"""Periodic all-walker structure dumps: config, cadence, and mmCIF round-trip."""

from __future__ import annotations

import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from tps_cofolding.backends.boltz.constants import (
    NONPOLYMER_MOL_TYPE,
    PROTEIN_MOL_TYPE,
    RNA_MOL_TYPE,
)
from tps_cofolding.evaluation.tps.oneopes_checkpoint import (
    CheckpointError,
    CompatibilitySpec,
)
from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
from tps_cofolding.evaluation.tps.replica_exchange import (
    OneOPESProgress,
    OneOPESRunState,
    ReplicaState,
    _maybe_dump_all_walker_structures,
    advance_oneopes_round,
    init_oneopes_state,
)
from tps_cofolding.evaluation.tps.studies.oneopes import (
    _build_compatibility_spec,
    _parse_structure_dump_settings,
    _resolve_structure_dump_topology,
)
from tps_cofolding.evaluation.tps.structure_dump import (
    StructureDumpRuntime,
    StructureDumpSettings,
    structure_v2_from_all_atom_topology,
    write_all_walker_snapshot,
)
from tps_cofolding.io.all_atom_topology import (
    AllAtomTopology,
    chain_mol_types_from_structure,
    ensure_chain_mol_types,
)
from tps_cofolding.io.boltz_npz_export import load_topo
from tps_cofolding.physics.openmm.boltz_pdb import boltz_coords_to_mmcif_string

from tests.test_tps_loop import LoopFakeKernel, _terminal_x_cv


def _compat(**overrides: object) -> CompatibilitySpec:
    kwargs: dict[str, object] = dict(
        oneopes_mode="oneopes",
        n_replicas=2,
        replica_configs=({"kbt": 2.5}, {"kbt": 2.5}),
        exchange_interval=1,
        n_walkers_per_replica=1,
        master_seed=1,
        world_size=1,
    )
    kwargs.update(overrides)
    return CompatibilitySpec(**kwargs)  # type: ignore[arg-type]


def test_structure_dump_settings_default_when_block_absent() -> None:
    settings = _parse_structure_dump_settings({})
    assert settings.interval_rounds == 250
    assert settings.scope == "all_walkers"
    # mmCIF needs a CV topology; studies that never asked for it must still
    # start. Campaign YAMLs that want both formats name them explicitly.
    assert settings.formats == ("npz",)


def test_structure_dump_settings_default_when_block_empty() -> None:
    settings = _parse_structure_dump_settings({"study": {"structure_dump": {}}})
    assert settings.interval_rounds == 250
    assert settings.scope == "all_walkers"
    assert list(settings.formats) == ["npz"]


def test_structure_dump_settings_honours_explicit_values() -> None:
    settings = _parse_structure_dump_settings(
        {
            "study": {
                "structure_dump": {
                    "interval_rounds": 2,
                    "scope": "all_walkers",
                    "formats": ["npz"],
                },
            },
        },
    )
    assert settings.interval_rounds == 2
    assert settings.scope == "all_walkers"
    assert settings.formats == ("npz",)


@pytest.mark.parametrize("interval", [0, -1, -250])
def test_structure_dump_rejects_non_positive_interval(interval: int) -> None:
    with pytest.raises(ValueError, match="interval_rounds"):
        _parse_structure_dump_settings(
            {"study": {"structure_dump": {"interval_rounds": interval}}},
        )


def test_structure_dump_interval_override_beats_the_campaign() -> None:
    """A short run needs a short cadence without editing the campaign YAML.

    Every ablation cell ships ``interval_rounds: 250``, so a 20-round smoke at
    the campaign's own cadence writes no snapshot at all and the artifact check
    reports a missing dump for a reason that has nothing to do with the writer.
    """
    campaign = {
        "study": {
            "structure_dump": {
                "interval_rounds": 250,
                "scope": "all_walkers",
                "formats": ["npz", "mmcif"],
            },
        },
    }
    settings = _parse_structure_dump_settings(campaign, interval_override=2)
    assert settings.interval_rounds == 2
    # Only the cadence is overridden; scope and formats stay as configured.
    assert settings.scope == "all_walkers"
    assert settings.formats == ("npz", "mmcif")
    # None means "leave the campaign alone", not "fall back to the default".
    assert _parse_structure_dump_settings(campaign).interval_rounds == 250
    assert (
        _parse_structure_dump_settings(campaign, interval_override=None).interval_rounds
        == 250
    )


@pytest.mark.parametrize("interval", [0, -1])
def test_structure_dump_override_is_validated_and_names_its_source(
    interval: int,
) -> None:
    """A bad override must not be reported as a bad campaign key."""
    with pytest.raises(ValueError, match="--structure-dump-interval"):
        _parse_structure_dump_settings({}, interval_override=interval)


def test_structure_dump_rejects_unknown_scope() -> None:
    with pytest.raises(ValueError, match="scope"):
        _parse_structure_dump_settings(
            {"study": {"structure_dump": {"scope": "replica0_only"}}},
        )


def test_structure_dump_rejects_unknown_format() -> None:
    with pytest.raises(ValueError, match="format"):
        _parse_structure_dump_settings(
            {"study": {"structure_dump": {"formats": ["npz", "pdb"]}}},
        )


def test_topology_resolution_names_an_unconfigured_campaign() -> None:
    """No topology configured at all is one reason, and it is reported as such."""
    topology, n_struct, reason = _resolve_structure_dump_topology({}, None)
    assert topology is None
    assert n_struct is None
    assert reason is not None
    assert "topo_npz" in reason


def test_topology_resolution_distinguishes_an_absent_cache(tmp_path: Path) -> None:
    """A configured-but-uncached topology is a different failure from an absent one.

    The campaign named where its topology lives and the file had simply not been
    built. That is a cache to build, not a campaign that never wanted mmCIF, and
    the caller has to be able to tell the two apart.
    """
    missing = tmp_path / "not_built_yet.npz"
    campaign = {"study": {"topo_npz": str(missing)}}
    topology, n_struct, reason = _resolve_structure_dump_topology(campaign, None)
    assert topology is None
    assert n_struct is None
    assert reason is not None
    assert str(missing) in reason
    # Distinguishable from the unconfigured case, not just non-empty.
    assert reason != _resolve_structure_dump_topology({}, None)[2]


def test_topology_resolution_prefers_the_session_topology() -> None:
    """An all-atom topology on the session wins and reports no reason."""

    class _Topo:
        n_all = 17

    class _Bundle:
        all_atom_topology = _Topo()

    class _Session:
        bundle = _Bundle()

    topology, n_struct, reason = _resolve_structure_dump_topology(
        {}, {"session": _Session()},
    )
    assert topology is not None
    assert n_struct == 17
    assert reason is None


def test_structure_dump_cadence_mismatch_fails_resume() -> None:
    checkpoint = _compat(structure_dump_interval_rounds=250)
    runtime = _compat(structure_dump_interval_rounds=100)
    with pytest.raises(CheckpointError, match="structure_dump_interval_rounds"):
        checkpoint.validate_against(runtime)


def test_structure_dump_fields_round_trip_canonical_dict() -> None:
    spec = _compat(
        structure_dump_interval_rounds=2,
        structure_dump_scope="all_walkers",
        structure_dump_formats=("npz",),
    )
    restored = CompatibilitySpec.from_canonical_dict(spec.canonical_dict())
    assert restored.structure_dump_interval_rounds == 2
    assert restored.structure_dump_scope == "all_walkers"
    assert restored.structure_dump_formats == ("npz",)
    restored.validate_against(spec)
    keys = list(spec.canonical_dict())
    assert keys == sorted(keys)


def test_build_compatibility_spec_threads_structure_dump() -> None:
    from tps_cofolding.evaluation.tps.replica_config import ReplicaExchangeConfig

    replica_cfg = ReplicaExchangeConfig(
        replicas=(
            ReplicaConfig(kbt=2.5, score_scale=1.0),
            ReplicaConfig(kbt=2.5, score_scale=0.9),
        ),
        exchange_interval=2,
    )
    spec = _build_compatibility_spec(
        explore_mode="oneopes",
        replica_cfg=replica_cfg,
        bias_engine="torch",
        leading_pace=1,
        exchange_interval=2,
        n_walkers=1,
        master_seed=7,
        world_size=1,
        collect_replica0_interval=50,
        shared_explore=False,
        leading_ndim=2,
        aux_names=(),
        deterministic=True,
        structure_dump_interval_rounds=2,
        structure_dump_scope="all_walkers",
        structure_dump_formats=("npz", "mmcif"),
    )
    assert spec.structure_dump_interval_rounds == 2
    assert spec.structure_dump_scope == "all_walkers"
    assert spec.structure_dump_formats == ("npz", "mmcif")
    assert spec.collect_replica0_interval == 50


def _empty_progress() -> OneOPESProgress:
    return OneOPESProgress(
        n_shoot=0,
        n_shoot_accepted=0,
        n_exchange=0,
        n_exchange_accepted=0,
        per_replica=[],
    )


def _dump_runtime(
    tmp_path: Path,
    *,
    interval_rounds: int,
    formats: tuple[str, ...] = ("npz",),
    topology: object | None = None,
    n_struct: int | None = None,
) -> StructureDumpRuntime:
    return StructureDumpRuntime(
        settings=StructureDumpSettings(
            interval_rounds=interval_rounds,
            scope="all_walkers",
            formats=formats,
        ),
        checkpoint_root=tmp_path / "checkpoints",
        topology=topology,
        n_struct=n_struct,
    )


N_PROD_WALKERS = 148


def test_six_rounds_at_interval_two_dump_three_all_walker_snapshots(
    tmp_path: Path,
) -> None:
    kernel = LoopFakeKernel()
    configs = tuple(ReplicaConfig(kbt=1.0, score_scale=1.0 + 0.01 * i) for i in range(N_PROD_WALKERS))
    state = init_oneopes_state(
        kernel,
        _terminal_x_cv,
        configs,
        explore_biases=tuple(None for _ in range(N_PROD_WALKERS)),
        slot_groups=tuple(0 for _ in range(N_PROD_WALKERS)),
    )
    dump = _dump_runtime(tmp_path, interval_rounds=2, formats=("npz",))
    rng = random.Random(0)
    for mc_step in range(1, 7):
        advance_oneopes_round(
            state,
            mc_step,
            kernel,
            _terminal_x_cv,
            exchange_interval=0,
            rng=rng,
            collect_replica0_interval=1000,
            record_terminal_clash_count=False,
            reshuffle_prob=1.0,
            structure_dump=dump,
        )

    snap_dirs = sorted((tmp_path / "checkpoints").glob("step_*/structures"))
    assert [p.parent.name for p in snap_dirs] == [
        "step_000000000002",
        "step_000000000004",
        "step_000000000006",
    ]
    for snap in snap_dirs:
        npz_path = snap / "all_walkers.npz"
        assert npz_path.is_file()
        payload = np.load(npz_path)
        assert payload["coords"].shape[0] == N_PROD_WALKERS
        for key in (
            "replica_idx",
            "walker_idx",
            "mc_step",
            "score_scale",
            "log_path_weight",
        ):
            assert payload[key].shape[0] == N_PROD_WALKERS, key


def test_structure_dump_cadence_is_independent_of_replica0_collect(
    tmp_path: Path,
) -> None:
    kernel = LoopFakeKernel()
    configs = (ReplicaConfig(kbt=1.0), ReplicaConfig(kbt=1.0, score_scale=0.5))
    state = init_oneopes_state(
        kernel,
        _terminal_x_cv,
        configs,
        explore_biases=(None, None),
    )
    dump = _dump_runtime(tmp_path, interval_rounds=2, formats=("npz",))
    rng = random.Random(1)
    for mc_step in range(1, 5):
        advance_oneopes_round(
            state,
            mc_step,
            kernel,
            _terminal_x_cv,
            exchange_interval=0,
            rng=rng,
            collect_replica0_interval=1000,
            record_terminal_clash_count=False,
            reshuffle_prob=1.0,
            structure_dump=dump,
        )
    assert len(state.replica0_terminals) == 0
    assert len(list((tmp_path / "checkpoints").glob("step_*/structures/all_walkers.npz"))) == 2


def _tiny_all_atom_topology() -> AllAtomTopology:
    keys = (("A", 1, "N"), ("A", 1, "CA"), ("A", 1, "C"))
    return AllAtomTopology(
        atom_keys=keys,
        atomic_numbers=np.array([7, 6, 6], dtype=np.int64),
        heavy_atom_mask=np.ones(3, dtype=bool),
        parent_heavy_index=np.arange(3, dtype=np.int64),
        heavy_to_all_index=np.arange(3, dtype=np.int64),
        residue_names={("A", 1): "ALA"},
    )


# --- the Boltz-Structure branch, which the five Boltz targets take -------------

#: Prepped topology for a real campaign target. Absent on a fresh checkout, so
#: the test that uses it skips rather than failing; the synthetic test below
#: covers the same writer unconditionally.
_CHIGNOLIN_TOPO = Path(
    "cache/boltz_prep/gb99dms/boltz_prep_chignolin/processed/structures/chignolin.npz",
)


def _cif_atoms(gemmi_mod: Any, cif: str) -> tuple[np.ndarray, list[str]]:
    model = gemmi_mod.read_structure_string(cif)[0]
    atoms = [atom for chain in model for residue in chain for atom in residue]
    coords = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in atoms], dtype=np.float64)
    return coords, [a.name.strip() for a in atoms]


def test_boltz_structure_mmcif_round_trips_a_real_prepped_target() -> None:
    """Atom naming and coordinates survive the writer on a real Boltz topology."""
    gemmi = pytest.importorskip("gemmi")
    if not _CHIGNOLIN_TOPO.is_file():
        pytest.skip(f"prepped topology not cached at {_CHIGNOLIN_TOPO}")
    topology, n_struct = load_topo(_CHIGNOLIN_TOPO)
    coords = np.random.default_rng(0).normal(scale=5.0, size=(n_struct, 3))

    cif_coords, names = _cif_atoms(
        gemmi, boltz_coords_to_mmcif_string(topology, n_struct, coords),
    )

    assert cif_coords.shape == (n_struct, 3)
    # float32 is the storage dtype inside the Boltz Structure, so the round-trip
    # is exact only to single precision.
    np.testing.assert_allclose(cif_coords, coords, atol=1.0e-4, rtol=0.0)
    assert names == [str(name) for name in topology.atoms["name"][:n_struct]]


def test_padding_rows_past_n_struct_are_ignored() -> None:
    """Live terminals carry window padding; the writer must drop it, not emit it."""
    pytest.importorskip("gemmi")
    if not _CHIGNOLIN_TOPO.is_file():
        pytest.skip(f"prepped topology not cached at {_CHIGNOLIN_TOPO}")
    topology, n_struct = load_topo(_CHIGNOLIN_TOPO)
    coords = np.random.default_rng(1).normal(scale=5.0, size=(n_struct, 3))
    padded = np.vstack([coords, np.zeros((7, 3))])

    assert boltz_coords_to_mmcif_string(
        topology, n_struct, padded,
    ) == boltz_coords_to_mmcif_string(topology, n_struct, coords)


def test_too_few_coordinate_rows_is_rejected() -> None:
    pytest.importorskip("gemmi")
    if not _CHIGNOLIN_TOPO.is_file():
        pytest.skip(f"prepped topology not cached at {_CHIGNOLIN_TOPO}")
    topology, n_struct = load_topo(_CHIGNOLIN_TOPO)
    with pytest.raises(ValueError, match=r"expected coords \(76, 3\)"):
        boltz_coords_to_mmcif_string(topology, n_struct, np.zeros((3, 3)))


def test_a_non_finite_terminal_is_rejected_before_it_reaches_disk() -> None:
    """A blown-up walker must fail loudly, not write a NaN structure."""
    topology = structure_v2_from_all_atom_topology(
        _tiny_all_atom_topology(),
        np.zeros((3, 3)),
    )
    coords = np.zeros((3, 3))
    coords[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite coordinates"):
        boltz_coords_to_mmcif_string(topology, 3, coords)


def test_a_synthetic_boltz_structure_round_trips_without_a_prep_cache() -> None:
    gemmi = pytest.importorskip("gemmi")
    topology = structure_v2_from_all_atom_topology(
        _tiny_all_atom_topology(),
        np.zeros((3, 3)),
    )
    coords = np.array([[1.5, 2.5, 3.5], [4.5, 5.5, 6.5], [7.5, 8.5, 9.5]])

    cif_coords, names = _cif_atoms(
        gemmi, boltz_coords_to_mmcif_string(topology, 3, coords),
    )

    np.testing.assert_allclose(cif_coords, coords, atol=1.0e-4, rtol=0.0)
    assert names == ["N", "CA", "C"]


def test_dumped_mmcif_round_trips_coords_against_npz(tmp_path: Path) -> None:
    gemmi = pytest.importorskip("gemmi")
    topology = _tiny_all_atom_topology()
    coords = np.array(
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]],
        dtype=np.float64,
    )
    traj = torch.zeros(5, 1, 3, 3, dtype=torch.float64)
    traj[-1, 0] = torch.as_tensor(coords)
    path = TPSPath(trajectory=traj, sigmas=torch.linspace(10.0, 0.1, 5))
    state = OneOPESRunState(
        replicas=[
            ReplicaState(
                config=ReplicaConfig(kbt=1.0, score_scale=1.25),
                path=path,
                group_idx=0,
                walker_idx=0,
            ),
        ],
        completed_round=0,
        exchange_round=0,
        replica0_terminals=[],
        replica0_samples=[],
        all_replica_samples=[],
        progress=_empty_progress(),
    )
    dump = _dump_runtime(
        tmp_path,
        interval_rounds=1,
        formats=("npz", "mmcif"),
        topology=topology,
        n_struct=3,
    )
    _maybe_dump_all_walker_structures(state, mc_step=1, structure_dump=dump)
    snap = tmp_path / "checkpoints" / "step_000000000001" / "structures"
    payload = np.load(snap / "all_walkers.npz")
    cif_files = sorted(snap.glob("*.cif"))
    assert len(cif_files) == 1
    st = gemmi.read_structure(str(cif_files[0]))
    model = st[0]
    cif_coords = np.array(
        [[atom.pos.x, atom.pos.y, atom.pos.z] for chain in model for residue in chain for atom in residue],
        dtype=np.float64,
    )
    assert cif_coords.shape[0] == 3
    np.testing.assert_allclose(cif_coords, payload["coords"][0], atol=1.0e-4, rtol=0.0)
    names = [atom.name.strip() for chain in model for residue in chain for atom in residue]
    assert names == ["N", "CA", "C"]
    residue = next(iter(next(iter(model))))
    assert residue.name == "ALA"
    assert residue.seqid.num == 1


def test_snapshot_records_the_temperature_factor_of_each_walker(tmp_path: Path) -> None:
    """Post-hoc tools label rungs by ``beta_scale``; the drift multiplier alone
    does not say which temperature a band-pass rung was written for."""
    kernel = LoopFakeKernel()
    configs = (
        ReplicaConfig(kbt=1.0),
        ReplicaConfig(kbt=1.0, score_scale=0.85, beta_scale=0.7),
        ReplicaConfig(kbt=1.0, score_scale=0.9, noise_scale=1.1),
    )
    state = init_oneopes_state(
        kernel,
        _terminal_x_cv,
        configs,
        explore_biases=(None, None, None),
    )
    dump = _dump_runtime(tmp_path, interval_rounds=1, formats=("npz",))
    _maybe_dump_all_walker_structures(state, mc_step=1, structure_dump=dump)
    payload = np.load(tmp_path / "checkpoints" / "step_000000000001" / "structures" / "all_walkers.npz")
    assert payload["score_scale"].tolist() == [1.0, 0.85, 0.9]
    assert payload["noise_scale"].tolist() == [1.0, 1.0, 1.1]
    beta = payload["beta_scale"]
    assert np.isnan(beta[0]) and np.isnan(beta[2])
    assert beta[1] == 0.7


def test_mmcif_walkers_defaults_to_every_walker_and_can_be_capped() -> None:
    assert _parse_structure_dump_settings({}).mmcif_walkers is None
    settings = _parse_structure_dump_settings(
        {"study": {"structure_dump": {"formats": ["npz", "mmcif"], "mmcif_walkers": 2}}},
    )
    assert settings.mmcif_walkers == 2


@pytest.mark.parametrize("value", [0, -3, 1.5, "two", True])
def test_mmcif_walkers_must_be_a_positive_count(value: object) -> None:
    with pytest.raises(ValueError, match="mmcif_walkers"):
        _parse_structure_dump_settings(
            {"study": {"structure_dump": {"formats": ["npz", "mmcif"], "mmcif_walkers": value}}},
        )


def test_capped_snapshot_names_atoms_once_and_keeps_every_coordinate(tmp_path: Path) -> None:
    """The npz holds every walker; the mmCIF files are there to name the atoms
    and to look at, and a thousand of them per round is only inodes."""
    pytest.importorskip("gemmi")
    topology = _tiny_all_atom_topology()
    replicas = []
    for walker in range(5):
        traj = torch.zeros(3, 1, 3, 3, dtype=torch.float64)
        traj[-1, 0] = torch.arange(9, dtype=torch.float64).reshape(3, 3) + walker
        replicas.append(
            ReplicaState(
                config=ReplicaConfig(kbt=1.0),
                path=TPSPath(trajectory=traj, sigmas=torch.linspace(10.0, 0.1, 3)),
                group_idx=0,
                walker_idx=walker,
            ),
        )
    state = OneOPESRunState(
        replicas=replicas,
        completed_round=0,
        exchange_round=0,
        replica0_terminals=[],
        replica0_samples=[],
        all_replica_samples=[],
        progress=_empty_progress(),
    )
    dump = StructureDumpRuntime(
        settings=StructureDumpSettings(
            interval_rounds=1, scope="all_walkers", formats=("npz", "mmcif"), mmcif_walkers=2,
        ),
        checkpoint_root=tmp_path / "checkpoints",
        topology=topology,
        n_struct=3,
    )
    _maybe_dump_all_walker_structures(state, mc_step=1, structure_dump=dump)
    snap = tmp_path / "checkpoints" / "step_000000000001" / "structures"
    assert np.load(snap / "all_walkers.npz")["coords"].shape[0] == 5
    assert sorted(p.name for p in snap.glob("*.cif")) == ["r000_w000.cif", "r000_w001.cif"]


# --- chain types: the all-atom branch writes each chain as Boltz typed it ------

#: Protein chain A, an RNA chain B (two nucleotides) and a lone PHE ligand E, as in
#: the EF-Tu ternary complex: residue names alone call B a ligand and E a protein.
#: Two residues per polymer: ihm writes any one-residue entity as a non-polymer.
_MIXED_KEYS = (
    ("A", 1, "N"), ("A", 1, "CA"), ("A", 1, "C"), ("A", 2, "N"), ("A", 2, "CA"), ("A", 2, "C"),
    ("B", 1, "P"), ("B", 1, "C1'"), ("B", 2, "P"), ("B", 2, "C1'"),
    ("E", 1, "N"), ("E", 1, "CA"), ("E", 1, "C"),
)
_MIXED_NAMES = {("A", 1): "ALA", ("A", 2): "GLY", ("B", 1): "A", ("B", 2): "G", ("E", 1): "PHE"}
_MIXED_TYPES = {"A": PROTEIN_MOL_TYPE, "B": RNA_MOL_TYPE, "E": NONPOLYMER_MOL_TYPE}


def _mixed_topology(chain_mol_types: dict[str, int] | None) -> AllAtomTopology:
    n = len(_MIXED_KEYS)
    return AllAtomTopology(
        atom_keys=_MIXED_KEYS,
        atomic_numbers=np.array([7, 6, 6, 7, 6, 6, 15, 6, 15, 6, 7, 6, 6], dtype=np.int64),
        heavy_atom_mask=np.ones(n, dtype=bool),
        parent_heavy_index=np.arange(n, dtype=np.int64),
        heavy_to_all_index=np.arange(n, dtype=np.int64),
        residue_names=dict(_MIXED_NAMES),
        chain_mol_types=chain_mol_types,
    )


def test_all_atom_structure_takes_the_boltz_chain_types() -> None:
    structure = structure_v2_from_all_atom_topology(
        _mixed_topology(dict(_MIXED_TYPES)), np.zeros((len(_MIXED_KEYS), 3)),
    )
    assert [str(c["name"]) for c in structure.chains] == ["A", "B", "E"]
    assert structure.chains["mol_type"].tolist() == [PROTEIN_MOL_TYPE, RNA_MOL_TYPE, NONPOLYMER_MOL_TYPE]
    # standard monomers of their own chain type; the PHE ligand is no polymer residue
    assert structure.residues["is_standard"].tolist() == [True, True, True, True, False]


def test_all_atom_structure_without_chain_types_keeps_the_residue_name_rule() -> None:
    """Inventories pickled before ``chain_mol_types`` fall back to the old guess."""
    structure = structure_v2_from_all_atom_topology(
        _mixed_topology(None), np.zeros((len(_MIXED_KEYS), 3)),
    )
    assert structure.chains["mol_type"].tolist() == [PROTEIN_MOL_TYPE, NONPOLYMER_MOL_TYPE, PROTEIN_MOL_TYPE]


def test_dumped_mmcif_writes_rna_as_a_polymer_and_the_ligand_as_hetero(tmp_path: Path) -> None:
    gemmi = pytest.importorskip("gemmi")
    n = len(_MIXED_KEYS)
    write_all_walker_snapshot(
        tmp_path,
        coords=np.arange(n * 3, dtype=np.float64).reshape(1, n, 3),
        replica_idx=np.array([0]),
        walker_idx=np.array([0]),
        mc_step=np.array([1]),
        score_scale=np.array([1.0]),
        log_path_weight=np.array([0.0]),
        formats=("mmcif",),
        topology=_mixed_topology(dict(_MIXED_TYPES)),
        n_struct=n,
    )
    st = gemmi.read_structure(str(tmp_path / "r000_w000.cif"))
    st.setup_entities()
    entity_of = {sub: ent for ent in st.entities for sub in ent.subchains}
    seen = {}
    for chain in st[0]:
        ent = entity_of[chain[0].subchain]
        seen[chain.name] = (ent.entity_type, ent.polymer_type, {res.het_flag for res in chain})
    assert seen["A"][:2] == (gemmi.EntityType.Polymer, gemmi.PolymerType.PeptideL)
    assert seen["B"] == (gemmi.EntityType.Polymer, gemmi.PolymerType.Rna, {"A"})
    assert seen["E"][0] == gemmi.EntityType.NonPolymer and seen["E"][2] == {"H"}


def test_chain_types_come_from_the_structure_and_reach_an_old_inventory() -> None:
    from boltz.data.types import Chain  # noqa: PLC0415

    chains = np.zeros(3, dtype=Chain)
    for i, (name, mt) in enumerate(_MIXED_TYPES.items()):
        chains[i]["name"] = name
        chains[i]["mol_type"] = mt
    structure = SimpleNamespace(chains=chains)
    assert chain_mol_types_from_structure(structure) == _MIXED_TYPES

    # an inventory pickled before the field existed: its __dict__ has no entry for it
    old = object.__new__(AllAtomTopology)
    state = dict(_mixed_topology(None).__dict__)
    del state["chain_mol_types"]
    old.__dict__.update(state)
    assert old.chain_mol_types is None
    assert ensure_chain_mol_types(old, structure).chain_mol_types == _MIXED_TYPES
    present = _mixed_topology({"A": PROTEIN_MOL_TYPE})
    assert ensure_chain_mol_types(present, structure) is present
