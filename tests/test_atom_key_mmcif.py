"""mmCIF output for backends whose atom layout is only an atom-key list.

The Boltz writer round-trips through ``boltz.data.write.mmcif``, which is absent
from the ``of3p`` environment, so every ConforNet cell would abort on a campaign
asking for mmCIF. These cover the gemmi writer that serves those cells, driven
from the same atom array the CVs index.
"""

from __future__ import annotations

import numpy as np
import pytest

from tps_cofolding.backends.of3p.trunk import atom_keys_from_of3p_atom_array
from tps_cofolding.io.atom_key_topology import (
    AtomKeyTopology,
    atom_key_coords_to_mmcif_string,
    atom_key_topology_from_atom_array,
)

BACKBONE = ("N", "CA", "C", "O")
ELEMENTS = {"N": "N", "CA": "C", "C": "C", "O": "O"}


class _AtomArray:
    """Stand-in for the biotite ``AtomArray`` OF3p carries on its query."""

    def __init__(
        self,
        n_res: int,
        *,
        chain: str = "A",
        resname: str = "ALA",
        first_res_id: int = 1,
    ) -> None:
        keys = [
            (res + first_res_id, name)
            for res in range(n_res)
            for name in BACKBONE
        ]
        self.chain_id = np.array([chain] * len(keys))
        self.res_id = np.array([r for r, _n in keys], dtype=np.int64)
        self.atom_name = np.array([n for _r, n in keys])
        self.res_name = np.array([resname] * len(keys))
        self.element = np.array([ELEMENTS[n] for _r, n in keys])

    def __len__(self) -> int:
        return int(len(self.res_id))


def _coords(n_atoms: int) -> np.ndarray:
    rng = np.random.default_rng(20260911)
    return rng.normal(scale=12.0, size=(n_atoms, 3))


def _read_mmcif(text: str):
    """Parse an mmCIF string without ``setup_entities``, which may split chains."""
    import gemmi

    return gemmi.make_structure_from_block(gemmi.cif.read_string(text).sole_block())


def test_topology_rows_match_the_cv_atom_key_order() -> None:
    """One source of truth: the topology must not reorder against the CV keys."""
    array = _AtomArray(5)
    topology = atom_key_topology_from_atom_array(array)
    assert list(topology.atom_keys) == atom_keys_from_of3p_atom_array(array)
    assert topology.n_all == 20
    assert topology.residue_names[1] == "ALA"
    assert topology.elements[1] == "C"


def test_trailing_padding_is_dropped_from_every_parallel_field() -> None:
    """Padding sits past the real atoms, so dropping it keeps rows aligned."""
    import torch

    array = _AtomArray(4)
    mask = torch.ones(len(array))
    mask[12:] = 0.0
    topology = atom_key_topology_from_atom_array(array, atom_mask=mask)
    assert topology.n_all == 12
    assert len(topology.residue_names) == 12
    assert len(topology.elements) == 12
    assert list(topology.atom_keys) == atom_keys_from_of3p_atom_array(
        array, atom_mask=mask,
    )
    assert {key[1] for key in topology.atom_keys} == {1, 2, 3}


def test_a_mask_with_an_interior_gap_is_refused() -> None:
    """Dropping interior atoms shifts later rows off the live coordinates.

    The live tensor keeps its own width and is indexed by position, so a topology
    whose rows have been closed up would label every following coordinate wrong.
    """
    import torch

    array = _AtomArray(4)
    mask = torch.ones(len(array))
    mask[4:8] = 0.0
    with pytest.raises(ValueError, match="leading prefix"):
        atom_key_topology_from_atom_array(array, atom_mask=mask)


def test_field_lengths_that_disagree_are_rejected() -> None:
    """The parallel fields are indexed together, so a short one is a silent bug."""
    with pytest.raises(ValueError, match="parallel"):
        AtomKeyTopology(
            atom_keys=(("A", 1, "N"), ("A", 1, "CA")),
            residue_names=("ALA",),
            elements=("N", "C"),
        )


def test_a_residue_split_across_the_layout_is_rejected() -> None:
    """mmCIF writes contiguous residue blocks, so a split residue cannot be written."""
    with pytest.raises(ValueError, match="contiguous"):
        AtomKeyTopology(
            atom_keys=(("A", 1, "N"), ("A", 2, "N"), ("A", 1, "CA")),
            residue_names=("ALA", "GLY", "ALA"),
            elements=("N", "N", "C"),
        )


def test_mmcif_round_trips_through_gemmi() -> None:
    """Atom count, naming, numbering and coordinates all survive the writer."""
    pytest.importorskip("gemmi")
    array = _AtomArray(6, chain="B", resname="GLY", first_res_id=7)
    topology = atom_key_topology_from_atom_array(array)
    xyz = _coords(topology.n_all)
    text = atom_key_coords_to_mmcif_string(topology, xyz, n_atoms=topology.n_all)

    st = _read_mmcif(text)
    atoms = [
        (chain.name, residue.seqid.num, residue.name, atom.name, atom.pos)
        for model in st
        for chain in model
        for residue in chain
        for atom in residue
    ]
    assert len(atoms) == topology.n_all
    for idx, (chain_name, seq_num, res_name, name, pos) in enumerate(atoms):
        assert (chain_name, seq_num, name) == topology.atom_keys[idx]
        assert res_name == topology.residue_names[idx]
        got = np.array([pos.x, pos.y, pos.z])
        # mmCIF stores three decimals, so this is the writer's full precision.
        assert np.allclose(got, xyz[idx], atol=1e-3)


def test_coords_narrower_than_the_layout_are_refused() -> None:
    """Writing fewer atoms than the topology names would mislabel every row."""
    array = _AtomArray(3)
    topology = atom_key_topology_from_atom_array(array)
    with pytest.raises(ValueError, match="12"):
        atom_key_coords_to_mmcif_string(
            topology, _coords(8), n_atoms=topology.n_all,
        )


def test_padded_coordinate_rows_beyond_the_layout_are_dropped() -> None:
    """Live tensors carry padding columns the topology does not name."""
    pytest.importorskip("gemmi")
    array = _AtomArray(3)
    topology = atom_key_topology_from_atom_array(array)
    xyz = _coords(topology.n_all + 9)
    text = atom_key_coords_to_mmcif_string(topology, xyz, n_atoms=topology.n_all)
    st = _read_mmcif(text)
    n_written = sum(len(residue) for model in st for chain in model for residue in chain)
    assert n_written == topology.n_all


def test_structure_dump_routes_this_topology_to_the_gemmi_writer() -> None:
    """The dump path must not fall through to the writer that needs boltz."""
    pytest.importorskip("gemmi")
    from tps_cofolding.evaluation.tps.structure_dump import _coords_to_mmcif_string

    array = _AtomArray(4)
    topology = atom_key_topology_from_atom_array(array)
    xyz = _coords(topology.n_all)
    text = _coords_to_mmcif_string(topology, xyz, n_atoms=topology.n_all)
    st = _read_mmcif(text)
    n_written = sum(len(residue) for model in st for chain in model for residue in chain)
    assert n_written == topology.n_all


def _fake_of3p_session(topology, *, on_conditioning: bool):
    """An OF3p session built from a stub denoiser, as the kernel tests do."""
    import torch

    from tps_cofolding.backends.of3p.kernel import build_of3p_session_from_modules
    from tps_cofolding.backends.of3p.sampler_core import OF3pConditioning

    cond = OF3pConditioning(
        batch={},
        s_inputs=torch.zeros(1, 2),
        s=torch.zeros(1, 2),
        z=torch.zeros(1, 2, 2),
        n_atoms=topology.n_all,
    )
    if on_conditioning:
        cond.backend_all_atom_topology = topology

    def _denoise(*, x_noisy, t_hat_noise_level, conditioning):
        del t_hat_noise_level, conditioning
        return x_noisy * 0.9

    return build_of3p_session_from_modules(
        _denoise,
        cond,
        n_atoms=topology.n_all,
        num_sampling_steps=2,
        backend_atom_keys=list(topology.atom_keys),
        backend_all_atom_topology=None if on_conditioning else topology,
    )


@pytest.mark.parametrize("on_conditioning", [True, False])
def test_session_carries_the_dump_topology(on_conditioning: bool) -> None:
    """The trunk attaches it to the conditioning; callers may pass it directly."""
    topology = atom_key_topology_from_atom_array(_AtomArray(3))
    session = _fake_of3p_session(topology, on_conditioning=on_conditioning)
    assert session.backend_all_atom_topology is topology
    # Reusing the name all_atom_topology would change CV construction, so the
    # session must not answer to it.
    assert getattr(session, "all_atom_topology", None) is None


def test_dump_resolver_finds_the_session_topology() -> None:
    """Without this the campaign refuses mmCIF even though a layout exists."""
    from tps_cofolding.evaluation.tps.studies.oneopes import (
        _resolve_structure_dump_topology,
    )

    topology = atom_key_topology_from_atom_array(_AtomArray(5))
    session = _fake_of3p_session(topology, on_conditioning=True)
    resolved, n_struct, reason = _resolve_structure_dump_topology(
        {}, {"session": session},
    )
    assert resolved is topology
    assert n_struct == topology.n_all
    assert reason is None


def test_dump_resolver_still_reports_a_session_with_no_layout() -> None:
    """A missing layout has to stay loud, not become an empty structure."""
    from tps_cofolding.evaluation.tps.studies.oneopes import (
        _resolve_structure_dump_topology,
    )

    topology = atom_key_topology_from_atom_array(_AtomArray(2))
    session = _fake_of3p_session(topology, on_conditioning=False)
    session.backend_all_atom_topology = None
    resolved, n_struct, reason = _resolve_structure_dump_topology(
        {}, {"session": session},
    )
    assert resolved is None
    assert n_struct is None
    assert reason


def test_multiple_chains_keep_their_own_residue_numbering() -> None:
    """Two chains may both start at residue 1 without colliding."""
    pytest.importorskip("gemmi")
    left = _AtomArray(3, chain="A")
    right = _AtomArray(2, chain="B")
    topology = AtomKeyTopology(
        atom_keys=(
            *atom_keys_from_of3p_atom_array(left),
            *atom_keys_from_of3p_atom_array(right),
        ),
        residue_names=tuple(["ALA"] * 12 + ["ALA"] * 8),
        elements=tuple(
            [ELEMENTS[k[2]] for k in atom_keys_from_of3p_atom_array(left)]
            + [ELEMENTS[k[2]] for k in atom_keys_from_of3p_atom_array(right)]
        ),
    )
    xyz = _coords(topology.n_all)
    text = atom_key_coords_to_mmcif_string(topology, xyz, n_atoms=topology.n_all)
    st = _read_mmcif(text)
    names = [chain.name for model in st for chain in model]
    assert set(names) == {"A", "B"}
    seq_ids = {
        chain.name: [residue.seqid.num for residue in chain]
        for model in st
        for chain in model
    }
    assert seq_ids == {"A": [1, 2, 3], "B": [1, 2]}
