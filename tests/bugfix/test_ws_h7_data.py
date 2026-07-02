"""WS-H7 bug audit: behavioral tests for data manifest/build-cache modules."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from tps_cofolding.backends.boltz.cache_topology import CacheTopologyBundle
from tps_cofolding.data import pool_cv_config
from tps_cofolding.data.corpus_split import SplitResult, split_targets
from tps_cofolding.data.gb99dms_build_caches import ensure_gb99dms_native_x1_cache
from tps_cofolding.data.gb99dms_manifest import (
    _effective_cluster_id,
    compute_cluster_weights,
    write_split_manifests,
)
from tps_cofolding.data.md_boltz_align import (
    align_md_frame_to_boltz_x1,
    map_md_coords_to_boltz_inventory,
    mdtraj_coord_by_key,
    mdtraj_heavy_coord_by_key,
)
from tps_cofolding.data.mdd_build_caches import ensure_mdd_native_x1_cache
from tps_cofolding.data.mdd_catalog import MddTarget
from tps_cofolding.data.mdd_manifest import compute_cluster_weights as mdd_compute_cluster_weights
from tps_cofolding.data.mdd_manifest import write_split_manifests as mdd_write_split_manifests
from tps_cofolding.io.all_atom_topology import AllAtomTopology
from tps_cofolding.training.bm_target_holo import X1_CACHE_VERSION


# --- helpers --------------------------------------------------------------------


def _minimal_topo(*, include_h: bool = True) -> AllAtomTopology:
    keys: list[tuple[str, int, str]] = [("A", 1, "N"), ("A", 1, "CA"), ("A", 1, "C")]
    heavy_mask = np.array([True, True, True], dtype=bool)
    if include_h:
        keys.append(("A", 1, "H"))
        heavy_mask = np.append(heavy_mask, False)
    parent = np.array([-1, 0, 1, 1], dtype=np.int64)[: len(keys)]
    heavy_to_all = np.arange(sum(heavy_mask), dtype=np.int64)
    z = np.array([7, 6, 6, 1][: len(keys)], dtype=np.int64)
    return AllAtomTopology(
        atom_keys=tuple(keys),
        atomic_numbers=z,
        heavy_atom_mask=heavy_mask,
        parent_heavy_index=parent,
        heavy_to_all_index=heavy_to_all,
    )


def _mock_mdtraj_traj(frame_xyz_nm: list[list[float]]) -> SimpleNamespace:
    atoms = [
        SimpleNamespace(
            index=0,
            name=" N  ",
            residue=SimpleNamespace(resSeq=1, name="ALA", chain=SimpleNamespace(chain_id="A")),
        ),
        SimpleNamespace(
            index=1,
            name=" CA ",
            residue=SimpleNamespace(resSeq=1, name="ALA", chain=SimpleNamespace(chain_id="A")),
        ),
        SimpleNamespace(
            index=2,
            name=" C  ",
            residue=SimpleNamespace(resSeq=1, name="ALA", chain=SimpleNamespace(chain_id="A")),
        ),
    ]
    return SimpleNamespace(
        xyz=np.asarray([frame_xyz_nm], dtype=float),
        topology=SimpleNamespace(atoms=atoms),
    )


@dataclass
class _FakeGb99Target:
    name: str
    split: str = ""
    cluster_id: str = ""
    category: str = "folded"
    pdb_path: str = "target.pdb"
    yaml: str = ""
    n_chains: int = 1
    n_res: int = 1
    chain_sequences: dict[str, str] = field(default_factory=lambda: {"A": "A"})
    reference_pdb: str = ""
    hard_merge_key: str = ""

    def __post_init__(self) -> None:
        if not self.yaml:
            self.yaml = f"{self.name}.yaml"
        if not self.hard_merge_key:
            self.hard_merge_key = self.name

    def to_manifest_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "split": self.split,
            "cluster_id": self.cluster_id,
            "category": self.category,
            "pdb_path": self.pdb_path,
            "yaml": self.yaml,
            "n_chains": self.n_chains,
            "n_res": self.n_res,
            "chain_sequences": self.chain_sequences,
            "trajectories": [],
            "reference_pdb": self.reference_pdb,
            "hard_merge_key": self.hard_merge_key,
        }


@dataclass
class _FakeMddTarget(_FakeGb99Target):
    complex_dir: str = "complex"
    gro_path: str = "complex/reference.gro"
    pdb_path: str = "complex/target.pdb"
    n_ligands: int = 1
    ligands: list[object] = field(default_factory=list)

    def to_manifest_dict(self) -> dict[str, object]:
        base = super().to_manifest_dict()
        base.update(
            {
                "complex_dir": self.complex_dir,
                "gro_path": self.gro_path,
                "pdb_path": self.pdb_path,
                "n_ligands": self.n_ligands,
                "ligands": self.ligands,
            }
        )
        return base


def _split_result(targets: list[_FakeGb99Target]) -> SplitResult:
    return SplitResult(
        targets=targets,
        split_counts={"train": len(targets)},
        cluster_splits={t.cluster_id: t.split for t in targets if t.cluster_id},
        deleak_audit={"deleak_depth": 2, "val_test_seed_nodes": [], "leaked_node_count": 0, "removed_train_clusters": []},
        similarity_edges=[],
        hard_merge_edges=[],
    )


# --- pool_cv_config.py ----------------------------------------------------------


@pytest.mark.parametrize(
    ("backend", "expected"),
    [
        ("gb99dms", "gb99dms"),
        ("GB99DMS_CUDA", "gb99dms"),
        ("amber_gb_cuda", "mdd"),
        ("torchmd_amber_gb", "torchmd_amber"),
    ],
)
def test_pool_name_for_backend_normalizes_case(backend: str, expected: str) -> None:
    assert pool_cv_config.pool_name_for_backend(backend) == expected


def test_fes_cv_names_for_backend_unknown_raises() -> None:
    with pytest.raises(ValueError, match="no canonical FES CV mapping"):
        pool_cv_config.fes_cv_names_for_backend("unknown_backend")


def test_fes_cv_names_for_pool_returns_canonical_pair() -> None:
    assert pool_cv_config.fes_cv_names_for_pool("MDD") == ("ligand_rmsd", "ligand_contacts")


def test_cv_names_match_fes_ignores_configured_case() -> None:
    assert pool_cv_config.cv_names_match_fes(["RG", "RMSD"], mlip_backend="gb99dms") is True


def test_reference_cv_cache_dir_for_backend() -> None:
    assert pool_cv_config.reference_cv_cache_dir_for_backend("gb99dms") == "cache/gb99dms_ref_cvs"
    assert pool_cv_config.reference_cv_cache_dir_for_backend("amber_gb_cuda") == "cache/mdd_ref_cvs"
    assert pool_cv_config.reference_cv_cache_dir_for_backend("torchmd_amber_gb") is None


def test_resolve_sampler_eval_cv_names_prefers_explicit_opes_list() -> None:
    resolved = pool_cv_config.resolve_sampler_eval_cv_names(
        opes_cv_names=(" Ligand_RMSD ", "LIGAND_CONTACTS"),
        mlip_backend="gb99dms",
    )
    assert resolved == ("ligand_rmsd", "ligand_contacts")


def test_resolve_sampler_eval_cv_names_falls_back_to_backend_registry() -> None:
    resolved = pool_cv_config.resolve_sampler_eval_cv_names(
        opes_cv_names=None,
        mlip_backend="amber_gb_cuda",
    )
    assert resolved == ("ligand_rmsd", "ligand_contacts")


def test_validate_fkc_differentiable_rejects_non_diff_cvs() -> None:
    with pytest.raises(ValueError, match="not FKC-differentiable"):
        pool_cv_config.validate_fkc_differentiable(["rg", "openmm"])


def test_cv_names_require_topo_for_eval_true_for_ligand_cvs() -> None:
    assert pool_cv_config.cv_names_require_topo_for_eval(["ligand_rmsd", "ligand_contacts"]) is True
    assert pool_cv_config.cv_names_require_topo_for_eval(["rg", "rmsd"]) is False


def test_warn_if_opes_bias_cv_mismatch_logs(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        pool_cv_config.warn_if_opes_bias_cv_mismatch(
            mlip_backend="gb99dms",
            bias_cv=["ligand_rmsd", "ligand_contacts"],
        )
    assert any("does not match canonical FES CVs" in record.message for record in caplog.records)


# --- md_boltz_align.py ----------------------------------------------------------


def test_mdtraj_coord_by_key_converts_nm_to_angstrom() -> None:
    traj = _mock_mdtraj_traj([[0.1, 0.2, 0.3], [0.11, 0.21, 0.31], [0.12, 0.22, 0.32]])
    coords = mdtraj_coord_by_key(traj, 0)
    assert coords[("A", 1, "N")] == pytest.approx([1.0, 2.0, 3.0])
    assert coords[("A", 1, "CA")] == pytest.approx([1.1, 2.1, 3.1])


def test_mdtraj_coord_by_key_normalizes_blank_chain_to_a() -> None:
    atom = SimpleNamespace(
        index=0,
        name=" CA ",
        residue=SimpleNamespace(resSeq=1, name="ALA", chain=SimpleNamespace(chain_id="")),
    )
    traj = SimpleNamespace(
        xyz=np.asarray([[[0.2, 0.3, 0.4]]], dtype=float),
        topology=SimpleNamespace(atoms=[atom]),
    )
    coords = mdtraj_coord_by_key(traj, 0)
    assert ("A", 1, "CA") in coords


def test_mdtraj_heavy_coord_by_key_excludes_hydrogens() -> None:
    atoms = [
        SimpleNamespace(
            index=0,
            name=" CA ",
            residue=SimpleNamespace(resSeq=1, name="ALA", chain=SimpleNamespace(chain_id="A")),
        ),
        SimpleNamespace(
            index=1,
            name=" HA ",
            residue=SimpleNamespace(resSeq=1, name="ALA", chain=SimpleNamespace(chain_id="A")),
        ),
    ]
    traj = SimpleNamespace(
        xyz=np.asarray([[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]], dtype=float),
        topology=SimpleNamespace(atoms=atoms),
    )
    heavy = mdtraj_heavy_coord_by_key(traj, 0)
    assert ("A", 1, "CA") in heavy
    assert ("A", 1, "HA") not in heavy


def test_map_md_coords_to_boltz_inventory_matches_hydrogen_aliases() -> None:
    topo = _minimal_topo(include_h=True)
    md_coords = {
        ("A", 1, "N"): [0.0, 0.0, 0.0],
        ("A", 1, "CA"): [1.0, 0.0, 0.0],
        ("A", 1, "C"): [2.0, 0.0, 0.0],
        ("A", 1, "H"): [1.0, 1.0, 0.0],
    }
    mapped = map_md_coords_to_boltz_inventory(topo, md_coords)
    assert mapped[("A", 1, "H")] == [1.0, 1.0, 0.0]


def test_align_md_frame_to_boltz_x1_requires_all_atom_topology() -> None:
    bundle = CacheTopologyBundle(
        target_name="demo",
        all_atom_topology=None,  # type: ignore[arg-type]
        topo_npz=Path("topo.npz"),
        processed_dir=Path("processed"),
        n_real=3,
        n_padded=4,
    )
    with pytest.raises(ValueError, match="no all_atom_topology"):
        align_md_frame_to_boltz_x1(_mock_mdtraj_traj([[0.1, 0.2, 0.3]] * 3), 0, bundle)


def test_align_md_frame_to_boltz_x1_maps_complete_heavy_frame() -> None:
    topo = _minimal_topo(include_h=False)
    bundle = CacheTopologyBundle(
        target_name="demo",
        all_atom_topology=topo,
        topo_npz=Path("topo.npz"),
        processed_dir=Path("processed"),
        n_real=3,
        n_padded=3,
    )
    traj = _mock_mdtraj_traj([[0.1, 0.2, 0.3], [0.11, 0.21, 0.31], [0.12, 0.22, 0.32]])
    x1, mask = align_md_frame_to_boltz_x1(
        traj,
        0,
        bundle,
        require_complete_hydrogens=False,
    )
    assert x1.shape == (1, 3, 3)
    assert mask.shape == (1, 3)


# --- gb99dms_manifest.py / mdd_manifest.py --------------------------------------


def test_effective_cluster_id_treats_empty_as_singleton() -> None:
    assert _effective_cluster_id({"name": "solo", "cluster_id": ""}) == "_singleton_solo"
    assert _effective_cluster_id({"name": "clustered", "cluster_id": "cluster_0001"}) == "cluster_0001"


def test_compute_cluster_weights_inverse_cluster_size() -> None:
    entries = [
        {"name": "a", "cluster_id": "c1"},
        {"name": "b", "cluster_id": "c1"},
        {"name": "c", "cluster_id": "c2"},
    ]
    weights = compute_cluster_weights(entries)
    assert weights["a"] == pytest.approx(weights["b"])
    assert weights["c"] > weights["a"]
    assert sum(weights.values()) == pytest.approx(1.0)


def test_compute_cluster_weights_treats_empty_cluster_ids_as_singletons() -> None:
    entries = [
        {"name": "a", "cluster_id": ""},
        {"name": "b", "cluster_id": ""},
    ]
    weights = compute_cluster_weights(entries)
    assert weights["a"] == pytest.approx(0.5)
    assert weights["b"] == pytest.approx(0.5)


@pytest.mark.parametrize("compute_fn", [compute_cluster_weights, mdd_compute_cluster_weights])
def test_manifest_cluster_weight_helpers_match(compute_fn) -> None:
    entries = [{"name": "x", "cluster_id": "cluster_0000"}]
    assert compute_fn(entries) == {"x": pytest.approx(1.0)}


def test_write_split_manifests_writes_cluster_weight_and_corpus_metadata(tmp_path: Path) -> None:
    targets = [
        _FakeGb99Target(name="alpha", split="train", cluster_id="cluster_0000"),
        _FakeGb99Target(name="beta", split="train", cluster_id="cluster_0000"),
    ]
    result = _split_result(targets)
    out_root = tmp_path / "gb99dms"
    repo_root = tmp_path

    paths = write_split_manifests(result, out_root=out_root, repo_root=repo_root, seed=7)
    assert paths["train"].is_file()

    manifest = json.loads(paths["train"].read_text())
    assert len(manifest) == 2

    weights = json.loads((out_root / "train" / "cluster_weights.json").read_text())
    assert weights["alpha"] == pytest.approx(weights["beta"])

    corpus = (out_root / "train" / "gb99dms_corpus.yaml").read_text()
    assert "n_entries: 2" in corpus
    assert "n_unique_clusters: 1" in corpus
    assert (out_root / "train" / "alpha.yaml").is_file()


def test_write_split_manifests_counts_empty_cluster_ids_as_singletons(tmp_path: Path) -> None:
    targets = [
        _FakeGb99Target(name="solo_a", split="train", cluster_id=""),
        _FakeGb99Target(name="solo_b", split="train", cluster_id=""),
    ]
    result = _split_result(targets)
    write_split_manifests(result, out_root=tmp_path / "gb99dms", repo_root=tmp_path, seed=1)
    corpus = (tmp_path / "gb99dms" / "train" / "gb99dms_corpus.yaml").read_text()
    assert "n_unique_clusters: 2" in corpus


def test_mdd_write_split_manifests_skips_non_mdd_targets(tmp_path: Path) -> None:
    mdd_target = MddTarget(
        name="1abc",
        complex_dir="complex/1abc",
        gro_path="complex/1abc/reference.gro",
        pdb_path="complex/1abc/1abc.pdb",
        n_chains=1,
        n_res=10,
        n_ligands=0,
        chain_sequences={"A": "A"},
        ligands=[],
        split="train",
        cluster_id="cluster_0000",
    )
    result = SplitResult(
        targets=[mdd_target, {"name": "not-a-target"}],
        split_counts={"train": 1},
        cluster_splits={"cluster_0000": "train"},
        deleak_audit={"deleak_depth": 2, "val_test_seed_nodes": [], "leaked_node_count": 0, "removed_train_clusters": []},
        similarity_edges=[],
        hard_merge_edges=[],
    )
    mdd_write_split_manifests(result, out_root=tmp_path / "mdd", repo_root=tmp_path, seed=3)
    manifest = json.loads((tmp_path / "mdd" / "train" / "manifest.json").read_text())
    assert [entry["name"] for entry in manifest] == ["1abc"]
    assert (tmp_path / "mdd" / "train" / "mdd_corpus.yaml").is_file()


def test_corpus_split_merges_hard_merge_keys() -> None:
    targets = [
        _FakeGb99Target(name="a_conf1", hard_merge_key="shared", chain_sequences={"A": "AAAA"}),
        _FakeGb99Target(name="a_conf2", hard_merge_key="shared", chain_sequences={"A": "AAAA"}),
        _FakeGb99Target(name="other", hard_merge_key="other", chain_sequences={"A": "CCCC"}),
    ]
    result = split_targets(
        targets,
        threshold=0.99,
        train_frac=0.34,
        val_frac=0.33,
        test_frac=0.33,
        seed=1,
        deleak_depth=1,
    )
    assert result.targets[0].cluster_id == result.targets[1].cluster_id
    assert result.targets[0].cluster_id != result.targets[2].cluster_id
    assert result.hard_merge_edges


# --- gb99dms_build_caches.py / mdd_build_caches.py ------------------------------


def test_ensure_gb99dms_native_x1_cache_returns_existing_valid_cache(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    cache_path = cache_dir / "demo_native_x1.npz"
    bundle = SimpleNamespace(topo_npz=tmp_path / "topo.npz", atom_mask=torch.ones(3))

    cache_dir.mkdir(parents=True)

    with patch("tps_cofolding.training.bm_target_pdb.load_x1_cache") as mock_load:
        mock_load.return_value = (torch.zeros(3, 3), torch.ones(3), X1_CACHE_VERSION, {})
        cache_path.touch()
        out = ensure_gb99dms_native_x1_cache(
            name="demo",
            pdb_path=tmp_path / "demo.pdb",
            yaml_path=tmp_path / "demo.yaml",
            bundle=bundle,
            cache_dir=cache_dir,
        )
    assert out == cache_path


def test_ensure_gb99dms_native_x1_cache_requires_topo_npz(tmp_path: Path) -> None:
    bundle = SimpleNamespace(topo_npz=None, atom_mask=torch.ones(3))
    with pytest.raises(ValueError, match="no topo_npz"):
        ensure_gb99dms_native_x1_cache(
            name="demo",
            pdb_path=tmp_path / "demo.pdb",
            yaml_path=tmp_path / "demo.yaml",
            bundle=bundle,
            cache_dir=tmp_path / "cache",
            force_rebuild=True,
        )


def test_ensure_mdd_native_x1_cache_returns_existing_valid_cache(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    cache_path = cache_dir / "demo_native_x1.npz"
    bundle = SimpleNamespace(
        all_atom_topology=object(),
        topo_npz=tmp_path / "topo.npz",
        atom_mask=torch.ones(3),
    )

    cache_dir.mkdir(parents=True)

    with patch("tps_cofolding.data.mdd_build_caches.load_x1_cache") as mock_load:
        mock_load.return_value = (torch.zeros(3, 3), torch.ones(3), X1_CACHE_VERSION, {})
        cache_path.touch()
        out = ensure_mdd_native_x1_cache(
            name="demo",
            pdb_path=tmp_path / "demo.pdb",
            bundle=bundle,
            cache_dir=cache_dir,
        )
    assert out == cache_path


def test_ensure_mdd_native_x1_cache_requires_all_atom_topology(tmp_path: Path) -> None:
    bundle = SimpleNamespace(all_atom_topology=None, topo_npz=tmp_path / "topo.npz", atom_mask=torch.ones(3))
    with pytest.raises(ValueError, match="missing all_atom_topology"):
        ensure_mdd_native_x1_cache(
            name="demo",
            pdb_path=tmp_path / "demo.pdb",
            bundle=bundle,
            cache_dir=tmp_path / "cache",
            force_rebuild=True,
        )


def test_ensure_mdd_native_x1_cache_builds_when_missing(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    bundle = SimpleNamespace(
        all_atom_topology=_minimal_topo(include_h=False),
        topo_npz=tmp_path / "topo.npz",
        atom_mask=torch.ones(3),
    )
    fake_x1 = torch.arange(9, dtype=torch.float32).view(3, 3)
    fake_mask = torch.ones(3)

    with (
        patch("tps_cofolding.data.mdd_build_caches.load_x1_cache", side_effect=FileNotFoundError),
        patch("tps_cofolding.io.boltz_npz_export.load_topo", return_value=(MagicMock(), 3)),
        patch("tps_cofolding.data.mdd_build_caches.resolve_bm_pdb_text", return_value="ATOM"),
        patch(
            "tps_cofolding.training.bm_target_holo.load_native_x1_holo_all_atom",
            return_value=(fake_x1, fake_mask, {"backend": "test"}),
        ),
        patch("tps_cofolding.io.ligand_h_inventory.resolve_mol_dirs_for_bundle", return_value=None),
        patch("tps_cofolding.data.mdd_build_caches.save_x1_cache") as mock_save,
    ):
        out = ensure_mdd_native_x1_cache(
            name="demo",
            pdb_path=tmp_path / "demo.pdb",
            bundle=bundle,
            cache_dir=cache_dir,
            force_rebuild=True,
        )

    assert out == cache_dir / "demo_native_x1.npz"
    mock_save.assert_called_once()
