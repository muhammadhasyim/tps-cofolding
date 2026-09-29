"""OneOPES MDD CV build must refuse collapsed native X1* placeholders."""

from __future__ import annotations

from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest
import torch

from tps_cofolding.data.native_targets.bm_target_pdb import save_x1_cache
from tps_cofolding.evaluation.tps.cv_setup import resolve_all_atom_topology_for_mdd_native
from tps_cofolding.evaluation.tps.studies import _kernel_build
from tps_cofolding.paths import repo_root
from tps_cofolding.io.all_atom_topology import AllAtomTopology
from tps_cofolding.physics.bias.factory import BiasConfig


def _aa_topo(n_ca: int = 4) -> AllAtomTopology:
    n = n_ca + 1
    keys = [("A", i + 1, "CA" if i < n_ca else "C1") for i in range(n)]
    heavy_mask = np.ones(n, dtype=bool)
    return AllAtomTopology(
        atom_keys=tuple(keys),
        atomic_numbers=np.full(n, 6, dtype=np.int64),
        heavy_atom_mask=heavy_mask,
        parent_heavy_index=np.arange(n, dtype=np.int64),
        heavy_to_all_index=np.arange(n, dtype=np.int64),
        residue_names={("A", i + 1): ("ALA" if i < n_ca else "LIG") for i in range(n)},
    )


def test_ensure_mdd_native_does_not_mutate_frozen_boltz_bundle() -> None:
    from dataclasses import dataclass

    native = np.ones((5664, 3), dtype=np.float64) * 50.0
    @dataclass(frozen=True)
    class _FrozenBundle:
        all_atom_topology: object | None = None
        batch: object | None = None

    bundle = _FrozenBundle(all_atom_topology=None, batch=None)
    session = SimpleNamespace(n_real=5664, bundle=bundle)

    def _pass_sanity(native_ang, aa_topo, **kwargs):
        return True, ""

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(
        "tps_cofolding.evaluation.tps.cv_setup.native_geometry_sanity_check",
        _pass_sanity,
    )
    monkeypatch.setattr(
        "tps_cofolding.evaluation.tps.cv_setup.resolve_all_atom_topology_for_mdd_native",
        lambda session, topo: _aa_topo(),
    )
    try:
        out = _kernel_build._ensure_mdd_native_ang(
            session,
            native,
            target="1a9u",
            topo_npz=Path("cache/boltz_prep/mdd/1a9u/processed/structures/1a9u.npz"),
            cache_dir=Path("cache/bm_targets/mdd"),
        )
        assert out.shape == native.shape
        assert bundle.all_atom_topology is None
    finally:
        monkeypatch.undo()


def test_resolve_all_atom_topology_from_prep_inventory() -> None:
    root = repo_root()
    topo = root / "cache/boltz_prep/mdd/1a9u/processed/structures/1a9u.npz"
    if not topo.is_file():
        pytest.skip("1a9u boltz prep not present")
    session = SimpleNamespace(bundle=SimpleNamespace(all_atom_topology=None, batch=None))
    aa_topo = resolve_all_atom_topology_for_mdd_native(session, topo)
    assert aa_topo is not None
    assert int(aa_topo.n_all) > 1000


def test_ensure_mdd_native_raises_when_collapsed_and_rebuild_fails(monkeypatch) -> None:
    native = np.zeros((5, 3), dtype=np.float64)
    aa_topo = _aa_topo()
    session = SimpleNamespace(
        n_real=5,
        bundle=SimpleNamespace(all_atom_topology=aa_topo, atom_mask=None),
    )

    def _no_rebuild(**kwargs):
        raise RuntimeError("no Boltz terminal fallback coords")

    monkeypatch.setattr(
        "tps_cofolding.evaluation.tps.cv_setup.resolve_mdd_tps_cv_context",
        _no_rebuild,
    )
    with pytest.raises(RuntimeError, match="Native X1|collapsed|geometry sanity|rebuild"):
        _kernel_build._ensure_mdd_native_ang(
            session,
            native,
            target="dummy_target",
            topo_npz=Path("missing.npz"),
            cache_dir=Path("cache/unused"),
        )


def test_build_study_cv_fn_mdd_runs_native_sanity(tmp_path: Path, monkeypatch) -> None:
    coords = np.zeros((5, 3), dtype=np.float64)
    path = tmp_path / "dummy_target_native_x1.npz"
    save_x1_cache(
        torch.from_numpy(coords).unsqueeze(0),
        torch.ones(1, 5),
        path,
        x1_source="test",
        target_name="dummy_target",
    )
    aa_topo = _aa_topo()
    session = SimpleNamespace(
        n_real=5,
        bundle=SimpleNamespace(all_atom_topology=aa_topo, atom_mask=None),
    )
    called: dict[str, bool] = {}

    def _ensure(session_obj, native_ang, **kwargs):
        called["yes"] = True
        raise RuntimeError("Native X1* still invalid after holo rebuild: collapsed native")

    monkeypatch.setattr(_kernel_build, "_ensure_mdd_native_ang", _ensure)
    campaign = {
        "system": {
            "benchmark": "mdd",
            "boltz_yaml": "data/boltz_yamls/hero/dummy_target.yaml",
        },
        "study": {
            "native_cache_dir": str(tmp_path),
            "topo_npz": str(tmp_path / "unused.npz"),
        },
    }
    bias = BiasConfig(
        engine="torch",
        method="opes_explore",
        kbt=2.4943398,
        pace=10,
        cvs=("ligand_rmsd", "ligand_pocket_dist"),
    )
    with pytest.raises(RuntimeError, match="Native X1"):
        _kernel_build.build_study_cv_fn_with_context(
            campaign,
            bias,
            kernel_context={"session": session},
        )
    assert called.get("yes") is True
