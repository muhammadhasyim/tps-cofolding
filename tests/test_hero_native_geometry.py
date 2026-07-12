"""Hero MEK1 native cache must be holo-deposited, not collapsed Boltz placeholders."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tps_cofolding.evaluation.tps.cv_setup import native_geometry_sanity_check

_HERO_NATIVE = Path("cache/bm_targets/hero/mek1_fzc_7xlp_native_x1.npz")
_7XLP = Path("data/external/hero/7XLP.cif")


@pytest.mark.skipif(not _HERO_NATIVE.is_file(), reason="hero native cache missing")
def test_hero_native_geometry_is_not_collapsed() -> None:
    """Collapsed inventory_ref_coords natives fail pocket-shell sanity."""
    from tps_cofolding.backends.boltz.cv_pose import build_pose_cv_indexer
    from tps_cofolding.config.yaml_config import load_yaml
    from tps_cofolding.core.inference.boltz_eval_session import build_boltz_eval_session
    from tps_cofolding.evaluation.tps.cv_setup import resolve_mdd_tps_cv_context
    from tps_cofolding.paths import repo_root
    from tps_cofolding.training.bm_target_pdb import load_x1_cache

    repo = repo_root()
    yaml = repo / "data/campaigns/eval/hero_mek1_fzc_opes_explore.yaml"
    boltz = repo / "data/boltz_yamls/hero/mek1_fzc_7xlp.yaml"
    if not yaml.is_file() or not boltz.is_file():
        pytest.skip("hero campaign yaml missing")

    session = build_boltz_eval_session(
        yaml.resolve(),
        out_dir=repo / "outputs/hero/mek1_fzc_7xlp/opes_explore_60k",
        device="cpu",
        boltz_yaml_override=boltz,
        cfg=load_yaml(yaml.resolve()),
    )
    topo_npz = Path(str(session.bundle.topo_npz))
    cv_ctx = resolve_mdd_tps_cv_context(
        session,
        "mek1_fzc_7xlp",
        topo_npz=topo_npz,
        cache_dir=repo / "cache/bm_targets/hero",
        repo_root=repo,
        force_rebuild_native=not _HERO_NATIVE.is_file(),
    )
    ok, reason = native_geometry_sanity_check(cv_ctx.native_ang, cv_ctx.all_atom_topology)
    assert ok, reason

    indexer = build_pose_cv_indexer(
        cv_ctx.native_ang,
        all_atom_topology=cv_ctx.all_atom_topology,
    )
    assert indexer.pocket_heavy_idx.size < 800, (
        f"pocket shell too large ({indexer.pocket_heavy_idx.size} heavy atoms)"
    )
    ca = cv_ctx.native_ang[indexer.protein_ca_idx]
    ca_rg = float(np.sqrt(np.mean(np.sum((ca - ca.mean(axis=0)) ** 2, axis=1))))
    assert ca_rg > 10.0, f"protein Cα Rg too small ({ca_rg:.1f} Å)"

    x1, _, _, meta = load_x1_cache(_HERO_NATIVE)
    assert meta.get("x1_source") in {"mdd_holo", "mdd_holo_boltz_fallback"} or str(
        meta.get("x1_source", "")
    ).startswith("mdd")


@pytest.mark.skipif(not _7XLP.is_file(), reason="7XLP reference missing")
def test_collapsed_placeholder_fails_sanity() -> None:
    """Synthetic collapsed coords must trip the sanity gate."""
    from tps_cofolding.backends.boltz.cv_pose import build_pose_cv_indexer
    from tps_cofolding.config.yaml_config import load_yaml
    from tps_cofolding.core.inference.boltz_eval_session import build_boltz_eval_session
    from tps_cofolding.paths import repo_root

    repo = repo_root()
    yaml = repo / "data/campaigns/eval/hero_mek1_fzc_opes_explore.yaml"
    boltz = repo / "data/boltz_yamls/hero/mek1_fzc_7xlp.yaml"
    if not yaml.is_file():
        pytest.skip("hero campaign yaml missing")

    session = build_boltz_eval_session(
        yaml.resolve(),
        out_dir=repo / "outputs/hero/mek1_fzc_7xlp/opes_explore_60k",
        device="cpu",
        boltz_yaml_override=boltz,
        cfg=load_yaml(yaml.resolve()),
    )
    aa_topo = session.bundle.all_atom_topology
    collapsed = np.random.default_rng(0).normal(size=(aa_topo.n_all, 3)).astype(np.float64) * 0.5
    ok, reason = native_geometry_sanity_check(collapsed, aa_topo)
    assert not ok
    assert "Rg" in reason or "pocket" in reason.lower()
