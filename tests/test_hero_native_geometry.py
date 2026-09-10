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
    from tps_cofolding.data.native_targets.bm_target_pdb import load_x1_cache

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


def _holo_overlay_native_ang() -> tuple[np.ndarray, object]:
    """Map 7XLP onto the Boltz MEK1 structure (no live session)."""
    from tps_cofolding.backends.boltz.cv_pose import build_pose_cv_indexer
    from tps_cofolding.data.native_targets.bm_target_holo import (
        map_heavy_coords_from_holo,
        parse_pdb_holo_records,
    )
    from tps_cofolding.data.native_targets.bm_target_pdb import resolve_bm_pdb_text
    from tps_cofolding.io.boltz_npz_export import load_topo

    topo = Path(
        "cache/boltz_prep/hero/boltz_prep_mek1_fzc_7xlp/processed/structures/mek1_fzc_7xlp.npz"
    )
    structure, _ = load_topo(topo)
    pdb_text = resolve_bm_pdb_text(
        _7XLP,
        use_pdbfixer=False,
        keep_ligands=True,
        remove_heterogens=False,
    )
    holo = parse_pdb_holo_records(_7XLP, pdb_text=pdb_text)
    heavy, _n_miss, _keys, _ = map_heavy_coords_from_holo(
        structure,
        holo,
        target_name="mek1_fzc_7xlp",
    )
    native = np.zeros((len(structure.atoms), 3), dtype=np.float64)
    native[: int(heavy.shape[0])] = heavy
    indexer = build_pose_cv_indexer(native, structure=structure)
    return native, indexer


@pytest.mark.skipif(not _7XLP.is_file(), reason="7XLP reference missing")
def test_7xlp_overlay_self_cvs_are_native_pose() -> None:
    """Protein-frame ligand RMSD is 0 on the overlay; pocket is a local shell."""
    import torch

    from tps_cofolding.backends.boltz.cv_pose import (
        _ligand_pocket_distance_from_coords,
        _ligand_pose_rmsd_from_coords,
    )

    native, indexer = _holo_overlay_native_ang()
    ca = native[indexer.protein_ca_idx]
    ca_rg = float(np.sqrt(np.mean(np.sum((ca - ca.mean(axis=0)) ** 2, axis=1))))
    assert ca_rg > 10.0
    assert 10 <= int(indexer.pocket_ca_idx.size) < 80
    assert int(indexer.pocket_ca_idx.size) < 348

    x = torch.as_tensor(native, dtype=torch.float64)
    s1 = float(_ligand_pose_rmsd_from_coords(x, indexer))
    s2 = float(_ligand_pocket_distance_from_coords(x, indexer))
    lig_com = native[indexer.ligand_heavy_idx].mean(axis=0)
    closest_ca = float(
        np.linalg.norm(native[indexer.pocket_ca_idx] - lig_com, axis=1).min()
    )
    assert s1 == pytest.approx(0.0, abs=1e-6)
    assert 0.2 < s2 < 2.0
    assert closest_ca == pytest.approx(5.4, abs=0.3)
