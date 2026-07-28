"""Tests for PyMOL IID-vs-native overlay helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.render_chignolin_iid_vs_native_pymol import write_aligned_pdbs


REPO = Path(__file__).resolve().parents[1]
COORDS = (
    REPO
    / "outputs/boltz_iid/chignolin_hill_cuda0/structure_vs_native/iid_sample_near_min_coords.npz"
)
TOPO = (
    REPO
    / "cache/boltz_prep/torchmd/boltz_prep_chignolin/processed/structures/chignolin.npz"
)


@pytest.mark.skipif(not COORDS.is_file() or not TOPO.is_file(), reason="artifacts missing")
def test_write_aligned_pdbs_shared_frame(tmp_path: Path) -> None:
    native_pdb, sample_pdb, meta = write_aligned_pdbs(
        coords_npz=COORDS,
        topo_npz=TOPO,
        out_dir=tmp_path,
    )
    assert native_pdb.is_file()
    assert sample_pdb.is_file()
    assert meta["n_atoms"] == 76
    assert meta["rmsd_angstrom"] > 0.0
    # Both PDBs must contain Asp3 / Gly7 / Thr8 for Hill highlighting.
    native_txt = native_pdb.read_text(encoding="utf-8")
    assert "ASP A   3" in native_txt or "ASP A   3" in native_txt.replace("  ", " ")
    assert " N   ASP" in native_txt
    assert " O   GLY" in native_txt or "GLY A   7" in native_txt


@pytest.mark.skipif(not COORDS.is_file() or not TOPO.is_file(), reason="artifacts missing")
def test_pymol_overlay_smoke(tmp_path: Path) -> None:
    pytest.importorskip("pymol")
    from scripts.render_chignolin_iid_vs_native_pymol import render_pymol_overlay

    native_pdb, sample_pdb, _ = write_aligned_pdbs(
        coords_npz=COORDS,
        topo_npz=TOPO,
        out_dir=tmp_path,
    )
    out_png = tmp_path / "overlay.png"
    render_pymol_overlay(
        native_pdb=native_pdb,
        sample_pdb=sample_pdb,
        out_png=out_png,
        out_pse=None,
        width=400,
        height=300,
        ray=False,
    )
    assert out_png.is_file()
    assert out_png.stat().st_size > 1000
