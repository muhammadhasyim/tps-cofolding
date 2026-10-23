"""Runs N' Poses FES axes are read from a CV dump by name, whatever the column order.

The smooth-SuCOS and exact-SuCOS campaigns store their CVs in different orders (the bias CV first),
and an exact cell may bias the shape score or the protein-superposed score; a synthetic dump is
written in both orders and must give the same surface data.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.progress_report import rnp_fes  # noqa: E402
from scripts.progress_report.common import RNP_METHOD, RunSet  # noqa: E402

N = 400
#: Exact-SuCOS cell biased on the protein-superposed score (8C3U, 8A3A): similarity is column 3.
ORDER_PROTEIN_BIAS = ["sucos_protein_pocket_qcov", "ligand_rmsd_xtal", "lddt_pli_xtal", "sucos_shape_pocket_qcov", "pocket_qcov"]
#: Exact-SuCOS cell biased on the shape score (8CJG): similarity is column 0.
ORDER_SHAPE_BIAS = ["sucos_shape_pocket_qcov", "ligand_rmsd_xtal", "sucos_protein_pocket_qcov", "lddt_pli_xtal", "pocket_qcov"]
#: Smooth-SuCOS cell (before 14 Oct 2026): no exact score stored.
ORDER_SMOOTH = ["sucos_pocket_protein", "ligand_rmsd_xtal", "lddt_pli_xtal", "sucos_pocket_shape", "sucos_pocket_qcov"]


def _values() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    return {
        "sucos_shape_pocket_qcov": rng.uniform(0.2, 0.6, N),
        "ligand_rmsd_xtal": rng.uniform(0.5, 12.0, N),
        "sucos_protein_pocket_qcov": rng.uniform(0.0, 0.3, N),
        "lddt_pli_xtal": rng.uniform(0.1, 0.9, N),
        "pocket_qcov": rng.uniform(0.5, 1.0, N),
        "sucos_pocket_protein": rng.uniform(0.0, 0.3, N),
        "sucos_pocket_shape": rng.uniform(0.2, 0.6, N),
        "sucos_pocket_qcov": rng.uniform(0.5, 1.0, N),
    }


def _dump(order: list[str], vals: dict[str, np.ndarray]) -> dict:
    samples = [
        {
            "replica_idx": 0,
            "walker_idx": i % 8,
            "mc_step": 1 + i // 8,
            "cv": [float(vals[n][i]) for n in order],
            "explore_bias_kbt": float(0.1 * np.sin(i)),
            "log_path_weight": 0.0,
            "replica_score_scale": 1.0,
            "tempering_mode": "score",
        }
        for i in range(N)
    ]
    # dump_cvs is the campaign's list and deliberately not the column order (as in the 8CJG dumps).
    return {"stored_cv_names": order, "dump_cvs": ORDER_PROTEIN_BIAS, "bias_sharing": "per_group",
            "tempering_mode": "score", "samples": samples}


def _write_cell(root: Path, name: str, dump: dict) -> Path:
    cell = root / name / RNP_METHOD
    ck = cell / "checkpoints" / "step_000000000250-abc"
    ck.mkdir(parents=True)
    (ck / "all_replicas_cv_dump.json").write_text(json.dumps(dump))
    return cell


def test_axis_columns_by_name_in_both_orders():
    vals = _values()
    assert rnp_fes.axis_columns(_dump(ORDER_PROTEIN_BIAS, vals)) == [3, 1]
    assert rnp_fes.axis_columns(_dump(ORDER_SHAPE_BIAS, vals)) == [0, 1]


def test_axis_columns_fail_loudly():
    vals = _values()
    with pytest.raises(rnp_fes.MissingCVColumn, match="sucos_shape_pocket_qcov"):
        rnp_fes.axis_columns(_dump(ORDER_SMOOTH, vals))
    no_names = _dump(ORDER_SHAPE_BIAS, vals)
    del no_names["stored_cv_names"]
    with pytest.raises(rnp_fes.MissingCVColumn, match="no stored_cv_names"):
        rnp_fes.axis_columns(no_names)  # dump_cvs is never taken as the column order
    short = _dump(ORDER_SHAPE_BIAS, vals)
    short["stored_cv_names"] = ORDER_SHAPE_BIAS[:4]
    with pytest.raises(rnp_fes.MissingCVColumn, match="width"):
        rnp_fes.axis_columns(short)


def test_load_gives_the_same_axes_in_both_column_orders(tmp_path):
    vals = _values()
    a = rnp_fes._load(_write_cell(tmp_path / "a", "rnp_8c3u_t9c", _dump(ORDER_PROTEIN_BIAS, vals)), "rnp_8c3u_t9c")
    b = rnp_fes._load(_write_cell(tmp_path / "b", "rnp_8c3u_t9c", _dump(ORDER_SHAPE_BIAS, vals)), "rnp_8c3u_t9c")
    assert a is not None and b is not None
    assert (a["cv_x"], a["cv_y"]) == (b["cv_x"], b["cv_y"]) == ("sucos_shape_pocket_qcov", "ligand_rmsd_xtal")
    np.testing.assert_array_equal(a["cv"], b["cv"])
    np.testing.assert_array_equal(a["w"], b["w"])
    # the columns are the named CVs, not the first two stored
    want = np.stack([vals["sucos_shape_pocket_qcov"], vals["ligand_rmsd_xtal"]], axis=1)
    rows = {tuple(r) for r in np.round(want, 12)}
    assert all(tuple(r) in rows for r in np.round(a["cv"], 12))
    assert a["cv"][:, 0].min() >= 0.2  # the shape score's range, not the protein score's (0 to 0.3)


def test_compute_raises_on_a_dump_without_the_similarity_column(tmp_path):
    root = tmp_path / "rnp"
    _write_cell(root, "rnp_8c3u_t9c", _dump(ORDER_SMOOTH, _values()))
    rs = RunSet(key="x", label="x", ablation_roots=(), rnp_root=str(root))
    with pytest.raises(rnp_fes.MissingCVColumn):
        rnp_fes.compute(tmp_path, [rs], log=lambda s: None)


def test_compute_labels_the_surface_with_the_named_axes(tmp_path):
    root = tmp_path / "rnp"
    _write_cell(root, "rnp_8cjg_uv3", _dump(ORDER_SHAPE_BIAS, _values()))
    rs = RunSet(key="x", label="x", ablation_roots=(), rnp_root=str(root))
    out = rnp_fes.compute(tmp_path, [rs], log=lambda s: None)
    assert list(out) == ["rnp_8cjg_uv3"]
    assert (out["rnp_8cjg_uv3"]["cv_x"], out["rnp_8cjg_uv3"]["cv_y"]) == ("sucos_shape_pocket_qcov", "ligand_rmsd_xtal")
