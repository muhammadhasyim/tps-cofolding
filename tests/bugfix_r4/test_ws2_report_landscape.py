"""Round 4 WS2: report landscape block must not swallow metric failures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tps_cofolding.evaluation.suite import basins as basins_mod
from tps_cofolding.evaluation.suite import report
from tps_cofolding.evaluation.suite.config import BenchmarkCase, ReferenceSpec
from tps_cofolding.evaluation.tps.opes_fes_estimate import OpesKernelFesResult


def test_landscape_invalid_basin_bounds_propagate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x = np.linspace(0.0, 1.0, 5)
    y = np.linspace(0.0, 1.0, 5)
    xx, yy = np.meshgrid(x, y, indexing="xy")
    fes = (xx + yy) - (xx + yy).min()
    ref_path = tmp_path / "ref.npz"
    np.savez(
        ref_path,
        x_centres=x,
        y_centres=y,
        fes_2d=fes,
        fes_x=fes.min(axis=0),
        fes_y=fes.min(axis=1),
        kbt=1.0,
    )

    opes_fes = OpesKernelFesResult(
        target_name="t",
        cv_x="cv_x",
        cv_y="cv_y",
        x_centres=x,
        y_centres=y,
        fes_2d_kbt=fes,
        fes_x_kbt=fes.min(axis=0),
        fes_y_kbt=fes.min(axis=1),
        kbt=1.0,
        n_kernels=1,
    )
    case = BenchmarkCase(
        id="landscape_bad_basin",
        tier="multistate",
        references={"A": ReferenceSpec(native_x1_npz="dummy/a.npz")},
        basins={
            "A": {"cv_x": ("bad", "bounds")},
            "B": {"cv_x": (0.5, 1.0)},
        },
        md_reference_fes=str(ref_path),
        target_state="A",
        budget={"b": 1},
    )
    terminal = np.zeros((2, 4, 3), dtype=np.float64)
    monkeypatch.setattr(
        basins_mod,
        "load_case_references",
        lambda *_args, **_kwargs: {"A": terminal[0]},
    )
    monkeypatch.setattr(
        basins_mod,
        "compute_case_cv_values",
        lambda *_args, **_kwargs: {"rmsd_to_A": np.array([0.1, 0.2])},
    )
    monkeypatch.setattr(
        basins_mod,
        "basin_membership",
        lambda *_args, **_kwargs: {
            "A": np.array([True, False]),
            "B": np.array([False, True]),
        },
    )

    with pytest.raises(ValueError):
        report.compute_case_metrics(
            case,
            terminal,
            opes_fes=opes_fes,
            repo_root=tmp_path,
        )
