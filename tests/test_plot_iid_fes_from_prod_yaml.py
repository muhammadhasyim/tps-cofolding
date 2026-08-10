"""Tests for IID histogram FES plotting on prod grids."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from scripts.plot_iid_fes_from_prod_yaml import histogram_fes_2d, plot_iid_fes_from_prod_yaml


def test_histogram_fes_min_is_zero() -> None:
    rng = np.random.default_rng(0)
    xy = rng.normal(loc=(5.0, 5.0), scale=0.3, size=(400, 2))
    _, _, fes = histogram_fes_2d(
        xy,
        grid_min=(2.5, 2.5),
        grid_max=(9.0, 9.0),
        n_bins=(40, 40),
    )
    finite = fes[np.isfinite(fes)]
    assert finite.size > 0
    assert finite.min() == pytest.approx(0.0)


def test_plot_iid_fes_from_prod_yaml(tmp_path: Path) -> None:
    prod = tmp_path / "oneopes_chignolin_score_tempering_prod.yaml"
    prod.write_text(
        yaml.safe_dump(
            {
                "bias": {"cvs": ["d_asp3n_gly7o", "d_asp3n_thr8o"]},
                "study": {
                    "fes": {
                        "dump_cvs": ["d_asp3n_gly7o", "d_asp3n_thr8o"],
                        "dump_grid_min": [2.5, 2.5],
                        "dump_grid_max": [9.0, 9.0],
                        "dump_n_bins": [40, 40],
                    },
                },
            },
        ),
        encoding="utf-8",
    )
    in_dir = tmp_path / "iid"
    in_dir.mkdir()
    np.save(in_dir / "cv_samples.npy", np.full((120, 2), [5.0, 5.5]))
    summary = plot_iid_fes_from_prod_yaml(
        input_dir=in_dir,
        prod_yaml=prod,
        output_dir=in_dir / "model_fes",
    )
    assert summary["n_samples"] == 120
    assert Path(str(summary["png"])).is_file()
    assert Path(str(summary["json"])).is_file()
