"""Round 4 WS1: mdd_fes model-path GPR defaults and CV validation."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

from tps_cofolding.evaluation import mdd_fes
from tps_cofolding.evaluation.fes_smoothing import compute_multimethod_fes


def test_estimate_fes_from_ligand_cv_arrays_uses_mdd_gpr_support_iterations() -> None:
    rng = np.random.default_rng(1)
    ligand_rmsd = rng.normal(0.5, 0.1, 120)
    ligand_contacts = rng.uniform(5.0, 15.0, 120)
    captured: list[int] = []

    def _capture(*args, **kwargs):
        captured.append(kwargs["gpr_support_close_iterations"])
        kwargs = dict(kwargs)
        kwargs["methods"] = ("histogram",)
        return compute_multimethod_fes(*args, **kwargs)

    with patch("tps_cofolding.evaluation.mdd_fes.compute_multimethod_fes", side_effect=_capture):
        mdd_fes.estimate_fes_from_ligand_cv_arrays(ligand_rmsd, ligand_contacts, "demo")

    assert captured == [mdd_fes.MDD_DEFAULT_GPR_SUPPORT_CLOSE_ITERATIONS]


def test_estimate_fes_from_ligand_cv_arrays_rejects_unpopulated_rg_cv() -> None:
    rng = np.random.default_rng(2)
    ligand_rmsd = rng.normal(0.5, 0.1, 80)
    ligand_contacts = rng.uniform(5.0, 15.0, 80)
    with pytest.raises(ValueError, match="rg"):
        mdd_fes.estimate_fes_from_ligand_cv_arrays(
            ligand_rmsd,
            ligand_contacts,
            "demo",
            cv_x="rg",
            cv_y="ligand_contacts",
            methods=("histogram",),
        )


def test_estimate_mdd_model_fes_from_coords_forwards_gpr_support_iterations() -> None:
    rng = np.random.default_rng(3)
    coords = rng.normal(0.0, 1.0, (4, 10, 3))
    native = rng.normal(0.0, 1.0, (10, 3))
    samples = mdd_fes.TargetCvSamples(
        target_name="demo",
        ligand_rmsd=rng.normal(0.5, 0.1, 120),
        ligand_contacts=rng.uniform(5.0, 15.0, 120),
        rg=np.full(120, np.nan),
        n_frames=120,
        n_trajectories=1,
    )
    captured: list[int] = []

    def _capture(*args, **kwargs):
        captured.append(kwargs["gpr_support_close_iterations"])
        kwargs = dict(kwargs)
        kwargs["methods"] = ("histogram",)
        return compute_multimethod_fes(*args, **kwargs)

    with patch("tps_cofolding.evaluation.mdd_fes.collect_model_cv_samples", return_value=samples):
        with patch("tps_cofolding.evaluation.mdd_fes.compute_multimethod_fes", side_effect=_capture):
            mdd_fes.estimate_mdd_model_fes_from_coords(
                coords,
                native,
                "demo",
                topo_npz="/tmp/fake.npz",
                methods=("histogram",),
            )

    assert captured == [mdd_fes.MDD_DEFAULT_GPR_SUPPORT_CLOSE_ITERATIONS]


def test_estimate_fes_from_ligand_cv_arrays_requires_matching_lengths() -> None:
    with pytest.raises(ValueError, match="same length"):
        mdd_fes.estimate_fes_from_ligand_cv_arrays(
            np.ones(10),
            np.ones(5),
            "demo",
            methods=("histogram",),
        )
