"""AMARO virial and the by-temperature Boltzmann report.

The virial ``sum (x - xbar) . grad U`` needs no Laplacian and weights every
mode equally, so it complements the configurational temperature, which is
dominated by the stiffest terms of the potential. A harmonic stand-in for the
model gives both a closed form.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from tps_cofolding.physics.cv import amaro_energy as ae

REPO = Path(__file__).resolve().parents[1]
STIFFNESS_KCAL = 3.0
STIFFNESS_KJ = STIFFNESS_KCAL * ae.KCAL_TO_KJ
KB = 0.0083144626
N_ATOMS = 6


class _HarmonicRepresentation(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.distance = types.SimpleNamespace(n_per_walker=0)

    def forward(self, z, pos, batch):
        per_atom = 0.5 * STIFFNESS_KCAL * (pos**2).sum(-1, keepdim=True)
        return per_atom, None, z, pos, batch


class _PassThroughOutput:
    def pre_reduce(self, x, v, z, pos, batch):
        del v, z, pos, batch
        return x

    def post_reduce(self, energy):
        return energy


class _HarmonicModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.representation_model = _HarmonicRepresentation()
        self.output_model = _PassThroughOutput()
        self.mean = None
        self.std = None


def _evaluator() -> ae.AmaroEvaluator:
    return ae.AmaroEvaluator(
        np.ones(N_ATOMS, dtype=np.int64),
        np.ones(N_ATOMS, dtype=bool),
        device="cpu",
        model=_HarmonicModel(),
    )


@pytest.fixture(scope="module")
def report():
    spec = importlib.util.spec_from_file_location(
        "amaro_boltzmann_report", REPO / "scripts" / "amaro_boltzmann_report.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_virial_is_not_an_in_run_cv() -> None:
    assert "amaro_virial" not in ae.AMARO_CV_NAMES
    assert ae.AMARO_POSTHOC_NAMES == (*ae.AMARO_CV_NAMES, "amaro_virial")


def test_virial_is_the_centred_coordinate_dotted_with_the_gradient() -> None:
    torch.manual_seed(0)
    coords = torch.randn(5, N_ATOMS, 3)
    out = _evaluator().evaluate(coords, need=("amaro_energy", "amaro_virial"))
    centred = coords.double() - coords.double().mean(dim=1, keepdim=True)
    expected = (centred * (STIFFNESS_KJ * coords.double())).sum((-2, -1))
    assert out["amaro_virial"].tolist() == pytest.approx(expected.tolist(), rel=1e-5)
    assert "amaro_laplacian" not in out


def test_broken_walkers_give_nan_virial() -> None:
    coords = torch.randn(3, N_ATOMS, 3)
    coords[1, 0, 0] = float("nan")
    virial = _evaluator().evaluate(coords, need=("amaro_virial",))["amaro_virial"]
    assert torch.isnan(virial[1])
    assert torch.isfinite(virial[[0, 2]]).all()


def test_virial_temperature_of_a_thermal_ensemble_is_its_temperature(report) -> None:
    temperature = 350.0
    rng = np.random.default_rng(1)
    sigma = np.sqrt(KB * temperature / STIFFNESS_KJ)
    coords = torch.as_tensor(rng.normal(0.0, sigma, size=(4000, N_ATOMS, 3)), dtype=torch.float32)
    virial = _evaluator().evaluate(coords, need=("amaro_virial",))["amaro_virial"].numpy()
    assert report.t_virial(virial, N_ATOMS) == pytest.approx(temperature, rel=0.02)
    weights = rng.uniform(0.5, 1.5, size=virial.shape)
    assert report.t_virial(virial, N_ATOMS, weights) == pytest.approx(temperature, rel=0.03)


def _write_posthoc(cell: Path, rng: np.random.Generator) -> None:
    """One snapshot whose rungs are thermal ensembles at ``T0 / beta``."""
    t0 = 300.0
    rows = {k: [] for k in ("amaro_force_sq", "amaro_laplacian", "amaro_virial", "score_scale")}
    dof = 3 * N_ATOMS
    for beta in (1.0, 0.8, 0.6):
        sigma = np.sqrt(KB * (t0 / beta) / STIFFNESS_KJ)
        x = rng.normal(0.0, sigma, size=(600, N_ATOMS, 3))
        centred = x - x.mean(axis=1, keepdims=True)
        rows["amaro_force_sq"].append(((STIFFNESS_KJ * x) ** 2).sum((-2, -1)))
        rows["amaro_laplacian"].append(np.full(600, STIFFNESS_KJ * dof))
        rows["amaro_virial"].append((centred * STIFFNESS_KJ * x).sum((-2, -1)))
        # Legacy drift multiplier of a thermal rung: gamma = (1 + beta) / 2.
        rows["score_scale"].append(np.full(600, 0.5 * (1.0 + beta)))
    out = cell / "posthoc_cvs"
    out.mkdir(parents=True)
    np.savez(out / "step_000000000010.npz", **{k: np.concatenate(v) for k, v in rows.items()})
    (out / "manifest.json").write_text(json.dumps({"n_amaro_atoms": N_ATOMS}))


def test_report_reads_each_temperature_band_against_one_over_beta(report, tmp_path) -> None:
    cell = tmp_path / "target" / "cell"
    _write_posthoc(cell, np.random.default_rng(2))
    rep = report.report_cell(cell, t_ref=300.0, n_bins=4, min_bin=200, beta_bands=2)
    bands = rep["sources"]["step_000000000010"]["by_beta"]
    assert [b["label"] for b in bands][0] == "beta=1"
    base, *hot = bands
    assert base["t_conf_ratio"] == pytest.approx(1.0)
    assert base["t_virial_K"] == pytest.approx(300.0, rel=0.04)
    for band in hot:
        assert band["target_ratio"] == pytest.approx(1.0 / band["beta_mean"], rel=0.02)
        assert band["t_conf_ratio"] == pytest.approx(band["target_ratio"], rel=0.06)
        assert band["t_virial_ratio"] == pytest.approx(band["target_ratio"], rel=0.06)
    stored = json.loads((cell / "posthoc_cvs" / "amaro_boltzmann_report.json").read_text())
    assert stored["sources"]["step_000000000010"]["by_beta"][0]["label"] == "beta=1"


def test_report_without_a_virial_column_still_reports_t_conf(report, tmp_path) -> None:
    cell = tmp_path / "target" / "cell"
    _write_posthoc(cell, np.random.default_rng(3))
    path = cell / "posthoc_cvs" / "step_000000000010.npz"
    data = dict(np.load(path))
    data.pop("amaro_virial")
    np.savez(path, **data)
    rep = report.report_cell(cell, t_ref=300.0, n_bins=4, min_bin=200)
    band = rep["sources"]["step_000000000010"]["by_beta"][-1]
    assert band["t_virial_K"] is None
    assert band["t_conf_ratio"] == pytest.approx(band["target_ratio"], rel=0.06)


def test_report_labels_rungs_by_their_recorded_temperature_factor(report, tmp_path) -> None:
    """A band-pass rung's drift multiplier does not follow the drift relabel,
    and rungs written without ``beta_scale`` carry NaN in that column."""
    cell = tmp_path / "target" / "cell"
    _write_posthoc(cell, np.random.default_rng(4))
    path = cell / "posthoc_cvs" / "step_000000000010.npz"
    data = dict(np.load(path))
    betas = np.repeat([1.0, 0.8, 0.6], 600)
    # Band-pass multipliers 1 - theta(beta) for beta = 1, 0.8, 0.6.
    data["score_scale"] = np.repeat([1.0, 0.7904, 0.5361], 600)
    data["beta_scale"] = np.where(betas == 1.0, np.nan, betas)
    np.savez(path, **data)
    rep = report.report_cell(cell, t_ref=300.0, n_bins=4, min_bin=200, beta_bands=2)
    bands = rep["sources"]["step_000000000010"]["by_beta"]
    assert [b["label"] for b in bands] == ["beta=1", "beta=0.800-0.800", "beta=0.600-0.600"]
    assert [b["beta_mean"] for b in bands] == pytest.approx([1.0, 0.8, 0.6])
    for band in bands[1:]:
        assert band["t_conf_ratio"] == pytest.approx(1.0 / band["beta_mean"], rel=0.06)


def test_report_can_give_every_rung_its_own_band(report, tmp_path) -> None:
    """Equal-count bands split a rung or merge two whenever the rungs do not
    hold one band's worth of walkers each; a gate then reads part of a rung."""
    cell = tmp_path / "target" / "cell"
    _write_posthoc(cell, np.random.default_rng(5))
    path = cell / "posthoc_cvs" / "step_000000000010.npz"
    data = dict(np.load(path))
    # Unequal rungs: 600 base walkers, then 900 and 300.
    data["score_scale"] = np.concatenate(
        [np.full(600, 1.0), np.full(900, 0.9), np.full(300, 0.8)],
    )
    np.savez(path, **data)
    rep = report.report_cell(cell, t_ref=300.0, n_bins=4, min_bin=200, beta_bands="rung")
    bands = rep["sources"]["step_000000000010"]["by_beta"]
    assert [b["label"] for b in bands] == ["beta=1", "beta=0.800", "beta=0.600"]
    assert [b["n"] for b in bands] == [600, 900, 300]
    assert report.main([str(cell), "--beta-bands", "rung"]) == 0
    with pytest.raises(SystemExit):
        report.main([str(cell), "--beta-bands", "some"])
