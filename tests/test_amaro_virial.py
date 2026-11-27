"""AMARO virial: the centred coordinate dotted with the gradient of the energy.

The virial ``sum (x - xbar) . grad U`` needs no Laplacian and weights every
mode equally, so it complements the configurational temperature, which is
dominated by the stiffest terms of the potential. A harmonic stand-in for the
model gives both a closed form.
"""

from __future__ import annotations

import json
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from tps_cofolding.cvs import energy as ae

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
