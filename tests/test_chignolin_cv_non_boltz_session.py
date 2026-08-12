"""Chignolin OPES CVs must work with OF3p/Protenix/DeCAF sessions (no Boltz bundle)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import yaml

from tps_cofolding.evaluation.tps.studies._kernel_build import build_study_cv_fn_with_context
from tps_cofolding.paths import repo_root
from tps_cofolding.physics.bias.factory import BiasConfig


@dataclass
class _FakeNonBoltzSession:
    boltz_atom_keys: list[tuple[str, int, str]]
    backend_atom_keys: list[tuple[str, int, str]] | None = None


def test_chignolin_cv_from_boltz_atom_keys_without_bundle() -> None:
    root = repo_root()
    campaign = yaml.safe_load(
        (root / "data/campaigns/studies/oneopes_chignolin_score_tempering_stage_b.yaml").read_text()
    )
    # Minimal heavy-atom key list matching chignolin Hill distances (ASP3 N, GLY7 O, THR8 O).
    # Indices only need to be consistent with tensor width.
    keys = [("A", r, a) for r, a in [
        (1, "N"), (1, "CA"), (1, "C"), (1, "O"),
        (2, "N"), (2, "CA"), (2, "C"), (2, "O"),
        (3, "N"), (3, "CA"), (3, "C"), (3, "O"),
        (4, "N"), (4, "CA"), (4, "C"), (4, "O"),
        (5, "N"), (5, "CA"), (5, "C"), (5, "O"),
        (6, "N"), (6, "CA"), (6, "C"), (6, "O"),
        (7, "N"), (7, "CA"), (7, "C"), (7, "O"),
        (8, "N"), (8, "CA"), (8, "C"), (8, "O"),
        (9, "N"), (9, "CA"), (9, "C"), (9, "O"),
        (10, "N"), (10, "CA"), (10, "C"), (10, "O"),
    ]]
    bias = BiasConfig(
        engine="torch",
        method="opes_explore",
        kbt=2.4943398,
        pace=50,
        cvs=["d_asp3n_gly7o", "d_asp3n_thr8o"],
        params={"barrier": 20.0, "biasfactor": 4.0, "sigma": "ADAPTIVE"},
    )
    session = _FakeNonBoltzSession(boltz_atom_keys=keys)
    cv_fn = build_study_cv_fn_with_context(
        campaign,
        bias,
        target="chignolin",
        kernel_context={"session": session},
    )
    x = torch.randn(1, len(keys), 3, dtype=torch.float32)
    out = cv_fn(x)
    assert out.shape[-1] >= 2
    assert torch.isfinite(out).all()


def test_resolve_numeric_bias_sigma_skips_adaptive() -> None:
    from tps_cofolding.evaluation.tps.studies.oneopes import resolve_numeric_bias_sigma

    assert resolve_numeric_bias_sigma("ADAPTIVE", fallback=0.12) == 0.12
    assert resolve_numeric_bias_sigma([0.2, 0.3], cv_index=1, fallback=0.1) == 0.3
    assert resolve_numeric_bias_sigma(0.25, fallback=0.1) == 0.25
