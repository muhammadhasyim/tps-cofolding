"""Guardrails for Phase B (prod-resume MBAR + freeze) OneOPES campaigns."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

STUDIES = Path("data/campaigns/studies")

PHASE_B_YAMLS: dict[str, str] = {
    "chignolin": "oneopes_chignolin_score_tempering_prod_phase_b.yaml",
    "cryptic": "oneopes_cryptic_score_tempering_prod_phase_b.yaml",
    "kinase_dfg": "oneopes_kinase_dfg_score_tempering_prod_phase_b.yaml",
    "mdd_1a9u": "oneopes_mdd_1a9u_score_tempering_prod_phase_b.yaml",
    "mek1_fzc": "oneopes_mek1_fzc_score_tempering_prod_phase_b.yaml",
}

PHASE_A_END = 50_000
PHASE_B_TOTAL = 100_000
BIAS_EPOCH_STRIDE = 2_000


def _load(stem: str) -> dict:
    path = STUDIES / PHASE_B_YAMLS[stem]
    assert path.is_file(), f"missing Phase B campaign: {path}"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@pytest.fixture(params=sorted(PHASE_B_YAMLS), ids=sorted(PHASE_B_YAMLS))
def phase_b_campaign(request: pytest.FixtureRequest) -> tuple[str, dict]:
    return request.param, _load(request.param)


def test_phase_b_uses_mbar_and_resume(phase_b_campaign: tuple[str, dict]) -> None:
    stem, cfg = phase_b_campaign
    fes = cfg["study"]["fes"]
    assert fes["estimator"] == "mbar", stem
    assert int(fes["bias_epoch_stride"]) == BIAS_EPOCH_STRIDE, stem
    assert cfg["study"]["checkpoint"]["resume"] == "auto", stem


def test_phase_b_freezes_at_phase_a_end(phase_b_campaign: tuple[str, dict]) -> None:
    stem, cfg = phase_b_campaign
    update_until = int(cfg["bias"]["params"]["update_until"])
    assert update_until == PHASE_A_END, stem


def test_phase_b_burnin_is_post_freeze_only(phase_b_campaign: tuple[str, dict]) -> None:
    stem, cfg = phase_b_campaign
    expected = 0.2
    fes = cfg["study"]["fes"]
    assert fes["burnin_fraction"] == pytest.approx(expected), stem
    assert fes["model_fes"]["burnin_fraction"] == pytest.approx(expected), stem


def test_phase_b_checkpoint_cadence_covers_budget(phase_b_campaign: tuple[str, dict]) -> None:
    stem, cfg = phase_b_campaign
    interval = int(cfg["study"]["checkpoint"]["interval_rounds"])
    assert PHASE_B_TOTAL // interval >= 8, f"{stem}: interval_rounds={interval}"
