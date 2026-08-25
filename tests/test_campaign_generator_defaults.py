"""Campaign generator scripts default move_schedule and deposit_timing.

Gate test: every generator's emitted (study, replicas) block must survive the
validation predicates at studies/oneopes.py (move_schedule / exchange_prob /
deposit_timing / terminal_reshoot / the mixture + exchange_interval check).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from generate_focused_paper_yamls import slc39_score_tempering, _opes_variant
from generate_matrix_campaign_yamls import confornets_campaign, mdd_campaign
from generate_stochastic_heun_dense_yamls import (
    derive_dense_campaign,
    derive_oneopes_like_campaign,
    derive_probe_campaign,
)
from generate_transfer_ladder_campaigns import _write_campaign
from tps_cofolding.evaluation.tps.replica_config import replica_configs_from_campaign
from tps_cofolding.paths import repo_root

_EXPECTED_MOVE_SCHEDULE = "mixture"
_EXPECTED_DEPOSIT_TIMING = "end_of_round"


def _assert_reversible_study_defaults(study: dict) -> None:
    assert study["move_schedule"] == _EXPECTED_MOVE_SCHEDULE
    assert study["deposit_timing"] == _EXPECTED_DEPOSIT_TIMING


def _validate_study_replicas_against_parser(campaign: dict) -> None:
    """Run the same predicates as run_oneopes_study validation (lines 1822-1888).

    Raises ValueError if the campaign would be rejected at startup.
    """
    study = campaign.get("study") or {}
    replica_cfg = replica_configs_from_campaign(campaign)

    allow_biased_terminal_reshoot = bool(
        study.get("allow_biased_terminal_reshoot", False),
    )
    raw_reshoot = study.get("terminal_reshoot_dgamma")
    if raw_reshoot is not None and str(raw_reshoot).strip() != "":
        if not allow_biased_terminal_reshoot:
            raise ValueError(
                "study.terminal_reshoot_dgamma requires "
                "allow_biased_terminal_reshoot: true",
            )

    move_schedule = str(study.get("move_schedule", "composed"))
    if move_schedule not in ("composed", "mixture"):
        raise ValueError(
            f"study.move_schedule must be 'composed' or 'mixture'; got {move_schedule!r}",
        )
    exchange_prob = float(study.get("exchange_prob", 0.5))
    if not (0.0 < exchange_prob < 1.0):
        raise ValueError(
            f"study.exchange_prob must satisfy 0 < p < 1; got {exchange_prob}",
        )
    if move_schedule == "mixture":
        if replica_cfg.exchange_interval <= 0:
            raise ValueError(
                "move_schedule='mixture' requires exchange_interval > 0",
            )
        if len(replica_cfg.replicas) < 2:
            raise ValueError(
                "move_schedule='mixture' requires at least 2 rungs",
            )

    deposit_timing = str(study.get("deposit_timing", "inline"))
    if deposit_timing not in ("inline", "end_of_round"):
        raise ValueError(
            f"study.deposit_timing must be 'inline' or 'end_of_round'; got {deposit_timing!r}",
        )
    if deposit_timing == "end_of_round":
        bias_params = (campaign.get("bias") or {}).get("params") or {}
        oneopes_mode = bias_params.get("oneopes_mode", "oneopes")
        aux_cvs = bias_params.get("aux_cvs") or []
        if oneopes_mode == "oneopes_multicv" and aux_cvs and len(replica_cfg.replicas) > 1:
            raise ValueError(
                "deposit_timing='end_of_round' is incompatible with "
                "oneopes_multicv + aux_cvs on a multi-rung ladder "
                "(would produce auxiliary_biases)",
            )


def test_matrix_campaign_generators_default_to_reversible_schedule() -> None:
    for builder in (mdd_campaign, confornets_campaign):
        campaign = builder("1a9u")
        _assert_reversible_study_defaults(campaign["study"])


def test_focused_paper_generator_defaults_to_reversible_schedule() -> None:
    _assert_reversible_study_defaults(slc39_score_tempering()["study"])


def test_transfer_ladder_generator_defaults_to_reversible_schedule(tmp_path: Path) -> None:
    out = tmp_path / "campaign.yaml"
    _write_campaign(out, tid="slc39", group="membrane", grid_max=2.5, sigma=0.12)
    campaign = yaml.safe_load(out.read_text(encoding="utf-8"))
    _assert_reversible_study_defaults(campaign["study"])


def test_stochastic_heun_dense_generators_default_to_reversible_schedule() -> None:
    root = repo_root()
    prod = yaml.safe_load(
        (root / "data/campaigns/studies/oneopes_mek1_fzc_score_tempering_prod.yaml").read_text(
            encoding="utf-8",
        ),
    )
    for campaign in (
        derive_dense_campaign(prod, system="mek1"),
        derive_probe_campaign(prod, system="mek1"),
    ):
        _assert_reversible_study_defaults(campaign["study"])


def test_oneopes_like_generator_uses_inline_deposit() -> None:
    """oneopes_like must use inline deposit (end_of_round incompatible with multicv aux)."""
    root = repo_root()
    prod = yaml.safe_load(
        (root / "data/campaigns/studies/oneopes_mek1_fzc_score_tempering_prod.yaml").read_text(
            encoding="utf-8",
        ),
    )
    campaign = derive_oneopes_like_campaign(prod, system="mek1", n_hot=4)
    study = campaign["study"]
    assert study["move_schedule"] == "mixture"
    assert study["deposit_timing"] == "inline"
    assert study["allow_biased_terminal_reshoot"] is True
    assert study.get("terminal_reshoot_dgamma") is not None


def test_opes_variant_uses_composed_schedule() -> None:
    """Single-replica _opes_variant must not use mixture (no ladder to exchange over)."""
    campaign = _opes_variant(slc39_score_tempering(), target_id="slc39")
    study = campaign["study"]
    assert study["move_schedule"] == "composed"
    assert "deposit_timing" not in study or study["deposit_timing"] == "inline"


@pytest.mark.parametrize(
    "campaign_fn",
    [
        pytest.param(lambda: mdd_campaign("1a9u"), id="mdd_1a9u"),
        pytest.param(lambda: confornets_campaign("1a9u"), id="confornets_1a9u"),
        pytest.param(lambda: slc39_score_tempering(), id="slc39_score_tempering"),
        pytest.param(
            lambda: _opes_variant(slc39_score_tempering(), target_id="slc39"),
            id="slc39_opes_variant",
        ),
        pytest.param(
            lambda: derive_dense_campaign(
                yaml.safe_load(
                    (repo_root() / "data/campaigns/studies/oneopes_mek1_fzc_score_tempering_prod.yaml")
                    .read_text(encoding="utf-8")
                ),
                system="mek1",
            ),
            id="mek1_dense",
        ),
        pytest.param(
            lambda: derive_probe_campaign(
                yaml.safe_load(
                    (repo_root() / "data/campaigns/studies/oneopes_mek1_fzc_score_tempering_prod.yaml")
                    .read_text(encoding="utf-8")
                ),
                system="mek1",
            ),
            id="mek1_probe",
        ),
        pytest.param(
            lambda: derive_oneopes_like_campaign(
                yaml.safe_load(
                    (repo_root() / "data/campaigns/studies/oneopes_mek1_fzc_score_tempering_prod.yaml")
                    .read_text(encoding="utf-8")
                ),
                system="mek1",
                n_hot=4,
            ),
            id="mek1_oneopes_like",
        ),
    ],
)
def test_generator_study_block_survives_parser_validation(campaign_fn) -> None:
    """Gate test: every generator's study+replicas block must pass the parser checks."""
    campaign = campaign_fn()
    _validate_study_replicas_against_parser(campaign)
