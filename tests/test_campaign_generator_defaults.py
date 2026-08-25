"""Campaign generator scripts default move_schedule and deposit_timing."""

from __future__ import annotations

from pathlib import Path

import yaml

from generate_focused_paper_yamls import slc39_score_tempering
from generate_matrix_campaign_yamls import confornets_campaign, mdd_campaign
from generate_stochastic_heun_dense_yamls import (
    derive_dense_campaign,
    derive_oneopes_like_campaign,
    derive_probe_campaign,
)
from generate_transfer_ladder_campaigns import _write_campaign
from tps_cofolding.paths import repo_root

_EXPECTED_MOVE_SCHEDULE = "mixture"
_EXPECTED_DEPOSIT_TIMING = "end_of_round"


def _assert_reversible_study_defaults(study: dict) -> None:
    assert study["move_schedule"] == _EXPECTED_MOVE_SCHEDULE
    assert study["deposit_timing"] == _EXPECTED_DEPOSIT_TIMING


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
        derive_oneopes_like_campaign(prod, system="mek1", n_hot=4),
    ):
        _assert_reversible_study_defaults(campaign["study"])
