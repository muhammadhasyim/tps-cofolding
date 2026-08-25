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
    derive_mw_campaign,
    derive_oneopes_like_campaign,
    derive_probe_campaign,
)
from generate_transfer_ladder_campaigns import _write_campaign
from tps_cofolding.evaluation.tps.replica_config import replica_configs_from_campaign
from tps_cofolding.evaluation.tps.studies.oneopes import validate_round_schedule
from tps_cofolding.paths import repo_root
from tps_cofolding.physics.bias.walls import CompositeBias, OneSidedWallBias
from tests.test_replica_exchange import MockBias

_EXPECTED_MOVE_SCHEDULE = "mixture"
_EXPECTED_DEPOSIT_TIMING = "end_of_round"


def _assert_reversible_study_defaults(study: dict) -> None:
    assert study["move_schedule"] == _EXPECTED_MOVE_SCHEDULE
    assert study["deposit_timing"] == _EXPECTED_DEPOSIT_TIMING


def _validate_study_replicas_against_parser(campaign: dict) -> None:
    """Run the real round-schedule predicate (``validate_round_schedule``)
    that ``run_oneopes_study`` enforces at startup.

    Raises ValueError if the campaign would be rejected at startup. Generator
    campaigns are checked at the YAML level, before any bias objects are
    built, so this always passes ``n_walkers=1``, ``auxiliary_biases_list=None``,
    ``explore_biases=None`` -- the ``explore_biases`` full-CV predicate (I6) is
    exercised separately, against a real bias object, by
    ``test_validate_round_schedule_rejects_end_of_round_with_full_cv_explore``
    below.
    """
    study = campaign.get("study") or {}
    replica_cfg = replica_configs_from_campaign(campaign)
    validate_round_schedule(
        study,
        replica_cfg,
        n_walkers=1,
        auxiliary_biases_list=None,
        explore_biases=None,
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
        pytest.param(
            lambda: derive_mw_campaign(
                derive_dense_campaign(
                    yaml.safe_load(
                        (repo_root() / "data/campaigns/studies/oneopes_mek1_fzc_score_tempering_prod.yaml")
                        .read_text(encoding="utf-8")
                    ),
                    system="mek1",
                ),
                system="mek1",
                base_walkers=10,
            ),
            id="mek1_mw",
        ),
    ],
)
def test_generator_study_block_survives_parser_validation(campaign_fn) -> None:
    """Gate test: every generator's study+replicas block must pass the parser checks."""
    campaign = campaign_fn()
    _validate_study_replicas_against_parser(campaign)


def test_validate_round_schedule_rejects_end_of_round_with_full_cv_explore() -> None:
    """I6: ``deposit_timing='end_of_round'`` must reject a full-CV (composite/
    wall-bearing) explore bias. Generator campaigns never construct real bias
    objects, so ``test_generator_study_block_survives_parser_validation``
    above cannot exercise this predicate from YAML alone; this calls
    ``validate_round_schedule`` directly against a real ``CompositeBias``
    (constructed the same way as the     ``run_oneopes_study``-level regression
    test in ``tests/test_oneopes_study_cli.py``).
    """
    study = {"deposit_timing": "end_of_round"}
    replica_cfg = replica_configs_from_campaign(
        {"replicas": {"exchange_interval": 1, "configs": [{"kbt": 1.0}, {"kbt": 1.0}]}},
    )
    plain = MockBias(scale=0.0)
    wall = OneSidedWallBias(cv_index=0, at=5.0, kappa=100.0, kind="upper", kbt=2.4943398)
    composite = CompositeBias(main=plain, walls=[wall], cv_names=("cv0",), main_ndim=1)

    with pytest.raises(ValueError, match="full CV"):
        validate_round_schedule(
            study,
            replica_cfg,
            n_walkers=1,
            auxiliary_biases_list=None,
            explore_biases=[composite],
        )
