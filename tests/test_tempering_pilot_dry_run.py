"""The study loop runs every score-tempered campaign on Algorithm 18, whatever integrator the command line names."""

from __future__ import annotations


def test_the_study_loop_resolves_af3() -> None:
    import tps_cofolding.campaign.schema as campaign_schema

    assert campaign_schema.resolve_integrator(
        cli_integrator="heun_churn", rollout_integrator="af3", score_tempering=True,
    ) == "af3"
