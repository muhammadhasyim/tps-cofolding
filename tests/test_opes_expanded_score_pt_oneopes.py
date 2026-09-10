"""OneOPES-side wiring for ``bias.method: opes_expanded_score_pt``.

Covers the two integration points added to
``tps_cofolding.evaluation.tps.studies.oneopes``: the fail-fast campaign
validation, and ``_build_mw_stacks`` building one shared
:class:`TorchOPESExpandedScorePT` across every rung and walker.
"""

from __future__ import annotations

import pytest

from tps_cofolding.evaluation.tps.replica_config import (
    MW_MODE,
    replica_configs_from_campaign,
)
from tps_cofolding.evaluation.tps.studies.oneopes import (
    _build_mw_stacks,
    validate_expanded_score_pt_campaign,
)
from tps_cofolding.physics.bias.opes_expanded_score_pt import TorchOPESExpandedScorePT

KBT = 2.5


def _mw_config(
    group_sizes: tuple[int, ...],
    *,
    gammas: tuple[float, ...],
    bias_sharing: str = "global",
    bias_scales: tuple[float, ...] | None = None,
):
    scales = bias_scales if bias_scales is not None else tuple(1.0 for _ in group_sizes)
    return replica_configs_from_campaign(
        {
            "replicas": {
                "mode": MW_MODE,
                "exchange_interval": 1,
                "bias_sharing": bias_sharing,
                "configs": [
                    {"kbt": KBT, "score_scale": g, "n_walkers": n, "bias_scale": s}
                    for g, n, s in zip(gammas, group_sizes, scales, strict=True)
                ],
            },
        },
    )


def test_validate_rejects_non_mw_or_non_global_sharing() -> None:
    cfg = _mw_config((10, 1), gammas=(1.0, 0.9), bias_sharing="per_group")
    with pytest.raises(ValueError, match="bias_sharing: global"):
        validate_expanded_score_pt_campaign(cfg, mw_mode=True, deposit_weight_mode="vanilla")
    with pytest.raises(ValueError, match="bias_sharing: global"):
        validate_expanded_score_pt_campaign(cfg, mw_mode=False, deposit_weight_mode="vanilla")


def test_validate_rejects_non_vanilla_deposit_weight_mode() -> None:
    cfg = _mw_config((10, 1), gammas=(1.0, 0.9))
    with pytest.raises(ValueError, match="deposit_weight_mode"):
        validate_expanded_score_pt_campaign(cfg, mw_mode=True, deposit_weight_mode="path_weight")


def test_validate_rejects_nonunit_bias_scale() -> None:
    cfg = _mw_config((10, 1), gammas=(1.0, 0.9), bias_scales=(1.0, 1.5))
    with pytest.raises(ValueError, match="bias_scale"):
        validate_expanded_score_pt_campaign(cfg, mw_mode=True, deposit_weight_mode="vanilla")


def test_validate_accepts_well_formed_campaign() -> None:
    cfg = _mw_config((1, 1, 1), gammas=(1.0, 0.95, 0.9))
    validate_expanded_score_pt_campaign(cfg, mw_mode=True, deposit_weight_mode="vanilla")


def test_validate_rejects_multi_walker_group() -> None:
    cfg = _mw_config((10, 1), gammas=(1.0, 0.9))
    with pytest.raises(ValueError, match="n_walkers: 1"):
        validate_expanded_score_pt_campaign(cfg, mw_mode=True, deposit_weight_mode="vanilla")


def test_build_mw_stacks_shares_one_expanded_bias_across_ladder(tmp_path) -> None:
    cfg = _mw_config((2, 1, 1), gammas=(1.0, 0.95, 0.9))
    explore_cfg = {
        "engine": "torch",
        "method": "opes_expanded_score_pt",
        "cvs": [],
        "kbt": KBT,
        "pace": 1,
        "params": {"observation_steps": 10},
        "walls": [],
    }
    explore_biases, aux = _build_mw_stacks(
        cfg,
        explore_cfg=explore_cfg,
        device="cpu",
        work_dir=tmp_path,
        mpi_comm=None,
    )
    assert len(explore_biases) == 4  # 2 + 1 + 1 walkers
    assert len(aux) == 4
    first = explore_biases[0]
    assert isinstance(first, TorchOPESExpandedScorePT)
    assert all(bias is first for bias in explore_biases)
    assert first.score_scales == [1.0, 0.95, 0.9]
    assert first.noise_scales == [1.0, 1.0, 1.0]
