"""OneOPES study wiring for opes_composite_score_pt campaigns."""

from __future__ import annotations

from pathlib import Path

import pytest

from tps_cofolding.campaign.replicas import MW_MODE, ReplicaConfig, ReplicaExchangeConfig
from tps_cofolding.campaign.bias_stacks import _build_composite_oneopes_stacks
from tps_cofolding.campaign.validation import (
    validate_composite_score_pt_campaign,
    validate_expanded_score_pt_campaign,
)
from tps_cofolding.enhanced.unwrap import as_composite_oneopes_bias


def _mw_cfg(*, n_walkers_r0: int = 10, sharing: str = "per_group") -> ReplicaExchangeConfig:
    replicas = [
        ReplicaConfig(kbt=2.5, score_scale=1.0, n_walkers=n_walkers_r0),
        ReplicaConfig(kbt=2.5, score_scale=0.5, n_walkers=1, multithermal_temp_max=400.0),
    ]
    return ReplicaExchangeConfig(
        mode=MW_MODE,
        bias_sharing=sharing,
        replicas=replicas,
    )


def test_validate_composite_allows_path_weight_and_r0_walkers() -> None:
    cfg = _mw_cfg(n_walkers_r0=10)
    validate_composite_score_pt_campaign(
        cfg,
        mw_mode=True,
        bias_cvs=("a", "b"),
        multithermal_start_replica=1,
    )


def test_validate_composite_rejects_empty_cvs() -> None:
    cfg = _mw_cfg()
    with pytest.raises(ValueError, match="non-empty bias.cvs"):
        validate_composite_score_pt_campaign(cfg, mw_mode=True, bias_cvs=())


def test_validate_composite_rejects_global_sharing() -> None:
    cfg = _mw_cfg(sharing="global")
    with pytest.raises(ValueError, match="per_group"):
        validate_composite_score_pt_campaign(cfg, mw_mode=True, bias_cvs=("a", "b"))


def test_validate_expanded_still_requires_n_walkers_one() -> None:
    cfg = _mw_cfg(n_walkers_r0=10, sharing="global")
    with pytest.raises(ValueError, match="n_walkers: 1"):
        validate_expanded_score_pt_campaign(
            cfg, mw_mode=True, deposit_weight_mode="vanilla",
        )


def test_build_composite_stacks_shares_r0_not_across_groups(tmp_path: Path) -> None:
    replica_cfg = _mw_cfg(n_walkers_r0=3)
    explore_cfg = {
        "engine": "torch",
        "method": "opes_composite_score_pt",
        "cvs": ["ligand_rmsd", "ligand_pocket_dist"],
        "kbt": 2.5,
        "pace": 1,
        "params": {
            "kernel_method": "opes_explore",
            "barrier": 50.0,
            "biasfactor": 50.0,
            "sigma": [0.05, 0.02],
            "multithermal_start_replica": 1,
        },
    }
    explore_biases, aux = _build_composite_oneopes_stacks(
        replica_cfg,
        explore_cfg=explore_cfg,
        device="cpu",
        work_dir=tmp_path,
        mpi_comm=None,
    )
    assert len(explore_biases) == 4  # r0 x3 + r1 x1
    assert aux == [()] * 4
    r0 = as_composite_oneopes_bias(explore_biases[0])
    r1 = as_composite_oneopes_bias(explore_biases[3])
    assert r0 is not None and r1 is not None
    assert all(as_composite_oneopes_bias(b) is r0 for b in explore_biases[:3])
    assert r0 is not r1
    assert r0.kernel is not r1.kernel
    assert r0.multithermal is None
    assert r1.multithermal is not None
    assert r1.score_scale == pytest.approx(0.5)
