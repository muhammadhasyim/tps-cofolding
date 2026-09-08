"""OneOPES study wiring for opes_composite_score_pt campaigns."""

from __future__ import annotations

from pathlib import Path

import pytest

from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig, ReplicaExchangeConfig
from tps_cofolding.evaluation.tps.studies.oneopes import (
    MW_MODE,
    _build_mw_stacks,
    validate_composite_score_pt_campaign,
    validate_expanded_score_pt_campaign,
)
from tps_cofolding.physics.bias.introspection import as_composite_kernel_expanded_bias


def _mw_cfg(*, n_walkers_r0: int = 10) -> ReplicaExchangeConfig:
    replicas = [
        ReplicaConfig(kbt=2.5, score_scale=1.0, n_walkers=n_walkers_r0),
        ReplicaConfig(kbt=2.5, score_scale=0.5, n_walkers=1),
    ]
    return ReplicaExchangeConfig(
        mode=MW_MODE,
        bias_sharing="global",
        replicas=replicas,
    )


def test_validate_composite_allows_path_weight_and_r0_walkers() -> None:
    cfg = _mw_cfg(n_walkers_r0=10)
    validate_composite_score_pt_campaign(cfg, mw_mode=True, bias_cvs=("a", "b"))


def test_validate_composite_rejects_empty_cvs() -> None:
    cfg = _mw_cfg()
    with pytest.raises(ValueError, match="non-empty bias.cvs"):
        validate_composite_score_pt_campaign(cfg, mw_mode=True, bias_cvs=())


def test_validate_expanded_still_requires_n_walkers_one() -> None:
    cfg = _mw_cfg(n_walkers_r0=10)
    with pytest.raises(ValueError, match="n_walkers: 1"):
        validate_expanded_score_pt_campaign(
            cfg, mw_mode=True, deposit_weight_mode="vanilla",
        )


def test_build_mw_stacks_shares_one_composite(tmp_path: Path) -> None:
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
            "deposit_weight_mode": "path_weight",
        },
    }
    explore_biases, aux = _build_mw_stacks(
        replica_cfg,
        explore_cfg=explore_cfg,
        device="cpu",
        work_dir=tmp_path,
        mpi_comm=None,
    )
    assert len(explore_biases) == 4  # r0 x3 + r1 x1
    assert aux == [()] * 4
    shared = as_composite_kernel_expanded_bias(explore_biases[0])
    assert shared is not None
    assert all(as_composite_kernel_expanded_bias(b) is shared for b in explore_biases)
    assert len(shared.expanded.score_scales) == 2
