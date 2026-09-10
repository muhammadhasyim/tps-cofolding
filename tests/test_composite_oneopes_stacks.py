"""Stack builder and campaign validation for paper-faithful composite."""

from __future__ import annotations

from pathlib import Path

import pytest

from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig, ReplicaExchangeConfig
from tps_cofolding.evaluation.tps.studies.oneopes import (
    MW_MODE,
    _build_composite_oneopes_stacks,
    validate_composite_score_pt_campaign,
)
from tps_cofolding.physics.bias.introspection import as_composite_oneopes_bias
from tps_cofolding.physics.bias.slice_cv_bias import SliceCVBias


def _mw_replicas(*, n_r0: int = 3, n_rungs: int = 6) -> list[ReplicaConfig]:
    reps = [ReplicaConfig(kbt=2.5, score_scale=1.0, n_walkers=n_r0)]
    for i in range(1, n_rungs):
        temp = 350.0 + 10.0 * i if i >= 4 else None
        reps.append(
            ReplicaConfig(
                kbt=2.5,
                score_scale=1.0 - 0.05 * i,
                n_walkers=1,
                multithermal_temp_max=temp,
            ),
        )
    return reps


def _mw_cfg(*, n_r0: int = 3, n_rungs: int = 6, sharing: str = "per_group") -> ReplicaExchangeConfig:
    return ReplicaExchangeConfig(
        mode=MW_MODE,
        bias_sharing=sharing,
        replicas=_mw_replicas(n_r0=n_r0, n_rungs=n_rungs),
    )


def test_validate_composite_requires_per_group_mw() -> None:
    cfg = _mw_cfg(sharing="global")
    with pytest.raises(ValueError, match="per_group"):
        validate_composite_score_pt_campaign(
            cfg,
            mw_mode=True,
            bias_cvs=("a", "b"),
        )


def test_validate_composite_requires_cvs() -> None:
    cfg = _mw_cfg()
    with pytest.raises(ValueError, match="non-empty bias.cvs"):
        validate_composite_score_pt_campaign(cfg, mw_mode=True, bias_cvs=())


def test_validate_composite_requires_temp_max_on_hot_rungs() -> None:
    cfg = _mw_cfg(n_rungs=6)
    with pytest.raises(ValueError, match="multithermal_temp_max"):
        validate_composite_score_pt_campaign(
            cfg,
            mw_mode=True,
            bias_cvs=("a", "b"),
            multithermal_start_replica=3,
        )


def test_validate_composite_allows_r0_walkers() -> None:
    cfg = _mw_cfg(n_r0=10)
    validate_composite_score_pt_campaign(cfg, mw_mode=True, bias_cvs=("a", "b"))


def test_build_composite_stacks_local_per_group(tmp_path: Path) -> None:
    replica_cfg = _mw_cfg(n_r0=3, n_rungs=6)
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
            "multithermal_start_replica": 4,
        },
    }
    explore_biases, aux = _build_composite_oneopes_stacks(
        replica_cfg,
        explore_cfg=explore_cfg,
        device="cpu",
        work_dir=tmp_path,
        mpi_comm=None,
    )
    assert len(explore_biases) == 8  # r0 x3 + 5 hot
    assert aux == [()] * 8
    r0 = [as_composite_oneopes_bias(b) for b in explore_biases[:3]]
    assert all(b is r0[0] for b in r0)
    assert r0[0] is not None and r0[0].multithermal is None
    hot = [as_composite_oneopes_bias(b) for b in explore_biases[3:]]
    assert all(b is not None for b in hot)
    assert hot[0] is not hot[1]
    assert hot[0].kernel is not hot[1].kernel
    assert hot[0].multithermal is None  # group 1,2,3 < start 4
    assert hot[3].multithermal is not None  # group 4
    assert hot[4].multithermal is not None
    assert hot[3].score_scale == pytest.approx(replica_cfg.replicas[4].score_scale)


def test_build_composite_stacks_hot_rungs_get_progressive_aux(tmp_path: Path) -> None:
    replica_cfg = _mw_cfg(n_r0=3, n_rungs=6)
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
            "multithermal_start_replica": 4,
        },
    }
    explore_biases, aux = _build_composite_oneopes_stacks(
        replica_cfg,
        explore_cfg=explore_cfg,
        device="cpu",
        work_dir=tmp_path,
        mpi_comm=None,
        aux_cvs=("ligand_theta", "ligand_phi", "ligand_contacts"),
        aux_barrier=3.0,
        aux_sigma=(0.08, 0.25, 0.10),
        aux_cv_indices=(4, 5, 2),
    )
    assert len(explore_biases) == 8
    assert all(a == () for a in aux[:3])
    assert len(aux[3]) == 1
    assert len(aux[4]) == 2
    assert len(aux[5]) == 3
    assert len(aux[6]) == 3
    assert len(aux[7]) == 3
    assert all(isinstance(b, SliceCVBias) for b in aux[7])
    assert aux[7][0].cv_index == 4
    assert aux[7][1].cv_index == 5
    assert aux[7][2].cv_index == 2
    assert aux[3] is not aux[4]
    assert aux[6][0] is not aux[7][0]
