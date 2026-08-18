"""Tests for CV-window umbrella ladder (model-only corridor coverage)."""

from __future__ import annotations

import math
import random

import pytest
import torch

from tps_cofolding.evaluation.tps.replica_config import (
    ReplicaConfig,
    ReplicaExchangeConfig,
    replica_configs_from_campaign,
    validate_cv_umbrella_config,
)
from tps_cofolding.evaluation.tps.replica_exchange import (
    advance_oneopes_round,
    init_oneopes_state,
)
from tps_cofolding.evaluation.tps.studies.oneopes import (
    _build_cv_umbrella_stacks,
    load_campaign_yaml,
)
from tps_cofolding.paths import repo_root
from tps_cofolding.physics.bias.checkpoint import (
    attach_bias_graph_to_replicas,
    build_bias_graph_checkpoint,
    restore_bias_graph_checkpoint,
)
from tps_cofolding.physics.bias.slice_cv_bias import SliceCVBias
from tps_cofolding.physics.bias.umbrella import HarmonicUmbrellaBias

from tests.conftest import require_repo_path
from tests.test_tps_loop import LoopFakeKernel, _always_reactive


def _terminal_xy_cv(x: torch.Tensor) -> torch.Tensor:
    """Two leading CVs for OPES(ndim=2) + umbrella on index 0."""
    return torch.stack(
        [x[0, 0, 0].reshape(()), x[0, 0, 1].reshape(())],
        dim=0,
    )


def test_validate_cv_umbrella_requires_distinct_centers() -> None:
    cfg = ReplicaExchangeConfig(
        replicas=(
            ReplicaConfig(kbt=2.5, umbrella_center=0.3, umbrella_kappa=100.0),
            ReplicaConfig(kbt=2.5, umbrella_center=0.3, umbrella_kappa=100.0),
        ),
        exchange_interval=1,
        mode="cv_umbrella",
    )
    with pytest.raises(ValueError, match="distinct umbrella_center"):
        validate_cv_umbrella_config(cfg)


def test_trypsin_cv_umbrella_campaign_parses() -> None:
    campaign = load_campaign_yaml(
        require_repo_path("data/campaigns/studies/oneopes_trypsin_cv_umbrella.yaml"),
    )
    cfg = replica_configs_from_campaign(campaign)
    assert cfg.mode == "cv_umbrella"
    validate_cv_umbrella_config(cfg)
    centers = [float(r.umbrella_center) for r in cfg.replicas]
    assert centers[0] < centers[-1]
    assert centers[-1] >= 2.0  # reaches unbound corridor


def test_aggressive_score_tempering_campaigns_parse() -> None:
    parsed = 0
    for name in (
        "oneopes_trypsin_score_tempering_aggressive.yaml",
        "oneopes_chignolin_score_tempering_aggressive.yaml",
        "oneopes_alanine_score_tempering.yaml",
    ):
        path = repo_root() / "data/campaigns/studies" / name
        if not path.is_file():
            continue
        parsed += 1
        campaign = load_campaign_yaml(path)
        cfg = replica_configs_from_campaign(campaign)
        assert cfg.mode == "score_tempering"
        scales = [float(r.score_scale) for r in cfg.replicas]
        assert 1.0 in scales
        assert min(scales) <= 0.6 + 1e-12
        assert str(campaign["system"]["energy_backend"]) == "none"
        assert str(campaign["rollout"]["integrator"]) == "euler"
    if parsed == 0:
        pytest.skip("no aggressive score-tempering campaigns present")


def test_cv_umbrella_stacks_and_roundtrip_checkpoint() -> None:
    cfg = ReplicaExchangeConfig(
        replicas=(
            ReplicaConfig(kbt=2.5, umbrella_center=0.3, umbrella_kappa=50.0),
            ReplicaConfig(kbt=2.5, umbrella_center=1.0, umbrella_kappa=50.0),
            ReplicaConfig(kbt=2.5, umbrella_center=2.0, umbrella_kappa=50.0),
        ),
        exchange_interval=1,
        mode="cv_umbrella",
    )
    explore_cfg = {
        "engine": "torch",
        "method": "opes_explore",
        "cvs": ["x", "y"],
        "kbt": 2.5,
        "pace": 1,
        "params": {"barrier": 10.0, "biasfactor": 5.0, "sigma": [0.1, 0.1]},
        "walls": [],
    }
    explore_biases, aux_list = _build_cv_umbrella_stacks(
        cfg,
        explore_cfg=explore_cfg,
        device="cpu",
        work_dir=repo_root() / "outputs" / "_tmp_cv_umbrella_test",
        mpi_comm=None,
        umbrella_cv_index=0,
    )
    assert len(explore_biases) == 3
    assert explore_biases[0] is explore_biases[1] is explore_biases[2]
    assert len(aux_list) == 3
    for aux, center in zip(aux_list, (0.3, 1.0, 2.0), strict=True):
        assert len(aux) == 1
        assert isinstance(aux[0], SliceCVBias)
        assert isinstance(aux[0].inner, HarmonicUmbrellaBias)
        assert float(aux[0].inner.center) == pytest.approx(center)

    kernel = LoopFakeKernel()
    state = init_oneopes_state(
        kernel,
        _terminal_xy_cv,
        cfg.replicas,
        explore_biases=tuple(explore_biases),
        auxiliary_biases_list=aux_list,
    )
    for step in (1, 2, 3):
        advance_oneopes_round(
            state,
            mc_step=step,
            kernel=kernel,
            cv_fn=_terminal_xy_cv,
            exchange_interval=1,
            reactivity_fn=_always_reactive,
            rng=random.Random(step),
            collect_replica0_interval=1,
            leading_ndim=2,
        )

    graph = build_bias_graph_checkpoint(state.replicas)
    built = restore_bias_graph_checkpoint(graph, device="cpu")
    attach_bias_graph_to_replicas(state.replicas, graph, built)
    for rep, center in zip(state.replicas, (0.3, 1.0, 2.0), strict=True):
        assert len(rep.auxiliary_biases) == 1
        aux = rep.auxiliary_biases[0]
        assert isinstance(aux, SliceCVBias)
        assert isinstance(aux.inner, HarmonicUmbrellaBias)
        assert float(aux.inner.center) == pytest.approx(center)


def test_umbrella_evaluate_and_acceptance() -> None:
    umb = HarmonicUmbrellaBias(center=1.0, kappa=200.0, kbt=2.5)
    assert umb.evaluate(1.0) == pytest.approx(0.0)
    assert umb.evaluate(2.0) == pytest.approx(0.5 * 200.0)
    factor = float(umb.compute_acceptance_factor(1.0, 2.0).item())
    expected = math.exp(-(100.0) / 2.5)
    assert factor == pytest.approx(expected)
    # Tensor CV path used by SliceCVBias / TPS loop.
    v = umb.evaluate(torch.tensor([1.5], dtype=torch.float64))
    assert v == pytest.approx(0.5 * 200.0 * 0.25)
