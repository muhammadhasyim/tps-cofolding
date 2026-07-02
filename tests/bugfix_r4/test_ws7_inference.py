"""Round 4 WS7: core inference module bugs."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

from tps_cofolding.core.bridge import GeometricAdjointSchedule
from tps_cofolding.core.controller import BoltzAdjointController
from tps_cofolding.core.inference import adjoint_rollout_factory, boltz_eval_session, edm_sampler


class _FakeBoltz(nn.Module):
    sigma_data = 16.0
    score_model = None

    def c_in(self, sigma: torch.Tensor) -> torch.Tensor:
        return torch.ones_like(sigma)

    def c_noise(self, sigma: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(sigma)

    def raw_network_forward(
        self,
        y: torch.Tensor,
        sigma: torch.Tensor,
        network_condition_kwargs: dict | None = None,
    ) -> dict[str, torch.Tensor]:
        del network_condition_kwargs
        return {"r_update": y * 0.0}

    def preconditioned_network_forward(
        self,
        y: torch.Tensor,
        sigma: torch.Tensor,
        network_condition_kwargs: dict | None = None,
    ) -> torch.Tensor:
        del network_condition_kwargs
        return y


def _schedule_and_h1() -> tuple[GeometricAdjointSchedule, float]:
    schedule = GeometricAdjointSchedule(sigma_min=0.05, sigma_max=32.0)
    h1 = float(schedule.h(torch.tensor([1.0], dtype=torch.float64)).item())
    return schedule, h1


def test_edm_bridge_rollout_aligns_expanded_training_nck() -> None:
    """Bug: rollout passed micro-batched trunk tensors unchanged and crashed."""
    schedule, h1 = _schedule_and_h1()
    controller = BoltzAdjointController(
        _FakeBoltz(),
        schedule,
        karras_head_mode="boltz_y",
    )
    x0 = torch.randn(1, 4, 3)
    nck = {
        "s_trunk": torch.randn(8, 4, 32),
        "multiplicity": 8,
    }
    edm_sampler.edm_bridge_rollout(
        controller,
        x0,
        schedule,
        2,
        network_condition_kwargs=nck,
        rollout_cfg=edm_sampler.EdmBridgeRolloutConfig(
            stochastic=False,
            integrator="euler",
        ),
    )


def test_edm_bridge_rollout_config_from_dict_reads_diagnostics_flags() -> None:
    """Bug: record_per_step_rmsd/check_finite from YAML were silently dropped."""
    cfg = edm_sampler.edm_bridge_rollout_config_from_dict(
        {"record_per_step_rmsd": True, "check_finite": True},
        sde_cfg={},
    )
    assert cfg.record_per_step_rmsd is True
    assert cfg.check_finite is True


def test_run_controller_rollout_honors_stochastic_kwarg() -> None:
    """Bug: run_controller_rollout popped stochastic without updating rollout_cfg."""
    schedule, _ = _schedule_and_h1()
    x0 = torch.randn(1, 4, 3)

    class _Ctrl:
        def reset_rollout_self_conditioning(self) -> None:
            return None

        def __call__(self, x_t, sigma, *, atom_mask=None, network_condition_kwargs=None):
            return torch.zeros_like(x_t)

    seen: list[bool] = []
    orig = edm_sampler.noise_level_step

    def _spy(*args, **kwargs):
        seen.append(bool(kwargs["stochastic"]))
        kwargs["stochastic"] = False
        return orig(*args, **kwargs)

    with patch.object(edm_sampler, "noise_level_step", side_effect=_spy):
        edm_sampler.run_controller_rollout(
            "edm_bridge",
            _Ctrl(),
            x0,
            schedule,
            2,
            stochastic=False,
        )
    assert seen
    assert all(flag is False for flag in seen)


def test_run_controller_rollout_merges_stochastic_into_existing_rollout_cfg() -> None:
    schedule, _ = _schedule_and_h1()
    x0 = torch.randn(1, 3, 3)
    rollout_cfg = edm_sampler.EdmBridgeRolloutConfig(stochastic=True)

    class _Ctrl:
        def reset_rollout_self_conditioning(self) -> None:
            return None

        def __call__(self, x_t, sigma, *, atom_mask=None, network_condition_kwargs=None):
            return torch.zeros_like(x_t)

    captured: list[edm_sampler.EdmBridgeRolloutConfig] = []
    orig = edm_sampler.edm_bridge_rollout

    def _capture(*args, **kwargs):
        captured.append(kwargs["rollout_cfg"])
        kwargs["rollout_cfg"] = dataclasses.replace(
            kwargs["rollout_cfg"],
            stochastic=False,
        )
        return orig(*args, **kwargs)

    with patch.object(edm_sampler, "edm_bridge_rollout", side_effect=_capture):
        edm_sampler.run_controller_rollout(
            "edm_bridge",
            _Ctrl(),
            x0,
            schedule,
            1,
            rollout_cfg=rollout_cfg,
            stochastic=False,
        )
    assert captured
    assert captured[0].stochastic is False


def test_resolve_rollout_integrator_prefers_rollout_block() -> None:
    rollout_cfg = {"integrator": "euler"}
    sde_cfg = {"integrator": "heun"}
    assert (
        adjoint_rollout_factory._resolve_rollout_integrator_from_cfg(
            rollout_cfg,
            sde_cfg,
        )
        == "euler"
    )


def test_load_adjoint_checkpoint_refuses_pretrained_only_v1() -> None:
    session = MagicMock()
    with pytest.raises(NotImplementedError, match="Checkpoint loading is disabled"):
        boltz_eval_session.load_adjoint_checkpoint(session, "/tmp/fake.pt")


def test_resolve_boltz_yaml_requires_system_key(tmp_path: Path) -> None:
    campaign = tmp_path / "campaign.yaml"
    campaign.write_text("system: {}\n")
    with pytest.raises(KeyError, match="system.boltz_yaml is required"):
        boltz_eval_session._resolve_boltz_yaml({}, campaign, None)
