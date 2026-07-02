"""Round 4 WS5: controller, factory, and preconditioning bugs."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

from tps_cofolding.core import factory, preconditioning as pc
from tps_cofolding.core.bridge import GeometricAdjointSchedule, subtract_com
from tps_cofolding.core.controller import BoltzAdjointController


class _FakeBoltz(nn.Module):
    """Minimal Boltz bundle stub for controller forward tests."""

    def __init__(self) -> None:
        super().__init__()
        self.score_model = nn.Identity()
        self.sigma_data = 16.0

    def c_in(self, sigma: torch.Tensor) -> torch.Tensor:
        return 1.0 / (sigma**2 + 256).sqrt()

    def c_noise(self, sigma: torch.Tensor) -> torch.Tensor:
        return (sigma.clamp(min=1e-12) / 16).log() / 4.0

    def raw_network_forward(
        self,
        y: torch.Tensor,
        sigma: torch.Tensor,
        network_condition_kwargs: dict | None = None,
    ) -> dict[str, torch.Tensor]:
        del network_condition_kwargs
        return {"r_update": y * 0.1}

    def preconditioned_network_forward(
        self,
        y: torch.Tensor,
        sigma: torch.Tensor,
        network_condition_kwargs: dict | None = None,
    ) -> torch.Tensor:
        del network_condition_kwargs
        return y * 0.9


def _com_of_real_atoms(pos: torch.Tensor, mask_1d: torch.Tensor) -> torch.Tensor:
    m = mask_1d.bool()
    return pos[:, m].reshape(pos.shape[0], -1, 3).mean(dim=1)


def test_controller_forward_runs_without_adapter_probe_module() -> None:
    """Bug: forward imported missing training.adapter_probe and always crashed."""
    schedule = GeometricAdjointSchedule(sigma_min=0.05, sigma_max=32.0)
    controller = BoltzAdjointController(
        _FakeBoltz(),
        schedule,
        karras_head_mode="boltz_y",
    )
    x_t = torch.randn(2, 4, 3)
    sigma = torch.tensor([1.0, 2.0])
    nck = {"s_trunk": torch.randn(1, 4, 128)}
    u = controller(x_t, sigma, network_condition_kwargs=nck)
    assert u.shape == x_t.shape


def test_controller_forward_applies_sigma_edm_max() -> None:
    """Bug: sigma_edm_max was ignored on the sigma-native forward path."""
    schedule = GeometricAdjointSchedule(sigma_min=0.05, sigma_max=32.0)
    controller = BoltzAdjointController(
        _FakeBoltz(),
        schedule,
        sigma_edm_max=10.0,
        karras_head_mode="boltz_y",
    )
    seen: list[float] = []
    orig = controller._call_preconditioned_network_forward

    def _record(
        y: torch.Tensor,
        sig: torch.Tensor,
        *,
        network_condition_kwargs: dict,
    ) -> tuple[torch.Tensor, None]:
        seen.append(float(sig.reshape(-1).max()))
        return orig(y, sig, network_condition_kwargs=network_condition_kwargs)

    controller._call_preconditioned_network_forward = _record  # type: ignore[method-assign]
    x_t = torch.randn(1, 3, 3)
    controller(
        x_t,
        torch.tensor([100.0]),
        network_condition_kwargs={"s_trunk": torch.randn(1, 3, 128)},
    )
    assert seen
    assert seen[0] == pytest.approx(10.0)


def test_controller_forward_expands_1d_atom_mask() -> None:
    """Bug: (N,) atom_mask with B>1 must COM-subtract and mask per sample."""
    schedule = GeometricAdjointSchedule(sigma_min=0.05, sigma_max=32.0)
    controller = BoltzAdjointController(
        _FakeBoltz(),
        schedule,
        karras_head_mode="boltz_y",
    )
    x_t = torch.randn(3, 5, 3)
    sigma = torch.tensor([1.0, 2.0, 3.0])
    mask = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0])
    u = controller(
        x_t,
        sigma,
        atom_mask=mask,
        network_condition_kwargs={"s_trunk": torch.randn(1, 5, 128)},
    )
    com = _com_of_real_atoms(u, mask)
    assert torch.allclose(com, torch.zeros_like(com), atol=1e-5)


def test_factory_endpoint_adjoint_defaults_enable_adapter() -> None:
    """Bug: ram defaults never ran because enabled=False short-circuited first."""
    cfg = {
        "ram_loss_mode": "endpoint_adjoint",
        "control_adapter": {"type": "base_trunk_dual"},
    }
    fake_adapter_mod = MagicMock()
    built = MagicMock()
    fake_adapter_mod.DualHeadControlAdapter.from_config.return_value.to.return_value = built
    fake_adapter_mod.DualHeadControlAdapterConfig.return_value = MagicMock()
    with patch.dict(
        "sys.modules",
        {
            "tps_cofolding.core.amber_physics_graph": MagicMock(
                AMBER_TERM_ORDER=["bonded"],
            ),
            "tps_cofolding.core.adapter": fake_adapter_mod,
        },
    ):
        adapter = factory.maybe_build_control_adapter(cfg, torch.device("cpu"))
    assert adapter is built


def test_compute_bms_control_batch_stats_expands_1d_mask() -> None:
    """Bug: (N,) atom_mask with B>1 raised IndexError in batch stats."""
    x = torch.randn(2, 3, 3)
    z = torch.randn(2, 3, 3)
    mask = torch.tensor([1.0, 1.0, 0.0])
    stats = pc.compute_bms_control_batch_stats(x, z, atom_mask=mask)
    assert stats["s_x_sq"] >= 0.0
    assert stats["s_z_sq"] >= 0.0


def test_bms_target_residual_rms_sq_expands_1d_mask() -> None:
    residual = torch.randn(2, 4, 3)
    mask = torch.tensor([1.0, 1.0, 1.0, 0.0])
    per_sample = pc.bms_target_residual_rms_sq(residual, atom_mask=mask)
    assert per_sample.shape == (2,)
    assert torch.all(per_sample >= 0.0)


def test_estimate_c_xg_batch_ignores_redundant_wrong_mask_broadcast() -> None:
    """Bug: post-subtract (N,1) mask re-mask corrupted batch-centered covariance."""
    torch.manual_seed(0)
    x1 = torch.randn(3, 4, 3, dtype=torch.float64)
    grad = torch.randn(3, 4, 3, dtype=torch.float64)
    mask = torch.tensor([1.0, 1.0, 1.0, 0.0])

    x = subtract_com(x1, mask)
    g = subtract_com(grad, mask)
    expected = float(
        (
            (x.reshape(3, -1) - x.reshape(3, -1).mean(0, keepdim=True))
            * (g.reshape(3, -1) - g.reshape(3, -1).mean(0, keepdim=True))
        ).mean()
    )
    got = pc.estimate_c_xg_batch(x1, grad, atom_mask=mask)
    assert abs(got - expected) < 1e-5
