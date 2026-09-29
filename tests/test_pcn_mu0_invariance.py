"""V=0 mu_0-invariance for a pure pCN chain (seeded)."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import pytest
import torch

from tps_cofolding.evaluation.tps.pcn import (
    PCNConfig,
    forbid_guided_pcn,
    pcn_refresh_suffix,
)
from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.loop import tps_step


@dataclass
class BaseDrawKernel:
    """Toy kernel whose stored ``step_eps`` are standardized ``N(0, q)`` draws."""

    n_steps: int = 4
    q: float = 0.25
    sigma_init: float = 1.0

    @property
    def initial_sigma(self) -> float:
        return float(self.sigma_init)

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    def generate_path(
        self,
        *,
        batch_size: int = 1,
        noise_scale: float = 1.0,
        score_scale: float = 1.0,
        guide_fn=None,
    ) -> TPSPath:
        del score_scale
        b = int(batch_size)
        x0 = float(self.sigma_init) * torch.randn(b, 2, 3)
        return self.generate_suffix(
            x0,
            start_step=0,
            noise_scale=noise_scale,
            guide_fn=guide_fn,
        )

    def generate_suffix(
        self,
        x_k: torch.Tensor,
        start_step: int,
        *,
        batch_size: int | None = None,
        noise_scale: float = 1.0,
        score_scale: float = 1.0,
        guide_fn=None,
        step_eps_override: list[torch.Tensor] | None = None,
    ) -> TPSPath:
        del batch_size, score_scale
        n_suffix = self.n_steps - int(start_step)
        frames = [x_k]
        x = x_k
        eps_list: list[torch.Tensor] = []
        c = float(noise_scale)
        for j in range(n_suffix):
            if step_eps_override is None:
                base = math.sqrt(self.q) * torch.randn_like(x)
            else:
                base = step_eps_override[j]
            u = torch.zeros_like(x)
            if guide_fn is not None:
                u = guide_fn(x, int(start_step) + j)
            x = x + c * base + u
            frames.append(x)
            eps_list.append(base)
        traj = torch.stack(frames, dim=0)
        sigmas = torch.linspace(2.0, 0.1, n_suffix + 1)
        return TPSPath(
            trajectory=traj,
            sigmas=sigmas,
            step_eps=torch.stack(eps_list, dim=0),
            step_noise_var=torch.full((n_suffix,), float(self.q), dtype=torch.float64),
        )


def _ks_standard_normal(samples: torch.Tensor) -> float:
    """One-sample KS statistic against N(0, 1), no SciPy dependency."""
    z = samples.reshape(-1).to(dtype=torch.float64).sort().values
    n = int(z.numel())
    cdf = 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))
    i = torch.arange(1, n + 1, dtype=torch.float64)
    d_plus = (i / n - cdf).max()
    d_minus = (cdf - (i - 1) / n).max()
    return float(torch.maximum(d_plus, d_minus).item())


@pytest.mark.parametrize("noise_scale", [0.6, 1.0, 1.4])
def test_v0_pcn_leaves_mu0_invariant_on_tempered_rung(noise_scale: float) -> None:
    torch.manual_seed(11)
    rng = random.Random(11)
    kernel = BaseDrawKernel()
    path = kernel.generate_path(batch_size=1, noise_scale=noise_scale)
    cfg = PCNConfig(rho=0.5)
    collected: list[torch.Tensor] = []
    for step in range(40):
        path, accepted, _, _ = tps_step(
            kernel,
            path,
            None,
            None,
            shoot_index=0,
            pcn=True,
            pcn_config=cfg,
            rng=rng,
            noise_scale=noise_scale,
        )
        assert accepted is True
        assert path.step_eps is not None
        collected.append(path.step_eps.reshape(-1) / math.sqrt(kernel.q))
    stacked = torch.cat(collected)
    # Critical value ~1.36/sqrt(n) at 5%; stay well below for a long chain.
    ks = _ks_standard_normal(stacked)
    assert ks < 0.08


def test_v0_pcn_leaves_mu0_invariant_with_guide() -> None:
    torch.manual_seed(13)
    rng = random.Random(13)

    def _guide(x: torch.Tensor, step: int) -> torch.Tensor:
        del step
        return 0.35 * torch.ones_like(x)

    kernel = BaseDrawKernel()
    path = kernel.generate_path(batch_size=1, noise_scale=1.2, guide_fn=_guide)
    assert path.step_eps is not None
    z = path.step_eps.reshape(-1) / math.sqrt(kernel.q)
    assert _ks_standard_normal(z) < 0.25
    cfg = PCNConfig(rho=0.4)
    for _ in range(20):
        path, accepted, _, _ = tps_step(
            kernel,
            path,
            None,
            None,
            shoot_index=0,
            pcn=True,
            pcn_config=cfg,
            rng=rng,
            noise_scale=1.2,
            opes_steer_lambda=0.0,
        )
        assert accepted is True
    assert path.step_eps is not None
    z = path.step_eps.reshape(-1) / math.sqrt(kernel.q)
    assert _ks_standard_normal(z) < 0.20


def test_forbid_guided_pcn_at_config_time() -> None:
    with pytest.raises(ValueError, match="opes_steer_lambda"):
        forbid_guided_pcn(0.5, 1.0)
    forbid_guided_pcn(0.0, 1.0)
    forbid_guided_pcn(0.5, 0.0)


def test_rho_zero_suffix_equals_independent_redraw() -> None:
    torch.manual_seed(3)
    rng = random.Random(3)
    kernel = BaseDrawKernel(n_steps=3)
    path = kernel.generate_path(batch_size=1)
    assert path.step_eps is not None and path.step_noise_var is not None
    overrides = pcn_refresh_suffix(
        path.step_eps,
        path.step_noise_var,
        0.0,
        shoot_index=0,
        rng=rng,
    )
    redrawn = kernel.generate_suffix(
        path.trajectory[0],
        start_step=0,
        step_eps_override=overrides,
    )
    assert redrawn.step_eps is not None
    # Independent of the old seed except through the shared RNG stream.
    assert not torch.allclose(redrawn.step_eps, path.step_eps)
