"""Two rungs, pCN and exact swaps: each rung must keep its own law.

With no bias the chain on rung ``gamma`` has to sample that rung's path law.
Independent paths give the reference second moment, so a move that starts
from noise standardized against the wrong rung shows up as a rung that runs
too hot or too cold.
"""

from __future__ import annotations

import math

import pytest
import torch

from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore
from tps_cofolding.evaluation.tps.boltz_heun_kernel import BoltzHeunKernel
from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.pcn import rung_base_draws
from tps_cofolding.physics.tilt import log_rn_increment_from_lq
from tests.mock_boltz_diffusion import GaussianPosteriorMockDiffusion

N_ATOMS = 3
N_STEPS = 8
N_CHAINS = 6000
N_SWEEPS = 26
BURN_IN = 6
RHO = 0.8
GAMMAS = (1.0, 0.8)
_PER_WALKER = (
    "trajectory",
    "step_eps",
    "step_tilt_dir",
    "step_tilt_shift",
    "step_noise_scale",
    "step_score_linear",
    "step_score_quadratic",
    "step_eps_quadratic",
    "step_noise_dof",
)


@pytest.fixture(autouse=True, scope="module")
def _single_thread():
    """Tiny tensors, many calls: intra-op threads only add contention."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def _kernel() -> BoltzHeunKernel:
    core = BoltzSamplerCore(
        GaussianPosteriorMockDiffusion(mode_variance=100.0),
        torch.ones(1, N_ATOMS, dtype=torch.float32),
        {},
        multiplicity=1,
        sampling_solver="stochastic_heun",
        record_tilt_direction=True,
    )
    core.build_schedule(N_STEPS)
    core._always_record_score_tempering_stats = True
    return BoltzHeunKernel(core, n_steps=N_STEPS, schedule_power=0.0)


def _moment(path: TPSPath) -> float:
    terminal = path.trajectory[-1].to(dtype=torch.float64)
    centered = terminal - terminal.mean(dim=1, keepdim=True)
    return float(centered.pow(2).mean())


def _exchange_rows(left: TPSPath, right: TPSPath, mask: torch.Tensor):
    """Swap whole paths, noise included, on the walkers where ``mask`` holds."""

    def pick(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # A per-step value shared by every walker is stored as ``(L,)``.
        if a.ndim == 1:
            a = a.unsqueeze(1).expand(-1, N_CHAINS)
        if b.ndim == 1:
            b = b.unsqueeze(1).expand(-1, N_CHAINS)
        m = mask.view(1, -1, *([1] * (a.ndim - 2)))
        return torch.where(m, b, a)

    new_left = {k: pick(getattr(left, k), getattr(right, k)) for k in _PER_WALKER}
    new_right = {k: pick(getattr(right, k), getattr(left, k)) for k in _PER_WALKER}
    shared = {
        "sigmas": left.sigmas,
        "step_noise_var": left.step_noise_var,
        "step_aug_identity": True,
    }
    return TPSPath(**new_left, **shared), TPSPath(**new_right, **shared)


def _run_chain(kernel: BoltzHeunKernel, *, convert: bool) -> tuple[list[float], float]:
    torch.manual_seed(2026)
    paths = [
        kernel.generate_path(batch_size=N_CHAINS, score_scale=gamma) for gamma in GAMMAS
    ]
    q = paths[0].step_noise_var.to(dtype=torch.float32).view(-1, 1, 1, 1)
    sums = [0.0, 0.0]
    n_swaps = 0.0
    for sweep in range(N_SWEEPS):
        for r, gamma in enumerate(GAMMAS):
            path = paths[r]
            draws = (
                rung_base_draws(path, shift=gamma - 1.0, noise_scale=1.0)
                if convert
                else path.step_eps
            )
            fresh = torch.sqrt(q) * torch.randn_like(draws)
            refreshed = RHO * draws + math.sqrt(1.0 - RHO * RHO) * fresh
            paths[r] = kernel.generate_suffix(
                path.trajectory[0], 0,
                score_scale=gamma,
                step_eps_override=[refreshed[k] for k in range(N_STEPS)],
            )
        hot_shift = GAMMAS[1] - 1.0
        log_w = [
            log_rn_increment_from_lq(
                p.step_score_linear, p.step_score_quadratic, scale=hot_shift,
            ).sum(dim=0)
            for p in paths
        ]
        accept = torch.log(torch.rand(N_CHAINS, dtype=torch.float64)) < (
            log_w[1] - log_w[0]
        )
        paths[0], paths[1] = _exchange_rows(paths[0], paths[1], accept)
        if sweep >= BURN_IN:
            n_swaps += float(accept.double().mean())
            for r in range(2):
                sums[r] += _moment(paths[r])
    kept = N_SWEEPS - BURN_IN
    return [s / kept for s in sums], n_swaps / kept


@pytest.fixture(scope="module")
def references() -> list[float]:
    kernel = _kernel()
    torch.manual_seed(7)
    return [
        _moment(kernel.generate_path(batch_size=40000, score_scale=gamma))
        for gamma in GAMMAS
    ]


def test_each_rung_keeps_its_law_under_pcn_and_swaps(references) -> None:
    moments, swap_rate = _run_chain(_kernel(), convert=True)
    assert 0.15 < swap_rate < 0.95
    for measured, reference in zip(moments, references, strict=True):
        assert measured == pytest.approx(reference, rel=0.03)


def test_refreshing_noise_as_stored_heats_the_hot_rung(references) -> None:
    """What the conversion prevents; also shows the test above has power."""
    moments, _swap_rate = _run_chain(_kernel(), convert=False)
    assert moments[1] > 1.05 * references[1]
    assert moments[0] < 0.98 * references[0]
