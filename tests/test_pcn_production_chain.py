"""pCN and swaps through the production call sites keep every rung at its law.

Thermal rungs parsed by the campaign parser, a tapered band gate and a padded
atom mask; partial-suffix pCN through ``_pcn_replicas_cross_batched`` and
swaps through ``attempt_replica_swap``. There is no bias, so each rung has to
keep the second moment of independent draws from its own law. With the noise
refreshed as stored, heat leaks: the base rung runs cold and the hot rung hot.
"""

from __future__ import annotations

import random

import pytest
import torch

from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore
from tps_cofolding.backends.boltz.reverse_sde_sampler import TemperingGate
from tps_cofolding.evaluation.tps.boltz_heun_kernel import BoltzHeunKernel
from tps_cofolding.evaluation.tps.loop import batched_suffix_for_replica
from tps_cofolding.evaluation.tps.pcn import PCNConfig
from tps_cofolding.evaluation.tps.replica_config import replica_configs_from_campaign
from tps_cofolding.evaluation.tps.replica_exchange import (
    OneOPESProgress,
    OneOPESRunState,
    ReplicaState,
    _pcn_replicas_cross_batched,
    attempt_replica_swap,
)
from tps_cofolding.evaluation.tps.studies._kernel_build import enable_tilt_recording
from tests.mock_boltz_diffusion import GaussianPosteriorMockDiffusion

WALKERS = 1000
SWEEPS, BURN = 22, 8
N_STEPS = 8
MASK = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0]])
BETAS = (1.0, 0.75, 0.55)


@pytest.fixture(autouse=True)
def _environment(monkeypatch):
    monkeypatch.setenv("TPS_CROSS_REPLICA_SHOOT_BATCH", "100000")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def _campaign(direction: str, frame: str) -> dict:
    return {
        "rollout": {"integrator": "stochastic_heun"},
        "adjoint_sde": {"tempering_direction": direction},
        "study": {"pcn": {"rho": 0.8, "noise_frame": frame}},
        "replicas": {
            "preset": "thermal",
            "mode": "mw",
            "configs": [
                {"kbt": 2.5, "beta_scale": beta, "n_walkers": WALKERS} for beta in BETAS
            ],
        },
    }


def _moment(terminal: torch.Tensor) -> float:
    mask = MASK.double().reshape(1, -1, 1)
    x = terminal.double()
    centred = (x - (x * mask).sum(1, keepdim=True) / mask.sum()) * mask
    return float((centred.pow(2).sum(dim=(-2, -1)) / (3.0 * mask.sum())).mean())


def _rung_ratios(direction: str, frame: str) -> list[float]:
    """Chain second moment of each rung over that of independent draws."""
    campaign = _campaign(direction, frame)
    rungs = replica_configs_from_campaign(campaign).replicas
    core = BoltzSamplerCore(
        GaussianPosteriorMockDiffusion(mode_variance=100.0),
        MASK,
        {},
        multiplicity=1,
        sampling_solver="stochastic_heun",
    )
    core.build_schedule(N_STEPS)
    core._always_record_score_tempering_stats = True
    core.tempering_direction = direction
    core.tempering_gate = TemperingGate(kind="band", sigma_off_below=3.0, taper_log_width=0.3)
    enable_tilt_recording(campaign, core)
    kernel = BoltzHeunKernel(core, n_steps=N_STEPS, schedule_power=2.0)

    torch.manual_seed(211)
    reference = [
        _moment(kernel.generate_path(batch_size=20000, score_scale=r.score_scale).trajectory[-1])
        for r in rungs
    ]
    torch.manual_seed(212)
    replicas: list[ReplicaState] = []
    for group, rung in enumerate(rungs):
        batch = kernel.generate_path(batch_size=WALKERS, score_scale=rung.score_scale)
        replicas.extend(
            ReplicaState(
                config=rung,
                path=batched_suffix_for_replica(batch, walker),
                group_idx=group,
                walker_idx=walker,
            )
            for walker in range(WALKERS)
        )
    state = OneOPESRunState(
        replicas=replicas,
        completed_round=0,
        exchange_round=0,
        replica0_terminals=[],
        replica0_samples=[],
        all_replica_samples=[],
        progress=OneOPESProgress(
            0, 0, 0, 0,
            per_replica=[{"n_shoot": 0, "n_shoot_accepted": 0} for _ in replicas],
        ),
    )
    rng = random.Random(205)

    def cv_fn(x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.shape[0], -1)[:, :2].double()

    sums = [0.0] * len(rungs)
    for sweep in range(SWEEPS):
        _pcn_replicas_cross_batched(
            state, mc_step=sweep + 1, kernel=kernel, cv_fn=cv_fn, rng=rng,
            leading_ndim=2, pcn_config=PCNConfig(rho=0.8, full_seed=False),
            deposit_bias=False,
        )
        pair = sweep % 2
        for walker in range(WALKERS):
            attempt_replica_swap(
                replicas[pair * WALKERS + walker],
                replicas[(pair + 1) * WALKERS + walker],
                explore_bias=None, cv_fn=cv_fn, rng=rng,
            )
        if sweep >= BURN:
            for group in range(len(rungs)):
                terminal = torch.cat(
                    [replicas[group * WALKERS + w].path.trajectory[-1] for w in range(WALKERS)],
                )
                sums[group] += _moment(terminal)
    kept = SWEEPS - BURN
    return [sums[g] / kept / reference[g] for g in range(len(rungs))]


@pytest.mark.parametrize("direction", ["drift", "bandpass"])
def test_holder_frame_keeps_every_rung_at_its_own_law(direction) -> None:
    ratios = _rung_ratios(direction, "holder")
    assert ratios == pytest.approx([1.0, 1.0, 1.0], abs=0.04)
    assert abs(ratios[-1] - ratios[0]) < 0.05


def test_stored_frame_leaks_heat_down_the_ladder() -> None:
    """What ladders did before the setting existed, and still do under
    ``noise_frame: stored``."""
    ratios = _rung_ratios("drift", "stored")
    assert ratios[0] < 0.98
    assert ratios[-1] - ratios[0] > 0.05
