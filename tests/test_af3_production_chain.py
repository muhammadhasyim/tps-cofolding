"""Algorithm 18 rungs through the production pCN and swap call sites keep their law.

The af3 twin of ``test_pcn_production_chain``: score rungs (a mean tilt along
``prefix_velocity`` or ``pre_noise_score``) and noise rungs, a band gate, a
padded atom mask, batched pCN with stored augmentations replayed, and swaps.
Each rung must keep the second moment of independent draws from its own law.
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
SCORE_RUNGS = (1.0, 0.85, 0.7)
NOISE_RUNGS = (1.0, 1.1, 1.2)


@pytest.fixture(autouse=True)
def _environment(monkeypatch):
    monkeypatch.setenv("TPS_CROSS_REPLICA_SHOOT_BATCH", "100000")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def _campaign(preset: str, direction: str, frame: str) -> dict:
    if preset == "score":
        configs = [{"kbt": 2.5, "score_scale": g, "n_walkers": WALKERS} for g in SCORE_RUNGS]
    else:
        configs = [{"kbt": 2.5, "noise_scale": c, "n_walkers": WALKERS} for c in NOISE_RUNGS]
    return {
        "rollout": {"integrator": "af3"},
        "adjoint_sde": {"tempering_direction": direction},
        "study": {"pcn": {"rho": 0.8, "noise_frame": frame}},
        "replicas": {"preset": preset, "mode": "mw", "configs": configs},
    }


def _moment(terminal: torch.Tensor) -> float:
    mask = MASK.double().reshape(1, -1, 1)
    x = terminal.double()
    centred = (x - (x * mask).sum(1, keepdim=True) / mask.sum()) * mask
    return float((centred.pow(2).sum(dim=(-2, -1)) / (3.0 * mask.sum())).mean())


def _rung_ratios(preset: str, direction: str, frame: str, *, augmentation: str = "keep") -> list[float]:
    """Chain second moment of each rung over that of independent draws."""
    campaign = _campaign(preset, direction, frame)
    rungs = replica_configs_from_campaign(campaign).replicas
    diffusion = GaussianPosteriorMockDiffusion(mode_variance=100.0)
    diffusion.gamma_0 = 0.8
    core = BoltzSamplerCore(diffusion, MASK, {}, multiplicity=1, sampling_solver="af3")
    core.build_schedule(N_STEPS)
    core.tempering_direction = direction
    core.tempering_gate = TemperingGate(kind="band", sigma_off_below=3.0)
    enable_tilt_recording(campaign, core)
    kernel = BoltzHeunKernel(core, n_steps=N_STEPS, schedule_power=0.0)

    def draw(rung, n):
        gamma, c = rung.tempering_params
        return kernel.generate_path(batch_size=n, score_scale=gamma, noise_scale=c)

    torch.manual_seed(211)
    reference = [_moment(draw(r, 20000).trajectory[-1]) for r in rungs]
    torch.manual_seed(212)
    replicas: list[ReplicaState] = []
    for group, rung in enumerate(rungs):
        batch = draw(rung, WALKERS)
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
            leading_ndim=2, pcn_config=PCNConfig(rho=0.8, full_seed=False, augmentation=augmentation),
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


@pytest.mark.parametrize(
    "preset,direction,augmentation",
    [("score", "prefix_velocity", "keep"), ("score", "pre_noise_score", "keep"), ("noise", "prefix_velocity", "keep"),
     ("score", "prefix_velocity", "redraw")],
)
def test_holder_frame_keeps_every_rung_at_its_own_law(preset, direction, augmentation) -> None:
    ratios = _rung_ratios(preset, direction, "holder", augmentation=augmentation)
    assert ratios == pytest.approx([1.0, 1.0, 1.0], abs=0.04)
    assert abs(ratios[-1] - ratios[0]) < 0.05


def test_stored_frame_runs_without_tilt_fields() -> None:
    """The legacy frame records no direction and replays as stored.

    On Algorithm 18 with a 3 Å band gate and shifts of -0.15 / -0.3 the bias
    of the stored frame is below the resolution of this chain (the reverse-SDE
    twin leaks visibly); this only pins that the frame still runs and that no
    replay check fires when the fields are absent.
    """
    ratios = _rung_ratios("score", "prefix_velocity", "stored")
    assert all(0.9 < r < 1.1 for r in ratios)
