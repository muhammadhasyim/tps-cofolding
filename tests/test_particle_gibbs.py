"""Conditional SMC (Particle Gibbs) suffix updates: toy kernel, no Boltz."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import pytest
import torch

from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.loop import tps_step
from tps_cofolding.evaluation.tps.particle_gibbs import (
    csmc_replica_chunk_size,
    csmc_suffix_update,
    csmc_suffix_update_batch,
    format_csmc_cohort_log,
    is_untempered_r0,
    overwrite_reference_rows,
    particle_row_replica_index,
    partition_csmc_cohorts,
    reference_row_mask,
    require_csmc_split_wired,
    resample_ancestors,
    resolve_replica_particle_n,
)
from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
from tps_cofolding.evaluation.tps.studies.oneopes import validate_particle_gibbs_campaign


def _always_reactive(_sigmas: list[float]) -> bool:
    return True


@dataclass
class RandomWalkKernel:
    """1-D Gaussian RW stored as ``(L+1, B, 1, 3)``; one Heun-like step = add noise."""

    n_steps: int = 6
    h: float = 0.25
    generator: torch.Generator | None = None
    last_batch_size: int | None = None
    last_eps_overrides: list[torch.Tensor | None] | None = None

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    def generate_segment(
        self,
        atom_coords: torch.Tensor,
        start_step: int,
        end_step: int,
        *,
        eps_overrides: list[torch.Tensor | None] | None = None,
        guide_fn: object | None = None,
        noise_scale: float | torch.Tensor = 1.0,
        score_scale: float | torch.Tensor = 1.0,
        schedule_power: float = 2.0,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[dict]]:
        del score_scale, schedule_power
        x = atom_coords if atom_coords.ndim == 3 else atom_coords.unsqueeze(0)
        self.last_batch_size = int(x.shape[0])
        self.last_eps_overrides = list(eps_overrides) if eps_overrides is not None else None
        n_seg = int(end_step) - int(start_step)
        traj = [x.clone()]
        eps_list: list[torch.Tensor] = []
        scale = float(noise_scale) if not isinstance(noise_scale, torch.Tensor) else 1.0
        ns_rows: torch.Tensor | None = None
        if isinstance(noise_scale, torch.Tensor) and noise_scale.numel() == x.shape[0]:
            ns_rows = noise_scale.reshape(-1).to(dtype=x.dtype)
        for i, step_idx in enumerate(range(int(start_step), int(end_step))):
            extra = None
            if guide_fn is not None:
                extra = guide_fn(x, step_idx)
            if eps_overrides is not None and i < len(eps_overrides) and eps_overrides[i] is not None:
                eps = eps_overrides[i]
                assert eps is not None
            else:
                kw: dict = {}
                if self.generator is not None:
                    kw["generator"] = self.generator
                eps = torch.randn(x.shape, **kw) * math.sqrt(self.h)
                if ns_rows is not None:
                    eps = eps * ns_rows.reshape(-1, 1, 1)
                else:
                    eps = eps * scale
            x = x + eps
            if extra is not None:
                x = x + extra
            traj.append(x.clone())
            eps_list.append(eps)
        del n_seg
        empty: list[torch.Tensor] = []
        metas = []
        for eps in eps_list:
            n_b = int(eps.shape[0])
            metas.append(
                {
                    "score_linear": torch.zeros(n_b, dtype=torch.float64),
                    "score_quadratic": torch.zeros(n_b, dtype=torch.float64),
                    "eps_quadratic": (eps * eps).sum(dim=(-2, -1)).to(dtype=torch.float64),
                    "noise_dof": torch.full((n_b,), 3.0, dtype=torch.float64),
                },
            )
        return traj, eps_list, empty, empty, metas

    def generate_suffix(
        self,
        x_k: torch.Tensor,
        start_step: int,
        *,
        batch_size: int | None = None,
        score_scale: float = 1.0,
        noise_scale: float = 1.0,
        step_eps_override: list[torch.Tensor] | None = None,
        guide_fn: object | None = None,
    ) -> TPSPath:
        del batch_size
        x = x_k if x_k.ndim == 3 else x_k.unsqueeze(0)
        overrides = None if step_eps_override is None else list(step_eps_override)
        traj, eps_list, _, _, _ = self.generate_segment(
            x,
            start_step,
            self.n_steps,
            eps_overrides=overrides,
            guide_fn=guide_fn,
            noise_scale=noise_scale,
            score_scale=score_scale,
        )
        stacked = torch.stack(traj, dim=0)
        n_frames = int(stacked.shape[0])
        sigmas = torch.linspace(5.0, 0.1, n_frames)
        step_eps = torch.stack(eps_list, dim=0) if eps_list else None
        step_noise_var = (
            torch.full((n_frames - 1,), float(self.h)) if eps_list else None
        )
        return TPSPath(
            trajectory=stacked,
            sigmas=sigmas,
            step_eps=step_eps,
            step_noise_var=step_noise_var,
            step_aug_identity=True,
        )

    def generate_path(self, *, batch_size: int = 1, score_scale: float = 1.0, noise_scale: float = 1.0) -> TPSPath:
        x0 = torch.zeros(int(batch_size), 1, 3)
        return self.generate_suffix(x0, start_step=0, score_scale=score_scale, noise_scale=noise_scale)


@dataclass
class QuadraticTerminalV:
    """``V(s) = (s - 1)^2`` with ``s = x[..., 0, 0]``."""

    kbt: float = 1.0
    ndim: int = 1
    target: float = 1.0

    def evaluate(self, cv: torch.Tensor | float) -> torch.Tensor:
        x = torch.as_tensor(cv, dtype=torch.float64).reshape(-1)
        return (x[0] - self.target) ** 2

    def evaluate_batch(self, cv: torch.Tensor) -> torch.Tensor:
        x = cv.reshape(cv.shape[0], -1)[:, 0].to(dtype=torch.float64)
        return (x - self.target) ** 2


@dataclass
class TrackingNoMHBias:
    """Bias that must not see a Metropolis factor when cSMC is the move."""

    kbt: float = 1.0
    ndim: int = 1
    n_kernels: int = 0
    n_update: int = 0
    n_accept: int = 0

    def compute_acceptance_factor(self, *args: object, **kwargs: object) -> torch.Tensor:
        del args, kwargs
        self.n_accept += 1
        raise AssertionError("cSMC must skip compute_acceptance_factor")

    def evaluate(self, cv: torch.Tensor | float) -> torch.Tensor:
        del cv
        return torch.zeros((), dtype=torch.float64)

    def evaluate_batch(self, cv: torch.Tensor) -> torch.Tensor:
        return torch.zeros(int(cv.reshape(cv.shape[0], -1).shape[0]), dtype=torch.float64)

    def update(self, cv: object, mc_step: int, **kwargs: object) -> None:
        del cv, mc_step, kwargs
        self.n_update += 1


def _coord_cv(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 2:
        return x[0, 0].reshape(())
    return x[..., 0, 0]


def _make_path_from_coords(coords: list[float], *, h: float = 0.25) -> TPSPath:
    """Build a 1-D path whose frames are ``coords`` (length L+1)."""
    L = len(coords) - 1
    traj = torch.zeros(L + 1, 1, 1, 3)
    for i, val in enumerate(coords):
        traj[i, 0, 0, 0] = float(val)
    eps = torch.zeros(L, 1, 1, 3)
    for j in range(L):
        eps[j, 0, 0, 0] = float(coords[j + 1] - coords[j])
    sigmas = torch.linspace(4.0, 0.2, L + 1)
    return TPSPath(
        trajectory=traj,
        sigmas=sigmas,
        step_eps=eps,
        step_noise_var=torch.full((L,), float(h)),
        step_aug_identity=True,
        step_score_linear=torch.zeros(L, dtype=torch.float64),
        step_score_quadratic=torch.zeros(L, dtype=torch.float64),
        step_eps_quadratic=torch.zeros(L, dtype=torch.float64),
        step_noise_dof=torch.full((L,), 3.0, dtype=torch.float64),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cuda required")
def test_systematic_resample_accepts_cuda_log_g() -> None:
    log_g = torch.tensor([0.0, -0.2, 0.1, -1.0], dtype=torch.float64, device="cuda")
    idx = resample_ancestors(
        log_g,
        n_particles=4,
        method="systematic",
        rng=random.Random(0),
    )
    assert idx.shape == (4,)
    assert int(idx[0].item()) == 0
    assert int(idx.min()) >= 0
    assert int(idx.max()) < 4


def test_csmc_n1_is_identity() -> None:
    kernel = RandomWalkKernel(n_steps=5, h=0.25)
    path = _make_path_from_coords([0.0, -0.4, -0.9, -1.3, -1.8, -2.2])
    out = csmc_suffix_update(
        kernel,
        path,
        shoot_index=2,
        n_particles=1,
        rng=random.Random(0),
        reactivity_fn=_always_reactive,
    )
    assert out is not None
    torch.testing.assert_close(out.trajectory, path.trajectory)
    assert out.step_eps is not None and path.step_eps is not None
    torch.testing.assert_close(out.step_eps, path.step_eps)


def test_csmc_drawn_path_keeps_stat_sums() -> None:
    kernel = RandomWalkKernel(n_steps=5, h=0.25)
    path = _make_path_from_coords([0.0, -0.4, -0.9, -1.3, -1.8, -2.2])
    assert path.stat_sums() is not None
    out = csmc_suffix_update(
        kernel,
        path,
        shoot_index=2,
        n_particles=4,
        rng=random.Random(0),
        reactivity_fn=_always_reactive,
    )
    assert out is not None
    assert out.stat_sums() is not None
    assert out.has_score_tempering_stats
    assert out.has_joint_tempering_stats


def test_particle_zero_stays_on_reference_after_resample() -> None:
    kernel = RandomWalkKernel(n_steps=5, h=0.25)
    path = _make_path_from_coords([0.0, 0.1, 0.0, -0.2, -0.5, -0.8])
    seen: list[torch.Tensor] = []

    def _on_after_resample(step_j: int, x: torch.Tensor) -> None:
        del step_j
        seen.append(x[0].detach().clone())

    out = csmc_suffix_update(
        kernel,
        path,
        shoot_index=1,
        n_particles=4,
        rng=random.Random(1),
        reactivity_fn=_always_reactive,
        on_after_resample=_on_after_resample,
    )
    assert out is not None
    assert seen, "expected resample callbacks"
    k = 1
    for j, slot0 in enumerate(seen):
        ref = path.trajectory[k + 1 + j, 0]
        torch.testing.assert_close(slot0, ref)


def test_quadratic_v_pulls_terminal_toward_one() -> None:
    kernel = RandomWalkKernel(n_steps=6, h=0.36)
    start = _make_path_from_coords([-2.0, -2.1, -2.0, -2.2, -2.3, -2.1, -2.4])
    bias = QuadraticTerminalV()
    n_draw = 40
    terminals_n1: list[float] = []
    terminals_n8: list[float] = []
    for i in range(n_draw):
        p1 = csmc_suffix_update(
            kernel,
            start,
            shoot_index=0,
            n_particles=1,
            rng=random.Random(100 + i),
            opes_bias=bias,
            cv_fn=_coord_cv,
            reactivity_fn=_always_reactive,
        )
        p8 = csmc_suffix_update(
            kernel,
            start,
            shoot_index=0,
            n_particles=8,
            rng=random.Random(200 + i),
            opes_bias=bias,
            cv_fn=_coord_cv,
            reactivity_fn=_always_reactive,
        )
        assert p1 is not None and p8 is not None
        terminals_n1.append(float(p1.trajectory[-1, 0, 0, 0]))
        terminals_n8.append(float(p8.trajectory[-1, 0, 0, 0]))
    mean1 = sum(terminals_n1) / n_draw
    mean8 = sum(terminals_n8) / n_draw
    assert mean1 == pytest.approx(-2.4, abs=1e-6)
    assert mean8 > mean1 + 0.4


def test_free_path_measure_has_no_systematic_drift() -> None:
    kernel = RandomWalkKernel(n_steps=5, h=0.25)
    n_draw = 60
    x_in: list[float] = []
    x_out: list[float] = []
    for i in range(n_draw):
        g = torch.Generator().manual_seed(300 + i)
        kernel_i = RandomWalkKernel(n_steps=5, h=0.25, generator=g)
        start = kernel_i.generate_path(batch_size=1)
        drawn = csmc_suffix_update(
            RandomWalkKernel(n_steps=5, h=0.25, generator=torch.Generator().manual_seed(900 + i)),
            start,
            shoot_index=0,
            n_particles=8,
            rng=random.Random(400 + i),
            reactivity_fn=_always_reactive,
        )
        assert drawn is not None
        x_in.append(float(start.trajectory[-1, 0, 0, 0]))
        x_out.append(float(drawn.trajectory[-1, 0, 0, 0]))
    mean_in = sum(x_in) / n_draw
    mean_out = sum(x_out) / n_draw
    assert abs(mean_out - mean_in) < 0.55
    assert abs(mean_out) < 0.7


def test_tps_step_csmc_skips_mh_and_deposits_once() -> None:
    kernel = RandomWalkKernel(n_steps=4, h=0.2)
    path = _make_path_from_coords([0.0, 0.1, 0.0, -0.1, 0.05], h=0.2)
    bias = TrackingNoMHBias()
    new_path, accepted, log_ratio, _cv = tps_step(
        kernel,
        path,
        bias,
        _coord_cv,
        shoot_index=1,
        reactivity_fn=_always_reactive,
        particle_gibbs_n=4,
        rng=random.Random(7),
        mc_step=1,
    )
    assert accepted is True
    assert log_ratio == 0.0
    assert bias.n_accept == 0
    assert bias.n_update == 1
    assert new_path.trajectory.shape == path.trajectory.shape


def test_batched_layout_and_reference_rows_survive() -> None:
    n_replicas = 2
    n_particles = 3
    idx = particle_row_replica_index(n_replicas, n_particles)
    assert idx.tolist() == [0, 0, 0, 1, 1, 1]
    mask = reference_row_mask(n_replicas, n_particles)
    assert mask.tolist() == [True, False, False, True, False, False]
    assert csmc_replica_chunk_size(3, 8) == 2
    assert csmc_replica_chunk_size(3, 3) == 1
    assert csmc_replica_chunk_size(4, 148) == 37

    ref = torch.tensor(
        [[[1.0, 0.0, 0.0]], [[2.0, 0.0, 0.0]]],
        dtype=torch.float64,
    )
    noise = torch.zeros(6, 1, 3, dtype=torch.float64)
    noise[:, 0, 1] = torch.arange(6, dtype=torch.float64)
    overwritten = overwrite_reference_rows(noise, ref, n_particles=n_particles)
    torch.testing.assert_close(overwritten[0], ref[0])
    torch.testing.assert_close(overwritten[3], ref[1])
    assert float(overwritten[1, 0, 1]) == 1.0
    assert float(overwritten[4, 0, 1]) == 4.0

    kernel = RandomWalkKernel(n_steps=4, h=0.2)
    path_a = _make_path_from_coords([0.0, 0.5, 1.0, 1.5, 2.0], h=0.2)
    path_b = _make_path_from_coords([0.0, -0.5, -1.0, -1.5, -2.0], h=0.2)
    suffixes = csmc_suffix_update_batch(
        kernel,
        [path_a, path_b],
        shoot_index=1,
        n_particles=3,
        rng=random.Random(3),
        reactivity_fn=_always_reactive,
    )
    assert kernel.last_batch_size == 6
    assert len(suffixes) == 2
    assert suffixes[0] is not None and suffixes[1] is not None
    torch.testing.assert_close(suffixes[0].trajectory[1], path_a.trajectory[1])
    torch.testing.assert_close(suffixes[1].trajectory[1], path_b.trajectory[1])


def _cfg(*, score_scale: float, tempering_mode: str = "score") -> ReplicaConfig:
    return ReplicaConfig(
        kbt=2.4943398,
        score_scale=float(score_scale),
        noise_scale=1.0,
        tempering_mode=tempering_mode,
    )


@dataclass
class _Walker:
    config: ReplicaConfig


def test_untempered_r0_is_gamma_c_unity() -> None:
    assert is_untempered_r0(_Walker(_cfg(score_scale=1.0)))
    assert not is_untempered_r0(_Walker(_cfg(score_scale=0.7)))


def test_resolve_replica_particle_n_split_and_uniform() -> None:
    r0 = _Walker(_cfg(score_scale=1.0))
    hot = _Walker(_cfg(score_scale=0.7))
    assert resolve_replica_particle_n(r0, n=8, n_r0=8, n_hot=2) == 8
    assert resolve_replica_particle_n(hot, n=8, n_r0=8, n_hot=2) == 2
    assert resolve_replica_particle_n(r0, n=8, n_r0=None, n_hot=None) == 8
    assert resolve_replica_particle_n(hot, n=8, n_r0=None, n_hot=None) == 8
    assert resolve_replica_particle_n(hot, n=8, n_r0=None, n_hot=2) == 2


def test_partition_csmc_cohorts_r0_then_hot() -> None:
    walkers = [_Walker(_cfg(score_scale=1.0)) for _ in range(10)]
    walkers.extend(_Walker(_cfg(score_scale=0.7)) for _ in range(3))
    cohorts = partition_csmc_cohorts(walkers, n=8, n_r0=8, n_hot=2)
    assert cohorts == ((8, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)), (2, (10, 11, 12)))


def test_partition_csmc_cohorts_skips_n_below_two() -> None:
    walkers = [_Walker(_cfg(score_scale=1.0)), _Walker(_cfg(score_scale=0.7))]
    cohorts = partition_csmc_cohorts(walkers, n=8, n_r0=8, n_hot=0)
    assert cohorts == ((8, (0,)),)


def test_require_csmc_split_wired_rejects_partial_disable() -> None:
    walkers = [_Walker(_cfg(score_scale=1.0)), _Walker(_cfg(score_scale=0.7))]
    with pytest.raises(ValueError, match="not wired"):
        require_csmc_split_wired(walkers, n=8, n_r0=8, n_hot=0)
    require_csmc_split_wired(walkers, n=8, n_r0=8, n_hot=2)
    require_csmc_split_wired(walkers, n=0, n_r0=None, n_hot=None)


def test_format_csmc_cohort_log() -> None:
    walkers = [_Walker(_cfg(score_scale=1.0)) for _ in range(10)]
    walkers.extend(_Walker(_cfg(score_scale=0.7)) for _ in range(3))
    cohorts = partition_csmc_cohorts(walkers, n=8, n_r0=8, n_hot=2)
    assert format_csmc_cohort_log(walkers, cohorts) == "r0 n=8 slots=10; hot n=2 slots=3"


def test_validate_particle_gibbs_n() -> None:
    validate_particle_gibbs_campaign(
        particle_gibbs_n=0,
        particle_gibbs_resample="systematic",
        integrator="heun",
    )
    validate_particle_gibbs_campaign(
        particle_gibbs_n=4,
        particle_gibbs_resample="systematic",
        integrator="stochastic_heun",
    )
    with pytest.raises(ValueError, match="identity"):
        validate_particle_gibbs_campaign(
            particle_gibbs_n=1,
            particle_gibbs_resample="systematic",
            integrator="stochastic_heun",
        )
    with pytest.raises(ValueError, match="stochastic_heun"):
        validate_particle_gibbs_campaign(
            particle_gibbs_n=4,
            particle_gibbs_resample="systematic",
            integrator="heun",
        )
    with pytest.raises(ValueError, match="resample"):
        validate_particle_gibbs_campaign(
            particle_gibbs_n=4,
            particle_gibbs_resample="stratified",
            integrator="stochastic_heun",
        )
    validate_particle_gibbs_campaign(
        particle_gibbs_n=8,
        particle_gibbs_n_r0=8,
        particle_gibbs_n_hot=2,
        particle_gibbs_resample="systematic",
        integrator="stochastic_heun",
    )
    validate_particle_gibbs_campaign(
        particle_gibbs_n=8,
        particle_gibbs_n_r0=8,
        particle_gibbs_n_hot=0,
        particle_gibbs_resample="systematic",
        integrator="stochastic_heun",
    )
    with pytest.raises(ValueError, match="identity"):
        validate_particle_gibbs_campaign(
            particle_gibbs_n=8,
            particle_gibbs_n_hot=1,
            particle_gibbs_resample="systematic",
            integrator="stochastic_heun",
        )
