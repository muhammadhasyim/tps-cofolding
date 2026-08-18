"""Tests for BoltzHeunKernel (Boltz-2 native EDM Heun TPS kernel)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from tps_cofolding.evaluation.tps.boltz_heun_kernel import BoltzHeunKernel, path_from_boltz_segment
from tps_cofolding.evaluation.tps.kernel import TPSForwardKernel


@dataclass(frozen=True)
class _ScheduleEntry:
    sigma_tm: float
    sigma_t: float
    gamma: float = 0.0
    t_hat: float = 0.0
    noise_var: float = 0.01


@dataclass
class _FakeDiffusion:
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))


@dataclass
class FakeBoltzCore:
    """Minimal BoltzSamplerCore stand-in for unit tests."""

    n_steps: int = 5
    multiplicity: int = 1
    n_atoms: int = 4
    diffusion: _FakeDiffusion = field(default_factory=_FakeDiffusion)
    _schedule: list[_ScheduleEntry] | None = None
    _step_counter: int = 0

    def build_schedule(self, num_sampling_steps: int | None = None) -> None:
        n = num_sampling_steps if num_sampling_steps is not None else self.n_steps
        sigmas = torch.linspace(8.0, 0.2, n + 1).tolist()
        self._schedule = [
            _ScheduleEntry(
                sigma_tm=sigmas[i],
                sigma_t=sigmas[i + 1],
                t_hat=sigmas[i],
            )
            for i in range(n)
        ]

    @property
    def num_sampling_steps(self) -> int:
        if self._schedule is None:
            self.build_schedule()
        return len(self._schedule)

    def sample_initial_noise(self, batch_size: int | None = None) -> torch.Tensor:
        b = self.multiplicity if batch_size is None else int(batch_size)
        return torch.full((b, self.n_atoms, 3), 8.0)

    def generate_segment(
        self,
        atom_coords: torch.Tensor,
        start_step: int,
        end_step: int,
        *,
        noise_scale: float = 1.0,
        score_scale: float = 1.0,
        schedule_power: float = 2.0,
    ) -> tuple[list[torch.Tensor], list, list, list, list[dict[str, Any]]]:
        del noise_scale, score_scale, schedule_power
        if self._schedule is None:
            self.build_schedule()
        traj = [atom_coords.clone()]
        meta_list: list[dict[str, Any]] = []
        x = atom_coords
        for s in range(start_step, end_step):
            self._step_counter += 1
            sched = self._schedule[s]
            x = x - 0.5 + 0.01 * float(self._step_counter)
            traj.append(x.clone())
            meta_list.append({"sigma_t": sched.sigma_t, "sigma_tm": sched.sigma_tm, "t_hat": sched.t_hat})
        return traj, [], [], [], meta_list


def test_path_from_boltz_segment_sigma_length() -> None:
    frames = [torch.zeros(1, 3, 3), torch.ones(1, 3, 3), torch.full((1, 3, 3), 2.0)]
    schedule = [
        _ScheduleEntry(sigma_tm=5.0, sigma_t=3.0, t_hat=5.0),
        _ScheduleEntry(sigma_tm=3.0, sigma_t=1.0, t_hat=3.0),
    ]
    meta = [{"sigma_t": 3.0}, {"sigma_t": 1.0}]
    path = path_from_boltz_segment(frames, meta, schedule, start_step=0)
    assert path.trajectory.shape == (3, 1, 3, 3)
    assert path.sigmas.shape == (3,)
    assert path.sigmas[0].item() == 5.0
    assert path.sigmas[-1].item() == 1.0


def test_boltz_heun_kernel_generate_path_monotone_sigmas() -> None:
    fake = FakeBoltzCore(n_steps=6)
    kernel = BoltzHeunKernel(fake)  # type: ignore[arg-type]
    assert isinstance(kernel, TPSForwardKernel)

    path = kernel.generate_path(batch_size=1)
    assert path.trajectory.shape[0] == 7
    assert path.sigmas.shape[0] == 7
    sigmas = path.sigmas.detach().cpu().tolist()
    assert sigmas == sorted(sigmas, reverse=True)
    pair = kernel.generate_path(batch_size=2)
    assert pair.trajectory.shape[1] == 2


def test_boltz_heun_kernel_suffix_reuses_shooting_frame() -> None:
    fake = FakeBoltzCore(n_steps=4)
    kernel = BoltzHeunKernel(fake)  # type: ignore[arg-type]
    full = kernel.generate_path(batch_size=1)
    x_k = full.trajectory[2].clone()
    suffix = kernel.generate_suffix(x_k, start_step=2)
    assert torch.allclose(suffix.trajectory[0], x_k)
    assert suffix.n_steps == 2
    assert suffix.sigmas.shape[0] == 3
