"""TPS loop acceptance with physical energy_fn."""

from __future__ import annotations

import random

import torch

from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.loop import tps_step


class _EnergyLoopKernel:
    n_steps = 2

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    def generate_suffix(
        self,
        x_k: torch.Tensor,
        start_step: int,
        *,
        batch_size: int | None = None,
        terminal_x: float = 2.0,
    ) -> TPSPath:
        del batch_size, start_step
        if x_k.ndim == 2:
            x_k = x_k.unsqueeze(0)
        frame = x_k.clone()
        frame[..., 0, 0] = terminal_x
        traj = torch.cat([x_k.unsqueeze(0), frame.unsqueeze(0)], dim=0)
        sigmas = torch.tensor([2.5, 0.2])
        return TPSPath(trajectory=traj, sigmas=sigmas)


def _always_reactive(_sigmas: list[float]) -> bool:
    return True


def test_tps_step_energy_rejects_high_energy_terminal() -> None:
    kernel = _EnergyLoopKernel()
    traj = torch.zeros(2, 1, 2, 3)
    traj[0, 0, 0, 0] = 1.0
    traj[1, 0, 0, 0] = 1.0
    init = TPSPath(trajectory=traj, sigmas=torch.tensor([3.0, 0.2]))

    def energy_fn(x: torch.Tensor) -> torch.Tensor:
        return (x[..., 0, 0] ** 2).reshape(-1)

    path, accepted, log_ratio, _ = tps_step(
        kernel,
        init,
        None,
        None,
        shoot_index=1,
        reactivity_fn=_always_reactive,
        energy_fn=energy_fn,
        kbt=1.0,
        rng=random.Random(0),
    )
    assert accepted is False
    assert log_ratio < 0.0
    assert float(path.terminal[0, 0, 0].item()) == 1.0


def test_tps_step_energy_accepts_low_energy_terminal() -> None:
    kernel = _EnergyLoopKernel()
    traj = torch.zeros(2, 1, 2, 3)
    traj[0, 0, 0, 0] = 5.0
    traj[1, 0, 0, 0] = 5.0
    init = TPSPath(trajectory=traj, sigmas=torch.tensor([3.0, 0.2]))
    kernel.generate_suffix = lambda x_k, start_step, batch_size=None: _EnergyLoopKernel.generate_suffix(  # type: ignore[method-assign]
        kernel, x_k, start_step, batch_size=batch_size, terminal_x=1.0
    )

    def energy_fn(x: torch.Tensor) -> torch.Tensor:
        return (x[..., 0, 0] ** 2).reshape(-1)

    path, accepted, log_ratio, _ = tps_step(
        kernel,
        init,
        None,
        None,
        shoot_index=1,
        reactivity_fn=_always_reactive,
        energy_fn=energy_fn,
        kbt=1.0,
        rng=random.Random(0),
    )
    assert accepted is True
    assert log_ratio >= 0.0
    assert float(path.terminal[0, 0, 0].item()) == 1.0
