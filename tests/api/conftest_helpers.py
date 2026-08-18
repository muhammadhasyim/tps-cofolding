"""Shared test helpers for the OpenMM-style API tests."""

from __future__ import annotations

import torch

from tps_cofolding.evaluation.tps.kernel import TPSPath


class FakeKernel:
    n_steps: int = 4
    terminal_shift: float = 0.0

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    def generate_path(self, *, batch_size: int = 1) -> TPSPath:
        L = self.n_steps
        base = torch.linspace(10.0, 0.1, L + 1).view(L + 1, 1, 1, 1)
        traj = base.expand(L + 1, batch_size, 2, 3).clone()
        traj[-1, :, 0, 0] = 1.0 + self.terminal_shift
        sigmas = torch.linspace(10.0, 0.1, L + 1)
        return TPSPath(trajectory=traj, sigmas=sigmas)

    def generate_suffix(
        self,
        x_k: torch.Tensor,
        start_step: int,
        *,
        batch_size: int | None = None,
        score_scale: float = 1.0,
        noise_scale: float = 1.0,
    ) -> TPSPath:
        del batch_size, score_scale, noise_scale
        L = self.n_steps
        n_suffix = L - start_step
        frames = [x_k.unsqueeze(0)]
        for j in range(n_suffix):
            frame = x_k.clone()
            frame[..., 0, 0] = float(start_step + j + 1)
            frames.append(frame.unsqueeze(0))
        traj = torch.cat(frames, dim=0)
        sigmas = torch.linspace(5.0, 0.1, n_suffix + 1)
        return TPSPath(trajectory=traj, sigmas=sigmas)


def always_reactive(_sigmas: list[float]) -> bool:
    return True
