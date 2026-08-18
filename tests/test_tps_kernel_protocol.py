"""Tests for architecture-agnostic TPS path/kernel protocol."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from tps_cofolding.evaluation.tps.kernel import TPSForwardKernel, TPSPath


@dataclass
class FakeKernel:
    """Minimal kernel for protocol conformance tests."""

    n_steps: int = 4
    sigma_start: float = 10.0
    sigma_end: float = 0.1

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    def generate_path(self, *, batch_size: int = 1) -> TPSPath:
        L = self.n_steps
        traj = torch.randn(L + 1, batch_size, 3, 3)
        sigmas = torch.linspace(self.sigma_start, self.sigma_end, L + 1)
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
        suffix_frames = [x_k.unsqueeze(0)]
        for _ in range(n_suffix):
            suffix_frames.append(torch.randn_like(x_k).unsqueeze(0))
        traj = torch.cat(suffix_frames, dim=0)
        sigmas = torch.linspace(
            float(self.sigma_start * (L - start_step) / L),
            self.sigma_end,
            n_suffix + 1,
        )
        return TPSPath(trajectory=traj, sigmas=sigmas)


def test_tps_path_terminal_returns_last_frame() -> None:
    traj = torch.randn(5, 1, 4, 3)
    sigmas = torch.linspace(8.0, 0.2, 5)
    path = TPSPath(trajectory=traj, sigmas=sigmas)

    assert path.n_steps == 4
    assert path.terminal.shape == (1, 4, 3)
    assert torch.allclose(path.terminal, traj[-1])
    assert path.sigmas.shape == (5,)


def test_tps_path_validates_sigma_length() -> None:
    traj = torch.randn(3, 1, 2, 3)
    try:
        TPSPath(trajectory=traj, sigmas=torch.tensor([1.0, 0.5]))
        raise AssertionError("expected ValueError for sigma length mismatch")
    except ValueError as exc:
        assert "sigmas" in str(exc).lower()


def test_fake_kernel_satisfies_protocol() -> None:
    kernel: TPSForwardKernel = FakeKernel(n_steps=6)
    path = kernel.generate_path(batch_size=2)
    assert path.trajectory.shape == (7, 2, 3, 3)
    assert path.sigmas.shape == (7,)

    x_k = path.trajectory[2]
    suffix = kernel.generate_suffix(x_k, start_step=2)
    assert suffix.trajectory[0].shape == x_k.shape
    assert suffix.n_steps == 4

