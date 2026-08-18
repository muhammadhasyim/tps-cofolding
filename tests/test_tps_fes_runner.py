"""Tests for TPS+OPES -> weighted model FES runner."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from tps_cofolding.evaluation.tps.fes_runner import (
    opes_unbiased_reweights,
    run_tps_fes,
)
from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias


@dataclass
class FesFakeKernel:
    n_steps: int = 3

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    def generate_path(self, *, batch_size: int = 1) -> TPSPath:
        L = self.n_steps
        traj = torch.zeros(L + 1, batch_size, 4, 3)
        traj[-1, 0, 0, 0] = 1.0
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
            frame[0, 0] = float(j + 1)
            frames.append(frame.unsqueeze(0))
        traj = torch.cat(frames, dim=0)
        sigmas = torch.linspace(5.0, 0.1, n_suffix + 1)
        return TPSPath(trajectory=traj, sigmas=sigmas)


def _always_reactive(_sigmas: list[float]) -> bool:
    return True


def _scalar_cv(x: torch.Tensor) -> torch.Tensor:
    return x[0, 0, 0].reshape(()).to(dtype=torch.float64)


def test_opes_unbiased_reweights_uniform_when_no_bias() -> None:
    coords = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]])
    w = opes_unbiased_reweights(None, _scalar_cv, coords)
    np.testing.assert_allclose(w, np.ones(1))


def test_run_tps_fes_returns_result_with_fake_kernel() -> None:
    torch.manual_seed(0)
    kernel = FesFakeKernel()
    native = np.zeros((4, 3), dtype=np.float64)
    ca_idx = np.arange(4, dtype=np.int64)
    opes = TorchOPESBias(ndim=1, kbt=1.0, biasfactor=10.0, device="cpu")

    result, samples, collection = run_tps_fes(
        kernel,
        native,
        ca_idx,
        "test_target",
        n_mc_steps=6,
        opes_bias=opes,
        cv_fn=_scalar_cv,
        reactivity_fn=_always_reactive,
        reshuffle_prob=0.0,
        min_kernels=1,
    )
    assert collection.opes_fes is not None
    assert collection.opes_fes.n_kernels >= 1
    assert collection.opes_fes.method == "opes_state"
    assert samples.n_frames == collection.terminal_coords_ang.shape[0]
    assert collection.terminal_coords_ang.shape[0] >= 1
    assert collection.opes_weights.shape[0] == collection.terminal_coords_ang.shape[0]
