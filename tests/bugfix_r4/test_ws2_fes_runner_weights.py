"""Round 4 WS2: fes_runner reweight metadata when OPES bias lacks CV fn."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from tps_cofolding.evaluation.tps.fes_runner import _run_tps_collect
from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias


@dataclass
class _FakeKernel:
    n_steps: int = 3

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    def generate_path(self, *, batch_size: int = 1) -> TPSPath:
        length = self.n_steps
        traj = torch.zeros(length + 1, batch_size, 4, 3)
        traj[-1, 0, 0, 0] = 1.0
        return TPSPath(trajectory=traj, sigmas=torch.linspace(10.0, 0.1, length + 1))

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
        length = self.n_steps
        suffix_len = length - start_step
        frames = [x_k.unsqueeze(0)]
        for j in range(suffix_len):
            frame = x_k.clone()
            frame[0, 0] = float(j + 1)
            frames.append(frame.unsqueeze(0))
        traj = torch.cat(frames, dim=0)
        return TPSPath(trajectory=traj, sigmas=torch.linspace(5.0, 0.1, suffix_len + 1))


def test_run_tps_collect_without_cv_fn_uses_uniform_reweight_label() -> None:
    opes = TorchOPESBias(ndim=1, kbt=1.0, biasfactor=10.0, device="cpu")
    _coords, weights, _sample_cvs, _times, reweight, *_rest = _run_tps_collect(
        _FakeKernel(),
        n_mc_steps=4,
        opes_bias=opes,
        cv_fn=None,
        init_path=None,
        reshuffle_prob=0.0,
        reactivity_fn=lambda _sigmas: True,
        checkpoint_root=None,
        log_path=None,
        checkpoint_interval=0,
        colvar_recorder=None,
    )
    assert reweight.reweight_method == "uniform"
    np.testing.assert_allclose(weights, np.ones(len(weights)))
