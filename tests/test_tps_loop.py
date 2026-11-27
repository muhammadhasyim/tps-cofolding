"""Tests for architecture-agnostic TPS loop."""

from __future__ import annotations

import random
from dataclasses import dataclass

import pytest
import torch

from tps_cofolding.tps.path import TPSPath
from tps_cofolding.tps.splicing import _sigmas_list, batched_suffix_for_replica, concat_paths_along_batch
from tps_cofolding.tps.single_walker import run_tps, tps_step
from tps_cofolding.enhanced.opes.bias import TorchOPESBias


@dataclass
class LoopFakeKernel:
    n_steps: int = 4
    terminal_shift: float = 0.0

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    @property
    def initial_sigma(self) -> float:
        return 10.0

    def generate_path(self, *, batch_size: int = 1, score_scale: float = 1.0, noise_scale: float = 1.0) -> TPSPath:
        del score_scale, noise_scale
        L = self.n_steps
        base = torch.linspace(10.0, 0.1, L + 1).view(L + 1, 1, 1, 1)
        traj = base.expand(L + 1, batch_size, 2, 3).clone()
        traj[-1, :, 0, 0] = 1.0 + self.terminal_shift
        sigmas = torch.linspace(10.0, 0.1, L + 1)
        step_eps = torch.randn(L, batch_size, 2, 3)
        step_noise_var = torch.linspace(0.2, 0.01, L)
        return TPSPath(
            trajectory=traj,
            sigmas=sigmas,
            step_eps=step_eps,
            step_noise_var=step_noise_var,
        )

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
        del score_scale, noise_scale, guide_fn
        del batch_size
        L = self.n_steps
        n_suffix = L - start_step
        frames = [x_k.unsqueeze(0)]
        eps_rows: list[torch.Tensor] = []
        for j in range(n_suffix):
            frame = x_k.clone()
            if step_eps_override is not None:
                eps = step_eps_override[j]
                eps_rows.append(eps)
                frame = frame + eps.sum(dim=(-2, -1), keepdim=True) * 0.01
            frame[..., 0, 0] = float(start_step + j + 1)
            frames.append(frame.unsqueeze(0))
        traj = torch.cat(frames, dim=0)
        sigmas = torch.linspace(5.0, 0.1, n_suffix + 1)
        step_eps = torch.stack(eps_rows, dim=0) if eps_rows else None
        step_noise_var = torch.linspace(0.15, 0.01, n_suffix) if eps_rows else None
        return TPSPath(
            trajectory=traj,
            sigmas=sigmas,
            step_eps=step_eps,
            step_noise_var=step_noise_var,
        )


class _TrackingOPES(TorchOPESBias):
    def __init__(self) -> None:
        super().__init__(ndim=1, kbt=1.0, biasfactor=10.0, device="cpu")
        self.update_calls: list[float] = []

    def update(self, cv_accepted, mc_step: int, *, defer: bool = False) -> None:
        del defer
        val = float(cv_accepted.reshape(()).item()) if isinstance(cv_accepted, torch.Tensor) else float(cv_accepted)
        self.update_calls.append(val)
        super().update(cv_accepted, mc_step)




def _terminal_x_cv(x: torch.Tensor) -> torch.Tensor:
    return x[0, 0, 0].reshape(())


def test_tps_step_accepts_suffix_without_opes() -> None:
    kernel = LoopFakeKernel()
    init = kernel.generate_path(batch_size=1)
    new_path, accepted, log_ratio, cv_committed = tps_step(
        kernel,
        init,
        None,
        None,
        shoot_index=2,
    )
    assert accepted is True
    assert log_ratio == 0.0
    assert new_path.trajectory.shape == init.trajectory.shape
    assert cv_committed is None


def test_run_tps_opes_update_every_proposal_move_kmc_time() -> None:
    """PLUMED-style kMC time: the bias advances on every proposal move,
    accepted or rejected, keyed on the *committed* (possibly held) CV."""
    torch.manual_seed(0)
    kernel = LoopFakeKernel()
    init = kernel.generate_path(batch_size=1)
    opes = _TrackingOPES()

    def cv_fn(x: torch.Tensor) -> torch.Tensor:
        return _terminal_x_cv(x)

    _, _, stats = run_tps(
        kernel,
        init_path=init,
        n_rounds=5,
        opes_bias=opes,
        cv_fn=cv_fn,
        reshuffle_prob=0.0,
    )
    n_accepted = sum(1 for s in stats if s["accepted"])
    # update() ticks once per round regardless of acceptance (kMC time).
    assert len(opes.update_calls) == len(stats) == 5
    assert n_accepted >= 1
    # On rejected rounds, the deposited CV is the held (previous committed)
    # value, not a freshly-recomputed one -- i.e. it repeats the prior tick's
    # committed value.
    for i, s in enumerate(stats):
        if not s["accepted"] and i > 0:
            assert opes.update_calls[i] == opes.update_calls[i - 1]


def test_run_tps_shoot_min_frac_restricts_shoot_index_to_late_path() -> None:
    """``shoot_min_frac`` should bias sampled shoot points toward the path
    end, shrinking the regenerated suffix (the classic TPS acceptance lever)."""
    kernel = LoopFakeKernel(n_steps=20)
    init = kernel.generate_path(batch_size=1)

    captured_k: list[int] = []
    real_generate_suffix = kernel.generate_suffix

    def _tracking_generate_suffix(x_k, start_step, **kwargs):
        captured_k.append(int(start_step))
        return real_generate_suffix(x_k, start_step, **kwargs)

    kernel.generate_suffix = _tracking_generate_suffix  # type: ignore[method-assign]

    rng = __import__("random").Random(7)
    _, _, stats = run_tps(
        kernel,
        init_path=init,
        n_rounds=50,
        reshuffle_prob=0.0,
        shoot_min_frac=0.75,
        rng=rng,
    )
    assert len(stats) == 50
    L = kernel.n_steps
    lo = max(1, -(-int(0.75 * (L - 1)) // 1))  # ceil
    assert all(k >= lo for k in captured_k)
    assert all(1 <= k <= L - 1 for k in captured_k)


def test_run_tps_reshuffle_move_runs_with_seed() -> None:
    torch.manual_seed(42)
    kernel = LoopFakeKernel()
    init = kernel.generate_path(batch_size=1)
    _, _, stats = run_tps(
        kernel,
        init_path=init,
        n_rounds=8,
        reshuffle_prob=1.0,
    )
    assert all(s["move"] == "reshuffle" for s in stats)
    assert len(stats) == 8


def test_batched_suffix_for_replica_slices_lb_stats() -> None:
    traj = torch.stack(
        [torch.full((2, 1, 3), float(i)) for i in range(3)],
        dim=0,
    )
    suffix = TPSPath(
        trajectory=traj,
        sigmas=torch.linspace(1.0, 0.1, 3),
        step_score_linear=torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64),
        step_score_quadratic=torch.tensor([[10.0, 20.0], [30.0, 40.0]], dtype=torch.float64),
        step_eps_quadratic=torch.tensor([[0.1, 0.2], [0.3, 0.4]], dtype=torch.float64),
        step_noise_dof=torch.tensor([[3.0, 3.0], [3.0, 3.0]], dtype=torch.float64),
    )
    left = batched_suffix_for_replica(suffix, 0)
    right = batched_suffix_for_replica(suffix, 1)
    assert left.trajectory.shape[1] == 1
    assert torch.equal(left.step_score_linear, torch.tensor([1.0, 3.0], dtype=torch.float64))
    assert torch.equal(right.step_score_linear, torch.tensor([2.0, 4.0], dtype=torch.float64))
    assert torch.equal(left.step_score_quadratic, torch.tensor([10.0, 30.0], dtype=torch.float64))
    assert torch.equal(right.step_eps_quadratic, torch.tensor([0.2, 0.4], dtype=torch.float64))


def test_concat_paths_along_batch_restores_lb_stats() -> None:
    chunks = []
    for gamma in (1.0, 0.85):
        chunks.append(
            TPSPath(
                trajectory=torch.full((3, 1, 1, 3), gamma),
                sigmas=torch.linspace(1.0, 0.1, 3),
                step_score_linear=torch.full((2,), gamma, dtype=torch.float64),
                step_score_quadratic=torch.ones(2, dtype=torch.float64),
            ),
        )
    merged = concat_paths_along_batch(chunks)
    assert merged.step_score_linear is not None
    assert merged.step_score_linear.shape == (2, 2)
    sliced = batched_suffix_for_replica(merged, 1)
    assert torch.allclose(sliced.step_score_linear, torch.full((2,), 0.85, dtype=torch.float64))


@dataclass
class SyncCounter:
    """Count ``Tensor.item()`` and ``Tensor.cpu()`` calls during a block."""

    item_calls: int = 0
    cpu_calls: int = 0

    def patch(self, monkeypatch) -> None:
        orig_item = torch.Tensor.item
        orig_cpu = torch.Tensor.cpu
        counter = self

        def counted_item(tensor, *args, **kwargs):
            counter.item_calls += 1
            return orig_item(tensor, *args, **kwargs)

        def counted_cpu(tensor, *args, **kwargs):
            counter.cpu_calls += 1
            return orig_cpu(tensor, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, "item", counted_item)
        monkeypatch.setattr(torch.Tensor, "cpu", counted_cpu)


def test_tps_step_sync_budget_cpu(monkeypatch) -> None:
    """``tps_step`` keeps host syncs bounded (one Metropolis ``.item()`` with bias)."""
    counter = SyncCounter()
    counter.patch(monkeypatch)

    kernel = LoopFakeKernel()
    init = kernel.generate_path(batch_size=1)
    opes = TorchOPESBias(ndim=1, kbt=1.0, biasfactor=10.0, device="cpu")
    rng = random.Random(0)

    tps_step(
        kernel,
        init,
        opes,
        _terminal_x_cv,
        shoot_index=2,
        mc_step=1,
        rng=rng,
        current_sigmas=_sigmas_list(init),
        cv_committed=_terminal_x_cv(init.terminal),
    )

    assert counter.item_calls <= 2
    assert counter.cpu_calls <= 2


@pytest.mark.cuda
def test_tps_step_sync_budget_cuda(monkeypatch, requires_cuda) -> None:
    """GPU CVs + GPU bias: loop keeps acceptance-factor syncs bounded."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    counter = SyncCounter()
    counter.patch(monkeypatch)

    device = requires_cuda
    kernel = LoopFakeKernel()
    init = kernel.generate_path(batch_size=1)
    opes = TorchOPESBias(ndim=1, kbt=1.0, biasfactor=10.0, device=device)

    def cv_fn(x: torch.Tensor) -> torch.Tensor:
        return x[0, 0, 0].reshape(()).to(device)

    rng = random.Random(1)
    tps_step(
        kernel,
        init,
        opes,
        cv_fn,
        shoot_index=2,
        mc_step=1,
        rng=rng,
        current_sigmas=_sigmas_list(init),
        cv_committed=cv_fn(init.terminal),
    )

    assert counter.item_calls <= 4
    assert counter.cpu_calls <= 3
