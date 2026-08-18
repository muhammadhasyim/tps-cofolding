"""Workstream C bugfix tests for tps/loop.py."""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch

from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.loop import run_tps, tps_step


@dataclass
class LoopFakeKernel:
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


class ZeroStepKernel:
    n_steps: int = 0

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    def generate_path(self, *, batch_size: int = 1) -> TPSPath:
        traj = torch.ones(1, batch_size, 2, 3)
        sigmas = torch.tensor([0.1])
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
        del batch_size, start_step, score_scale, noise_scale
        return TPSPath(trajectory=x_k.unsqueeze(0), sigmas=torch.tensor([0.1]))


def _always_reactive(_sigmas: list[float]) -> bool:
    return True


def test_tps_step_handles_zero_length_path() -> None:
    """L==0 shooting must not IndexError on trajectory[k]."""
    kernel = ZeroStepKernel()
    init = kernel.generate_path(batch_size=1)
    assert init.n_steps == 0
    new_path, accepted, _, _ = tps_step(
        kernel,
        init,
        None,
        None,
        reactivity_fn=_always_reactive,
    )
    assert new_path.trajectory.shape == init.trajectory.shape
    assert accepted is True


def test_run_tps_terminal_callback_before_step_callback() -> None:
    """Live FES needs accepted CVs collected before step_callback plots."""
    kernel = LoopFakeKernel()
    init = kernel.generate_path(batch_size=1)
    order: list[str] = []

    def terminal_cb(_step: int, _terminal: torch.Tensor, accepted: bool) -> None:
        if accepted:
            order.append("terminal")

    def step_cb(_step: int, entry: dict) -> None:
        if entry.get("accepted"):
            order.append("step")

    run_tps(
        kernel,
        init_path=init,
        n_rounds=12,
        reactivity_fn=_always_reactive,
        reshuffle_prob=0.0,
        terminal_callback=terminal_cb,
        step_callback=step_cb,
        seed=0,
    )
    assert order.count("terminal") >= 1
    assert order.count("step") >= 1
    for i in range(min(order.index("step"), len(order) - 1)):
        if order[i] == "terminal" and i + 1 < len(order):
            assert order[i + 1] in ("terminal", "step")
    # Every step pair: terminal immediately precedes step when both fire.
    pairs = list(zip(order[::2], order[1::2]))
    assert all(t == "terminal" and s == "step" for t, s in pairs)


def test_run_tps_seed_is_reproducible() -> None:
    """Optional seed/rng should make MC trajectories reproducible."""
    kernel = LoopFakeKernel()

    def run_once(seed: int) -> list[bool]:
        init = kernel.generate_path(batch_size=1)
        _, _, stats = run_tps(
            kernel,
            init_path=init,
            n_rounds=10,
            reactivity_fn=_always_reactive,
            reshuffle_prob=0.0,
            seed=seed,
        )
        return [bool(s["accepted"]) for s in stats]

    rng = random.Random(123)
    init = kernel.generate_path(batch_size=1)
    _, _, stats_a = run_tps(
        kernel,
        init_path=init,
        n_rounds=10,
        reactivity_fn=_always_reactive,
        reshuffle_prob=0.0,
        rng=rng,
    )
    rng2 = random.Random(123)
    _, _, stats_b = run_tps(
        kernel,
        init_path=init,
        n_rounds=10,
        reactivity_fn=_always_reactive,
        reshuffle_prob=0.0,
        rng=rng2,
    )
    assert [s["accepted"] for s in stats_a] == [s["accepted"] for s in stats_b]
    assert run_once(7) == run_once(7)
