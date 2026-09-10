"""Loop wiring for :class:`CompositeOneOPESBias`."""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import torch

from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.loop import tps_step
from tps_cofolding.physics.bias.composite_kernel_expanded import CompositeOneOPESBias
from tps_cofolding.physics.bias.opes_expanded_gpu import TorchOPESExpanded
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.tilt import PathStatSums

from tests.test_tps_loop import _always_reactive


def _score_tempered_path(linear: float, quadratic: float, *, n_steps: int = 2) -> TPSPath:
    return TPSPath(
        trajectory=torch.zeros(n_steps + 1, 1, 1, 3, dtype=torch.float64),
        sigmas=torch.linspace(1.0, 0.1, n_steps + 1, dtype=torch.float64),
        step_score_linear=torch.full((n_steps,), linear / n_steps, dtype=torch.float64),
        step_score_quadratic=torch.full((n_steps,), quadratic / n_steps, dtype=torch.float64),
        step_eps=torch.zeros(n_steps, 1, 1, 3, dtype=torch.float64),
        step_noise_var=torch.full((n_steps,), 0.2, dtype=torch.float64),
    )


class _SuffixKernel:
    def __init__(self, *, suffix_linear: float, suffix_quadratic: float) -> None:
        self._suffix_linear = suffix_linear
        self._suffix_quadratic = suffix_quadratic
        self.last_guide_fn = None

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    def generate_suffix(self, x_k, start_step, **kwargs):
        del start_step
        self.last_guide_fn = kwargs.get("guide_fn")
        n_atoms = int(x_k.shape[-2])
        batch = int(x_k.shape[0]) if x_k.ndim == 3 else 1
        traj = torch.cat([x_k.unsqueeze(0), x_k.unsqueeze(0).clone()], dim=0)
        return TPSPath(
            trajectory=traj,
            sigmas=torch.tensor([0.5, 0.1], dtype=torch.float64),
            step_score_linear=torch.tensor([self._suffix_linear], dtype=torch.float64),
            step_score_quadratic=torch.tensor([self._suffix_quadratic], dtype=torch.float64),
            step_eps=torch.zeros(1, batch, n_atoms, 3, dtype=torch.float64),
            step_noise_var=torch.tensor([0.24], dtype=torch.float64),
        )


@dataclass
class _TrackingComposite(CompositeOneOPESBias):
    kernel_calls: list[tuple[torch.Tensor, torch.Tensor]] = field(
        default_factory=list, init=False, repr=False,
    )
    expanded_calls: list[tuple[PathStatSums, PathStatSums]] = field(
        default_factory=list, init=False, repr=False,
    )
    update_calls: list[tuple[torch.Tensor, PathStatSums]] = field(
        default_factory=list, init=False, repr=False,
    )

    def compute_acceptance_factor(
        self,
        cv_old,
        cv_new,
        *,
        sums_old: PathStatSums,
        sums_new: PathStatSums,
        **kwargs,
    ):
        del kwargs
        self.kernel_calls.append((cv_old, cv_new))
        self.expanded_calls.append((sums_old, sums_new))
        return super().compute_acceptance_factor(
            cv_old, cv_new, sums_old=sums_old, sums_new=sums_new,
        )

    def update(self, cv_committed, mc_step, *, sums_committed: PathStatSums, **kwargs):
        self.update_calls.append((cv_committed, sums_committed))
        super().update(cv_committed, mc_step, sums_committed=sums_committed, **kwargs)


def _tracking_composite() -> _TrackingComposite:
    kernel = TorchOPESBias(
        ndim=2,
        kbt=2.5,
        barrier=50.0,
        biasfactor=50.0,
        pace=1,
        explore=True,
        fixed_sigma=[0.05, 0.02],
        device="cpu",
    )
    mt = TorchOPESExpanded(
        kbt=2.5,
        temp_max=400.0,
        pace=1,
        observation_steps=1,
        device="cpu",
    )
    return _TrackingComposite(
        kernel=kernel,
        multithermal=mt,
        cv_names=("a", "b"),
        score_scale=0.7,
        noise_scale=1.0,
    )


def _cv_fn(_path):
    return torch.tensor([0.5, 0.1], dtype=torch.float64)


def test_tps_step_uses_cv_and_path_sums_for_composite() -> None:
    current = _score_tempered_path(linear=2.0, quadratic=4.0)
    kernel = _SuffixKernel(suffix_linear=5.0, suffix_quadratic=6.0)
    bias = _tracking_composite()

    new_path, _accepted, _log_ratio, cv_committed = tps_step(
        kernel,
        current,
        bias,
        _cv_fn,
        shoot_index=1,
        reactivity_fn=_always_reactive,
        mc_step=2,
        rng=random.Random(0),
    )

    assert cv_committed is not None
    assert len(bias.kernel_calls) == 1
    assert len(bias.expanded_calls) == 1
    assert len(bias.update_calls) == 1
    assert bias.update_calls[0][1] == new_path.stat_sums()


def test_tps_step_steers_composite_via_kernel_grad() -> None:
    current = _score_tempered_path(linear=2.0, quadratic=4.0)
    kernel = _SuffixKernel(suffix_linear=5.0, suffix_quadratic=6.0)
    bias = _tracking_composite()
    step_diag: dict = {}

    new_path, _accepted, _log_ratio, cv_committed = tps_step(
        kernel,
        current,
        bias,
        _cv_fn,
        shoot_index=1,
        reactivity_fn=_always_reactive,
        mc_step=1,
        rng=random.Random(0),
        opes_steer_lambda=0.5,
        step_diag=step_diag,
    )

    assert cv_committed is not None
    assert kernel.last_guide_fn is not None
    assert "opes_steer_log_rn" in step_diag
    assert len(bias.kernel_calls) == 1
    assert len(bias.update_calls) == 1
    assert bias.update_calls[0][1] == new_path.stat_sums()
