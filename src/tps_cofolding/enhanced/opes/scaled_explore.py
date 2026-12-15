"""One explore bias shared by replicas, scaled per replica."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import torch
from typing import TYPE_CHECKING

from tps_cofolding.enhanced.base import CVValue, EnhancedSamplingBias

if TYPE_CHECKING:
    pass

__all__ = [
    "ScaledExploreBias",
]


@dataclass
class ScaledExploreBias:
    """Wrap a shared explore bias with per-replica scale (CV-space tempering).

    When ``inner`` is a :class:`~tps_cofolding.enhanced.restraints.CompositeBias`,
    only the OPES/main factor is raised to ``bias_scale``; static walls stay at
    base ``kBT`` (restraining funnel / z walls must not be tempered).
    """

    inner: EnhancedSamplingBias
    bias_scale: float = 1.0

    def evaluate(self, cv: CVValue) -> float:
        from tps_cofolding.enhanced.restraints import CompositeBias, _slice_cv_for_main

        scale = float(self.bias_scale)
        if isinstance(self.inner, CompositeBias):
            main_cv = _slice_cv_for_main(cv, self.inner.main_ndim)
            if hasattr(self.inner.main, "evaluate"):
                v_main = self.inner.main.evaluate(main_cv)  # type: ignore[attr-defined]
                v_main_f = float(v_main.reshape(()).item()) if isinstance(v_main, torch.Tensor) else float(v_main)
            else:
                v_tot = self.inner.evaluate(cv)
                v_tot_f = float(v_tot.reshape(()).item()) if isinstance(v_tot, torch.Tensor) else float(v_tot)
                w_f = self.inner.wall_energy_sum(cv)
                return scale * (v_tot_f - w_f) + w_f
            return scale * v_main_f + self.inner.wall_energy_sum(cv)
        val = self.inner.evaluate(cv)  # type: ignore[attr-defined]
        if isinstance(val, torch.Tensor):
            return float((scale * val).reshape(()).item())
        return scale * float(val)

    def compute_acceptance_factor(
        self,
        cv_old: CVValue,
        cv_new: CVValue,
    ) -> torch.Tensor:
        from tps_cofolding.enhanced.restraints import CompositeBias

        scale = float(self.bias_scale)
        if isinstance(self.inner, CompositeBias):
            main_old = cv_old
            main_new = cv_new
            if isinstance(cv_old, torch.Tensor):
                main_old = cv_old.reshape(-1)[: int(self.inner.main_ndim)]
            if isinstance(cv_new, torch.Tensor):
                main_new = cv_new.reshape(-1)[: int(self.inner.main_ndim)]
            factor = self.inner.main.compute_acceptance_factor(main_old, main_new)
            if not isinstance(factor, torch.Tensor):
                factor = torch.tensor(float(factor), dtype=torch.float64)
            factor = factor ** scale
            for wall in self.inner.walls:
                factor = factor * wall.compute_acceptance_factor(cv_old, cv_new)
            return factor

        factor = self.inner.compute_acceptance_factor(cv_old, cv_new)
        if not isinstance(factor, torch.Tensor):
            factor = torch.tensor(float(factor), dtype=torch.float64)
        return factor ** scale

    def compute_acceptance_factor_batch(
        self,
        cv_old: torch.Tensor,
        cv_new: torch.Tensor,
    ) -> torch.Tensor:
        from tps_cofolding.enhanced.restraints import CompositeBias

        scale = float(self.bias_scale)
        if isinstance(self.inner, CompositeBias):
            # Batch path is explore-only; walls applied per-row if needed.
            main_old = cv_old[..., : int(self.inner.main_ndim)]
            main_new = cv_new[..., : int(self.inner.main_ndim)]
            batch_fn = getattr(self.inner.main, "compute_acceptance_factor_batch", None)
            if batch_fn is None:
                raise RuntimeError(
                    "ScaledExploreBias batch acceptance requires torch OPES main bias",
                )
            factor = batch_fn(main_old, main_new) ** scale
            if self.inner.walls:
                # One vectorized call per wall over all R rows, instead of an
                # R-row Python loop calling the scalar per-row
                # `compute_acceptance_factor` once per (row, wall) pair.
                wall_factor = torch.ones_like(factor)
                for wall in self.inner.walls:
                    wall_factor = wall_factor * wall.compute_acceptance_factor_batch(
                        cv_old, cv_new,
                    )
                factor = factor * wall_factor
            return factor

        batch_fn = getattr(self.inner, "compute_acceptance_factor_batch", None)
        if batch_fn is None:
            raise RuntimeError(
                "ScaledExploreBias batch acceptance requires torch OPES inner bias",
            )
        factor = batch_fn(cv_old, cv_new)
        return factor ** scale

    def evaluate_batch(self, cv: torch.Tensor) -> torch.Tensor:
        """``bias_scale * V(cv)`` on ``(P, D)`` CVs, shape ``(P,)``.

        Uses the inner ``evaluate_batch`` when present (torch OPES). Mocks and
        other scalar inners fall back to stacked ``evaluate``.
        """
        from tps_cofolding.enhanced.restraints import CompositeBias

        scale = float(self.bias_scale)
        if isinstance(self.inner, CompositeBias):
            main_cv = cv[..., : int(self.inner.main_ndim)]
            ev = getattr(self.inner.main, "evaluate_batch", None)
            if callable(ev):
                val = ev(main_cv) * scale
            else:
                val = torch.stack(
                    [
                        _as_bias_value_tensor(self.inner.main.evaluate(main_cv[i]), device=cv.device)
                        * scale
                        for i in range(int(cv.shape[0]))
                    ],
                )
            if self.inner.walls:
                # One vectorized call per wall over all R rows, instead of an
                # R-row Python loop.
                wall_sum = torch.zeros_like(val)
                for wall in self.inner.walls:
                    wall_sum = wall_sum + wall.evaluate_batch(cv).to(
                        dtype=val.dtype, device=val.device,
                    )
                val = val + wall_sum
            return val
        ev = getattr(self.inner, "evaluate_batch", None)
        if callable(ev):
            return ev(cv) * scale
        return torch.stack(
            [
                _as_bias_value_tensor(self.inner.evaluate(cv[i]), device=cv.device) * scale
                for i in range(int(cv.shape[0]))
            ],
        )

    def update(self, cv_committed: CVValue, mc_step: int) -> None:
        self.inner.update(cv_committed, mc_step)

    @property
    def n_kernels(self) -> int:
        return int(getattr(self.inner, "n_kernels", 0))

    @property
    def kbt(self) -> float:
        return float(getattr(self.inner, "kbt", 1.0))


def _unwrap_opes_bias(bias: Any) -> Any:
    """Return the underlying :class:`TorchOPESBias` if wrapped."""
    from tps_cofolding.enhanced.composite.bias import CompositeOpesBias
    from tps_cofolding.enhanced.restraints import CompositeBias

    cur = bias
    if isinstance(cur, ScaledExploreBias):
        cur = cur.inner
    if isinstance(cur, CompositeBias):
        cur = cur.main
    if isinstance(cur, CompositeOpesBias):
        cur = cur.kernel
    return cur


def _as_bias_value_tensor(value: object, *, device: torch.device) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.reshape(()).to(dtype=torch.float64)
    return torch.as_tensor(value, dtype=torch.float64, device=device)


def _explore_scale(bias: EnhancedSamplingBias | None) -> float:
    if isinstance(bias, ScaledExploreBias):
        return float(bias.bias_scale)
    return 1.0


def _unwrap_explore(bias: EnhancedSamplingBias | None) -> EnhancedSamplingBias | None:
    if isinstance(bias, ScaledExploreBias):
        return bias.inner
    return bias


def _notify_explore_walker_discontinuity(
    bias: EnhancedSamplingBias | None,
    walker_idx: int,
) -> None:
    """Recenter adaptive σ after an accepted path swap (do not add the jump to M2)."""
    inner = _unwrap_explore(bias)
    if inner is None:
        return
    fn = getattr(inner, "notify_walker_discontinuity", None)
    if callable(fn):
        fn(int(walker_idx))
        return
    for attr in ("kernel", "main", "inner"):
        nested = getattr(inner, attr, None)
        nested_fn = getattr(nested, "notify_walker_discontinuity", None)
        if callable(nested_fn):
            nested_fn(int(walker_idx))
            return
