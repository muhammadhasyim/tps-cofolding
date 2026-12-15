"""Architecture-agnostic TPS path and forward-kernel protocol.

The TPS loop depends only on :class:`TPSForwardKernel`, not on a specific
sampler (Boltz-2 native EDM Heun, reverse-SDE Euler, ASBS/BMS κ-Heun, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Protocol, runtime_checkable

import torch

from tps_cofolding.backends.boltz.reverse_sde_sampler import (
    score_tempering_log_weight_from_stats,
)
from tps_cofolding.physics.tilt import (
    PathStatSums,
    joint_tempering_log_weight_from_stats,
)

__all__ = [
    "TPSForwardKernel",
    "TPSPath",
    "assert_standardized_base_draw",
    "cumulative_log_path_weight",
    "stack_step_stat",
]


def assert_standardized_base_draw(step_eps: torch.Tensor) -> None:
    """Assert stored increments are finite base draws (no NaN/Inf).

    The law ``N(0, q_k)`` is a convention the kernels must honour at every
    store and every read. This check cannot recover a leaked ``c`` or guide
    mean from the tensor alone; it only rejects values that cannot be draws.
    """
    if not torch.isfinite(step_eps).all():
        raise ValueError(
            "stored step_eps must be a finite standardized base draw "
            "(law N(0, q_k); rung c and guide mean are applied downstream)",
        )


def stack_step_stat(
    values: list[torch.Tensor],
    reference: torch.Tensor,
) -> torch.Tensor:
    """Stack per-step ``(B,)`` reductions into ``(L, B)``, or ``(L,)`` if ``B == 1``.

    This is the layout every path-statistic field on :class:`TPSPath` uses, and
    the one :func:`~tps_cofolding.evaluation.tps.loop.concat_paths_along_batch`
    produces: a single walker stays 1-D so path reductions can sum it directly,
    while a batch keeps its walker axis so
    :func:`~tps_cofolding.evaluation.tps.loop.slice_suffix_to_walker` can pick
    out one row.

    Parameters
    ----------
    values :
        One entry per step, each ``(B,)`` (batched) or 0-dim (unbatched).
    reference :
        Tensor whose device the result should live on, typically the stacked
        trajectory.
    """
    stacked = torch.stack(values, dim=0).to(
        dtype=torch.float64, device=reference.device,
    )
    if stacked.ndim == 2 and int(stacked.shape[1]) == 1:
        return stacked.reshape(-1)
    return stacked


def cumulative_log_path_weight(step_logw: torch.Tensor | None) -> float:
    """Sum per-step Girsanov log-weights along a path (legacy noise-tempering)."""
    if step_logw is None:
        return 0.0
    return float(step_logw.sum().detach().cpu().item())


@dataclass(frozen=True)
class TPSPath:
    """One denoising trajectory with an EDM-style sigma ladder.

    Optional Level-C tilt bookkeeping (in addition to legacy score-tempering
    ``(L_k, Q_k)``):

    * ``step_eps_quadratic`` / ``step_noise_dof`` — per-step ``E_k =
      ||eta_k||^2 / h_k`` and ``D_k = 3 n_real``. Together with ``(L_k, Q_k)``
      these are sufficient to rescore the path at any joint tempering pair
      ``(gamma, c)``; see :func:`tps_cofolding.physics.tilt.joint_tempering_log_weight_from_stats`.
    * ``step_tilt_logw`` — per-step composite RN increments (shape ``(L,)`` or
      ``(L, B)``).

    Stored ``step_eps`` is always the standardized, rung-independent,
    guide-free base draw, with conditional law ``N(0, q_k)`` given the prefix,
    under every rung's seed measure. Rung scaling ``c_i``, rung drift, and
    guide mean ``u`` are applied downstream by the kernel, never baked into
    the stored increment.

    A base draw is standardized against the rung that drew it. The realised
    innovation ``s_g d_k + c_g step_eps`` is what belongs to the path, so a
    path that changes rung carries ``step_tilt_dir`` (``d_k``, gate included)
    and the drawing rung's ``step_tilt_shift`` / ``step_noise_scale`` per
    step. :func:`~tps_cofolding.evaluation.tps.pcn.rung_base_draws` turns them
    into the holder's base draws. A NaN shift marks a step whose drawing rung
    is unknown.

    Thermometer statistics, both free by-products of a step:

    * ``step_shell_quadratic`` -- ``G_k = |h v0|^2 / q_k``, the tilt-direction
      quadratic without the gate. Its ratio to the base rung is the
      noise-shell temperature at that level.
    * ``step_virial`` -- ``-(x - xbar) . s``. Divided by the moving degrees of
      freedom it is an absolute temperature: 1 on the base rung.

    NaN marks a step that did not record them.
    """

    trajectory: torch.Tensor
    sigmas: torch.Tensor
    step_eps: torch.Tensor | None = None
    step_noise_var: torch.Tensor | None = None
    step_rot: torch.Tensor | None = None
    step_trans: torch.Tensor | None = None
    #: Optional unnormalized 4D Gaussian quaternion base draws ``(L, B, 4)``
    #: with law ``N(0, I_4)`` that generated ``step_rot`` via
    #: ``quaternion_gaussian_to_matrix``. Used by unified pCN SE(3) updates.
    step_quat: torch.Tensor | None = None
    #: Stochastic-Heun paths use ``R = I`` and ``t = 0`` at every step. Rather
    #: than store ``(L, B, 3, 3)`` and ``(L, B, 1, 3)`` of constants,
    #: :meth:`rotations` and :meth:`translations` synthesize them on demand.
    step_aug_identity: bool = False
    step_logw: torch.Tensor | None = None
    step_score_linear: torch.Tensor | None = None
    step_score_quadratic: torch.Tensor | None = None
    step_eps_quadratic: torch.Tensor | None = None
    step_noise_dof: torch.Tensor | None = None
    step_tilt_logw: torch.Tensor | None = None
    step_tilt_dir: torch.Tensor | None = None
    step_tilt_shift: torch.Tensor | None = None
    step_noise_scale: torch.Tensor | None = None
    step_shell_quadratic: torch.Tensor | None = None
    step_virial: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.trajectory.ndim != 4:
            raise ValueError(
                f"trajectory must be (L+1, B, N, 3), got {tuple(self.trajectory.shape)}"
            )
        if self.sigmas.ndim != 1:
            raise ValueError(f"sigmas must be 1-D, got {tuple(self.sigmas.shape)}")
        expected = self.trajectory.shape[0]
        if int(self.sigmas.shape[0]) != expected:
            raise ValueError(
                f"sigmas length {self.sigmas.shape[0]} != trajectory length {expected}"
            )
        n_steps = expected - 1
        if self.step_eps is not None:
            if self.step_eps.ndim != 4 or int(self.step_eps.shape[0]) != n_steps:
                raise ValueError(
                    f"step_eps must be (L, B, N, 3) with L={n_steps}, "
                    f"got {tuple(self.step_eps.shape)}"
                )
            assert_standardized_base_draw(self.step_eps)
        if self.step_noise_var is not None:
            if self.step_noise_var.ndim != 1 or int(self.step_noise_var.shape[0]) != n_steps:
                raise ValueError(
                    f"step_noise_var must be (L,) with L={n_steps}, "
                    f"got {tuple(self.step_noise_var.shape)}"
                )
        if (self.step_eps is None) ^ (self.step_noise_var is None):
            raise ValueError("step_eps and step_noise_var must both be set or both None")
        if self.step_rot is not None:
            if self.step_rot.ndim != 4 or int(self.step_rot.shape[0]) != n_steps:
                raise ValueError(
                    f"step_rot must be (L, B, 3, 3) with L={n_steps}, "
                    f"got {tuple(self.step_rot.shape)}"
                )
        if self.step_trans is not None:
            if self.step_trans.ndim != 4 or int(self.step_trans.shape[0]) != n_steps:
                raise ValueError(
                    f"step_trans must be (L, B, 1, 3) with L={n_steps}, "
                    f"got {tuple(self.step_trans.shape)}"
                )
        if (self.step_rot is None) ^ (self.step_trans is None):
            raise ValueError("step_rot and step_trans must both be set or both None")
        if self.step_quat is not None:
            if (
                self.step_quat.ndim != 3
                or int(self.step_quat.shape[0]) != n_steps
                or int(self.step_quat.shape[2]) != 4
            ):
                raise ValueError(
                    f"step_quat must be (L, B, 4) with L={n_steps}, "
                    f"got {tuple(self.step_quat.shape)}",
                )
            if self.step_rot is None:
                raise ValueError("step_quat requires step_rot and step_trans")
        if self.step_aug_identity and (self.step_rot is not None or self.step_quat is not None):
            raise ValueError(
                "step_aug_identity=True means the augmentation is implicit; "
                "do not also store step_rot / step_trans / step_quat",
            )
        for name, tensor in (
            ("step_logw", self.step_logw),
            ("step_score_linear", self.step_score_linear),
            ("step_score_quadratic", self.step_score_quadratic),
            ("step_eps_quadratic", self.step_eps_quadratic),
            ("step_noise_dof", self.step_noise_dof),
            ("step_shell_quadratic", self.step_shell_quadratic),
            ("step_virial", self.step_virial),
        ):
            if tensor is not None:
                if tensor.ndim not in (1, 2):
                    raise ValueError(
                        f"{name} must be 1-D or 2-D (L, B), got {tuple(tensor.shape)}",
                    )
                if int(tensor.shape[0]) != n_steps:
                    raise ValueError(
                        f"{name} length {tensor.shape[0]} != n_steps {n_steps}",
                    )
        for name, tensor in (
            ("step_eps_quadratic", self.step_eps_quadratic),
            ("step_noise_dof", self.step_noise_dof),
        ):
            if tensor is not None and int(tensor.shape[0]) != n_steps:
                raise ValueError(f"{name} length {tensor.shape[0]} != n_steps {n_steps}")
        if (self.step_score_linear is None) ^ (self.step_score_quadratic is None):
            raise ValueError(
                "step_score_linear and step_score_quadratic must both be set or both None",
            )
        if (self.step_eps_quadratic is None) ^ (self.step_noise_dof is None):
            raise ValueError(
                "step_eps_quadratic and step_noise_dof must both be set or both None",
            )
        if self.step_score_linear is not None:
            n_stats = int(self.step_score_linear.shape[0])
            if n_stats != n_steps:
                raise ValueError(
                    f"step_score_linear length {n_stats} != n_steps {n_steps}",
                )
            if self.step_score_quadratic is not None and int(self.step_score_quadratic.shape[0]) != n_stats:
                raise ValueError("step_score_linear and step_score_quadratic length mismatch")
        tilt_fields = (self.step_tilt_dir, self.step_tilt_shift, self.step_noise_scale)
        if any(t is None for t in tilt_fields) and any(t is not None for t in tilt_fields):
            raise ValueError(
                "step_tilt_dir, step_tilt_shift and step_noise_scale must all be "
                "set or all None",
            )
        if self.step_tilt_dir is not None:
            expected_dir = (n_steps, *tuple(self.trajectory.shape[1:]))
            if tuple(self.step_tilt_dir.shape) != expected_dir:
                raise ValueError(
                    f"step_tilt_dir must be {expected_dir}, "
                    f"got {tuple(self.step_tilt_dir.shape)}",
                )
            for name, tensor in (
                ("step_tilt_shift", self.step_tilt_shift),
                ("step_noise_scale", self.step_noise_scale),
            ):
                assert tensor is not None
                if tensor.ndim not in (1, 2) or int(tensor.shape[0]) != n_steps:
                    raise ValueError(
                        f"{name} must be (L,) or (L, B) with L={n_steps}, "
                        f"got {tuple(tensor.shape)}",
                    )
        if self.step_tilt_logw is not None:
            if self.step_tilt_logw.ndim not in (1, 2):
                raise ValueError(
                    f"step_tilt_logw must be 1-D or 2-D, got {tuple(self.step_tilt_logw.shape)}"
                )
            if int(self.step_tilt_logw.shape[0]) != n_steps:
                raise ValueError(
                    f"step_tilt_logw length {self.step_tilt_logw.shape[0]} != n_steps {n_steps}",
                )

    @property
    def n_steps(self) -> int:
        return int(self.trajectory.shape[0]) - 1

    @property
    def terminal(self) -> torch.Tensor:
        return self.trajectory[-1]

    @property
    def device(self) -> torch.device:
        return self.trajectory.device

    @property
    def has_score_tempering_stats(self) -> bool:
        return (
            self.step_score_linear is not None
            and self.step_score_quadratic is not None
        )

    @property
    def has_joint_tempering_stats(self) -> bool:
        """True when the path can be rescored at ``noise_scale != 1``."""
        return (
            self.step_eps_quadratic is not None
            and self.step_noise_dof is not None
        )

    def _require_single_walker_stats(self, caller: str) -> None:
        """Refuse to collapse ``(L, B>1)`` stats to one path scalar.

        Every reduction below sums over all elements, so an un-sliced batched
        path would silently add up B walkers and return a plausible number.
        Batched suffixes must go through
        :func:`~tps_cofolding.evaluation.tps.loop.slice_suffix_to_walker` first.
        """
        for name in (
            "step_score_linear",
            "step_score_quadratic",
            "step_eps_quadratic",
            "step_noise_dof",
        ):
            tensor = getattr(self, name)
            if tensor is None or tensor.ndim < 2:
                continue
            width = int(tensor.shape[1])
            if width > 1:
                raise ValueError(
                    f"{caller} would sum {name} across {width} walkers; slice the "
                    "batched suffix with slice_suffix_to_walker before reducing",
                )

    def score_tempering_log_weight(self, score_scale: float) -> float:
        """``log W_gamma = log P^1 / P^gamma`` from stored ``(L_k, Q_k)``."""
        self._require_single_walker_stats("score_tempering_log_weight")
        return score_tempering_log_weight_from_stats(
            self.step_score_linear,
            self.step_score_quadratic,
            score_scale,
        )

    def joint_tempering_log_weight(
        self,
        *,
        score_scale: float = 1.0,
        noise_scale: float = 1.0,
    ) -> float:
        """``log W(gamma, c) = log P^1 / P^{gamma,c}`` from the stored stats.

        Reduces to :meth:`score_tempering_log_weight` at ``noise_scale == 1``.
        """
        self._require_single_walker_stats("joint_tempering_log_weight")
        return joint_tempering_log_weight_from_stats(
            self.step_eps_quadratic,
            self.step_score_linear,
            self.step_score_quadratic,
            self.step_noise_dof,
            score_scale=score_scale,
            noise_scale=noise_scale,
        )

    def stat_sums(self) -> PathStatSums | None:
        """Path-summed ``(E, L, Q, D)``, or None when nothing was recorded.

        Four scalars are enough to rescore this path at any ``(gamma, c)``, so
        persisting them alongside a sample keeps cross-rung reweighting
        available long after the path object itself is gone. Channels the run
        did not record sum to zero, which is their correct contribution: a
        fixed-variance run has no ``(E, D)`` and never needs them, and a pure
        temperature ladder has no drift shift and never needs ``(L, Q)``.
        """
        if not (self.has_score_tempering_stats or self.has_joint_tempering_stats):
            return None
        self._require_single_walker_stats("stat_sums")

        def _sum(tensor: torch.Tensor | None) -> float:
            return 0.0 if tensor is None else float(tensor.sum().detach().cpu().item())

        return PathStatSums(
            eps_quadratic=_sum(self.step_eps_quadratic),
            linear=_sum(self.step_score_linear),
            quadratic=_sum(self.step_score_quadratic),
            noise_dof=_sum(self.step_noise_dof),
        )

    def stat_sum_tensors(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Path-summed ``(E, L, Q, D)`` as 0-dim tensors on the path device."""
        if not (self.has_score_tempering_stats or self.has_joint_tempering_stats):
            return None
        self._require_single_walker_stats("stat_sum_tensors")
        device = self.trajectory.device

        def _sum(tensor: torch.Tensor | None) -> torch.Tensor:
            if tensor is None:
                return torch.zeros((), dtype=torch.float64, device=device)
            return tensor.to(dtype=torch.float64).sum()

        return (
            _sum(self.step_eps_quadratic),
            _sum(self.step_score_linear),
            _sum(self.step_score_quadratic),
            _sum(self.step_noise_dof),
        )

    @property
    def log_path_weight(self) -> float:
        """Legacy cumulative weight (noise-tempering; stale after exchange)."""
        return cumulative_log_path_weight(self.step_logw)

    def to(self, device: torch.device | str) -> TPSPath:
        """Move all tensors to ``device``, preserving optional fields."""
        target = torch.device(device)

        def _mv(t: torch.Tensor | None) -> torch.Tensor | None:
            return None if t is None else t.to(device=target)

        return replace(
            self,
            trajectory=self.trajectory.to(device=target),
            sigmas=self.sigmas.to(device=target),
            step_eps=_mv(self.step_eps),
            step_noise_var=_mv(self.step_noise_var),
            step_rot=_mv(self.step_rot),
            step_trans=_mv(self.step_trans),
            step_quat=_mv(self.step_quat),
            step_logw=_mv(self.step_logw),
            step_score_linear=_mv(self.step_score_linear),
            step_score_quadratic=_mv(self.step_score_quadratic),
            step_eps_quadratic=_mv(self.step_eps_quadratic),
            step_noise_dof=_mv(self.step_noise_dof),
            step_tilt_logw=_mv(self.step_tilt_logw),
            step_tilt_dir=_mv(self.step_tilt_dir),
            step_tilt_shift=_mv(self.step_tilt_shift),
            step_noise_scale=_mv(self.step_noise_scale),
            step_shell_quadratic=_mv(self.step_shell_quadratic),
            step_virial=_mv(self.step_virial),
        )

    @property
    def has_exact_path_latents(self) -> bool:
        return (
            self.step_eps is not None
            and self.step_noise_var is not None
            and self.has_step_augmentation
        )

    @property
    def has_step_augmentation(self) -> bool:
        """True when the per-step SE(3) augmentation is known, stored or implicit."""
        return self.step_aug_identity or (
            self.step_rot is not None and self.step_trans is not None
        )

    def rotations(self) -> torch.Tensor | None:
        """Per-step rotations ``(L, B, 3, 3)``, materializing an implicit identity."""
        if self.step_rot is not None:
            return self.step_rot
        if not self.step_aug_identity:
            return None
        traj = self.trajectory
        eye = torch.eye(3, device=traj.device, dtype=traj.dtype)
        return eye.expand(self.n_steps, int(traj.shape[1]), 3, 3)

    def translations(self) -> torch.Tensor | None:
        """Per-step translations ``(L, B, 1, 3)``, materializing an implicit zero."""
        if self.step_trans is not None:
            return self.step_trans
        if not self.step_aug_identity:
            return None
        traj = self.trajectory
        return torch.zeros(
            (self.n_steps, int(traj.shape[1]), 1, 3),
            device=traj.device,
            dtype=traj.dtype,
        )


@runtime_checkable
class TPSForwardKernel(Protocol):
    """Forward path generator for TPS."""

    @property
    def device(self) -> torch.device:
        ...

    def generate_path(
        self,
        *,
        batch_size: int = 1,
        score_scale: float | torch.Tensor = 1.0,
        noise_scale: float | torch.Tensor = 1.0,
        guide_fn: object | None = None,
    ) -> TPSPath:
        ...

    def generate_suffix(
        self,
        x_k: torch.Tensor,
        start_step: int,
        *,
        batch_size: int | None = None,
        score_scale: float | torch.Tensor = 1.0,
        noise_scale: float | torch.Tensor = 1.0,
        guide_fn: object | None = None,
    ) -> TPSPath:
        ...

    @property
    def initial_sigma(self) -> float:
        """Prior width of ``x_0``, from ``schedule[0].sigma_tm``."""
        ...
