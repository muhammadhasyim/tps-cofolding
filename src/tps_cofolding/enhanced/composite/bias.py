"""CompositeOpesBias: local CV OPES kernels plus multithermal path-weight expansion on hot replicas.

Paper: Eq. (19) [eq:main-bias-total], Eq. (15) [eq:main-path-weight];
SI Alg. S6 [alg:replica-exchange].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

from tps_cofolding.enhanced.base import CVValue, EnhancedSamplingBias
from tps_cofolding.enhanced.composite.multithermal import TorchOPESExpanded
from tps_cofolding.enhanced.opes.bias import TorchOPESBias
from tps_cofolding.enhanced.tempering.distribution import drift_shift_scale
from tps_cofolding.enhanced.tempering.path_weight import (
    PathStatSums,
    _joint_log_weight_terms,
    joint_tempering_log_weight_from_sums,
    joint_tempering_log_weight_from_sums_batch,
)

__all__ = ["CompositeOpesBias", "CompositeOneOPESBias"]

#: Upper bound on ``rows x kernels`` per batched KDE block (~400 MB of float64
#: distances), so a mature kernel bank does not turn one call into one tensor.
_KERNEL_BLOCK_ELEMENTS = 50_000_000


def _leading_cv(cv: CVValue, ndim: int) -> torch.Tensor:
    if isinstance(cv, np.ndarray):
        # A numpy CV row (e.g. from an MBAR reduced-potential matrix) is a
        # sequence, not a scalar; without this it fell through to the scalar
        # branch and raised "scalar CV cannot satisfy ndim=2".
        cv = torch.as_tensor(np.asarray(cv, dtype=np.float64))
    if isinstance(cv, torch.Tensor):
        flat = cv.reshape(-1)
        if flat.numel() < ndim:
            raise ValueError(f"CV tensor has {flat.numel()} values, need {ndim}")
        return flat[:ndim]
    if isinstance(cv, (list, tuple)):
        vals = list(cv[:ndim])
        if len(vals) < ndim:
            raise ValueError(f"CV sequence has {len(vals)} values, need {ndim}")
        return torch.as_tensor(vals, dtype=torch.float64)
    if ndim != 1:
        raise ValueError(f"scalar CV cannot satisfy ndim={ndim}")
    return torch.as_tensor([float(cv)], dtype=torch.float64)


def path_weight_surrogate(
    sums: PathStatSums,
    *,
    score_scale: float,
    noise_scale: float,
) -> float:
    """Scalar energy analogue ``u = -log W_r`` at a replica's ``(gamma, c)``."""
    return -float(
        joint_tempering_log_weight_from_sums(
            sums,
            score_scale=float(score_scale),
            noise_scale=float(noise_scale),
        ),
    )


@dataclass
class CompositeOpesBias(EnhancedSamplingBias):
    """Composite bias ``B_i(Omega) = V_i(s_L) + V_{mt,i}(-l_i(Omega))`` for hot replicas.

    Paper: Eq. (19) [eq:main-bias-total].

    Cold replicas (``i < i_star``) leave ``multithermal`` unset so ``B_i = V_i(s_L)``.
    Hot replicas (``i >= i_star``) attach a :class:`TorchOPESExpanded` whose
    expansion coordinate is the path-weight surrogate ``u_i = -l_i(Omega)``.
    """

    kernel: TorchOPESBias
    multithermal: TorchOPESExpanded | None
    cv_names: tuple[str, ...]
    score_scale: float = 1.0
    noise_scale: float = 1.0

    @property
    def kbt(self) -> float:
        return float(self.kernel.kbt)

    @property
    def main_ndim(self) -> int:
        return int(self.kernel.ndim)

    def surrogate_energy(self, sums: PathStatSums) -> float:
        """``u_r = -log W_r`` at this replica's tempering parameters."""
        return path_weight_surrogate(
            sums,
            score_scale=self.score_scale,
            noise_scale=self.noise_scale,
        )

    def _multithermal_ready(self) -> bool:
        return self.multithermal is not None and bool(self.multithermal.initialized)

    def compute_acceptance_factor(
        self,
        cv_old: CVValue,
        cv_new: CVValue,
        *,
        sums_old: PathStatSums,
        sums_new: PathStatSums,
        **kwargs: Any,
    ) -> torch.Tensor:
        del kwargs
        cv_old_k = _leading_cv(cv_old, self.main_ndim)
        cv_new_k = _leading_cv(cv_new, self.main_ndim)
        f_k = self.kernel.compute_acceptance_factor(cv_old_k, cv_new_k)
        if not self._multithermal_ready():
            return f_k
        assert self.multithermal is not None
        u_old = self.surrogate_energy(sums_old)
        u_new = self.surrogate_energy(sums_new)
        return f_k * self.multithermal.compute_acceptance_factor(u_old, u_new)

    def surrogate_energies_from_sums(
        self,
        sums_batch: Sequence[PathStatSums],
    ) -> np.ndarray:
        """Vectorized ``u_r = -log W_r`` over a sequence of :class:`PathStatSums`."""
        n = len(sums_batch)
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        eps = np.fromiter((s.eps_quadratic for s in sums_batch), dtype=np.float64, count=n)
        lin = np.fromiter((s.linear for s in sums_batch), dtype=np.float64, count=n)
        quad = np.fromiter((s.quadratic for s in sums_batch), dtype=np.float64, count=n)
        dof = np.fromiter((s.noise_dof for s in sums_batch), dtype=np.float64, count=n)
        return -joint_tempering_log_weight_from_sums_batch(
            eps,
            lin,
            quad,
            dof,
            score_scale=float(self.score_scale),
            noise_scale=float(self.noise_scale),
        )

    def _surrogate_energies_from_sum_tensors(
        self,
        eps_quadratic: torch.Tensor,
        linear: torch.Tensor,
        quadratic: torch.Tensor,
        noise_dof: torch.Tensor,
    ) -> torch.Tensor:
        """On-device ``u_r = -log W_r`` from stacked ``(N,)`` path-sum tensors."""
        c = float(self.noise_scale)
        if abs(c - 1.0) < 1e-15:
            s = float(self.score_scale) - 1.0
            if abs(s) < 1e-15:
                return torch.zeros_like(linear, dtype=torch.float64)
            lin64 = linear.to(dtype=torch.float64)
            quad64 = quadratic.to(dtype=torch.float64)
            return -(-s * lin64 + 0.5 * s * s * quad64)
        shift = float(drift_shift_scale(score_scale=self.score_scale, noise_scale=c))
        eps64 = eps_quadratic.to(dtype=torch.float64)
        dof64 = noise_dof.to(dtype=torch.float64)
        if abs(shift) < 1e-15:
            lin64 = torch.zeros_like(eps64)
            quad64 = torch.zeros_like(eps64)
        else:
            lin64 = linear.to(dtype=torch.float64)
            quad64 = quadratic.to(dtype=torch.float64)
        return -_joint_log_weight_terms(
            eps64,
            lin64,
            quad64,
            dof64,
            shift=shift,
            noise_scale=c,
        )

    def compute_acceptance_factor_from_path_sums_batch(
        self,
        cv_old_batch: torch.Tensor,
        cv_new_batch: torch.Tensor,
        sums_old_batch: Sequence[PathStatSums],
        sums_new_batch: Sequence[PathStatSums],
    ) -> torch.Tensor:
        ndim = self.main_ndim
        cv_old_k = cv_old_batch[..., :ndim]
        cv_new_k = cv_new_batch[..., :ndim]
        f_k = self.kernel.compute_acceptance_factor_batch(cv_old_k, cv_new_k)
        if not self._multithermal_ready():
            return f_k
        assert self.multithermal is not None
        u_old = torch.as_tensor(
            self.surrogate_energies_from_sums(sums_old_batch),
            dtype=self.multithermal.dtype,
            device=self.multithermal.device,
        )
        u_new = torch.as_tensor(
            self.surrogate_energies_from_sums(sums_new_batch),
            dtype=self.multithermal.dtype,
            device=self.multithermal.device,
        )
        mt_factors = self.multithermal.compute_acceptance_factor_batch(u_old, u_new)
        return f_k * mt_factors.to(device=f_k.device, dtype=f_k.dtype)

    def compute_acceptance_factor_from_sum_tensors(
        self,
        cv_old_batch: torch.Tensor,
        cv_new_batch: torch.Tensor,
        eps_old: torch.Tensor,
        lin_old: torch.Tensor,
        quad_old: torch.Tensor,
        dof_old: torch.Tensor,
        eps_new: torch.Tensor,
        lin_new: torch.Tensor,
        quad_new: torch.Tensor,
        dof_new: torch.Tensor,
    ) -> torch.Tensor:
        """Zero-sync on-device batched Metropolis acceptance factors."""
        ndim = self.main_ndim
        f_k = self.kernel.compute_acceptance_factor_batch(
            cv_old_batch[..., :ndim],
            cv_new_batch[..., :ndim],
        )
        if not self._multithermal_ready():
            return f_k
        assert self.multithermal is not None
        u_old = self._surrogate_energies_from_sum_tensors(eps_old, lin_old, quad_old, dof_old)
        u_new = self._surrogate_energies_from_sum_tensors(eps_new, lin_new, quad_new, dof_new)
        mt_factors = self.multithermal.compute_acceptance_factor_batch(u_old, u_new)
        return f_k * mt_factors.to(device=f_k.device, dtype=f_k.dtype)

    def evaluate_batch_from_sum_tensors(
        self,
        cv: torch.Tensor,
        eps_quadratic: torch.Tensor,
        linear: torch.Tensor,
        quadratic: torch.Tensor,
        noise_dof: torch.Tensor,
    ) -> torch.Tensor:
        """Zero-sync on-device ``V_kernel(cv) + V_mt(-log W)`` for ``(N,)`` rows."""
        total = self.kernel.evaluate_batch(cv[..., : self.main_ndim]).to(dtype=torch.float64)
        if not self._multithermal_ready():
            return total
        assert self.multithermal is not None
        u = self._surrogate_energies_from_sum_tensors(
            eps_quadratic, linear, quadratic, noise_dof,
        )
        v_mt = self.multithermal.evaluate_batch(u).to(device=total.device, dtype=total.dtype)
        return total + v_mt

    def evaluate(self, cv: CVValue, *, sums: PathStatSums | None = None) -> float:
        cv_k = _leading_cv(cv, self.main_ndim)
        total = float(self.kernel.evaluate(cv_k).item())
        if sums is not None and self._multithermal_ready():
            assert self.multithermal is not None
            total += float(self.multithermal.evaluate(self.surrogate_energy(sums)))
        return total

    def evaluate_kernel_kbt(self, cv: CVValue) -> float:
        """Explore-only ``V_kernel / kBT`` for paper replica-0 reweight."""
        cv_k = _leading_cv(cv, self.main_ndim)
        return float(self.kernel.evaluate(cv_k).item()) / self.kbt

    def evaluate_multithermal_kbt(self, sums: PathStatSums | None) -> float:
        """``V_mt / kBT``; 0 when the replica has no initialized multithermal."""
        if sums is None or not self._multithermal_ready():
            return 0.0
        assert self.multithermal is not None
        return float(self.multithermal.evaluate(self.surrogate_energy(sums))) / self.kbt

    def evaluate_kernel_kbt_batch(self, cv: np.ndarray | torch.Tensor) -> np.ndarray:
        """:meth:`evaluate_kernel_kbt` at every row of an ``(N, n_cv)`` matrix.

        Equal to the row-by-row loop to round-off. Rows are taken in chunks so
        the ``(chunk, n_kernels)`` kernel-distance block stays a few hundred MB
        however many kernels the bank has grown to.
        """
        rows = torch.as_tensor(np.asarray(cv, dtype=np.float64))
        if rows.dim() == 1:
            rows = rows.reshape(-1, 1)
        if int(rows.shape[1]) < self.main_ndim:
            raise ValueError(f"CV rows have {int(rows.shape[1])} values, need {self.main_ndim}")
        rows = rows[:, : self.main_ndim]
        out = np.empty(int(rows.shape[0]), dtype=np.float64)
        chunk = max(256, _KERNEL_BLOCK_ELEMENTS // max(1, int(self.kernel.n_kernels)))
        for start in range(0, int(rows.shape[0]), chunk):
            block = self.kernel.evaluate_batch(rows[start : start + chunk])
            out[start : start + chunk] = block.detach().cpu().numpy()
        return out / self.kbt

    def evaluate_multithermal_kbt_from_sums(
        self,
        eps_quadratic: np.ndarray,
        linear: np.ndarray,
        quadratic: np.ndarray,
        noise_dof: np.ndarray,
        valid: np.ndarray | None = None,
    ) -> np.ndarray:
        """:meth:`evaluate_multithermal_kbt` over ``(N,)`` path statistics.

        ``valid`` marks the rows that carry path sums; the others get ``0``
        exactly as ``evaluate_multithermal_kbt(None)`` does.
        """
        n = int(np.asarray(linear).shape[0])
        if not self._multithermal_ready():
            return np.zeros(n, dtype=np.float64)
        assert self.multithermal is not None
        energy = -joint_tempering_log_weight_from_sums_batch(
            eps_quadratic,
            linear,
            quadratic,
            noise_dof,
            score_scale=float(self.score_scale),
            noise_scale=float(self.noise_scale),
        )
        bias = self.multithermal.evaluate_batch(torch.as_tensor(energy))
        out = bias.detach().cpu().numpy().astype(np.float64) / self.kbt
        if valid is not None:
            out = np.where(np.asarray(valid, dtype=bool), out, 0.0)
        return out

    def evaluate_batch(self, cv: torch.Tensor) -> torch.Tensor:
        return self.kernel.evaluate_batch(cv[..., : self.main_ndim])

    def update(
        self,
        cv_committed: CVValue,
        mc_step: int,
        *,
        sums_committed: PathStatSums,
        **kwargs: Any,
    ) -> None:
        cv_k = _leading_cv(cv_committed, self.main_ndim)
        accepted = {
            key: value
            for key, value in kwargs.items()
            if key in ("height_scale", "walker_idx")
        }
        self.kernel.update(cv_k, mc_step, **accepted)
        if self.multithermal is not None:
            self.multithermal.update(self.surrogate_energy(sums_committed), mc_step)

    def notify_walker_discontinuity(self, walker_idx: int = 0) -> None:
        """Forward a path-swap recenter to the local kernel bank."""
        self.kernel.notify_walker_discontinuity(walker_idx)

    def update_batch(
        self,
        cv_committed: torch.Tensor,
        mc_step: int,
        *,
        sums_batch: Sequence[PathStatSums],
        height_scales: torch.Tensor | None = None,
        walker_ids: Sequence[int] | None = None,
        **kwargs: Any,
    ) -> None:
        del kwargs
        batch_kwargs: dict[str, Any] = {}
        if height_scales is not None:
            batch_kwargs["height_scales"] = height_scales
        if walker_ids is not None:
            batch_kwargs["walker_ids"] = walker_ids
        cv_k = cv_committed[..., : self.main_ndim]
        self.kernel.update_batch(cv_k, mc_step, **batch_kwargs)
        if self.multithermal is None:
            return
        for sums in sums_batch:
            self.multithermal.update(self.surrogate_energy(sums), mc_step)

    def state_dict(self) -> dict[str, Any]:
        return {
            "cv_names": list(self.cv_names),
            "score_scale": float(self.score_scale),
            "noise_scale": float(self.noise_scale),
            "kernel": self.kernel.state_dict(),
            "multithermal": (
                None if self.multithermal is None else self.multithermal.state_dict()
            ),
        }

    @classmethod
    def from_state_dict(
        cls,
        state: dict[str, Any],
        *,
        cv_names: tuple[str, ...] | None = None,
        device: str = "cpu",
    ) -> CompositeOpesBias:
        names = tuple(cv_names or state.get("cv_names") or ())
        kernel = TorchOPESBias.from_state_dict(state["kernel"], device=device)
        mt_state = state.get("multithermal")
        multithermal = (
            None
            if mt_state is None
            else TorchOPESExpanded.from_state_dict(mt_state, device=device)
        )
        return cls(
            kernel=kernel,
            multithermal=multithermal,
            cv_names=names,
            score_scale=float(state.get("score_scale", 1.0)),
            noise_scale=float(state.get("noise_scale", 1.0)),
        )


#: Old name of the class: checkpoints record it as a bias-graph node type, and the tests import it.
CompositeOneOPESBias = CompositeOpesBias
