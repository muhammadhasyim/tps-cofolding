# SPDX-License-Identifier: MIT
# An independent PyTorch implementation of OPES (Invernizzi & Parrinello, J. Phys. Chem. Lett. 11, 2731 (2020);
# Invernizzi, Piaggi & Parrinello, Phys. Rev. X 10, 041034 (2020); Invernizzi & Parrinello, J. Chem. Theory Comput.
# 18, 3988 (2022)), written to give the numbers of OPES_METAD in PLUMED 2 (src/opes/OPESmetad.cpp, by Michele
# Invernizzi) and to read and write its state files. PLUMED is credited in THIRD_PARTY.md.
"""TorchOPESBias: GPU-native OPES kernel bank, bias evaluation, and deposition.

Paper: Eqs. (10)-(13) [eq:main-opes-target, eq:main-opes-wt, eq:main-opes-kde, eq:main-opes];
SI Alg. S3 [alg:opes-deposit].

Truncated-Gaussian KDE evaluation, moment-matching kernel compression, and exact
Z_t center normalization live in :mod:`tps_cofolding.enhanced.opes.kernel_bank`.
Per-walker Welford running variance and Silverman bandwidth shrinkage live in
:mod:`tps_cofolding.enhanced.opes.adaptive_sigma`. JSON/checkpoint/PLUMED state
serialization lives in :mod:`tps_cofolding.enhanced.opes.serialization`.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Callable, Union

import torch

from tps_cofolding.enhanced.opes.adaptive_sigma import (
    adaptive_welford_step,
    apply_sigma_bounds,
    compute_deposition_sigma,
    legacy_welford_step,
    resize_bool_list,
    resize_int_list,
    silverman_rescale,
)
from tps_cofolding.enhanced.opes.kernel_bank import (
    DepositWeightMode,
    add_kernel_to_bank,
    compute_zed_exact,
    delta_norm2,
    find_mergeable_kernel,
    grow_kernel_buffers,
    merge_kernel_at_index,
    nlist_needs_rebuild,
    normalize_deposit_weight_mode,
    raw_kde_batch,
    raw_kde_single,
    rebuild_nlist,
)
from tps_cofolding.enhanced.opes.serialization import (
    bias_to_checkpoint_state_dict,
    copy_restored_state_into,
    restore_bias_from_parsed_state,
    save_bias_state_json,
    snapshot_bias,
    tensor_to_checkpoint_list,
)

__all__ = [
    "DepositWeightMode",
    "TorchOPESBias",
    "normalize_deposit_weight_mode",
]

_LOG_OVERFLOW_GUARD = 700.0
_INITIAL_CAPACITY = 512


def _ensure_1d(
    v: Union[float, torch.Tensor, Sequence[float]],
    ndim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Coerce scalar, sequence, or 1-D tensor to shape ``[ndim]`` on ``device``."""
    if isinstance(v, (int, float)):
        return torch.full((ndim,), float(v), device=device, dtype=dtype)
    if isinstance(v, (list, tuple)):
        t = torch.tensor(v, device=device, dtype=dtype)
    else:
        t = v.to(device=device, dtype=dtype)
    if t.dim() == 0:
        return t.expand(ndim)
    if t.shape != (ndim,):
        raise ValueError(f"Expected CV of shape ({ndim},), got {t.shape}")
    return t


def _normalize_cv_batch(cv: torch.Tensor, ndim: int) -> torch.Tensor:
    """Return ``cv`` as shape ``[B, ndim]`` from 1-D or 2-D inputs."""
    if cv.dim() == 2:
        return cv
    if cv.dim() == 1:
        if ndim == 1:
            return cv.unsqueeze(1)  # [B, 1]
        return cv.unsqueeze(0)  # [1, ndim]
    raise ValueError(
        f"_normalize_cv_batch: expected 1-D or 2-D tensor, got shape {tuple(cv.shape)}"
    )


class TorchOPESBias:
    """GPU-native OPES_METAD and OPES_METAD_EXPLORE bias with pre-allocated buffers.

    Paper: Eqs. (10)-(13) [eq:main-opes-target, eq:main-opes-wt, eq:main-opes-kde, eq:main-opes];
    SI Alg. S3 [alg:opes-deposit].

    In convergence mode (``explore=False``), ``bias_prefactor = 1 - 1 / gamma_wt``
    estimates the marginal CV density directly via Eq. (12). In explore mode
    (``explore=True``), ``bias_prefactor = gamma_wt - 1`` estimates the
    well-tempered target density and deposits unit-height kernels.
    """

    def __init__(
        self,
        *,
        ndim: int = 1,
        kbt: float = 1.0,
        barrier: float = 5.0,
        biasfactor: float | None = None,
        epsilon: float | None = None,
        kernel_cutoff: float | None = None,
        compression_threshold: float = 1.0,
        pace: int = 1,
        sigma_min: float | torch.Tensor = 0.0,
        sigma_max: float | torch.Tensor = 0.0,
        fixed_sigma: float | torch.Tensor | None = None,
        fixed_sigma_no_shrink: bool = False,
        adaptive_sigma: bool = False,
        adaptive_sigma_stride: int | None = None,
        recursive_merge: bool = True,
        explore: bool = False,
        cv_period: float | torch.Tensor | None = None,
        no_zed: bool = False,
        nlist: bool = False,
        nlist_param: tuple[float, float] | list[float] = (3.0, 0.5),
        nlist_pace_reset: bool = False,
        nlist_distance: float | None = None,
        deposition_mode: str = "standard",
        max_bias_height_kbt: float | None = None,
        extra_bias_fn: Callable[[torch.Tensor], float] | None = None,
        excluded_region_fn: Callable[[torch.Tensor], bool] | None = None,
        calc_work: bool = False,
        num_walkers: int = 1,
        deposit_weight_mode: DepositWeightMode | str = "vanilla",
        update_until: int | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float64,
        capacity: int = _INITIAL_CAPACITY,
    ) -> None:
        self.ndim = max(1, int(ndim))
        self.kbt = float(kbt)
        self.barrier = float(barrier)
        self.update_until: int | None = (
            int(update_until) if update_until is not None else None
        )
        if biasfactor is None:
            if self.kbt <= 0:
                raise ValueError("kbt must be positive when biasfactor is omitted")
            self.biasfactor = self.barrier / self.kbt
        else:
            self.biasfactor = float(biasfactor)
        self.explore = bool(explore)
        self.device = torch.device(device)
        self.dtype = dtype

        # Eq. (11) & Eq. (13): kappa = 1 - 1/gamma_wt (convergence) or gamma_wt - 1 (explore)
        if math.isinf(self.biasfactor):
            self.bias_prefactor = 1.0
        else:
            self.bias_prefactor = 1.0 - 1.0 / self.biasfactor
        if self.explore:
            if math.isinf(self.biasfactor):
                raise ValueError("biasfactor=inf is not compatible with explore mode")
            self.bias_prefactor = self.biasfactor - 1.0

        # Eq. (13): barrier regularization floor epsilon_0 = exp(-Delta E / (kappa * k_B T))
        if epsilon is not None:
            self.epsilon = float(epsilon)
        else:
            self.epsilon = math.exp(-self.barrier / (self.bias_prefactor * self.kbt))

        if kernel_cutoff is not None:
            self.kernel_cutoff = float(kernel_cutoff)
        elif self.barrier > 0:
            if self.explore:
                self.kernel_cutoff = math.sqrt(2.0 * self.barrier / self.kbt)
            else:
                self.kernel_cutoff = math.sqrt(
                    2.0 * self.barrier / (self.bias_prefactor * self.kbt)
                )
        else:
            self.kernel_cutoff = math.sqrt(2.0 * 6.5)

        self.cutoff2 = self.kernel_cutoff ** 2
        self.cutoff_value = math.exp(-0.5 * self.cutoff2)

        self.compression_threshold = float(compression_threshold)
        self.threshold2 = self.compression_threshold ** 2
        self.recursive_merge = bool(recursive_merge)
        self.pace = max(1, int(pace))
        self.no_zed = bool(no_zed)
        valid_modes = {"standard", "opescom"}
        if deposition_mode not in valid_modes:
            raise ValueError(
                f"deposition_mode must be one of {sorted(valid_modes)}, got {deposition_mode!r}"
            )
        self.deposition_mode: str = deposition_mode
        self.max_bias_height_kbt: float | None = (
            float(max_bias_height_kbt) if max_bias_height_kbt is not None else None
        )
        self.nlist_distance = (
            float(nlist_distance) if nlist_distance is not None else None
        )
        self.nlist = bool(nlist) or self.nlist_distance is not None
        param = tuple(float(x) for x in nlist_param)
        if len(param) != 2:
            raise ValueError("nlist_param must have length 2")
        if param[0] <= 1.0:
            raise ValueError("nlist_param[0] must be > 1.0")
        if param[1] <= 0.0:
            raise ValueError("nlist_param[1] must be > 0.0")
        self.nlist_param: tuple[float, float] = (param[0], param[1])
        self.nlist_pace_reset = bool(nlist_pace_reset)
        self._nlist_index: torch.Tensor | None = None
        self._nlist_center = torch.zeros(self.ndim, device=self.device, dtype=self.dtype)
        self._nlist_dev2 = torch.zeros(self.ndim, device=self.device, dtype=self.dtype)
        self._nlist_steps: int = 0
        self._nlist_update: bool = True
        self.cv_period: torch.Tensor | None = (
            _ensure_1d(cv_period, self.ndim, self.device, self.dtype)
            if cv_period is not None
            else None
        )

        self.fixed_sigma: torch.Tensor | None = (
            _ensure_1d(fixed_sigma, self.ndim, self.device, self.dtype)
            if fixed_sigma is not None
            else None
        )
        self.fixed_sigma_no_shrink = bool(fixed_sigma_no_shrink)

        if self.fixed_sigma is not None:
            self.sigma_0 = self.fixed_sigma.clone()
            if self.explore and not math.isinf(self.biasfactor):
                self.sigma_0 = self.sigma_0 * math.sqrt(self.biasfactor)
        else:
            sigma0_val = (
                math.sqrt(2.0 * self.barrier / self.kbt) if self.barrier > 0 else 0.5
            )
            if self.explore and not math.isinf(self.biasfactor):
                sigma0_val *= math.sqrt(self.biasfactor)
            self.sigma_0 = torch.full(
                (self.ndim,), sigma0_val, device=self.device, dtype=self.dtype
            )

        self.sigma_min = _ensure_1d(sigma_min, self.ndim, self.device, self.dtype)
        self.sigma_max = _ensure_1d(sigma_max, self.ndim, self.device, self.dtype)

        self.adaptive_sigma = bool(adaptive_sigma)
        if adaptive_sigma_stride is None:
            self.adaptive_sigma_stride = max(self.pace, 10 * self.pace)
        else:
            stride = int(adaptive_sigma_stride)
            if stride < self.pace:
                raise ValueError(
                    f"adaptive_sigma_stride ({stride}) must be >= pace ({self.pace})"
                )
            self.adaptive_sigma_stride = stride
        self._num_walkers = max(1, int(num_walkers))
        self._sigma_0_from_adaptive = False
        self._alloc_adaptive_walker_state(self._num_walkers)

        self._welford_n: int = 0
        self._welford_mean = torch.zeros(self.ndim, device=self.device, dtype=self.dtype)
        self._welford_m2 = torch.zeros(self.ndim, device=self.device, dtype=self.dtype)

        # Pre-allocated kernel bank buffers: centers [cap, D], sigmas [cap, D], heights [cap]
        self._capacity: int = max(capacity, 16)
        self.centers = torch.zeros(
            self._capacity, self.ndim, device=self.device, dtype=self.dtype
        )
        self.sigmas = torch.ones(
            self._capacity, self.ndim, device=self.device, dtype=self.dtype
        )
        self.heights = torch.zeros(self._capacity, device=self.device, dtype=self.dtype)
        self.n_kernels: int = 0
        self._has_kernels: bool = False

        # Eq. (12): initial normalization N_0 = epsilon_0^kappa (or 1 when NO_ZED is active)
        init_sw = float(self.epsilon ** self.bias_prefactor)
        self.sum_weights = torch.tensor(init_sw, device=self.device, dtype=self.dtype)
        self.sum_weights2 = torch.tensor(
            init_sw * init_sw, device=self.device, dtype=self.dtype
        )
        if self.no_zed:
            self.sum_weights = torch.ones((), device=self.device, dtype=self.dtype)
            self.sum_weights2 = torch.ones((), device=self.device, dtype=self.dtype)
        self.counter: int = 1
        self._pace_counter: int = 0
        self.zed = torch.ones((), device=self.device, dtype=self.dtype)
        self.kde_norm = (
            torch.tensor(float(self.counter), device=self.device, dtype=self.dtype)
            if self.explore
            else self.sum_weights.clone()
        )
        self._is_first_step = True

        self.extra_bias_fn = extra_bias_fn
        self.excluded_region_fn = excluded_region_fn
        self.calc_work = bool(calc_work)
        self.deposit_weight_mode = normalize_deposit_weight_mode(deposit_weight_mode)
        self.work: float = 0.0
        self._n_merges: int = 0

        self.last_accepted_cv: torch.Tensor | None = None
        self._last_committed_cv: torch.Tensor | None = None
        self.saved_bias_cv: str | None = None
        self.saved_bias_cv_names: list[str] | None = None

    # ------------------------------------------------------------------
    # Walker & Welford properties
    # ------------------------------------------------------------------

    @property
    def n_merges(self) -> int:
        """Total number of kernel merge operations performed."""
        return self._n_merges

    @property
    def num_walkers(self) -> int:
        """Walkers sharing this kernel bank (PLUMED ``WALKERS_MPI`` count)."""
        return int(self._num_walkers)

    @num_walkers.setter
    def num_walkers(self, value: int) -> None:
        new = max(1, int(value))
        old = int(getattr(self, "_num_walkers", new))
        self._num_walkers = new
        if old != new or getattr(self, "av_cv", None) is None:
            self._sync_adaptive_walkers()

    @property
    def adaptive_counter(self) -> int | list[int]:
        """Welford sample count (scalar when ``num_walkers == 1``, list otherwise)."""
        if self._num_walkers == 1:
            return int(self._adaptive_counter[0])
        return list(self._adaptive_counter)

    @adaptive_counter.setter
    def adaptive_counter(self, value: int | Sequence[int]) -> None:
        if isinstance(value, (int, float)):
            fill = int(value)
            if self._num_walkers == 1:
                self._adaptive_counter[0] = fill
            else:
                self._adaptive_counter = [fill] * self._num_walkers
            return
        vals = [int(v) for v in value]
        if len(vals) < self._num_walkers:
            vals = vals + [0] * (self._num_walkers - len(vals))
        self._adaptive_counter = vals[: self._num_walkers]

    def _alloc_adaptive_walker_state(self, n_walkers: int) -> None:
        w = max(1, int(n_walkers))
        self.av_cv = torch.zeros(w, self.ndim, device=self.device, dtype=self.dtype)
        self.av_M2 = torch.zeros(w, self.ndim, device=self.device, dtype=self.dtype)
        self._adaptive_counter = [0] * w
        self._av_m2_biasfactor_applied = [False] * w
        self._skip_welford = [False] * w

    def _sync_adaptive_walkers(self) -> None:
        w = max(1, int(self._num_walkers))
        d = self.ndim
        old_cv = getattr(self, "av_cv", None)
        if (
            isinstance(old_cv, torch.Tensor)
            and old_cv.ndim == 2
            and int(old_cv.shape[0]) == w
            and int(old_cv.shape[1]) == d
        ):
            self._adaptive_counter = resize_int_list(
                getattr(self, "_adaptive_counter", []), w, 0
            )
            self._av_m2_biasfactor_applied = resize_bool_list(
                getattr(self, "_av_m2_biasfactor_applied", []), w, False
            )
            self._skip_welford = resize_bool_list(
                getattr(self, "_skip_welford", []), w, False
            )
            return
        new_cv = torch.zeros(w, d, device=self.device, dtype=self.dtype)
        new_m2 = torch.zeros(w, d, device=self.device, dtype=self.dtype)
        if isinstance(old_cv, torch.Tensor) and old_cv.numel() > 0:
            src = old_cv.reshape(-1, d) if old_cv.ndim == 1 else old_cv
            n_copy = min(w, int(src.shape[0]))
            new_cv[:n_copy] = src[:n_copy]
            old_m2 = getattr(self, "av_M2", None)
            if isinstance(old_m2, torch.Tensor) and old_m2.numel() > 0:
                src_m2 = old_m2.reshape(-1, d) if old_m2.ndim == 1 else old_m2
                new_m2[:n_copy] = src_m2[:n_copy]
        self.av_cv = new_cv
        self.av_M2 = new_m2
        self._adaptive_counter = resize_int_list(
            getattr(self, "_adaptive_counter", []), w, 0
        )
        self._av_m2_biasfactor_applied = resize_bool_list(
            getattr(self, "_av_m2_biasfactor_applied", []), w, False
        )
        self._skip_welford = resize_bool_list(
            getattr(self, "_skip_welford", []), w, False
        )

    def _ensure_walker(self, walker_idx: int) -> int:
        w = int(walker_idx)
        if w < 0:
            raise IndexError(f"walker_idx must be >= 0; got {walker_idx}")
        if w >= self._num_walkers:
            self.num_walkers = w + 1
        return w

    def _normalize_walker_ids(
        self,
        n_rows: int,
        walker_ids: Sequence[int] | None,
    ) -> list[int]:
        n_rows = int(n_rows)
        if walker_ids is None:
            if self._num_walkers <= 1:
                return [0] * n_rows
            return [min(i, self._num_walkers - 1) for i in range(n_rows)]
        ids = [int(w) for w in walker_ids]
        if len(ids) != n_rows:
            raise ValueError(
                f"walker_ids length {len(ids)} != batch rows {n_rows}"
            )
        if ids:
            need = max(ids) + 1
            if need > self._num_walkers:
                self.num_walkers = need
        return ids

    def _export_av_cv(self) -> torch.Tensor:
        return self.av_cv[0]

    def _export_av_M2(self) -> torch.Tensor:
        return self.av_M2[0]

    def _export_adaptive_counter(self) -> int:
        return int(self._adaptive_counter[0])

    @property
    def work_tensor(self) -> torch.Tensor:
        """Accumulated OPES work as a 0-dim tensor."""
        return torch.tensor(self.work, device=self.device, dtype=self.dtype)

    @property
    def nlker(self) -> int:
        """Number of kernels in the current neighbor list (PLUMED ``nlker``)."""
        if not self.nlist or self._nlist_index is None:
            return self.n_kernels
        return int(self._nlist_index.numel())

    @property
    def nlsteps(self) -> int:
        """Steps since last neighbor-list rebuild (PLUMED ``nlsteps``)."""
        return self._nlist_steps

    # ------------------------------------------------------------------
    # Buffer & neighbor-list delegates
    # ------------------------------------------------------------------

    def _sync_has_kernels(self) -> None:
        self._has_kernels = self.n_kernels > 0

    def _grow_if_needed(self) -> None:
        self.centers, self.sigmas, self.heights, self._capacity = grow_kernel_buffers(
            centers=self.centers,
            sigmas=self.sigmas,
            heights=self.heights,
            n_kernels=self.n_kernels,
            capacity=self._capacity,
        )

    def _active_centers(self) -> torch.Tensor:
        return self.centers[: self.n_kernels]

    def _active_sigmas(self) -> torch.Tensor:
        return self.sigmas[: self.n_kernels]

    def _active_heights(self) -> torch.Tensor:
        return self.heights[: self.n_kernels]

    def _rebuild_nlist(self, cv: torch.Tensor) -> None:
        if self.n_kernels == 0:
            self._nlist_index = None
            return
        self._nlist_index, self._nlist_dev2 = rebuild_nlist(
            cv,
            centers=self._active_centers(),
            sigmas=self._active_sigmas(),
            reach2=float(self.nlist_param[0]) * self.cutoff2,
            period=self.cv_period,
        )
        self._nlist_center = cv.detach().clone()
        self._nlist_steps = 0
        self._nlist_update = False

    def _maybe_rebuild_nlist(self, cv: torch.Tensor, *, force: bool = False) -> None:
        if not self.nlist or self.n_kernels == 0:
            return
        if (
            force
            or self._nlist_update
            or self._nlist_index is None
            or nlist_needs_rebuild(
                cv,
                nlist_center=self._nlist_center,
                nlist_dev2=self._nlist_dev2,
                drift_scale=float(self.nlist_param[1]),
                period=self.cv_period,
            )
        ):
            self._rebuild_nlist(cv)

    # ------------------------------------------------------------------
    # KDE & bias evaluation (Paper Eqs. 12-13)
    # ------------------------------------------------------------------

    def _delta_norm2(
        self,
        points: torch.Tensor,
        centers: torch.Tensor,
        sigmas: torch.Tensor,
        *,
        period: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return delta_norm2(points, centers, sigmas, period=period)

    def _raw_kde(self, cv: torch.Tensor, *, use_nlist: bool = False) -> torch.Tensor:
        if self.n_kernels == 0:
            return torch.zeros((), device=self.device, dtype=self.dtype)
        if use_nlist and self.nlist and self._nlist_index is not None:
            idx = self._nlist_index
            c, s, h = self.centers[idx], self.sigmas[idx], self.heights[idx]
        else:
            c, s, h = self._active_centers(), self._active_sigmas(), self._active_heights()
        return raw_kde_single(
            cv,
            centers=c,
            sigmas=s,
            heights=h,
            cutoff2=self.cutoff2,
            cutoff_value=self.cutoff_value,
            period=self.cv_period,
        )

    def _nlist_indices_for_grid(
        self,
        grid_cv: torch.Tensor,
        reach_mult: float,
    ) -> torch.Tensor | None:
        del grid_cv, reach_mult
        return None

    def _raw_kde_batch(
        self,
        grid_cv: torch.Tensor,
        *,
        period: torch.Tensor | None = None,
        kernel_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.n_kernels == 0:
            return torch.zeros(grid_cv.shape[0], device=self.device, dtype=self.dtype)
        if grid_cv.dim() == 1:
            grid_cv = grid_cv.unsqueeze(0)
        eff_period = self.cv_period if period is None else period
        if kernel_indices is None and self.nlist_distance is not None:
            kernel_indices = self._nlist_indices_for_grid(grid_cv, self.nlist_distance)
        if kernel_indices is not None:
            c = self.centers[kernel_indices]
            s = self.sigmas[kernel_indices]
            h = self.heights[kernel_indices]
        else:
            c, s, h = self._active_centers(), self._active_sigmas(), self._active_heights()
        return raw_kde_batch(
            grid_cv,
            centers=c,
            sigmas=s,
            heights=h,
            cutoff2=self.cutoff2,
            cutoff_value=self.cutoff_value,
            period=eff_period,
        )

    def prob_grid(
        self,
        grid_cv: torch.Tensor,
        *,
        period: torch.Tensor | None = None,
        kernel_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Regularized KDE probability ``p_hat_t(s) / Z_t + epsilon_0`` on ``grid_cv`` (``[P]``).

        Paper: Eqs. (12)-(13) [eq:main-opes-kde, eq:main-opes].
        """
        if grid_cv.dim() == 1:
            grid_cv = grid_cv.unsqueeze(0)
        if self.n_kernels == 0 or not self._has_kernels:
            return torch.full(
                (grid_cv.shape[0],),
                self.epsilon,
                device=self.device,
                dtype=self.dtype,
            )
        raw = self._raw_kde_batch(grid_cv, period=period, kernel_indices=kernel_indices)
        zed_eff = self.zed * self.kde_norm
        return raw / zed_eff + self.epsilon

    def bias_grid(self, grid_cv: torch.Tensor) -> torch.Tensor:
        """OPES bias potential ``V_t(s)`` at each grid point, shape ``[P]``.

        Paper: Eq. (13) [eq:main-opes].
        """
        if grid_cv.dim() == 1:
            grid_cv = grid_cv.unsqueeze(0)
        if self.n_kernels == 0 or not self._has_kernels:
            return self._epsilon_floor_bias().expand(grid_cv.shape[0])
        prob = self._raw_kde_batch(grid_cv) / self.kde_norm  # [P]
        # Eq. (13): V_t(s) = k_B T * kappa * ln(p_hat_t(s) / Z_t + epsilon_0)  [P]
        return self.kbt * self.bias_prefactor * torch.log(prob / self.zed + self.epsilon)

    def fes_state_grid(
        self,
        grid_cv: torch.Tensor,
        *,
        mintozero: bool = True,
        period: torch.Tensor | None = None,
        kernel_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Direct kernel-state landscape ``F(s) / k_B T`` (PLUMED ``FES_from_State``), shape ``[P]``.

        Paper: Eqs. (10)-(13) [eq:main-opes-target, eq:main-opes-wt, eq:main-opes];
        SI Alg. S7 [alg:fes-state-reweight].
        """
        prob = self.prob_grid(grid_cv, period=period, kernel_indices=kernel_indices)
        sf = self.fes_scale_factor_tensor()
        ref = (
            prob.max()
            if mintozero
            else torch.ones((), device=self.device, dtype=self.dtype)
        )
        ref = ref.clamp(min=torch.finfo(self.dtype).tiny)
        return -sf * torch.log(prob / ref)

    def fes_scale_factor_tensor(self) -> torch.Tensor:
        """Scale factor ``gamma_wt`` (explore) or ``1`` (convergence) as a 0-dim tensor."""
        if self.explore and not math.isinf(self.biasfactor):
            return torch.tensor(self.biasfactor, device=self.device, dtype=self.dtype)
        return torch.ones((), device=self.device, dtype=self.dtype)

    def _epsilon_floor_bias(self) -> torch.Tensor:
        eps_t = torch.tensor(self.epsilon, device=self.device, dtype=self.dtype)
        return self.kbt * self.bias_prefactor * torch.log(eps_t)

    def batch_evaluate(self, cv_batch: torch.Tensor) -> torch.Tensor:
        """Evaluate ``V_t(cv)`` for a batch of CVs; returns shape ``[B]``."""
        cv_batch = _normalize_cv_batch(cv_batch, self.ndim)  # [B, ndim]
        if self.n_kernels == 0 or not self._has_kernels:
            return self._epsilon_floor_bias().expand(cv_batch.shape[0])
        prob = self._raw_kde_batch(cv_batch) / self.kde_norm
        return self.kbt * self.bias_prefactor * torch.log(prob / self.zed + self.epsilon)

    def evaluate(self, cv: Union[float, torch.Tensor]) -> torch.Tensor:
        """Evaluate OPES bias potential ``V_t(cv)`` as a scalar tensor on ``self.device``.

        Paper: Eq. (13) [eq:main-opes].
        """
        cv_t = self._cv_tensor(cv)  # [ndim]
        if not torch.isfinite(cv_t).all():
            return torch.zeros((), device=self.device, dtype=self.dtype)
        if not self._has_kernels:
            return self._epsilon_floor_bias()
        if self.nlist:
            self._nlist_steps += 1
            self._maybe_rebuild_nlist(cv_t)
        prob = self._raw_kde(cv_t, use_nlist=self.nlist) / self.kde_norm
        # Eq. (13): V_t(s) = k_B T * kappa * ln(p_hat_t(s) / Z_t + epsilon_0)  [scalar]
        return self.kbt * self.bias_prefactor * torch.log(prob / self.zed + self.epsilon)

    def evaluate_batch(self, cv: torch.Tensor) -> torch.Tensor:
        """Evaluate OPES bias potential ``V_t(cv)`` at ``[P, ndim]`` CVs -> ``[P]``."""
        cv_t = cv.to(device=self.device, dtype=self.dtype)
        if cv_t.dim() == 1:
            cv_t = cv_t.unsqueeze(1) if int(self.ndim) == 1 else cv_t.unsqueeze(0)
        n_pts = int(cv_t.shape[0])
        if not self._has_kernels:
            return self._epsilon_floor_bias().expand(n_pts).to(dtype=self.dtype)
        finite = torch.isfinite(cv_t).all(dim=1)
        prob = self._raw_kde_batch(cv_t) / self.kde_norm
        val = self.kbt * self.bias_prefactor * torch.log(prob / self.zed + self.epsilon)
        return torch.where(finite, val, torch.zeros_like(val))

    def compute_acceptance_factor(
        self,
        cv_old: Union[float, torch.Tensor],
        cv_new: Union[float, torch.Tensor],
    ) -> torch.Tensor:
        """Return Metropolis bias ratio ``exp((V(s_L) - V(s'_L)) / k_B T)`` (Paper Eq. 9)."""
        cv_old_t = self._cv_tensor(cv_old)
        cv_new_t = self._cv_tensor(cv_new)
        if not torch.isfinite(cv_new_t).all():
            return torch.zeros((), device=self.device, dtype=self.dtype)
        if not self._has_kernels or not torch.isfinite(cv_old_t).all():
            return torch.ones((), device=self.device, dtype=self.dtype)
        v_old = self.evaluate(cv_old_t)
        v_new = self.evaluate(cv_new_t)
        # Eq. (9): exp(-(V(s'_L) - V(s_L)) / k_B T)  [scalar]
        exponent = (-(v_new - v_old) / self.kbt).clamp(
            -_LOG_OVERFLOW_GUARD, _LOG_OVERFLOW_GUARD
        )
        return torch.exp(exponent)

    def compute_acceptance_factor_batch(
        self,
        cv_old: torch.Tensor,
        cv_new: torch.Tensor,
    ) -> torch.Tensor:
        """Batched Metropolis bias ratio ``exp((V_old - V_new) / k_B T)`` for ``[R, D]`` CVs (Paper Eq. 9)."""
        old = cv_old.to(device=self.device, dtype=self.dtype)
        new = cv_new.to(device=self.device, dtype=self.dtype)
        if old.dim() == 1:
            old = old.unsqueeze(1)
        if new.dim() == 1:
            new = new.unsqueeze(1)
        n = old.shape[0]
        finite_new = torch.isfinite(new).all(dim=1)
        if not self._has_kernels:
            ones = torch.ones(n, device=self.device, dtype=self.dtype)
            return torch.where(finite_new, ones, torch.zeros_like(ones))
        finite_old = torch.isfinite(old).all(dim=1)
        safe_old = torch.where(finite_old.unsqueeze(1), old, torch.zeros_like(old))
        safe_new = torch.where(finite_new.unsqueeze(1), new, torch.zeros_like(new))
        prob_old = self._raw_kde_batch(safe_old) / self.kde_norm
        prob_new = self._raw_kde_batch(safe_new) / self.kde_norm
        v_old = self.kbt * self.bias_prefactor * torch.log(prob_old / self.zed + self.epsilon)
        v_new = self.kbt * self.bias_prefactor * torch.log(prob_new / self.zed + self.epsilon)
        # Eq. (9): exp(-(V_new - V_old) / k_B T)  [R]
        exponent = (-(v_new - v_old) / self.kbt).clamp(
            -_LOG_OVERFLOW_GUARD, _LOG_OVERFLOW_GUARD
        )
        factor = torch.exp(exponent)
        factor = torch.where(finite_old, factor, torch.ones_like(factor))
        return torch.where(finite_new, factor, torch.zeros_like(factor))

    # ------------------------------------------------------------------
    # Adaptive sigma & Welford delegates
    # ------------------------------------------------------------------

    def _welford_update(self, cv: torch.Tensor) -> None:
        self._welford_n = legacy_welford_step(
            cv,
            welford_n=self._welford_n,
            welford_mean=self._welford_mean,
            welford_m2=self._welford_m2,
        )

    def _adaptive_sigma_update(self, cv: torch.Tensor, walker_idx: int = 0) -> None:
        w = self._ensure_walker(walker_idx)
        adaptive_welford_step(
            cv,
            walker_idx=w,
            ndim=self.ndim,
            av_cv=self.av_cv,
            av_M2=self.av_M2,
            adaptive_counter=self._adaptive_counter,
            skip_welford=self._skip_welford,
            adaptive_sigma_stride=self.adaptive_sigma_stride,
            cv_period=self.cv_period,
        )

    def notify_walker_discontinuity(self, walker_idx: int = 0) -> None:
        """Skip the next Welford variance increment for ``walker_idx`` after a path swap."""
        w = self._ensure_walker(walker_idx)
        self._skip_welford[w] = True

    def _adaptive_warmup_blocks_deposit(self) -> bool:
        if not self.adaptive_sigma or self.counter != 1:
            return False
        return any(
            count < self.adaptive_sigma_stride for count in self._adaptive_counter
        )

    def _apply_sigma_floor(self, sigma: torch.Tensor) -> torch.Tensor:
        return apply_sigma_bounds(
            sigma, sigma_min=self.sigma_min, sigma_max=self.sigma_max
        )

    def _silverman_rescale(self, sigma: torch.Tensor) -> torch.Tensor:
        return silverman_rescale(
            sigma,
            ndim=self.ndim,
            explore=self.explore,
            counter=self.counter,
            sum_weights=self.sum_weights,
            sum_weights2=self.sum_weights2,
            sigma_min=self.sigma_min,
            sigma_max=self.sigma_max,
        )

    def _deposition_sigma(self, walker_idx: int = 0) -> torch.Tensor:
        w = self._ensure_walker(walker_idx) if self.adaptive_sigma else 0
        sigma, self.sigma_0, self._sigma_0_from_adaptive = compute_deposition_sigma(
            fixed_sigma=self.fixed_sigma,
            fixed_sigma_no_shrink=self.fixed_sigma_no_shrink,
            adaptive_sigma=self.adaptive_sigma,
            explore=self.explore,
            biasfactor=self.biasfactor,
            ndim=self.ndim,
            counter=self.counter,
            sum_weights=self.sum_weights,
            sum_weights2=self.sum_weights2,
            sigma_0=self.sigma_0,
            sigma_min=self.sigma_min,
            sigma_max=self.sigma_max,
            walker_idx=w,
            av_M2=self.av_M2,
            adaptive_counter=self._adaptive_counter,
            av_m2_biasfactor_applied=self._av_m2_biasfactor_applied,
            sigma_0_from_adaptive=self._sigma_0_from_adaptive,
            welford_n=self._welford_n,
            welford_m2=self._welford_m2,
        )
        return sigma

    def _current_sigma(self) -> torch.Tensor:
        return self._deposition_sigma()

    # ------------------------------------------------------------------
    # Kernel bank mutation & Z_t refresh delegates (SI Alg. S3)
    # ------------------------------------------------------------------

    def _find_mergeable(self, center: torch.Tensor, sigma: torch.Tensor) -> int:
        del sigma
        return find_mergeable_kernel(
            center,
            centers=self._active_centers(),
            sigmas=self._active_sigmas(),
            threshold2=self.threshold2,
            period=self.cv_period,
        )

    def _merge_kernel_at(
        self,
        idx: int,
        new_center: torch.Tensor,
        new_sigma: torch.Tensor,
        new_height: torch.Tensor | float,
    ) -> None:
        if merge_kernel_at_index(
            idx,
            new_center,
            new_sigma,
            new_height,
            centers=self.centers,
            sigmas=self.sigmas,
            heights=self.heights,
            period=self.cv_period,
            clamp_sigma_fn=self._apply_sigma_floor,
        ):
            self._n_merges += 1

    def _add_kernel(
        self,
        center: torch.Tensor,
        sigma: torch.Tensor,
        height: Union[float, torch.Tensor],
    ) -> None:
        (
            self.centers,
            self.sigmas,
            self.heights,
            self.n_kernels,
            self._capacity,
            merges_added,
        ) = add_kernel_to_bank(
            center,
            sigma,
            height,
            centers=self.centers,
            sigmas=self.sigmas,
            heights=self.heights,
            n_kernels=self.n_kernels,
            capacity=self._capacity,
            threshold2=self.threshold2,
            recursive_merge=self.recursive_merge,
            period=self.cv_period,
            clamp_sigma_fn=self._apply_sigma_floor,
        )
        self._n_merges += merges_added
        self._sync_has_kernels()

    def _update_zed(self) -> None:
        """Recompute exact center normalization ``Z_t`` in O(N^2) (Paper Eq. 13)."""
        if self.n_kernels == 0 or not self._has_kernels:
            self.zed = torch.ones((), device=self.device, dtype=self.dtype)
            return
        if self.no_zed:
            return
        self.zed = compute_zed_exact(
            centers=self._active_centers(),
            sigmas=self._active_sigmas(),
            heights=self._active_heights(),
            kde_norm=self.kde_norm,
            cutoff2=self.cutoff2,
            cutoff_value=self.cutoff_value,
            period=self.cv_period,
        )

    # ------------------------------------------------------------------
    # Kernel heights & deposition updates (Paper Eq. 12; SI Alg. S3)
    # ------------------------------------------------------------------

    def _compute_deposit_weight(self, cv: torch.Tensor) -> torch.Tensor:
        """Unnormalized importance weight ``w_n = exp(V_{t-1}(s_n) / k_B T)`` (Paper Eq. 12)."""
        v = self._epsilon_floor_bias() if self.n_kernels == 0 else self.evaluate(cv)
        log_w = (v / self.kbt).clamp(-_LOG_OVERFLOW_GUARD, _LOG_OVERFLOW_GUARD)
        if self.extra_bias_fn is not None:
            log_w = log_w + float(self.extra_bias_fn(cv))
        return torch.exp(log_w)

    def _kernel_height_before_sigma_ratio(self, cv: torch.Tensor) -> torch.Tensor:
        if self.explore:
            return torch.ones((), device=self.device, dtype=self.dtype)
        return self._compute_deposit_weight(cv)

    def _compute_height(self, cv: torch.Tensor) -> torch.Tensor:
        return self._kernel_height_before_sigma_ratio(cv)

    def _increment_counter_on_deposit(self, n_deposited: int = 1) -> None:
        if self.num_walkers > 1:
            self.counter += self.num_walkers
        else:
            self.counter += n_deposited

    def _weighted_explore_deposit(self) -> bool:
        return self.explore and self.deposit_weight_mode != "vanilla"

    def _deposit_kernel_at(
        self,
        cv: torch.Tensor,
        *,
        height_scale: Union[float, torch.Tensor] = 1.0,
        old_bias: torch.Tensor | None = None,
        update_zed: bool = True,
        walker_idx: int = 0,
    ) -> None:
        weighted_explore = self._weighted_explore_deposit()
        height_scale_t = (
            height_scale
            if isinstance(height_scale, torch.Tensor)
            else torch.as_tensor(float(height_scale), device=self.device, dtype=self.dtype)
        )
        if weighted_explore:
            deposit_weight = height_scale_t
        else:
            deposit_weight = self._compute_deposit_weight(cv) * height_scale_t
        self.sum_weights = self.sum_weights + deposit_weight
        self.sum_weights2 = self.sum_weights2 + deposit_weight * deposit_weight
        self.kde_norm = (
            self.sum_weights.clone()
            if weighted_explore or not self.explore
            else torch.tensor(float(self.counter), device=self.device, dtype=self.dtype)
        )

        sigma = self._deposition_sigma(walker_idx=walker_idx)
        kernel_height = (
            height_scale_t
            if weighted_explore
            else (
                torch.ones((), device=self.device, dtype=self.dtype)
                if self.explore
                else deposit_weight
            )
        )
        # Eq. (12): h_n = w_n * prod_d (sigma_{0,d} / sigma_{n,d})  [scalar]
        ratio = self.sigma_0 / sigma.clamp(min=1e-300)
        height_adjusted = kernel_height * ratio.prod()
        if self.max_bias_height_kbt is not None:
            height_adjusted = height_adjusted.clamp(
                max=self.max_bias_height_kbt * self.kbt
            )

        self._add_kernel(cv, sigma, height_adjusted)
        if self.nlist and self.nlist_pace_reset:
            self._nlist_update = True
        if update_zed:
            self._update_zed()
        self._sync_has_kernels()

        if self.calc_work and old_bias is not None:
            new_bias = self.evaluate(cv)
            self.work += float((new_bias - old_bias).item())

    def update(
        self,
        cv_committed: Union[float, torch.Tensor],
        mc_step: int,
        *,
        height_scale: float = 1.0,
        accepted: bool | None = None,
        walker_idx: int = 0,
    ) -> None:
        """Deposit a kernel every ``pace`` step-locked MC ticks (SI Alg. S3 / Alg. S4)."""
        cv = self._cv_tensor(cv_committed)
        if not torch.isfinite(cv).all():
            return
        if self._is_first_step:
            self._is_first_step = False
            return

        if accepted is True or (
            accepted is None
            and self._last_committed_cv is not None
            and not torch.equal(cv, self._last_committed_cv)
        ):
            self.last_accepted_cv = cv.detach().clone()
        self._last_committed_cv = cv.detach().clone()

        if self.adaptive_sigma:
            self._adaptive_sigma_update(cv, walker_idx=walker_idx)
        elif self.fixed_sigma is None:
            self._welford_update(cv)

        if self._adaptive_warmup_blocks_deposit():
            return
        if self.update_until is not None and int(mc_step) > int(self.update_until):
            return
        if mc_step % self.pace != 0:
            return
        if self.excluded_region_fn is not None and self.excluded_region_fn(cv):
            return

        old_bias = self.evaluate(cv) if self.calc_work else None
        self._increment_counter_on_deposit()
        self._deposit_kernel_at(
            cv,
            height_scale=height_scale,
            old_bias=old_bias,
            walker_idx=walker_idx,
        )

    def update_batch(
        self,
        cv_committed: torch.Tensor,
        mc_step: int,
        *,
        height_scale: float = 1.0,
        height_scales: torch.Tensor | None = None,
        walker_ids: Sequence[int] | None = None,
    ) -> None:
        """Deposit kernels for ``R`` walkers (``[R, D]``) with a single ``Z_t`` refresh."""
        if cv_committed.ndim == 1:
            scale = height_scale
            if height_scales is not None and int(height_scales.numel()) >= 1:
                scale = float(height_scales.reshape(-1)[0].item())
            wid = 0
            if walker_ids is not None and len(list(walker_ids)) >= 1:
                wid = int(list(walker_ids)[0])
            self.update(cv_committed, mc_step, height_scale=scale, walker_idx=wid)
            return

        if self._is_first_step:
            self._is_first_step = False
            return
        if self.update_until is not None and int(mc_step) > int(self.update_until):
            return

        ids = self._normalize_walker_ids(int(cv_committed.shape[0]), walker_ids)
        cv_all = cv_committed.to(device=self.device, dtype=self.dtype)  # [R, D]
        finite_list = torch.isfinite(cv_all).all(dim=1).tolist()
        deposit = mc_step % self.pace == 0

        if self.adaptive_sigma:
            for i, walker_idx in enumerate(ids):
                if not finite_list[i]:
                    continue
                cv = cv_all[i]
                self._last_committed_cv = cv.detach().clone()
                self._adaptive_sigma_update(cv, walker_idx=walker_idx)
            if self._adaptive_warmup_blocks_deposit() or not deposit:
                return
        elif not deposit:
            for i, _walker_idx in enumerate(ids):
                if not finite_list[i]:
                    continue
                cv = cv_all[i]
                self._last_committed_cv = cv.detach().clone()
                if self.fixed_sigma is None:
                    self._welford_update(cv)
            return

        old_bias_batch = self.evaluate_batch(cv_all) if self.calc_work else None
        height_scales_t = (
            height_scales.to(device=self.device, dtype=self.dtype).reshape(-1)
            if height_scales is not None
            else None
        )

        n_deposited = 0
        if self.num_walkers > 1:
            self._increment_counter_on_deposit()
        for i, walker_idx in enumerate(ids):
            if not finite_list[i]:
                continue
            cv = cv_all[i]
            if not self.adaptive_sigma:
                self._last_committed_cv = cv.detach().clone()
                if self.fixed_sigma is None:
                    self._welford_update(cv)
            if self.excluded_region_fn is not None and self.excluded_region_fn(cv):
                continue
            if self.num_walkers == 1:
                self._increment_counter_on_deposit()
            old_bias = old_bias_batch[i] if old_bias_batch is not None else None
            scale_i = height_scales_t[i] if height_scales_t is not None else height_scale
            self._deposit_kernel_at(
                cv,
                height_scale=scale_i,
                old_bias=old_bias,
                update_zed=False,
                walker_idx=walker_idx,
            )
            n_deposited += 1
        if n_deposited > 0:
            self._update_zed()
            self._sync_has_kernels()

    def batch_update(
        self,
        cv_values: torch.Tensor,
        weights: torch.Tensor,
        base_height: float = 1.0,
    ) -> None:
        """Deposit importance-weighted kernels for a batch of outer-round samples."""
        cv_values = _normalize_cv_batch(cv_values, self.ndim).to(
            device=self.device, dtype=self.dtype
        )
        weights = weights.to(device=self.device, dtype=self.dtype)
        batch_size = int(cv_values.shape[0])
        if batch_size == 0:
            return

        w_sum = weights.sum().clamp(min=1e-12)
        w_norm = weights / w_sum
        finite = torch.isfinite(cv_values).all(dim=1)
        if not finite.any():
            return

        apply_weights = (self.deposition_mode == "opescom") or (not self.explore)
        deposited = 0
        for i in range(batch_size):
            if not finite[i]:
                continue
            cv = cv_values[i]
            if self.adaptive_sigma:
                self._adaptive_sigma_update(cv)
            elif self.fixed_sigma is None:
                self._welford_update(cv)

            self._pace_counter += 1
            if self._pace_counter % self.pace != 0:
                continue

            deposit_weight = self._compute_deposit_weight(cv) * float(base_height)
            if apply_weights:
                deposit_weight = deposit_weight * w_norm[i]
            if deposit_weight <= 0:
                continue

            self.counter += 1
            self.sum_weights = self.sum_weights + deposit_weight
            self.sum_weights2 = self.sum_weights2 + deposit_weight * deposit_weight
            self.kde_norm = (
                torch.tensor(float(self.counter), device=self.device, dtype=self.dtype)
                if self.explore
                else self.sum_weights.clone()
            )
            sigma = self._deposition_sigma()
            kernel_height = (
                torch.ones((), device=self.device, dtype=self.dtype)
                if self.explore
                else deposit_weight
            )
            ratio = self.sigma_0 / sigma.clamp(min=1e-300)
            height_adjusted = kernel_height * ratio.prod()
            if self.max_bias_height_kbt is not None:
                height_adjusted = height_adjusted.clamp(
                    max=self.max_bias_height_kbt * self.kbt
                )
            self._add_kernel(cv, sigma, height_adjusted)
            deposited += 1

        if deposited > 0:
            self._update_zed()

    # ------------------------------------------------------------------
    # Diagnostic properties & CV coercion
    # ------------------------------------------------------------------

    @property
    def n_effective(self) -> torch.Tensor:
        """Kish effective sample size ``(1 + sum_w)^2 / (1 + sum_w^2)`` (0-dim tensor)."""
        sw2 = self.sum_weights2
        sw = self.sum_weights
        cnt = torch.tensor(float(self.counter), device=self.device, dtype=self.dtype)
        return torch.where(sw2 > 0, ((1.0 + sw) ** 2) / (1.0 + sw2), cnt)

    @property
    def rct(self) -> torch.Tensor:
        """Quasi-static reweighting offset ``c(t) = k_B T ln(sum_weights / counter)``."""
        if self.counter <= 0:
            return torch.zeros((), device=self.device, dtype=self.dtype)
        return self.kbt * torch.log(
            self.sum_weights.clamp(min=1e-300) / float(self.counter)
        )

    def _cv_tensor(self, cv: Union[float, torch.Tensor]) -> torch.Tensor:
        if isinstance(cv, (int, float)):
            return torch.full(
                (self.ndim,), float(cv), device=self.device, dtype=self.dtype
            )
        t = cv.to(device=self.device, dtype=self.dtype)
        if t.dim() == 0:
            if self.ndim == 1:
                return t.unsqueeze(0)
            raise ValueError(f"Scalar CV but ndim={self.ndim}")
        if t.shape != (self.ndim,):
            raise ValueError(f"CV shape {t.shape} != expected ({self.ndim},)")
        return t

    # ------------------------------------------------------------------
    # Serialization & snapshot delegates
    # ------------------------------------------------------------------

    def save_state(
        self,
        path: Path | str,
        *,
        bias_cv: str | None = None,
        bias_cv_names: list[str] | None = None,
    ) -> None:
        """Serialize full OPES state to JSON."""
        save_bias_state_json(
            self, path, bias_cv=bias_cv, bias_cv_names=bias_cv_names
        )

    @classmethod
    def load_state(
        cls,
        path: Path | str,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float64,
    ) -> "TorchOPESBias":
        """Restore a :class:`TorchOPESBias` from a JSON state file."""
        state = json.loads(Path(path).read_text())
        return cls._load_from_parsed_state(state, device=device, dtype=dtype)

    @classmethod
    def _load_from_parsed_state(
        cls,
        state: dict[str, Any],
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float64,
    ) -> "TorchOPESBias":
        return restore_bias_from_parsed_state(
            cls,
            state,
            device=device,
            dtype=dtype,
            initial_capacity=_INITIAL_CAPACITY,
        )

    def _tensor_to_checkpoint_list(
        self, tensor: torch.Tensor | None
    ) -> list[float] | None:
        return tensor_to_checkpoint_list(tensor)

    def _restore_committed_cvs(self, state: dict[str, Any]) -> None:
        lac = state.get("last_accepted_cv")
        lcc = state.get("last_committed_cv")
        self.last_accepted_cv = (
            torch.tensor(lac, device=self.device, dtype=self.dtype)
            if lac is not None
            else None
        )
        self._last_committed_cv = (
            torch.tensor(lcc, device=self.device, dtype=self.dtype)
            if lcc is not None
            else None
        )

    def reset_kernels(self) -> None:
        """Clear deposited kernels and OPES accumulators while keeping hyperparameters."""
        self.n_kernels = 0
        self._has_kernels = False
        init_sw = float(self.epsilon ** self.bias_prefactor)
        self.sum_weights.fill_(init_sw)
        self.sum_weights2.fill_(init_sw * init_sw)
        if self.no_zed:
            self.sum_weights.fill_(1.0)
            self.sum_weights2.fill_(1.0)
        self.counter = 1
        self._pace_counter = 0
        self.zed.fill_(1.0)
        self.kde_norm = (
            torch.tensor(float(self.counter), device=self.device, dtype=self.dtype)
            if self.explore
            else self.sum_weights.clone()
        )
        self._welford_n = 0
        self._welford_mean.zero_()
        self._welford_m2.zero_()
        self.adaptive_counter = 0
        self.av_cv.zero_()
        self.av_M2.zero_()
        self._av_m2_biasfactor_applied = [False] * self._num_walkers
        self._skip_welford = [False] * self._num_walkers
        self._sigma_0_from_adaptive = False
        self._is_first_step = True
        self._n_merges = 0
        self.work = 0.0
        self.last_accepted_cv = None
        self._last_committed_cv = None

    def state_dict(self) -> dict[str, Any]:
        """Return a checkpoint-serializable OPES state dict."""
        return bias_to_checkpoint_state_dict(self)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore OPES state in place from :meth:`state_dict`."""
        restored = self.__class__.from_state_dict(
            state, device=self.device, dtype=self.dtype
        )
        copy_restored_state_into(self, restored)

    @classmethod
    def from_state_dict(
        cls,
        state: dict[str, Any],
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float64,
    ) -> "TorchOPESBias":
        """Build a :class:`TorchOPESBias` from a :meth:`state_dict` payload."""
        return cls._from_parsed_state(state, device=device, dtype=dtype)

    @classmethod
    def _from_parsed_state(
        cls,
        state: dict[str, Any],
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float64,
    ) -> "TorchOPESBias":
        return cls._load_from_parsed_state(state, device=device, dtype=dtype)

    def snapshot(self) -> "TorchOPESBias":
        """Return a lightweight frozen copy with detached leaf tensors."""
        return snapshot_bias(self)

    def bias_on_grid(
        self,
        cv_min: float,
        cv_max: float,
        n_points: int = 200,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate bias on a 1-D uniform grid (requires ``ndim == 1``)."""
        if self.ndim != 1:
            raise NotImplementedError("bias_on_grid only supported for ndim=1")
        grid = torch.linspace(
            cv_min, cv_max, n_points, device=self.device, dtype=self.dtype
        )
        vals = torch.stack([self.evaluate(grid[i].unsqueeze(0)) for i in range(n_points)])
        return grid, vals

    def __repr__(self) -> str:
        return (
            f"TorchOPESBias(ndim={self.ndim}, n_kernels={self.n_kernels}, "
            f"counter={self.counter}, device={self.device})"
        )
