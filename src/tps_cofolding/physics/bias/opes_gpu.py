"""GPU-native OPES bias matching PLUMED2's OPES_METAD exactly.

All state lives as PyTorch tensors on the target device.  Hot paths avoid
redundant host round-trips where possible; JSON ``save_state`` still moves
buffers to the host.

Equations (identical to PLUMED OPESmetad.cpp):

    P(s)  = (1/W) * sum_i h_i * G(s; c_i, Sigma_i)   [truncated Gaussian KDE]
    V(s)  = bias_prefactor * kT * log(P(s)/Z + epsilon)
    bias_prefactor = 1 - 1/gamma  (convergence)  or  gamma - 1  (explore)
    epsilon        = exp(-barrier / bias_prefactor / kbt)          (default)
    kernel_cutoff  = sqrt(2*barrier/bias_prefactor/kbt)            (convergence default)
                   = sqrt(2*barrier/kbt)                           (explore default)

References
----------
Invernizzi & Parrinello, JPCL 11, 2731 (2020).
PLUMED2 source: third_party/plumed2/src/opes/OPESmetad.cpp

Parity notes (vs PLUMED OPES_METAD / OPES_METAD_EXPLORE)
-------------------------------------------------------
Adaptive sigma uses PLUMED's exponentially-decaying Welford when
``adaptive_sigma=True`` (``SIGMA=ADAPTIVE`` from factory). When
``fixed_sigma`` is set, no Welford accumulation runs on update.
(``counter=1``, ``sum_weights=epsilon**bias_prefactor``), and the first
``update()`` call is skipped.

Multi-walker adaptive σ is **per walker** (PLUMED ``WALKERS_MPI``: one
Welford per rank, shared kernels). ``update_batch`` must not fold all
terminals into one ``av_M2`` — that treats the ensemble diameter as a
time fluctuation and is what collapsed r0 to a single blob kernel.
``notify_walker_discontinuity`` recenters a walker's mean after an
accepted path swap so the jump does not enter ``M2``.

``adaptive_sigma_stride`` (default ``10*pace``, must be ``>= pace``) controls
how often adaptive sigma is refreshed; exposed via factory ``ADAPTIVE_SIGMA_STRIDE``.

``recursive_merge`` (default ``True``) gates recursive kernel merging in
``_add_kernel``; set ``recursive_merge_off: true`` in YAML to disable
(``RECURSIVE_MERGE_OFF``).

``nlist`` with ``nlist_param=(3.0, 0.5)`` and ``nlist_pace_reset`` implements
PLUMED's drift-based kernel neighbor list on the single-point ``evaluate()``
path only; grid/batch KDE still sums all kernels. Legacy ``nlist_distance``
enables NLIST for back-compat.

``dump_plumed_state`` / ``dump_plumed_kernels`` emit PLUMED-compatible
FIELDS, constant/adaptive SET lines, and ``logweight`` columns for
``STATE_RFILE`` restart interop (single-walker).

Multi-walker ``WALKERS_MPI`` is emulated via ``num_walkers`` /
``update_batch`` (no true MPI comms).

Intentional torch-only extensions (not PLUMED-parity targets):
``max_bias_height_kbt``, ``deposition_mode="opescom"``, ``batch_update`` FKC
importance weighting, and multi-walker ``update_batch`` (single ``_update_zed``).
Residual tolerances in parity tests (~1e-4 bias, ~1e-5 kernels) reflect
recursive-merge tie order and float64 host sync boundaries. Long explore streams
can show modest bias-grid drift from PLUMED's incremental ``Zed`` merge bookkeeping
vs torch's full pairwise ``_update_zed`` refresh.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Callable, Literal, Union

import torch

DepositWeightMode = Literal["vanilla", "path_weight", "mbar_live"]
_DEPOSIT_WEIGHT_MODES: frozenset[str] = frozenset({"vanilla", "path_weight", "mbar_live"})

__all__ = [
    "DepositWeightMode",
    "TorchOPESBias",
    "normalize_deposit_weight_mode",
]


def normalize_deposit_weight_mode(value: str | None) -> DepositWeightMode:
    """Return a validated deposition weight mode (default ``vanilla``)."""
    mode = str(value or "vanilla").strip().lower()
    if mode not in _DEPOSIT_WEIGHT_MODES:
        raise ValueError(
            f"deposit_weight_mode must be one of {sorted(_DEPOSIT_WEIGHT_MODES)!r}; got {value!r}",
        )
    return mode  # type: ignore[return-value]

# Maximum log/exp argument before clamping (matches _LOG_OVERFLOW_GUARD in opes.py)
_LOG_OVERFLOW_GUARD = 700.0

# Initial kernel buffer capacity; doubles when full
_INITIAL_CAPACITY = 512


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _ensure_1d(v: Union[float, torch.Tensor, Sequence[float]], ndim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Coerce scalar / 1-D tensor to shape ``(ndim,)`` on ``device``."""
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


def _resize_int_list(values: Sequence[int], n: int, fill: int) -> list[int]:
    """Copy ``values`` into a length-``n`` int list, padding or truncating."""
    out = [int(v) for v in values[:n]]
    if len(out) < n:
        out.extend([int(fill)] * (n - len(out)))
    return out


def _resize_bool_list(values: Sequence[bool], n: int, fill: bool) -> list[bool]:
    """Copy ``values`` into a length-``n`` bool list, padding or truncating."""
    out = [bool(v) for v in values[:n]]
    if len(out) < n:
        out.extend([bool(fill)] * (n - len(out)))
    return out


def _coerce_walker_matrix(
    val: Any,
    *,
    n_walkers: int,
    ndim: int,
    device: torch.device | str,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Load a 1-D (walker 0) or 2-D ``(W, D)`` Welford matrix from a checkpoint."""
    out = torch.zeros(max(1, int(n_walkers)), int(ndim), device=device, dtype=dtype)
    if val is None:
        return out
    tensor = torch.as_tensor(val, dtype=dtype)
    if tensor.numel() == 0:
        return out
    if tensor.ndim == 0:
        out[0] = tensor
        return out
    if tensor.ndim == 1:
        width = min(int(ndim), int(tensor.numel()))
        out[0, :width] = tensor[:width]
        return out
    n_copy = min(int(out.shape[0]), int(tensor.shape[0]))
    width = min(int(ndim), int(tensor.shape[1]))
    out[:n_copy, :width] = tensor[:n_copy, :width]
    return out


def _bring_back_in_pbc(center: torch.Tensor, period: torch.Tensor) -> torch.Tensor:
    """Map periodic CV coordinates into the primary cell (PLUMED bringBackInPbc)."""
    period = period.to(device=center.device, dtype=center.dtype)
    return center - period * torch.round(center / period)


def _apply_min_image(delta: torch.Tensor, period: torch.Tensor) -> torch.Tensor:
    """Shortest-path displacement for periodic CVs, shape-preserving."""
    period = period.to(device=delta.device, dtype=delta.dtype)
    while period.dim() < delta.dim():
        period = period.unsqueeze(0)
    return delta - period * torch.round(delta / period)


def _normalize_cv_batch(cv: torch.Tensor, ndim: int) -> torch.Tensor:
    """Return ``cv`` as shape ``(B, ndim)`` regardless of how it arrives.

    Callers that stack per-sample CVs with ``torch.stack([cv_fn(x[i]) for i])``
    produce shape ``(B,)`` when ``ndim==1`` (a 1-D scalar per sample) or shape
    ``(B, ndim)`` when ``ndim>1``.  A *single* sample with ``ndim>1`` arrives as
    ``(ndim,)``.  This helper disambiguates:

    * ``(B,)`` with ``ndim==1``  → ``(B, 1)``   — B samples, 1 CV dimension
    * ``(ndim,)`` with ``ndim>1`` → ``(1, ndim)`` — 1 sample, ndim CV dimensions
    * ``(B, ndim)`` already      → unchanged
    * anything else              → ``ValueError``
    """
    if cv.dim() == 2:
        return cv
    if cv.dim() == 1:
        if ndim == 1:
            # B scalar CV values packed as (B,) — each is one sample with 1 CV dim.
            return cv.unsqueeze(1)  # (B, 1)
        else:
            # Single sample with ndim CV values packed as (ndim,).
            return cv.unsqueeze(0)  # (1, ndim)
    raise ValueError(
        f"_normalize_cv_batch: expected 1-D or 2-D tensor, got shape {tuple(cv.shape)}"
    )


# ---------------------------------------------------------------------------
# TorchOPESBias
# ---------------------------------------------------------------------------

class TorchOPESBias:
    """GPU-native OPES_METAD bias with pre-allocated tensor kernel buffers.

    Parameters
    ----------
    ndim : int
        Number of CV dimensions.
    kbt : float
        Thermal energy kT (same units as bias potential).
    barrier : float
        Estimated free-energy barrier in kT units.
    biasfactor : float
        Well-tempering factor gamma (> 1, or ``math.inf`` for uniform target).
    epsilon : float or None
        Regularisation in the log.  Default: ``exp(-barrier/bias_prefactor/kbt)``.
    kernel_cutoff : float or None
        Truncation radius in units of sigma.  Default from barrier / gamma (PLUMED).
    compression_threshold : float
        Merge threshold in sigma-normalised distance.  Default: 1.0.
    pace : int
        Deposit a kernel every ``pace`` MC steps.  Default: 1.
    sigma_min : float or Tensor
        Per-dimension lower bound on adaptive sigma.  Default: 0.0.
    sigma_max : float or Tensor
        Per-dimension upper bound on adaptive / merged sigma.  ``0`` disables
        the ceiling.  Without a cap, a runaway Welford estimate on a
        multi-walker r0 bank can produce a single kernel that covers the
        whole CV space.
    fixed_sigma : float or Tensor or None
        If set, use this fixed sigma instead of adaptive widths.
    explore : bool
        If True, use OPES explore mode (``bias_prefactor = gamma - 1``).
    device : torch.device
        Target device for all tensors.
    dtype : torch.dtype
        Floating-point type for kernel arithmetic.  Default: float64 (matches
        PLUMED's double precision).
    capacity : int
        Initial kernel buffer capacity.  Doubles automatically when full.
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
        # Freeze deposits after this MC step (inclusive). None = never freeze.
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

        # ----- bias_prefactor (PLUMED lines 402-414) -----
        if math.isinf(self.biasfactor):
            self.bias_prefactor = 1.0
        else:
            self.bias_prefactor = 1.0 - 1.0 / self.biasfactor
        if self.explore:
            if math.isinf(self.biasfactor):
                raise ValueError("biasfactor=inf is not compatible with explore mode")
            self.bias_prefactor = self.biasfactor - 1.0

        # ----- epsilon (PLUMED line 453) -----
        if epsilon is not None:
            self.epsilon = float(epsilon)
        else:
            self.epsilon = math.exp(-self.barrier / (self.bias_prefactor * self.kbt))

        # ----- kernel_cutoff (PLUMED lines 459-462) -----
        if kernel_cutoff is not None:
            self.kernel_cutoff = float(kernel_cutoff)
        elif self.barrier > 0:
            if self.explore:
                self.kernel_cutoff = math.sqrt(2.0 * self.barrier / self.kbt)
            else:
                self.kernel_cutoff = math.sqrt(2.0 * self.barrier / (self.bias_prefactor * self.kbt))
        else:
            self.kernel_cutoff = math.sqrt(2.0 * 6.5)

        self.cutoff2 = self.kernel_cutoff ** 2
        self.cutoff_value = math.exp(-0.5 * self.cutoff2)

        self.compression_threshold = float(compression_threshold)
        self.threshold2 = self.compression_threshold ** 2
        self.recursive_merge = bool(recursive_merge)
        self.pace = max(1, int(pace))
        self.no_zed = bool(no_zed)
        _valid_deposition_modes = {"standard", "opescom"}
        if deposition_mode not in _valid_deposition_modes:
            raise ValueError(
                f"deposition_mode must be one of {sorted(_valid_deposition_modes)}, "
                f"got {deposition_mode!r}"
            )
        self.deposition_mode: str = deposition_mode
        # Optional kernel height cap from the OPES flooding paper (Invernizzi et al.
        # 2022, arXiv:2208.04942): heights are capped at max_bias_height_kbt * kbt
        # (in adjusted units after sigma_0/sigma ratio scaling) to avoid runaway
        # bias in TS regions with narrow kernels.  None disables the cap.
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
        if cv_period is None:
            self.cv_period: torch.Tensor | None = None
        else:
            self.cv_period = _ensure_1d(cv_period, self.ndim, self.device, self.dtype)

        # ----- fixed_sigma (before sigma_0 scaling) -----
        self.fixed_sigma: torch.Tensor | None = (
            _ensure_1d(fixed_sigma, self.ndim, self.device, self.dtype)
            if fixed_sigma is not None else None
        )
        self.fixed_sigma_no_shrink = bool(fixed_sigma_no_shrink)

        # ----- sigma_0 (PLUMED: explicit SIGMA -> sigma0_; else sqrt(2*barrier/kbt)) -----
        if self.fixed_sigma is not None:
            self.sigma_0 = self.fixed_sigma.clone()
            if self.explore and not math.isinf(self.biasfactor):
                self.sigma_0 = self.sigma_0 * math.sqrt(self.biasfactor)
        else:
            sigma0_val = math.sqrt(2.0 * self.barrier / self.kbt) if self.barrier > 0 else 0.5
            if self.explore and not math.isinf(self.biasfactor):
                sigma0_val *= math.sqrt(self.biasfactor)
            self.sigma_0 = torch.full(
                (self.ndim,), sigma0_val, device=self.device, dtype=self.dtype,
            )

        # ----- sigma_min / sigma_max (max=0 means no ceiling) -----
        self.sigma_min = _ensure_1d(sigma_min, self.ndim, self.device, self.dtype)
        self.sigma_max = _ensure_1d(sigma_max, self.ndim, self.device, self.dtype)

        # ----- adaptive sigma (PLUMED SIGMA=ADAPTIVE; explicit flag from factory) -----
        self.adaptive_sigma = bool(adaptive_sigma)
        if adaptive_sigma_stride is None:
            self.adaptive_sigma_stride = max(self.pace, 10 * self.pace)
        else:
            stride = int(adaptive_sigma_stride)
            if stride < self.pace:
                raise ValueError(
                    f"adaptive_sigma_stride ({stride}) must be >= pace ({self.pace})",
                )
            self.adaptive_sigma_stride = stride
        self._num_walkers = max(1, int(num_walkers))
        self._sigma_0_from_adaptive = False
        self._alloc_adaptive_walker_state(self._num_walkers)

        # Legacy cumulative Welford (unused when adaptive_sigma; kept for state I/O).
        self._welford_n: int = 0
        self._welford_mean = torch.zeros(self.ndim, device=self.device, dtype=self.dtype)
        self._welford_m2 = torch.zeros(self.ndim, device=self.device, dtype=self.dtype)

        # ----- Kernel buffers (pre-allocated, grow by doubling) -----
        self._capacity: int = max(capacity, 16)
        self.centers = torch.zeros(self._capacity, self.ndim, device=self.device, dtype=self.dtype)
        self.sigmas = torch.ones(self._capacity, self.ndim, device=self.device, dtype=self.dtype)
        self.heights = torch.zeros(self._capacity, device=self.device, dtype=self.dtype)
        self.n_kernels: int = 0  # active count; Python int — no sync
        self._has_kernels: bool = False  # cached; True iff n_kernels > 0

        # ----- Scalar accumulators (on device) -----
        # PLUMED: counter_=1, sum_weights_=epsilon^bias_prefactor (OPESmetad.cpp:369,445-446).
        _init_sw = float(self.epsilon ** self.bias_prefactor)
        self.sum_weights = torch.tensor(_init_sw, device=self.device, dtype=self.dtype)
        self.sum_weights2 = torch.tensor(_init_sw * _init_sw, device=self.device, dtype=self.dtype)
        if self.no_zed:
            # PLUMED NO_ZED resets weights to 1 for a gentler initial phase (lines 495-498).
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

        # Last accepted CV value — updated by update() on each accepted TPS step.
        # Used by callers (e.g. _build_tps_rollout_fn, DeferredTPSScoringRollout) to
        # avoid a redundant cv_fn evaluation for OPES importance weight computation.
        # None until the first accepted move deposits a kernel update.
        self.last_accepted_cv: torch.Tensor | None = None
        self._last_committed_cv: torch.Tensor | None = None
        self.saved_bias_cv: str | None = None
        self.saved_bias_cv_names: list[str] | None = None

    @property
    def n_merges(self) -> int:
        """Total number of kernel merge operations performed (public accessor)."""
        return self._n_merges

    @property
    def num_walkers(self) -> int:
        """Walkers that share this kernel bank (PLUMED ``WALKERS_MPI`` count)."""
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
        """Welford sample count. Scalar when ``num_walkers == 1`` (PLUMED)."""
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
        """Allocate per-walker Welford buffers (PLUMED one rank = one walker)."""
        w = max(1, int(n_walkers))
        self.av_cv = torch.zeros(w, self.ndim, device=self.device, dtype=self.dtype)
        self.av_M2 = torch.zeros(w, self.ndim, device=self.device, dtype=self.dtype)
        self._adaptive_counter = [0] * w
        self._av_m2_biasfactor_applied = [False] * w
        self._skip_welford = [False] * w

    def _sync_adaptive_walkers(self) -> None:
        """Grow or shrink per-walker Welford state to ``num_walkers``."""
        w = max(1, int(self._num_walkers))
        d = self.ndim
        old_cv = getattr(self, "av_cv", None)
        if (
            isinstance(old_cv, torch.Tensor)
            and old_cv.ndim == 2
            and int(old_cv.shape[0]) == w
            and int(old_cv.shape[1]) == d
        ):
            self._adaptive_counter = _resize_int_list(
                getattr(self, "_adaptive_counter", []), w, 0,
            )
            self._av_m2_biasfactor_applied = _resize_bool_list(
                getattr(self, "_av_m2_biasfactor_applied", []), w, False,
            )
            self._skip_welford = _resize_bool_list(
                getattr(self, "_skip_welford", []), w, False,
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
        self._adaptive_counter = _resize_int_list(
            getattr(self, "_adaptive_counter", []), w, 0,
        )
        self._av_m2_biasfactor_applied = _resize_bool_list(
            getattr(self, "_av_m2_biasfactor_applied", []), w, False,
        )
        self._skip_welford = _resize_bool_list(
            getattr(self, "_skip_welford", []), w, False,
        )

    def _ensure_walker(self, walker_idx: int) -> int:
        """Return a valid walker slot, growing buffers if ``walker_idx`` is new."""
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
        """Map a CV batch onto walker slots (default: ``range(n_rows)``)."""
        n_rows = int(n_rows)
        if walker_ids is None:
            if self._num_walkers <= 1:
                return [0] * n_rows
            return [min(i, self._num_walkers - 1) for i in range(n_rows)]
        ids = [int(w) for w in walker_ids]
        if len(ids) != n_rows:
            raise ValueError(
                f"walker_ids length {len(ids)} != batch rows {n_rows}",
            )
        if ids:
            need = max(ids) + 1
            if need > self._num_walkers:
                self.num_walkers = need
        return ids

    def _export_av_cv(self) -> torch.Tensor:
        """Walker-0 mean CV (PLUMED single-process STATE)."""
        return self.av_cv[0]

    def _export_av_M2(self) -> torch.Tensor:
        """Walker-0 Welford M2 (PLUMED single-process STATE)."""
        return self.av_M2[0]

    def _export_adaptive_counter(self) -> int:
        """Walker-0 adaptive sample count (PLUMED single-process STATE)."""
        return int(self._adaptive_counter[0])

    @property
    def work_tensor(self) -> torch.Tensor:
        """Accumulated OPES work (0-dim tensor); use :attr:`work` for host float."""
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

    def _rebuild_nlist(self, cv: torch.Tensor) -> None:
        """Rebuild kernel neighbor list around ``cv`` (PLUMED ``updateNlist``)."""
        if self.n_kernels == 0:
            self._nlist_index = None
            return
        c = self._active_centers()
        s = self._active_sigmas()
        norm2 = self._delta_norm2(
            cv.unsqueeze(0), c, s, period=self.cv_period,
        ).squeeze(0)
        reach2 = float(self.nlist_param[0]) * self.cutoff2
        mask = norm2 <= reach2
        indices = torch.nonzero(mask, as_tuple=False).view(-1)
        if indices.numel() == 0:
            self._nlist_index = None
            self._nlist_dev2 = s[-1] ** 2
        else:
            self._nlist_index = indices
            delta_raw = cv.unsqueeze(0) - c[indices]
            if self.cv_period is not None:
                delta_raw = _apply_min_image(delta_raw, self.cv_period)
            dev2 = (delta_raw * delta_raw).mean(dim=0)
            fallback = s[indices[-1]] ** 2
            self._nlist_dev2 = torch.where(dev2 > 0, dev2, fallback)
        self._nlist_center = cv.detach().clone()
        self._nlist_steps = 0
        self._nlist_update = False

    def _maybe_rebuild_nlist(self, cv: torch.Tensor, *, force: bool = False) -> None:
        if not self.nlist or self.n_kernels == 0:
            return
        if force or self._nlist_update or self._nlist_index is None:
            self._rebuild_nlist(cv)
            return
        for dim in range(self.ndim):
            diff = cv[dim] - self._nlist_center[dim]
            if self.cv_period is not None:
                period_i = self.cv_period[dim]
                diff = diff - period_i * torch.round(diff / period_i)
            if float(diff.item()) ** 2 > self.nlist_param[1] * float(
                self._nlist_dev2[dim].item(),
            ):
                self._rebuild_nlist(cv)
                return

    # ------------------------------------------------------------------
    # Buffer management
    # ------------------------------------------------------------------

    def _sync_has_kernels(self) -> None:
        """Refresh cached degenerate guard (no GPU sync)."""
        self._has_kernels = self.n_kernels > 0

    def _grow_if_needed(self) -> None:
        """Double kernel buffers when at capacity."""
        if self.n_kernels >= self._capacity:
            new_cap = self._capacity * 2
            new_c = torch.zeros(new_cap, self.ndim, device=self.device, dtype=self.dtype)
            new_s = torch.ones(new_cap, self.ndim, device=self.device, dtype=self.dtype)
            new_h = torch.zeros(new_cap, device=self.device, dtype=self.dtype)
            new_c[:self._capacity] = self.centers
            new_s[:self._capacity] = self.sigmas
            new_h[:self._capacity] = self.heights
            self.centers = new_c
            self.sigmas = new_s
            self.heights = new_h
            self._capacity = new_cap

    def _active_centers(self) -> torch.Tensor:
        return self.centers[:self.n_kernels]

    def _active_sigmas(self) -> torch.Tensor:
        return self.sigmas[:self.n_kernels]

    def _active_heights(self) -> torch.Tensor:
        return self.heights[:self.n_kernels]

    # ------------------------------------------------------------------
    # KDE evaluation (vectorised over all kernels)
    # ------------------------------------------------------------------

    def _raw_kde(self, cv: torch.Tensor, *, use_nlist: bool = False) -> torch.Tensor:
        """Unnormalised KDE sum at *cv* (shape ``(ndim,)``).

        Vectorised equivalent of PLUMED's ``getProbAndDerivatives``:
        for each of the N active kernels compute the truncated Gaussian,
        mask out kernels outside the cutoff, and sum.

        Returns
        -------
        torch.Tensor
            Scalar tensor on device.
        """
        if self.n_kernels == 0:
            return torch.zeros((), device=self.device, dtype=self.dtype)
        if use_nlist and self.nlist and self._nlist_index is not None:
            idx = self._nlist_index
            c = self.centers[idx]
            s = self.sigmas[idx]
            h = self.heights[idx]
        else:
            c = self._active_centers()   # (N, D)
            s = self._active_sigmas()    # (N, D)
            h = self._active_heights()   # (N,)

        # Normalised squared distance per dimension, shape (N, D)
        delta_raw = cv.unsqueeze(0) - c
        if self.cv_period is not None:
            delta_raw = _apply_min_image(delta_raw, self.cv_period)
        delta = delta_raw / s   # (N, D)
        norm2 = (delta * delta).sum(dim=1)   # (N,)

        # Truncation: set contribution to 0 where norm2 >= cutoff2
        mask = norm2 < self.cutoff2
        gauss = torch.exp(-0.5 * norm2) - self.cutoff_value   # (N,)
        gauss = gauss * mask.to(self.dtype)

        return (h * gauss).sum()

    def _delta_norm2(
        self,
        points: torch.Tensor,
        centers: torch.Tensor,
        sigmas: torch.Tensor,
        *,
        period: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Squared Mahalanobis distance, shape ``(P, N)`` for points ``(P, D)``."""
        delta_raw = points.unsqueeze(1) - centers.unsqueeze(0)
        if period is not None:
            delta_raw = _apply_min_image(delta_raw, period)
        delta = delta_raw / sigmas.unsqueeze(0)
        return (delta * delta).sum(dim=2)

    def _raw_kde_batch(
        self,
        grid_cv: torch.Tensor,
        *,
        period: torch.Tensor | None = None,
        kernel_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Unnormalised truncated KDE sum at each grid point, shape ``(P,)``.

        Parameters
        ----------
        grid_cv
            CV grid of shape ``(P, ndim)`` on device.
        period
            Optional per-dimension period for minimum-image distance.
        kernel_indices
            Optional 1-D int64 indices into active kernels (NLIST); evaluates
            only those kernels when set.
        """
        if self.n_kernels == 0:
            return torch.zeros(
                grid_cv.shape[0], device=self.device, dtype=self.dtype,
            )
        if grid_cv.dim() == 1:
            grid_cv = grid_cv.unsqueeze(0)
        if period is None:
            period = self.cv_period
        if kernel_indices is None and self.nlist_distance is not None:
            kernel_indices = self._nlist_indices_for_grid(grid_cv, self.nlist_distance)
        if kernel_indices is not None:
            c = self.centers[kernel_indices]
            s = self.sigmas[kernel_indices]
            h = self.heights[kernel_indices]
        else:
            c = self._active_centers()
            s = self._active_sigmas()
            h = self._active_heights()
        norm2 = self._delta_norm2(grid_cv, c, s, period=period)
        mask = norm2 < self.cutoff2
        gauss = torch.exp(-0.5 * norm2) - self.cutoff_value
        gauss = gauss * mask.to(self.dtype)
        return (gauss * h.unsqueeze(0)).sum(dim=1)

    def prob_grid(
        self,
        grid_cv: torch.Tensor,
        *,
        period: torch.Tensor | None = None,
        kernel_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``prob(s) = KDE_sum/(Zed*kde_norm) + epsilon`` (PLUMED FES_from_State)."""
        if grid_cv.dim() == 1:
            grid_cv = grid_cv.unsqueeze(0)
        if self.n_kernels == 0 or not self._has_kernels:
            return torch.full(
                (grid_cv.shape[0],),
                self.epsilon,
                device=self.device,
                dtype=self.dtype,
            )
        raw = self._raw_kde_batch(
            grid_cv, period=period, kernel_indices=kernel_indices,
        )
        zed_eff = self.zed * self.kde_norm
        return raw / zed_eff + self.epsilon

    def _nlist_indices_for_grid(
        self,
        grid_cv: torch.Tensor,
        reach_mult: float,
    ) -> torch.Tensor | None:
        """Kernel indices within reach of the CV grid bounding box.

        Disabled: the bounding-box subset was incorrect vs PLUMED NLIST; always
        evaluate the full active kernel set.
        """
        del grid_cv, reach_mult
        return None

    def bias_grid(self, grid_cv: torch.Tensor) -> torch.Tensor:
        """Bias potential ``V(s)`` at each grid point, shape ``(P,)``."""
        if grid_cv.dim() == 1:
            grid_cv = grid_cv.unsqueeze(0)
        if self.n_kernels == 0 or not self._has_kernels:
            return self._epsilon_floor_bias().expand(grid_cv.shape[0])
        raw = self._raw_kde_batch(grid_cv)
        prob = raw / self.kde_norm
        return (
            self.kbt
            * self.bias_prefactor
            * torch.log(prob / self.zed + self.epsilon)
        )

    def fes_state_grid(
        self,
        grid_cv: torch.Tensor,
        *,
        mintozero: bool = True,
        period: torch.Tensor | None = None,
        kernel_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """F/kBT from kernels (PLUMED ``FES_from_State.py``), shape ``(P,)``."""
        prob = self.prob_grid(
            grid_cv, period=period, kernel_indices=kernel_indices,
        )
        sf = self.fes_scale_factor_tensor()
        ref = prob.max() if mintozero else torch.ones((), device=self.device, dtype=self.dtype)
        ref = ref.clamp(min=torch.finfo(self.dtype).tiny)
        return -sf * torch.log(prob / ref)

    def fes_scale_factor_tensor(self) -> torch.Tensor:
        """PLUMED scaling factor as 0-dim tensor (``gamma`` explore, else ``1``)."""
        if self.explore and not math.isinf(self.biasfactor):
            return torch.tensor(
                self.biasfactor, device=self.device, dtype=self.dtype,
            )
        return torch.ones((), device=self.device, dtype=self.dtype)

    def _epsilon_floor_bias(self) -> torch.Tensor:
        """Bias when no kernels are deposited (PLUMED: log(prob/Z + epsilon) with prob=0)."""
        eps_t = torch.tensor(self.epsilon, device=self.device, dtype=self.dtype)
        return self.kbt * self.bias_prefactor * torch.log(eps_t)

    def batch_evaluate(self, cv_batch: torch.Tensor) -> torch.Tensor:
        """Evaluate ``V(cv)`` for a batch of CVs; returns shape ``(B,)``.

        Accepts ``cv_batch`` as ``(B, ndim)`` or ``(B,)`` when ``ndim==1``.
        """
        cv_batch = _normalize_cv_batch(cv_batch, self.ndim)
        if self.n_kernels == 0 or not self._has_kernels:
            return self._epsilon_floor_bias().expand(cv_batch.shape[0])
        raw = self._raw_kde_batch(cv_batch)
        prob = raw / self.kde_norm
        return (
            self.kbt
            * self.bias_prefactor
            * torch.log(prob / self.zed + self.epsilon)
        )

    def evaluate(self, cv: Union[float, torch.Tensor]) -> torch.Tensor:
        """Bias potential V(cv) as a scalar tensor on device."""
        cv_t = self._cv_tensor(cv)
        if not torch.isfinite(cv_t).all():
            return torch.zeros((), device=self.device, dtype=self.dtype)
        if not self._has_kernels:
            return self._epsilon_floor_bias()

        if self.nlist:
            self._nlist_steps += 1
            self._maybe_rebuild_nlist(cv_t)

        prob = self._raw_kde(cv_t, use_nlist=self.nlist) / self.kde_norm
        val = self.kbt * self.bias_prefactor * torch.log(prob / self.zed + self.epsilon)
        return val

    def evaluate_batch(self, cv: torch.Tensor) -> torch.Tensor:
        """Bias potential at ``(P, ndim)`` CVs, shape ``(P,)``."""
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
        """Return ``exp(-(V_new - V_old) / kbt)`` as a scalar tensor on device.

        Returns 1.0 when no kernels are deposited or CVs are non-finite.
        """
        if not self._has_kernels:
            return torch.ones((), device=self.device, dtype=self.dtype)
        cv_old_t = self._cv_tensor(cv_old)
        cv_new_t = self._cv_tensor(cv_new)
        if not (torch.isfinite(cv_old_t).all() and torch.isfinite(cv_new_t).all()):
            return torch.ones((), device=self.device, dtype=self.dtype)
        v_old = self.evaluate(cv_old_t)
        v_new = self.evaluate(cv_new_t)
        exponent = -(v_new - v_old) / self.kbt
        exponent = exponent.clamp(-_LOG_OVERFLOW_GUARD, _LOG_OVERFLOW_GUARD)
        return torch.exp(exponent)

    def compute_acceptance_factor_batch(
        self,
        cv_old: torch.Tensor,
        cv_new: torch.Tensor,
    ) -> torch.Tensor:
        """Batched ``exp(-(V_new - V_old)/kbt)`` for ``(R, D)`` walker CVs.

        Returns a ``(R,)`` tensor on device. Mirrors the single-point
        :meth:`compute_acceptance_factor` math (``prob = KDE/kde_norm``;
        ``V = kbt*prefactor*log(prob/zed + epsilon)``) but evaluates all R
        walkers in two batched KDE passes instead of ``2R`` scalar calls, so a
        multi-walker step does not serialize the OPES evaluation. Walkers with
        non-finite CVs get factor 1.0 (rejected downstream only by Metropolis).
        """
        old = cv_old.to(device=self.device, dtype=self.dtype)
        new = cv_new.to(device=self.device, dtype=self.dtype)
        if old.dim() == 1:
            old = old.unsqueeze(1)
        if new.dim() == 1:
            new = new.unsqueeze(1)
        n = old.shape[0]
        if not self._has_kernels:
            return torch.ones(n, device=self.device, dtype=self.dtype)
        prob_old = self._raw_kde_batch(old) / self.kde_norm
        prob_new = self._raw_kde_batch(new) / self.kde_norm
        v_old = self.kbt * self.bias_prefactor * torch.log(prob_old / self.zed + self.epsilon)
        v_new = self.kbt * self.bias_prefactor * torch.log(prob_new / self.zed + self.epsilon)
        exponent = (-(v_new - v_old) / self.kbt).clamp(
            -_LOG_OVERFLOW_GUARD, _LOG_OVERFLOW_GUARD
        )
        factor = torch.exp(exponent)
        finite = torch.isfinite(old).all(dim=1) & torch.isfinite(new).all(dim=1)
        return torch.where(finite, factor, torch.ones_like(factor))

    # ------------------------------------------------------------------
    # Welford online variance (adaptive sigma)
    # ------------------------------------------------------------------

    def _welford_update(self, cv: torch.Tensor) -> None:
        """Legacy cumulative Welford (fixed-sigma Silverman path only)."""
        self._welford_n += 1
        delta = cv - self._welford_mean
        self._welford_mean.add_(delta / self._welford_n)
        delta2 = cv - self._welford_mean
        self._welford_m2.add_(delta * delta2)

    def _adaptive_sigma_update(
        self,
        cv: torch.Tensor,
        walker_idx: int = 0,
    ) -> None:
        """Exponentially-decaying Welford (PLUMED OPESmetad.cpp:988-1000).

        Each walker (PLUMED MPI rank) has its own ``av_cv`` / ``av_M2``. After
        an accepted path swap, ``_skip_welford[w]`` recenters the mean on the
        incoming CV and does not add the jump to ``M2``.
        """
        w = self._ensure_walker(walker_idx)
        if self._skip_welford[w]:
            self.av_cv[w] = cv
            self._skip_welford[w] = False
            return
        self._adaptive_counter[w] += 1
        tau = min(self._adaptive_counter[w], self.adaptive_sigma_stride)
        tau_t = torch.tensor(float(tau), device=self.device, dtype=self.dtype)
        for i in range(self.ndim):
            diff_i = cv[i] - self.av_cv[w, i]
            if self.cv_period is not None:
                period_i = self.cv_period[i]
                diff_i = diff_i - period_i * torch.round(diff_i / period_i)
            self.av_cv[w, i] = self.av_cv[w, i] + diff_i / tau_t
            diff2_i = cv[i] - self.av_cv[w, i]
            if self.cv_period is not None:
                period_i = self.cv_period[i]
                diff2_i = diff2_i - period_i * torch.round(diff2_i / period_i)
            self.av_M2[w, i] = self.av_M2[w, i] + diff_i * diff2_i

    def notify_walker_discontinuity(self, walker_idx: int = 0) -> None:
        """Skip the next Welford increment for ``walker_idx`` (path swap).

        The following :meth:`_adaptive_sigma_update` recenters ``av_cv`` on the
        incoming CV and does not add the jump to ``av_M2``. Adaptive counter
        and warmup status are unchanged, so deposits do not re-block.
        """
        w = self._ensure_walker(walker_idx)
        self._skip_welford[w] = True

    def _adaptive_warmup_blocks_deposit(self) -> bool:
        """True when PLUMED skips deposition during adaptive sigma warmup."""
        if not self.adaptive_sigma or self.counter != 1:
            return False
        return any(
            count < self.adaptive_sigma_stride for count in self._adaptive_counter
        )

    def _apply_sigma_floor(self, sigma: torch.Tensor) -> torch.Tensor:
        """Clamp kernel width to ``[sigma_min, sigma_max]`` (max=0: no ceiling)."""
        out = torch.clamp(sigma, min=1e-6)
        if bool((self.sigma_min > 0).any().item()):
            out = torch.maximum(out, self.sigma_min)
        if bool((self.sigma_max > 0).any().item()):
            out = torch.minimum(out, self.sigma_max)
        return out

    def _silverman_rescale(self, sigma: torch.Tensor) -> torch.Tensor:
        """Silverman bandwidth rescaling (PLUMED OPESmetad.cpp:1081-1092)."""
        if self.explore:
            size = torch.tensor(
                float(self.counter) if self.counter > 0 else 1.0,
                device=sigma.device,
                dtype=sigma.dtype,
            )
        else:
            sw = self.sum_weights
            sw2 = self.sum_weights2
            size = ((1.0 + sw) ** 2) / (1.0 + sw2).clamp(min=1e-300)
        d = torch.as_tensor(float(self.ndim), device=sigma.device, dtype=sigma.dtype)
        s_rescale = (size.clamp(min=1e-300) * (d + 2.0) / 4.0).pow(-1.0 / (4.0 + d))
        return self._apply_sigma_floor(sigma * s_rescale)

    def _deposition_sigma(self, walker_idx: int = 0) -> torch.Tensor:
        """Kernel width at deposit time (PLUMED OPESmetad.cpp:1044-1092)."""
        if self.fixed_sigma is not None:
            sigma = self._apply_sigma_floor(self.sigma_0.clone())
            if self.fixed_sigma_no_shrink:
                return sigma
            return self._silverman_rescale(sigma)

        if self.adaptive_sigma:
            w = self._ensure_walker(walker_idx)
            factor = 1.0 if self.explore else float(self.biasfactor)
            factor_t = torch.tensor(factor, device=self.device, dtype=self.dtype)
            bf_t = torch.tensor(float(self.biasfactor), device=self.device, dtype=self.dtype)
            denom = torch.tensor(
                float(max(self._adaptive_counter[w], 1)),
                device=self.device,
                dtype=self.dtype,
            )
            if self.counter > 1 and not self._av_m2_biasfactor_applied[w]:
                # PLUMED OPESmetad.cpp:1047-1056 — first deposit scales av_M2 by
                # biasfactor even in explore mode (factor=1 for sigma divisor).
                self.av_M2[w] = self.av_M2[w] * bf_t
                self._av_m2_biasfactor_applied[w] = True
                if not self._sigma_0_from_adaptive:
                    variance0 = (self.av_M2[w] / denom / factor_t).clamp(min=1e-12)
                    self.sigma_0 = self._apply_sigma_floor(torch.sqrt(variance0))
                    self._sigma_0_from_adaptive = True
            variance = (self.av_M2[w] / denom / factor_t).clamp(min=1e-12)
            sigma = self._apply_sigma_floor(torch.sqrt(variance))
            if self.fixed_sigma_no_shrink:
                return sigma
            return self._silverman_rescale(sigma)

        if self._welford_n < 2:
            sigma = self._silverman_rescale(self.sigma_0.clone())
            if self.fixed_sigma_no_shrink:
                return self._apply_sigma_floor(self.sigma_0.clone())
            return sigma
        variance = (self._welford_m2 / self._welford_n).clamp(min=1e-12)
        sigma = torch.sqrt(variance)
        if self.fixed_sigma_no_shrink:
            return self._apply_sigma_floor(sigma)
        return self._silverman_rescale(sigma)

    def _current_sigma(self) -> torch.Tensor:
        """Current per-dimension kernel width (delegates to deposition sigma)."""
        return self._deposition_sigma()

    # ------------------------------------------------------------------
    # Kernel management
    # ------------------------------------------------------------------

    def _find_mergeable(self, center: torch.Tensor, sigma: torch.Tensor) -> int:
        """Return index of closest mergeable kernel, or -1 if none.

        Batched Mahalanobis distance using the **target** kernel's sigma
        (matches PLUMED getMergeableKernel, lines 1390-1430).

        Sync budget: **1 host sync** per call -- ``torch.min(dim=0)`` fetches
        both the minimum value and its index in a single D2H transfer, so we
        never need a second ``.item()`` to gate on "any below threshold?".
        The `below.any()` guard is merged into ``torch.where`` so no separate
        ``.any()`` sync is needed either.
        """
        if self.n_kernels == 0:
            return -1
        c = self._active_centers()   # (N, D)
        s = self._active_sigmas()    # (N, D)
        norm2 = self._delta_norm2(
            center.unsqueeze(0), c, s, period=self.cv_period,
        ).squeeze(0)
        # Mask entries above threshold with inf, then take the joint (value, index)
        # minimum in one GPU kernel; a single .cpu().tolist() covers both "any below?"
        # and "which one?" without a second sync.
        _inf = torch.full_like(norm2, float("inf"))
        norm2_masked = torch.where(norm2 < self.threshold2, norm2, _inf)
        min_val_t, min_idx_t = norm2_masked.min(dim=0)
        val, idx = torch.stack([min_val_t, min_idx_t.float()]).cpu().tolist()  # 1 sync
        return int(idx) if val < float("inf") else -1

    def _merge_kernel_at(
        self,
        idx: int,
        new_center: torch.Tensor,
        new_sigma: torch.Tensor,
        new_height: torch.Tensor | float,
    ) -> None:
        """Height-weighted merge of (new_center, new_sigma, new_height) into kernels[idx].

        Matches PLUMED mergeKernels (lines 1693-1712).

        Sync budget: **1 `.item()`** per call for the `total_h <= 0` guard.
        This is unavoidable because we need a Python bool to short-circuit
        the tensor writes below.
        """
        old_h = self.heights[idx]
        nh = (
            new_height
            if isinstance(new_height, torch.Tensor)
            else torch.as_tensor(
                float(new_height),
                device=old_h.device,
                dtype=old_h.dtype,
            )
        )
        total_h = old_h + nh
        if total_h.item() <= 0:  # intentional sync: guard against degenerate merge
            return

        old_c = self.centers[idx].clone()   # (D,)
        old_s = self.sigmas[idx].clone()    # (D,)
        w_old = old_h / total_h
        w_new = nh / total_h

        if self.cv_period is not None:
            delta = _apply_min_image(old_c - new_center, self.cv_period)
            old_c = new_center + delta

        merged_c = (old_h * old_c + nh * new_center) / total_h
        ss_k1 = old_h * (old_s ** 2 + old_c ** 2)
        ss_k2 = nh * (new_sigma ** 2 + new_center ** 2)
        merged_var = (ss_k1 + ss_k2) / total_h - merged_c ** 2
        merged_s = self._apply_sigma_floor(torch.sqrt(merged_var.clamp(min=1e-32)))

        if self.cv_period is not None:
            merged_c = _bring_back_in_pbc(merged_c, self.cv_period)

        self.centers[idx] = merged_c
        self.sigmas[idx] = merged_s
        self.heights[idx] = total_h
        self._n_merges += 1

    def _add_kernel(
        self,
        center: torch.Tensor,
        sigma: torch.Tensor,
        height: Union[float, torch.Tensor],
    ) -> None:
        """Add a kernel with recursive merging (matches PLUMED addKernel + recursive_merge_).

        After the initial merge, keep checking whether the merged kernel is
        itself within threshold of another kernel and merge again.
        """
        h_val = (
            height
            if isinstance(height, torch.Tensor)
            else torch.as_tensor(
                float(height), device=self.device, dtype=self.dtype,
            )
        )
        merge_idx = self._find_mergeable(center, sigma)
        if merge_idx == -1:
            self._grow_if_needed()
            self.centers[self.n_kernels] = center
            self.sigmas[self.n_kernels] = self._apply_sigma_floor(sigma)
            self.heights[self.n_kernels] = h_val
            self.n_kernels += 1
            self._sync_has_kernels()
            return

        # First merge
        self._merge_kernel_at(merge_idx, center, sigma, h_val)

        # Recursive merges (PLUMED recursive_merge_ = true by default)
        if not self.recursive_merge:
            return
        while True:
            merged_c = self.centers[merge_idx]
            merged_s = self.sigmas[merge_idx]

            # Search among all kernels except the merged one itself
            if self.n_kernels <= 1:
                break

            c = self._active_centers()   # (N, D)
            s = self._active_sigmas()    # (N, D)
            norm2 = self._delta_norm2(
                merged_c.unsqueeze(0), c, s, period=self.cv_period,
            ).squeeze(0)
            # Exclude self and entries above threshold with inf; use min(dim=0)
            # to fetch value + index in a single D2H transfer (same pattern as
            # _find_mergeable) -- no second sync for the "any below?" guard.
            norm2[merge_idx] = float("inf")
            _inf = torch.full_like(norm2, float("inf"))
            norm2_masked = torch.where(norm2 < self.threshold2, norm2, _inf)
            min_val_t, min_idx_t = norm2_masked.min(dim=0)
            next_val, next_idx_raw = torch.stack([min_val_t, min_idx_t.float()]).cpu().tolist()  # 1 sync
            if next_val >= float("inf"):
                break
            next_idx = int(next_idx_raw)

            # Merge into lower index, remove higher index
            taker = min(merge_idx, next_idx)
            giver = max(merge_idx, next_idx)
            giver_c = self.centers[giver].clone()
            giver_s = self.sigmas[giver].clone()
            giver_h = self.heights[giver]
            self._merge_kernel_at(taker, giver_c, giver_s, giver_h)

            # Remove giver by swapping with last and shrinking
            last = self.n_kernels - 1
            if giver != last:
                self.centers[giver] = self.centers[last]
                self.sigmas[giver] = self.sigmas[last]
                self.heights[giver] = self.heights[last]
            self.n_kernels -= 1
            self._sync_has_kernels()
            merge_idx = taker

    # ------------------------------------------------------------------
    # Zed update
    # ------------------------------------------------------------------

    def _update_zed(self) -> None:
        """Z = mean of P(c_i) over kernel centers (PLUMED lines 1175-1228).

        Always a full, batched O(N^2) recompute over the active kernels. An
        earlier incremental ``delta_kernels_``-style update (PLUMED's own
        scheme for cheaply patching Z after a single deposit) was replaced
        outright: profiling and a same-step brute-force cross-check both
        showed it (a) previously ran as a per-kernel Python ``.item()`` loop
        -- the deposit-phase host-sync storm that stalled MW rounds at
        6-10 minutes -- and (b) silently drifts from the true O(N^2) value
        whenever a deposit merges into an existing kernel (the merged
        kernel's *old* row is read from the just-mutated, already-merged
        array instead of its pre-merge state). A full recompute is exact by
        construction and, at the kernel counts this bias runs with, cheap
        enough on GPU that the extra accuracy is free.
        """
        n = self.n_kernels
        if n == 0 or not self._has_kernels:
            self.zed = torch.ones((), device=self.device, dtype=self.dtype)
            return
        if self.no_zed:
            return

        c = self._active_centers()   # (N, D)
        s = self._active_sigmas()    # (N, D)
        h = self._active_heights()   # (N,)

        c_i = c.unsqueeze(1)    # (N, 1, D)
        c_j = c.unsqueeze(0)    # (1, N, D)
        s_j = s.unsqueeze(0)    # (1, N, D)
        delta_raw = c_i - c_j
        if self.cv_period is not None:
            delta_raw = _apply_min_image(delta_raw, self.cv_period)
        delta = delta_raw / s_j   # (N, N, D)
        norm2 = (delta * delta).sum(dim=2)   # (N, N)

        mask = (norm2 < self.cutoff2).to(self.dtype)
        gauss = (torch.exp(-0.5 * norm2) - self.cutoff_value) * mask   # (N, N)
        prob_at_centers = (gauss * h.unsqueeze(0)).sum(dim=1)   # (N,)
        sum_uprob = prob_at_centers.sum()

        self.zed = sum_uprob / self.kde_norm / n

    # ------------------------------------------------------------------
    # Kernel height
    # ------------------------------------------------------------------

    def _compute_deposit_weight(self, cv: torch.Tensor) -> torch.Tensor:
        """Weight added to ``sum_weights`` (``exp(V/kT)``; PLUMED ``log_weight``)."""
        if self.n_kernels == 0:
            v = self._epsilon_floor_bias()
        else:
            v = self.evaluate(cv)
        log_w = (v / self.kbt).clamp(-_LOG_OVERFLOW_GUARD, _LOG_OVERFLOW_GUARD)
        if self.extra_bias_fn is not None:
            log_w = log_w + float(self.extra_bias_fn(cv))
        return torch.exp(log_w)

    def _kernel_height_before_sigma_ratio(self, cv: torch.Tensor) -> torch.Tensor:
        """Kernel height before ``sigma_0/sigma`` scaling (1 in explore, else weight)."""
        if self.explore:
            return torch.ones((), device=self.device, dtype=self.dtype)
        return self._compute_deposit_weight(cv)

    def _compute_height(self, cv: torch.Tensor) -> torch.Tensor:
        """Legacy alias for deposit weight (metad) or unit height (explore)."""
        return self._kernel_height_before_sigma_ratio(cv)

    # ------------------------------------------------------------------
    # Main update
    # ------------------------------------------------------------------

    def _increment_counter_on_deposit(self, n_deposited: int = 1) -> None:
        """Advance OPES counter after kernel deposition (PLUMED multi-walker)."""
        if self.num_walkers > 1:
            self.counter += self.num_walkers
        else:
            self.counter += n_deposited

    def _weighted_explore_deposit(self) -> bool:
        """True when explore deposits carry explicit path/MBAR importance heights."""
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
        """Deposit one kernel at ``cv`` and refresh Zed / work.

        ``height_scale`` may be a 0-dim device tensor (e.g. one row of a
        batched ``height_scales`` vector): it is used directly in tensor
        arithmetic and never forced through ``.item()``/``float()`` here, so
        a caller looping over walkers can pass ``height_scales[i]`` without
        a per-row host sync.
        """
        weighted_explore = self._weighted_explore_deposit()
        height_scale_t = (
            height_scale
            if isinstance(height_scale, torch.Tensor)
            else torch.as_tensor(float(height_scale), device=self.device, dtype=self.dtype)
        )
        # Path/MBAR explore heights are the importance scales themselves. Do
        # *not* fold PLUMED ``exp(V/kT)`` into ``sum_weights``/``kde_norm``:
        # mid-batch ``kde_norm = sum_weights`` with a stale Zed collapses the
        # norm after the first deposit and the next walker hits exp(700).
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
        ratio = self.sigma_0 / sigma.clamp(min=1e-300)
        height_adjusted = kernel_height * ratio.prod()
        if self.max_bias_height_kbt is not None:
            height_adjusted = height_adjusted.clamp(
                max=self.max_bias_height_kbt * self.kbt,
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
        """Deposit a kernel every ``pace`` steps and update the bias.

        Called once per proposal-move (kMC) tick, whether or not the move
        was accepted -- ``mc_step`` is the proposal-move counter, and
        ``self.pace`` therefore subsamples deposits in proposal-move time,
        matching PLUMED's own step-based ``PACE``.

        Parameters
        ----------
        cv_committed
            CV value of the chain's committed state this tick: the new path
            if the proposal was accepted, else the held old path (scalar or
            ``(D,)`` tensor on device).
        mc_step
            Current proposal-move (kMC) step number (1-indexed).
        height_scale
            Optional multiplicative scale on the kernel height (e.g. < 1 for
            down-weighting noisy proposals).
        """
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
        """Deposit kernels for ``R`` walkers with a single ``_update_zed`` pass.

        Mirrors ``R`` sequential :meth:`update` calls on ``(R, D)`` committed
        CVs. In explore mode (height=1) results match the per-walker loop
        exactly; in metad mode all walkers use the pre-step bias when computing
        kernel heights (standard multiple-walker OPES semantics).

        When ``height_scales`` is set (shape ``(R,)``), row ``i`` uses that scale
        instead of the scalar ``height_scale`` (path/MBAR weighted explore).
        ``walker_ids`` selects the per-walker Welford row for each CV; default
        is ``range(R)``.
        """
        if cv_committed.ndim == 1:
            scale = height_scale
            if height_scales is not None and int(height_scales.numel()) >= 1:
                scale = float(height_scales.reshape(-1)[0].item())
            wid = 0
            if walker_ids is not None and len(list(walker_ids)) >= 1:
                wid = int(list(walker_ids)[0])
            self.update(
                cv_committed, mc_step, height_scale=scale, walker_idx=wid,
            )
            return

        if self._is_first_step:
            self._is_first_step = False
            return

        if self.update_until is not None and int(mc_step) > int(self.update_until):
            return

        ids = self._normalize_walker_ids(int(cv_committed.shape[0]), walker_ids)
        cv_all = cv_committed.to(device=self.device, dtype=self.dtype)
        finite_list = torch.isfinite(cv_all).all(dim=1).tolist()   # 1 sync

        deposit = mc_step % self.pace == 0

        # Per-walker adaptive σ: finish every walker's Welford for this step
        # before the warmup check. ``_adaptive_warmup_blocks_deposit`` is
        # ``any(count < stride)``; incrementing ``counter`` first would skip
        # warmup (``counter != 1``) and the first deposit would miss walkers
        # that have not yet reached stride.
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

        # Shared Welford (not adaptive) is interleaved with each deposit
        # below. Updating every walker's CV first inflates σ and merges
        # kernels that sequential ``update()`` would keep separate.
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

    def evaluate_with_grad(
        self,
        coords: torch.Tensor,
        cv_fn: Callable,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute bias V(s(x)) and its gradient wrt atom coordinates.

        Parameters
        ----------
        coords : Tensor, shape (M, 3) or (B, M, 3)
            Atom coordinates.
        cv_fn : Callable
            Collective variable ``(M, 3) -> (ndim,)`` or batched
            ``(B, M, 3) -> (B, ndim)``. Must be differentiable (no
            ``torch.no_grad()`` inside).

        Returns
        -------
        V : Tensor
            Scalar for a single frame, or ``(B,)`` when ``cv_fn`` returns
            a batch of CVs. Uses the vectorized KDE (``evaluate_batch``)
            so a replica batch stays one GPU launch.
        grad_coords : Tensor, same shape as coords
        """
        if self.n_kernels == 0 or not self._has_kernels:
            zero = torch.zeros((), device=self.device, dtype=self.dtype)
            return zero, torch.zeros_like(coords, dtype=self.dtype)
        x = coords.detach().requires_grad_(True)
        cv = cv_fn(x)
        if cv.ndim >= 2:
            V = self.evaluate_batch(cv)
            if not V.requires_grad:
                return V.detach(), torch.zeros_like(coords, dtype=self.dtype)
            grad = torch.autograd.grad(
                V,
                x,
                grad_outputs=torch.ones_like(V),
                create_graph=False,
            )[0]
            return V.detach(), grad.detach()
        V = self.evaluate(cv)
        if not V.requires_grad:
            # V evaluated to a constant (e.g. non-finite cv guard hit)
            return V.detach(), torch.zeros_like(coords, dtype=self.dtype)
        grad = torch.autograd.grad(V, x, create_graph=False)[0]
        return V.detach(), grad.detach()

    def batch_evaluate_with_grad(
        self,
        coords_batch: torch.Tensor,
        cv_fn: Callable,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Batched version of :meth:`evaluate_with_grad`.

        Parameters
        ----------
        coords_batch : Tensor, shape (B, M, 3)
        cv_fn : Callable
            Collective variable ``(B, M, 3) -> (B, ndim)`` (preferred) or
            single-frame ``(M, 3) -> (ndim,)``.

        Returns
        -------
        V_batch : Tensor (B,)
        grad_batch : Tensor (B, M, 3)
        """
        V, g = self.evaluate_with_grad(coords_batch, cv_fn)
        if V.ndim == 1 and int(V.shape[0]) == int(coords_batch.shape[0]):
            return V, g
        V_list, grad_list = [], []
        for i in range(int(coords_batch.shape[0])):
            V_i, g_i = self.evaluate_with_grad(coords_batch[i], cv_fn)
            V_list.append(V_i)
            grad_list.append(g_i)
        return torch.stack(V_list), torch.stack(grad_list)

    def batch_update(
        self,
        cv_values: torch.Tensor,
        weights: torch.Tensor,
        base_height: float = 1.0,
    ) -> None:
        """Deposit kernels for a batch of FKC/TPS samples.

        Kernel deposition follows PLUMED ``OPESmetad.cpp`` semantics:

        - **Pace** (fix): ``self.pace`` subsamples deposits — only every
          ``pace``-th finite sample (tracked across calls via
          ``_pace_counter``) triggers a deposit.
        - **Sequential V evaluation** (fix 0B): the well-tempered scale
          ``exp(V(s_i)/kT)`` is evaluated from the *current* bias state
          inside the loop, so sample ``i`` sees kernels from samples
          ``0..i-1`` already deposited.
        - **Correct WT denominator** (fix 0A): ``denom = kT``, not
          ``(gamma-1)*kT``.  The factor ``gamma-1`` is already encoded in
          ``bias_prefactor``; applying it again in the exponential
          double-counted the dampening.
        - **OPESCOM mode** (1C): ``deposition_mode="opescom"`` always
          applies FKC/TPS importance weights *and* well-tempered dampening,
          regardless of ``self.explore``.  This follows Ray et al. JCTC
          2024 combined target distribution.
        - **Counter order** (fix 0C): ``self.counter`` is incremented
          *before* ``_current_sigma()`` is called, matching PLUMED's order
          where the step counter advances at the start of each deposit.

        Parameters
        ----------
        cv_values : Tensor (B, ndim) or (B,) when ndim==1
            CV values of the terminal structures from one FKC/TPS outer round.
        weights : Tensor (B,)
            Normalized FKC/TPS importance weights (renormalized internally).
        base_height : float
            Base kernel height before importance weighting.
        """
        cv_values = _normalize_cv_batch(cv_values, self.ndim)
        cv_values = cv_values.to(device=self.device, dtype=self.dtype)
        weights = weights.to(device=self.device, dtype=self.dtype)
        B = cv_values.shape[0]
        if B == 0:
            return

        w_sum = weights.sum().clamp(min=1e-12)
        w_norm = weights / w_sum
        finite = torch.isfinite(cv_values).all(dim=1)
        if not finite.any():
            return

        use_opescom = self.deposition_mode == "opescom"
        apply_weights = use_opescom or (not self.explore)

        deposited = 0
        for i in range(B):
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
            # Flooding paper height cap: prevent runaway bias at TS regions.
            if self.max_bias_height_kbt is not None:
                height_adjusted = height_adjusted.clamp(
                    max=self.max_bias_height_kbt * self.kbt
                )
            self._add_kernel(cv, sigma, height_adjusted)
            deposited += 1

        if deposited > 0:
            self._update_zed()

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def n_effective(self) -> torch.Tensor:
        """Effective sample size (0-dim tensor); ``float(n_effective)`` for host logging."""
        sw2 = self.sum_weights2
        sw = self.sum_weights
        cnt = torch.tensor(float(self.counter), device=self.device, dtype=self.dtype)
        return torch.where(
            sw2 > 0,
            ((1.0 + sw) ** 2) / (1.0 + sw2),
            cnt,
        )

    @property
    def rct(self) -> torch.Tensor:
        """Reweighting factor c(t) = kT * log(sum_weights / counter); 0-dim tensor."""
        if self.counter <= 0:
            return torch.zeros((), device=self.device, dtype=self.dtype)
        sw = self.sum_weights
        return self.kbt * torch.log(sw.clamp(min=1e-300) / float(self.counter))

    # ------------------------------------------------------------------
    # CV coercion
    # ------------------------------------------------------------------

    def _cv_tensor(self, cv: Union[float, torch.Tensor]) -> torch.Tensor:
        """Coerce float / tensor to ``(ndim,)`` on device."""
        if isinstance(cv, (int, float)):
            return torch.full((self.ndim,), float(cv), device=self.device, dtype=self.dtype)
        t = cv.to(device=self.device, dtype=self.dtype)
        if t.dim() == 0:
            if self.ndim == 1:
                return t.unsqueeze(0)
            raise ValueError(f"Scalar CV but ndim={self.ndim}")
        if t.shape != (self.ndim,):
            raise ValueError(f"CV shape {t.shape} != expected ({self.ndim},)")
        return t

    # ------------------------------------------------------------------
    # Serialization (JSON-compatible; same schema as OPESBias.save_state)
    # ------------------------------------------------------------------

    def save_state(
        self,
        path: Path | str,
        *,
        bias_cv: str | None = None,
        bias_cv_names: list[str] | None = None,
    ) -> None:
        """Serialize full OPES state to JSON for restart / interop with OPESBias."""
        c = self._active_centers().cpu().tolist()
        s = self._active_sigmas().cpu().tolist()
        h = self._active_heights().cpu().tolist()
        state = {
            "ndim": self.ndim,
            "kbt": self.kbt,
            "barrier": self.barrier,
            "biasfactor": self.biasfactor if not math.isinf(self.biasfactor) else "inf",
            "epsilon": self.epsilon,
            "kernel_cutoff": self.kernel_cutoff,
            "compression_threshold": self.compression_threshold,
            "recursive_merge": self.recursive_merge,
            "pace": self.pace,
            "update_until": self.update_until,
            "sigma_min": self.sigma_min.cpu().tolist(),
            "sigma_max": self.sigma_max.cpu().tolist(),
            "fixed_sigma": self.fixed_sigma.cpu().tolist() if self.fixed_sigma is not None else None,
            "fixed_sigma_no_shrink": self.fixed_sigma_no_shrink,
            "adaptive_counter": list(self._adaptive_counter),
            "adaptive_sigma_stride": self.adaptive_sigma_stride,
            "av_cv": self.av_cv.cpu().tolist(),
            "av_M2": self.av_M2.cpu().tolist(),
            "av_m2_biasfactor_applied": list(self._av_m2_biasfactor_applied),
            "skip_welford": list(self._skip_welford),
            "sigma_0_from_adaptive": bool(self._sigma_0_from_adaptive),
            "explore": self.explore,
            "deposition_mode": self.deposition_mode,
            "max_bias_height_kbt": self.max_bias_height_kbt,
            "no_zed": self.no_zed,
            "cv_period": (
                self.cv_period.detach().cpu().tolist()
                if self.cv_period is not None else None
            ),
            "nlist_distance": self.nlist_distance,
            "nlist": self.nlist,
            "nlist_param": list(self.nlist_param),
            "nlist_pace_reset": self.nlist_pace_reset,
            "bias_prefactor": self.bias_prefactor,
            "sigma_0": self.sigma_0.cpu().tolist(),
            "sum_weights": float(self.sum_weights.item()),
            "sum_weights2": float(self.sum_weights2.item()),
            "counter": self.counter,
            "pace_counter": self._pace_counter,
            "zed": float(self.zed.item()),
            "kde_norm": float(self.kde_norm.item()),
            "welford_n": self._welford_n,
            "welford_mean": self._welford_mean.cpu().tolist(),
            "welford_m2": self._welford_m2.cpu().tolist(),
            "n_merges": self._n_merges,
            "adaptive_sigma": self.adaptive_sigma,
            "calc_work": self.calc_work,
            "work": self.work,
            "num_walkers": self.num_walkers,
            "deposit_weight_mode": self.deposit_weight_mode,
            "kernels": [
                {"center": c[i], "sigma": s[i], "height": h[i]}
                for i in range(self.n_kernels)
            ],
        }
        if bias_cv is not None:
            state["bias_cv"] = str(bias_cv)
        if bias_cv_names is not None:
            state["bias_cv_names"] = [str(x) for x in bias_cv_names]
        Path(path).write_text(json.dumps(state, indent=2))

    @classmethod
    def load_state(
        cls,
        path: Path | str,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float64,
    ) -> "TorchOPESBias":
        """Restore a TorchOPESBias from a JSON state file.

        Accepts files written by either :class:`TorchOPESBias` or the legacy
        :class:`TorchOPESBias` (same JSON schema).
        """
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

        ndim = int(state.get("ndim", 1))

        def _load_list(key: str, default: list) -> list:
            val = state.get(key, default)
            if isinstance(val, (int, float)):
                return [val] * ndim
            return val

        sigma_min_list = _load_list("sigma_min", [0.0] * ndim)
        sigma_max_list = _load_list("sigma_max", [0.0] * ndim)
        fixed_sigma_list = state.get("fixed_sigma", None)
        if fixed_sigma_list is not None and isinstance(fixed_sigma_list, (int, float)):
            fixed_sigma_list = [fixed_sigma_list] * ndim

        bf_raw = state["biasfactor"]
        biasfactor = math.inf if str(bf_raw).lower() == "inf" else float(bf_raw)

        bias = cls(
            ndim=ndim,
            kbt=state["kbt"],
            barrier=state["barrier"],
            biasfactor=biasfactor,
            epsilon=state["epsilon"],
            kernel_cutoff=state["kernel_cutoff"],
            compression_threshold=state["compression_threshold"],
            pace=state["pace"],
            sigma_min=torch.tensor(sigma_min_list, dtype=dtype),
            sigma_max=torch.tensor(sigma_max_list, dtype=dtype),
            fixed_sigma=(
                torch.tensor(fixed_sigma_list, dtype=dtype)
                if fixed_sigma_list is not None else None
            ),
            explore=state.get("explore", False),
            deposition_mode=state.get("deposition_mode", "standard"),
            deposit_weight_mode=normalize_deposit_weight_mode(
                state.get("deposit_weight_mode", "vanilla"),
            ),
            max_bias_height_kbt=state.get("max_bias_height_kbt", None),
            no_zed=bool(state.get("no_zed", False)),
            fixed_sigma_no_shrink=bool(state.get("fixed_sigma_no_shrink", False)),
            adaptive_sigma=bool(
                state.get("adaptive_sigma", fixed_sigma_list is None),
            ),
            cv_period=state.get("cv_period"),
            nlist_distance=state.get("nlist_distance"),
            update_until=(
                int(state["update_until"])
                if state.get("update_until") is not None
                else None
            ),
            num_walkers=max(1, int(state.get("num_walkers", 1))),
            device=device,
            dtype=dtype,
            capacity=max(_INITIAL_CAPACITY, len(state.get("kernels", [])) * 2 + 16),
        )

        # Restore scalar state
        bias.sum_weights = torch.tensor(state["sum_weights"], device=bias.device, dtype=dtype)
        bias.sum_weights2 = torch.tensor(state["sum_weights2"], device=bias.device, dtype=dtype)
        bias.counter = int(state["counter"])
        bias._pace_counter = int(state.get("pace_counter", 0))
        bias.zed = torch.tensor(state["zed"], device=bias.device, dtype=dtype)
        bias.kde_norm = torch.tensor(state["kde_norm"], device=bias.device, dtype=dtype)
        bias._welford_n = int(state["welford_n"])

        wm = state["welford_mean"]
        wm2 = state["welford_m2"]
        if isinstance(wm, (int, float)):
            wm = [wm] * ndim
        if isinstance(wm2, (int, float)):
            wm2 = [wm2] * ndim
        bias._welford_mean = torch.tensor(wm, device=bias.device, dtype=dtype)
        bias._welford_m2 = torch.tensor(wm2, device=bias.device, dtype=dtype)

        bias._n_merges = int(state.get("n_merges", 0))
        bias.recursive_merge = bool(state.get("recursive_merge", True))
        bias.adaptive_sigma = bool(state.get("adaptive_sigma", bias.adaptive_sigma))
        bias.calc_work = bool(state.get("calc_work", False))
        bias.work = float(state.get("work", 0.0))
        bias.num_walkers = max(1, int(state.get("num_walkers", 1)))

        bias.nlist = bool(state.get("nlist", bias.nlist))
        if "nlist_param" in state:
            p = state["nlist_param"]
            bias.nlist_param = (float(p[0]), float(p[1]))
        bias.nlist_pace_reset = bool(state.get("nlist_pace_reset", bias.nlist_pace_reset))
        bias._nlist_update = True
        bias._nlist_index = None

        # sigma_0 from saved state
        s0 = _load_list("sigma_0", [math.sqrt(2.0 * float(state["barrier"]) / float(state["kbt"]))] * ndim)
        bias.sigma_0 = torch.tensor(s0, device=bias.device, dtype=dtype)

        if "adaptive_sigma_stride" in state:
            bias.adaptive_sigma_stride = int(state["adaptive_sigma_stride"])
        n_walkers = int(bias.num_walkers)
        bias.av_cv = _coerce_walker_matrix(
            state.get("av_cv"),
            n_walkers=n_walkers,
            ndim=ndim,
            device=bias.device,
            dtype=dtype,
        )
        bias.av_M2 = _coerce_walker_matrix(
            state.get("av_M2"),
            n_walkers=n_walkers,
            ndim=ndim,
            device=bias.device,
            dtype=dtype,
        )
        raw_counter = state.get("adaptive_counter", 0)
        if isinstance(raw_counter, (int, float)):
            counters = [0] * n_walkers
            counters[0] = int(raw_counter)
        else:
            counters = _resize_int_list(raw_counter, n_walkers, 0)
        bias._adaptive_counter = counters
        raw_applied = state.get("av_m2_biasfactor_applied")
        if raw_applied is None:
            inferred = int(state.get("counter", 1)) > (1 + n_walkers)
            applied = [inferred] + [False] * (n_walkers - 1)
        elif isinstance(raw_applied, bool):
            applied = [raw_applied] + [False] * (n_walkers - 1)
        else:
            applied = _resize_bool_list(raw_applied, n_walkers, False)
        bias._av_m2_biasfactor_applied = applied
        raw_skip = state.get("skip_welford")
        if raw_skip is None:
            bias._skip_welford = [False] * n_walkers
        elif isinstance(raw_skip, bool):
            bias._skip_welford = [raw_skip] + [False] * (n_walkers - 1)
        else:
            bias._skip_welford = _resize_bool_list(raw_skip, n_walkers, False)
        bias._sigma_0_from_adaptive = bool(
            state.get("sigma_0_from_adaptive", any(applied)),
        )

        # Restore kernels
        kernels = state.get("kernels", [])
        n = len(kernels)
        if n > 0:
            bias._capacity = max(bias._capacity, n * 2 + 16)
            bias.centers = torch.zeros(bias._capacity, ndim, device=bias.device, dtype=dtype)
            bias.sigmas = torch.ones(bias._capacity, ndim, device=bias.device, dtype=dtype)
            bias.heights = torch.zeros(bias._capacity, device=bias.device, dtype=dtype)
            for i, k in enumerate(kernels):
                c = k["center"]
                s = k["sigma"]
                if isinstance(c, (int, float)):
                    c = [c]
                if isinstance(s, (int, float)):
                    s = [s]
                bias.centers[i] = torch.tensor(c, dtype=dtype, device=bias.device)
                bias.sigmas[i] = torch.tensor(s, dtype=dtype, device=bias.device)
                bias.heights[i] = float(k["height"])
            bias.n_kernels = n
            bias._sync_has_kernels()

        bias.saved_bias_cv = state.get("bias_cv")
        bnames = state.get("bias_cv_names")
        bias.saved_bias_cv_names = (
            [str(x) for x in bnames] if isinstance(bnames, list) else None
        )
        bias._is_first_step = bool(state.get("is_first_step", False))
        bias._restore_committed_cvs(state)
        return bias

    def _tensor_to_checkpoint_list(self, tensor: torch.Tensor | None) -> list[float] | None:
        if tensor is None:
            return None
        return [float(v) for v in tensor.detach().cpu().reshape(-1).tolist()]

    def _restore_committed_cvs(self, state: dict[str, Any]) -> None:
        lac = state.get("last_accepted_cv")
        lcc = state.get("last_committed_cv")
        device = self.device
        dtype = self.dtype
        if lac is not None:
            self.last_accepted_cv = torch.tensor(lac, device=device, dtype=dtype)
        else:
            self.last_accepted_cv = None
        if lcc is not None:
            self._last_committed_cv = torch.tensor(lcc, device=device, dtype=dtype)
        else:
            self._last_committed_cv = None

    def reset_kernels(self) -> None:
        """Clear deposited kernels and OPES accumulators (keep hyperparameters)."""
        self.n_kernels = 0
        self._has_kernels = False
        _init_sw = float(self.epsilon ** self.bias_prefactor)
        self.sum_weights.fill_(_init_sw)
        self.sum_weights2.fill_(_init_sw * _init_sw)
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
        c = self._active_centers().detach().cpu().tolist() if self.n_kernels else []
        s = self._active_sigmas().detach().cpu().tolist() if self.n_kernels else []
        h = self._active_heights().detach().cpu().tolist() if self.n_kernels else []
        return {
            "ndim": self.ndim,
            "kbt": self.kbt,
            "barrier": self.barrier,
            "biasfactor": self.biasfactor if not math.isinf(self.biasfactor) else "inf",
            "epsilon": self.epsilon,
            "kernel_cutoff": self.kernel_cutoff,
            "compression_threshold": self.compression_threshold,
            "recursive_merge": self.recursive_merge,
            "pace": self.pace,
            "update_until": self.update_until,
            "sigma_min": self.sigma_min.detach().cpu().tolist(),
            "sigma_max": self.sigma_max.detach().cpu().tolist(),
            "fixed_sigma": (
                self.fixed_sigma.detach().cpu().tolist()
                if self.fixed_sigma is not None else None
            ),
            "fixed_sigma_no_shrink": self.fixed_sigma_no_shrink,
            "adaptive_counter": list(self._adaptive_counter),
            "adaptive_sigma_stride": self.adaptive_sigma_stride,
            "av_cv": self.av_cv.detach().cpu().tolist(),
            "av_M2": self.av_M2.detach().cpu().tolist(),
            "av_m2_biasfactor_applied": list(self._av_m2_biasfactor_applied),
            "skip_welford": list(self._skip_welford),
            "sigma_0_from_adaptive": bool(self._sigma_0_from_adaptive),
            "explore": self.explore,
            "deposition_mode": self.deposition_mode,
            "max_bias_height_kbt": self.max_bias_height_kbt,
            "no_zed": self.no_zed,
            "cv_period": (
                self.cv_period.detach().cpu().tolist()
                if self.cv_period is not None else None
            ),
            "nlist_distance": self.nlist_distance,
            "nlist": self.nlist,
            "nlist_param": list(self.nlist_param),
            "nlist_pace_reset": self.nlist_pace_reset,
            "bias_prefactor": self.bias_prefactor,
            "sigma_0": self.sigma_0.detach().cpu().tolist(),
            "sum_weights": float(self.sum_weights.item()),
            "sum_weights2": float(self.sum_weights2.item()),
            "counter": self.counter,
            "pace_counter": self._pace_counter,
            "zed": float(self.zed.item()),
            "kde_norm": float(self.kde_norm.item()),
            "welford_n": self._welford_n,
            "welford_mean": self._welford_mean.detach().cpu().tolist(),
            "welford_m2": self._welford_m2.detach().cpu().tolist(),
            "n_merges": self._n_merges,
            "adaptive_sigma": self.adaptive_sigma,
            "calc_work": self.calc_work,
            "work": self.work,
            "num_walkers": self.num_walkers,
            "deposit_weight_mode": self.deposit_weight_mode,
            "kernels": [
                {"center": c[i], "sigma": s[i], "height": h[i]}
                for i in range(self.n_kernels)
            ],
            "is_first_step": self._is_first_step,
            "last_committed_cv": self._tensor_to_checkpoint_list(self._last_committed_cv),
            "last_accepted_cv": self._tensor_to_checkpoint_list(self.last_accepted_cv),
            "checkpoint_schema_version": 2,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore OPES state from :meth:`state_dict`."""
        restored = self.__class__.from_state_dict(
            state, device=self.device, dtype=self.dtype,
        )
        self.n_kernels = restored.n_kernels
        self._has_kernels = restored._has_kernels
        self._capacity = restored._capacity
        self.centers = restored.centers
        self.sigmas = restored.sigmas
        self.heights = restored.heights
        self.sum_weights = restored.sum_weights
        self.sum_weights2 = restored.sum_weights2
        self.counter = restored.counter
        self._pace_counter = restored._pace_counter
        self.zed = restored.zed
        self.kde_norm = restored.kde_norm
        self._welford_n = restored._welford_n
        self._welford_mean = restored._welford_mean
        self._welford_m2 = restored._welford_m2
        self._n_merges = restored._n_merges
        self.recursive_merge = restored.recursive_merge
        self.sigma_0 = restored.sigma_0
        self.adaptive_sigma_stride = restored.adaptive_sigma_stride
        self._num_walkers = restored.num_walkers
        self.av_cv = restored.av_cv
        self.av_M2 = restored.av_M2
        self._adaptive_counter = list(restored._adaptive_counter)
        self._av_m2_biasfactor_applied = list(restored._av_m2_biasfactor_applied)
        self._skip_welford = list(restored._skip_welford)
        self._sigma_0_from_adaptive = bool(restored._sigma_0_from_adaptive)
        self.adaptive_sigma = restored.adaptive_sigma
        self.calc_work = restored.calc_work
        self.work = restored.work
        self._is_first_step = restored._is_first_step
        self.last_accepted_cv = restored.last_accepted_cv
        self._last_committed_cv = restored._last_committed_cv

    @classmethod
    def from_state_dict(
        cls,
        state: dict[str, Any],
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float64,
    ) -> "TorchOPESBias":
        """Build a TorchOPESBias from a :meth:`state_dict` payload."""
        return cls._from_parsed_state(state, device=device, dtype=dtype)

    @classmethod
    def _from_parsed_state(
        cls,
        state: dict[str, Any],
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float64,
    ) -> "TorchOPESBias":
        """Restore from an already-parsed state dict without JSON round-trip."""
        return cls._load_from_parsed_state(state, device=device, dtype=dtype)

    # ------------------------------------------------------------------
    # Snapshot (safe frozen copy for importance-weight computation)
    # ------------------------------------------------------------------

    def snapshot(self) -> "TorchOPESBias":
        """Return a lightweight frozen copy for importance-weight computation.

        ``copy.deepcopy`` fails on non-leaf PyTorch tensors (those with a
        ``grad_fn``), which can arise after OPES kernels have been deposited
        via :meth:`update` because expressions like
        ``self.sum_weights = self.sum_weights + height`` leave the result
        tensor with a computation history.  This method bypasses that
        restriction by shallow-copying the Python object and then replacing
        every tensor attribute with a fresh ``detach().clone()`` leaf, which
        is always safe to deep-copy and requires no grad.

        Returns
        -------
        TorchOPESBias
            A new instance whose tensor attributes are independent leaf
            copies of ``self``'s tensors.  Scalar Python attributes are
            shared (they are immutable).
        """
        import copy as _copy

        new = _copy.copy(self)  # shallow copy — scalar attrs shared, tensor refs copied

        # Core kernel buffers (pre-allocated; only [:n_kernels] is active but
        # we clone the full buffer to preserve capacity semantics).
        for attr in (
            "centers",
            "sigmas",
            "heights",
            "sum_weights",
            "sum_weights2",
            "zed",
            "kde_norm",
            "sigma_0",
            "sigma_min",
            "sigma_max",
            "_welford_mean",
            "_welford_m2",
            "av_cv",
            "av_M2",
        ):
            val = getattr(self, attr, None)
            if isinstance(val, torch.Tensor):
                setattr(new, attr, val.detach().clone())

        # Optional tensors
        new.fixed_sigma = (
            self.fixed_sigma.detach().clone()
            if self.fixed_sigma is not None
            else None
        )
        new.cv_period = (
            self.cv_period.detach().clone()
            if self.cv_period is not None
            else None
        )
        new.last_accepted_cv = (
            self.last_accepted_cv.detach().clone()
            if self.last_accepted_cv is not None
            else None
        )
        new._adaptive_counter = list(self._adaptive_counter)
        new._av_m2_biasfactor_applied = list(self._av_m2_biasfactor_applied)
        new._skip_welford = list(self._skip_welford)
        new._sigma_0_from_adaptive = bool(self._sigma_0_from_adaptive)

        return new

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def bias_on_grid(
        self,
        cv_min: float,
        cv_max: float,
        n_points: int = 200,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate bias on a 1-D uniform grid.  Raises for ndim > 1."""
        if self.ndim != 1:
            raise NotImplementedError("bias_on_grid only supported for ndim=1")
        grid = torch.linspace(cv_min, cv_max, n_points, device=self.device, dtype=self.dtype)
        vals = torch.stack([self.evaluate(grid[i].unsqueeze(0)) for i in range(n_points)])
        return grid, vals

    def __repr__(self) -> str:
        return (
            f"TorchOPESBias(ndim={self.ndim}, n_kernels={self.n_kernels}, "
            f"counter={self.counter}, device={self.device})"
        )
