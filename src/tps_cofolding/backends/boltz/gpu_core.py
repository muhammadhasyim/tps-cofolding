"""GPU-native Boltz-2 diffusion stepping (no OpenPathSampling imports).

:class:`BoltzSamplerCore` exposes the **forward** step path used by TPS
production: :meth:`single_forward_step`, :meth:`single_forward_step_trainable`,
:meth:`generate_segment`, and the deterministic-augmentation variant
:meth:`single_forward_step_deterministic_identity`.
"""

from __future__ import annotations

import logging
import os
import shutil
import sys
from dataclasses import dataclass
from math import log, sqrt
from collections.abc import Callable, Sequence
from typing import Any



import torch

try:
    from torch.compiler import cudagraph_mark_step_begin as _cudagraph_mark_step_begin
except ImportError:  # pragma: no cover - torch<2.4
    _cudagraph_mark_step_begin = None

from boltz.model.loss.diffusionv2 import weighted_rigid_align
from boltz.model.modules.utils import compute_random_augmentation

from tps_cofolding.backends.af3.params import AF3Params
from tps_cofolding.backends.boltz.network_kwargs import (
    boltz_network_kwargs as _kwargs_for_preconditioned_forward,
)
from tps_cofolding.backends.boltz.stochastic_heun import (
    REVERSE_SDE_EULER_SOLVERS,
    STOCHASTIC_HEUN_SOLVERS,
    TILT_DIRECTION_BANDPASS,
    TILT_DIRECTION_DRIFT,
    TILT_PLACEMENT_INNOVATION,
    normalize_tilt_placement,
    reverse_sde_euler_maruyama_step,
    reverse_sde_heun_corrector,
    reverse_sde_heun_innovation_step,
    reverse_sde_heun_predictor,
    reverse_sde_sigma_increment,
    reverse_sde_step_variance,
    reverse_sde_velocity,
    step_thermometer_stats,
)
from tps_cofolding.physics.tilt import (
    Scale,
    as_scale_tensor,
    drift_shift_scale,
    log_rn_increment,
)
from tps_cofolding.utils.einsum import einsum


def coords_for_compiled_network(x: torch.Tensor) -> torch.Tensor:
    """Cast float64 coords to float32 before the compiled / autocast denoiser.

    ``torch.autocast(..., dtype=bfloat16)`` does not downcast float64. A
    float64 state then hits bf16 Boltz weights and dies in einsum.
    """
    if x.dtype == torch.float64:
        return x.to(dtype=torch.float32)
    return x


def _stat_payload(value: torch.Tensor | float) -> float | torch.Tensor:
    """Keep a ``(B,)`` statistic on device; singleton batches stay ``(1,)``."""
    if not isinstance(value, torch.Tensor):
        return float(value)
    flat = value.detach().reshape(-1)
    if int(flat.numel()) == 1:
        return flat.reshape(1)
    return flat

def apply_se3_augmentation_einsum(
    x: torch.Tensor, rotation: torch.Tensor, translation: torch.Tensor,
) -> torch.Tensor:
    """Reference SE(3) augmentation through the opt_einsum wrapper.

    Kept as the numerical reference for :func:`apply_se3_augmentation`.
    """
    return einsum("bmd,bds->bms", x, rotation) + translation


def apply_se3_augmentation(
    x: torch.Tensor,
    rotation: torch.Tensor,
    translation: torch.Tensor,
    *,
    identity: bool = False,
) -> torch.Tensor:
    """``x @ R + t``, batched over rows, in one kernel.

    The stochastic-Heun path augments with ``R = I`` and ``t = 0``, where the
    whole expression is the input; the einsum wrapper would still issue a
    batched GEMM plus an add per step. When the rotation is real,
    :func:`torch.baddbmm` fuses the two into one launch.
    """
    if identity:
        return x
    return torch.baddbmm(translation, x, rotation)


from tps_cofolding.backends.af3.params import AF3_SOLVERS  # noqa: E402  (boltz-free home of the solver names)
_KNOWN_SAMPLING_SOLVERS = frozenset({"heun"}) | AF3_SOLVERS | STOCHASTIC_HEUN_SOLVERS

logger = logging.getLogger(__name__)


def _cuda_h_include_search_dirs() -> list[str]:
    """Ordered directories that may contain ``cuda.h`` (Triton JIT helper build)."""
    seen: set[str] = set()
    ordered: list[str] = []

    def add(path: str) -> None:
        p = os.path.normpath(os.path.expanduser(path))
        if p and p not in seen:
            seen.add(p)
            ordered.append(p)

    for key in ("CUDA_HOME", "CUDA_PATH"):
        v = os.environ.get(key)
        if v:
            add(os.path.join(v, "include"))
    nvcc = shutil.which("nvcc")
    if nvcc:
        root = os.path.dirname(os.path.dirname(os.path.realpath(nvcc)))
        add(os.path.join(root, "include"))
    add("/usr/local/cuda/include")
    add("/usr/lib/cuda/include")
    prefix = sys.prefix
    add(os.path.join(prefix, "targets/x86_64-linux/include"))
    add(os.path.join(prefix, "include"))
    return ordered


def _first_dir_with_cuda_h() -> str | None:
    for d in _cuda_h_include_search_dirs():
        if os.path.isfile(os.path.join(d, "cuda.h")):
            return d
    return None


def _prepend_cpath_for_cuda_toolkit(include_dir: str) -> None:
    """Prepend *include_dir* to CPATH / C_INCLUDE_PATH for subprocess gcc (Triton)."""
    for var in ("CPATH", "C_INCLUDE_PATH"):
        prev = os.environ.get(var, "")
        if prev:
            os.environ[var] = include_dir + os.pathsep + prev
        else:
            os.environ[var] = include_dir

@dataclass(frozen=True)
class StepSchedule:
    """One sampling step: sigma_tm -> sigma_t with gamma on the upper index."""

    sigma_tm: float
    sigma_t: float
    gamma: float
    t_hat: float
    noise_var: float


class BoltzSamplerCore:
    """Wraps :class:`boltz.model.modules.diffusionv2.AtomDiffusion` for TPS.

    An explicit :meth:`build_schedule` length is preserved until :meth:`build_schedule`
    is called again; :meth:`sample_initial_noise` does not reset the step count to
    the checkpoint default.

    ``quotient_space_sampling=True`` applies the horizontal projection in a
    mask-centered coordinate frame, removing rotational vertical motion.  The
    Boltz random translation is kept as an auxiliary stochastic draw in the
    extended path state rather than projected out as a CoM-free SE(3)
    coordinate.

    The production TPS path uses the evaluation driver in
    :mod:`tps_cofolding.evaluation.tps` (``BoltzHeunKernel`` / ``run_tps``) plus a
    global reshuffle move and optional OPES terminal tilt.
    """

    @staticmethod
    def _build_compile_batch_buckets(
        pad: int,
        n_buckets: int,
        *,
        spacing: str = "halving",
    ) -> tuple[int, ...]:
        """Static compile-shape ladder up to ``pad`` (``'halving'`` or ``'linear'``)."""
        if n_buckets < 1:
            raise ValueError(f"compile_batch_buckets must be >= 1; got {n_buckets}")
        if pad < 1:
            raise ValueError(f"compile_batch_pad must be >= 1; got {pad}")
        mode = str(spacing or "halving").strip().lower()
        if mode == "halving":
            sizes: list[int] = [pad]
            size = pad
            for _ in range(n_buckets - 1):
                size = max(1, -(-size // 2))
                sizes.append(size)
            return tuple(sorted(set(sizes)))
        if mode == "linear":
            return tuple(
                sorted(
                    set(max(1, -(-(pad * i) // n_buckets)) for i in range(1, n_buckets + 1)),
                )
            )
        raise ValueError(
            f"compile_batch_bucket_spacing must be 'halving' or 'linear'; got {spacing!r}",
        )

    def _pad_target_for_batch(self, batch_size: int) -> int | None:
        """Smallest compile bucket at or above ``batch_size``, or None if no pad."""
        pad = self.compile_batch_pad
        if pad is None or batch_size >= pad:
            return None
        for bucket in self._compile_batch_buckets:
            if bucket >= batch_size:
                return bucket
        return pad

    def __init__(
        self,
        diffusion_module: Any,
        atom_mask: torch.Tensor,
        network_condition_kwargs: dict[str, Any],
        multiplicity: int = 1,
        compile_model: bool = False,
        compile_mode: str = "reduce-overhead",
        compile_dynamic_batch: bool = True,
        compile_batch_pad: int | None = None,
        compile_batch_buckets: int | None = None,
        compile_batch_bucket_spacing: str | None = None,
        n_fixed_point: int = 4,
        inference_dtype: "torch.dtype | None" = None,
        quotient_space_sampling: bool = False,
        score_provider: Any | None = None,
        sampling_solver: str = "euler",
        tilt_placement: str = TILT_PLACEMENT_INNOVATION,
        record_tilt_direction: bool = False,
    ) -> None:
        """
        Parameters
        ----------
        record_tilt_direction : bool
            Keep each stochastic-Heun step's tilt direction ``d_k`` and rung
            on the path. A replica ladder needs them to re-standardize stored
            noise when a swap moves a path to another rung; they cost one more
            trajectory-sized tensor, so untempered runs leave this off.
        tilt_placement : str
            Where the rung tilt enters a stochastic-Heun step. ``innovation``
            passes it through the predictor, which keeps the stored path
            weights exact. ``legacy_corrector`` adds it after the predictor and
            is only for reproducing runs made that way.
        score_provider : optional object with
            ``compute_denoiser(x_noisy, sigma, ...)`` → x̂_0.
            When set, replaces the frozen Boltz-2 ``preconditioned_network_forward``
            in every diffusion step.  Adjoint SDE rollouts leave this unset
            (Boltz-only); the parameter remains for legacy TPS driver hooks.
        compile_dynamic_batch : bool
            Hint the coordinate batch as dynamic before every compiled call.
            One OneOPES round presents several batch sizes to the denoiser -- the
            full ladder for the shoot, a pair for each regrow -- and each new
            size otherwise costs a Dynamo recompile. Enough distinct sizes
            exhaust ``cache_size_limit`` and drop the denoiser to eager for the
            rest of the run.
        """
        self.compile_model = compile_model
        self.compile_mode = compile_mode
        if compile_batch_pad is None:
            raw_pad = os.environ.get("TPS_COMPILE_BATCH_PAD", "").strip()
            compile_batch_pad = int(raw_pad) if raw_pad else None
        if compile_batch_pad is not None and int(compile_batch_pad) < 1:
            raise ValueError(f"compile_batch_pad must be >= 1; got {compile_batch_pad}")
        self.compile_batch_pad = int(compile_batch_pad) if compile_batch_pad is not None else None
        if compile_batch_buckets is None:
            raw_buckets = os.environ.get("TPS_COMPILE_BATCH_BUCKETS", "").strip()
            compile_batch_buckets = int(raw_buckets) if raw_buckets else 4
        if int(compile_batch_buckets) < 1:
            raise ValueError(
                f"compile_batch_buckets must be >= 1; got {compile_batch_buckets}",
            )
        if compile_batch_bucket_spacing is None:
            raw_spacing = os.environ.get("TPS_COMPILE_BATCH_BUCKET_SPACING", "").strip()
            compile_batch_bucket_spacing = raw_spacing or "halving"
        self._compile_batch_buckets: tuple[int, ...] = ()
        if self.compile_batch_pad is not None:
            self._compile_batch_buckets = self._build_compile_batch_buckets(
                self.compile_batch_pad,
                int(compile_batch_buckets),
                spacing=compile_batch_bucket_spacing,
            )
        # A fixed pad size is the static-shape path; the dynamic hint would
        # prevent CUDA-graph capture of that one shape.
        self.compile_dynamic_batch = bool(compile_dynamic_batch) and self.compile_batch_pad is None
        self.n_fixed_point = n_fixed_point
        self.inference_dtype = inference_dtype
        self.quotient_space_sampling = quotient_space_sampling
        if quotient_space_sampling:
            raise NotImplementedError(
                "quotient_space_sampling=True was requested but the horizontal "
                "P_x projection is not wired into the reverse-diffusion step. "
                "Previously this flag was silently ignored, so sampling ran with "
                "the standard (non-quotient) Boltz update while callers believed "
                "quotient-space sampling was active. Until a validated horizontal "
                "projection matching the true-quotient training objective is "
                "implemented in single_forward_step, run with "
                "quotient_space_sampling=False (standard Boltz sampling), or gate "
                "it off in quotient_space_sampling_for_checkpoint() for "
                "true-quotient checkpoints."
            )
        self.diffusion = diffusion_module
        self.score_provider = score_provider
        self.sampling_solver = str(sampling_solver or "euler").lower()
        if self.sampling_solver not in _KNOWN_SAMPLING_SOLVERS:
            raise ValueError(
                f"unknown sampling_solver {self.sampling_solver!r}; "
                f"expected one of {sorted(_KNOWN_SAMPLING_SOLVERS)}",
            )
        self.tilt_placement = normalize_tilt_placement(tilt_placement)
        self.record_tilt_direction = bool(record_tilt_direction)
        # Algorithm 18: build the tilt direction on every path (some rung of
        # the ladder shifts along it). Builders clear it for shift-free ladders.
        self.always_direction = True
        # ``None`` keeps the legacy ramp driven by ``schedule_power``.
        self.tempering_gate: Any | None = None
        self.tempering_direction: str = TILT_DIRECTION_DRIFT
        # Keep the raw denoiser on ``diffusion`` for trainable-finetuning paths (grad).
        # When compile_model=True, use the compiled wrapper only while grad is disabled
        # (rollout + ``generate_segment``), matching trainable Boltz finetuning paths.
        pfn_raw = self.diffusion.preconditioned_network_forward
        self._preconditioned_pfn_uncompiled: Any = pfn_raw
        self._preconditioned_pfn_compiled: Any | None = None
        if compile_model:
            # torch.compile → inductor → Triton compiles driver.c with #include "cuda.h".
            # Conda PyTorch envs often lack toolkit headers under sys.prefix; system CUDA is
            # typically /usr/local/cuda/include — expose it to gcc via CPATH.
            cuda_inc = _first_dir_with_cuda_h()
            if cuda_inc is not None:
                _prepend_cpath_for_cuda_toolkit(cuda_inc)
                logger.debug("torch.compile: prepended CPATH for CUDA headers: %s", cuda_inc)
            elif torch.cuda.is_available():
                logger.warning(
                    "compile_model=True but cuda.h was not found in CUDA_HOME, nvcc parent, "
                    "/usr/local/cuda/include, or conda targets/*/include. "
                    "torch.compile may fail when Triton builds GPU helpers; "
                    "install the CUDA toolkit dev headers or set CUDA_HOME."
                )
            self._preconditioned_pfn_compiled = torch.compile(
                pfn_raw,
                mode=compile_mode,
            )
        # Keep masks on the same device as the score network (required for rigid align / batching).
        self.atom_mask = atom_mask.to(device=self.diffusion.device)
        self.network_condition_kwargs = network_condition_kwargs
        # Strip once. Reuse the same tensor objects on every NFE so compile
        # guards stay stable and we do not clone token_trans_bias per call.
        self._forward_kwargs = _kwargs_for_preconditioned_forward(
            dict(self.network_condition_kwargs),
        )
        self.multiplicity = multiplicity
        self._schedule: list[StepSchedule] | None = None
        self._num_sampling_steps: int | None = None
        # Per-step constants: the atom mask cast, the real-atom count, and the
        # identity SE(3) augmentation. All fixed for the life of the core.
        self._mask_cache: dict[
            tuple[torch.device, torch.dtype],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}
        self._identity_aug_cache: dict[
            tuple[int, torch.device, torch.dtype],
            tuple[torch.Tensor, torch.Tensor],
        ] = {}

    def _hint_dynamic_batch(self, *tensors: torch.Tensor) -> None:
        """Mark leading dims dynamic so one compile serves every batch size."""
        if not self.compile_dynamic_batch:
            return
        try:
            from torch._dynamo import maybe_mark_dynamic
        except ImportError:  # pragma: no cover - dynamo ships with torch
            return
        for tensor in tensors:
            if tensor.dim() >= 1:
                # ``maybe_`` is a hint: batch 1 still specializes, without raising.
                maybe_mark_dynamic(tensor, 0)

    def _call_preconditioned_network_forward(
        self,
        x_noisy: torch.Tensor,
        sigma_t_hat: torch.Tensor,
        *,
        network_condition_kwargs: dict,
    ) -> torch.Tensor:
        """Route to compiled denoiser only under inference (no autograd)."""
        if self._preconditioned_pfn_compiled is not None and not torch.is_grad_enabled():
            self._hint_dynamic_batch(x_noisy, sigma_t_hat)
            return self._preconditioned_pfn_compiled(
                x_noisy, sigma_t_hat, network_condition_kwargs=network_condition_kwargs
            )
        return self._preconditioned_pfn_uncompiled(
            x_noisy, sigma_t_hat, network_condition_kwargs=network_condition_kwargs
        )

    def build_schedule(self, num_sampling_steps: int | None = None) -> None:
        n = num_sampling_steps if num_sampling_steps is not None else self.diffusion.num_sampling_steps
        self._num_sampling_steps = n
        sigmas = self.diffusion.sample_schedule(n)
        gammas = torch.where(sigmas > self.diffusion.gamma_min, self.diffusion.gamma_0, 0.0)
        sigmas_cpu = sigmas.detach().cpu().tolist()
        gammas_cpu = gammas.detach().cpu().tolist()
        triples = list(zip(sigmas_cpu[:-1], sigmas_cpu[1:], gammas_cpu[1:]))
        self._schedule = []
        eta = self.diffusion.noise_scale
        for s_tm, s_t, g in triples:
            t_hat = s_tm * (1.0 + g)
            noise_var = float((eta**2) * (t_hat**2 - s_tm**2))
            self._schedule.append(
                StepSchedule(
                    sigma_tm=s_tm,
                    sigma_t=s_t,
                    gamma=g,
                    t_hat=t_hat,
                    noise_var=noise_var,
                )
            )

    @property
    def af3_params(self) -> AF3Params:
        """Native Boltz-2 details of Algorithm 18, read from the diffusion module."""
        return AF3Params.from_boltz_diffusion(self.diffusion)

    @property
    def num_sampling_steps(self) -> int:
        if self._num_sampling_steps is None:
            raise RuntimeError("Call build_schedule() first.")
        return self._num_sampling_steps

    @property
    def schedule(self) -> list[StepSchedule]:
        if self._schedule is None:
            raise RuntimeError("Call build_schedule() first.")
        return self._schedule

    def _shape(self) -> tuple[int, ...]:
        m = self.atom_mask.shape[1]
        return (self.multiplicity, m, 3)

    def _assert_coords_device(self, atom_coords: torch.Tensor) -> None:
        expected = self.diffusion.device
        if atom_coords.device != expected:
            raise ValueError(
                f"atom_coords must be on diffusion device {expected}, got {atom_coords.device}"
            )

    def _batched_atom_mask(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Return atom mask with leading dimension matching the current batch."""
        mask = self.atom_mask.to(device=device)
        if mask.dim() == 1:
            mask = mask.unsqueeze(0)
        if mask.shape[0] == batch_size:
            return mask
        if mask.shape[0] == 1:
            return mask.expand(batch_size, -1)
        raise ValueError(
            f"atom_mask batch dimension {mask.shape[0]} cannot broadcast to {batch_size}"
        )

    def _mask_terms(
        self, device: torch.device, dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(mask, mask_3, atom_count)`` on the requested device and dtype.

        The atom mask is fixed for the lifetime of the core and the real-atom
        count with it, so recasting and re-reducing them on every SDE step
        allocates and copies for nothing.
        """
        key = (device, dtype)
        cached = self._mask_cache.get(key)
        if cached is None:
            mask = self.atom_mask.to(device=device, dtype=dtype)
            if mask.dim() == 1:
                mask = mask.unsqueeze(0)
            mask_3 = mask.unsqueeze(-1)
            count = mask.sum(dim=1, keepdim=True).clamp(min=1.0).unsqueeze(-1)
            cached = (mask, mask_3, count)
            self._mask_cache[key] = cached
        return cached

    def _center_and_com(
        self, atom_coords: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Centred coordinates and the centre they were shifted by, in one pass.

        The step needs both, and computing them separately runs the masked
        reduction twice.
        """
        _mask, mask_3, count = self._mask_terms(atom_coords.device, atom_coords.dtype)
        center = (atom_coords * mask_3).sum(dim=1, keepdim=True) / count
        return (atom_coords - center) * mask_3, center

    def _masked_center(self, atom_coords: torch.Tensor) -> torch.Tensor:
        """Center real atoms with the mask-normalized COM and zero padded atoms."""
        centered, _center = self._center_and_com(atom_coords)
        return centered

    def _masked_center_of_mass(self, atom_coords: torch.Tensor) -> torch.Tensor:
        """Mask-normalized center of mass over real atoms."""
        _mask, mask_3, count = self._mask_terms(atom_coords.device, atom_coords.dtype)
        return (atom_coords * mask_3).sum(dim=1, keepdim=True) / count

    def _step_mask(
        self, batch_size: int, device: torch.device, dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Batch-broadcast ``(mask, mask_3)`` for one step, cached per batch size."""
        mask, mask_3, _count = self._mask_terms(device, dtype)
        if mask.shape[0] == 1 and batch_size > 1:
            mask = mask.expand(batch_size, -1)
            mask_3 = mask.unsqueeze(-1)
        return mask, mask_3

    def _identity_augmentation(
        self, batch_size: int, device: torch.device, dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Cached ``(I, 0)`` SE(3) augmentation.

        Callers must treat both as read-only: they are shared across steps.
        """
        key = (batch_size, device, dtype)
        cached = self._identity_aug_cache.get(key)
        if cached is None:
            eye = (
                torch.eye(3, device=device, dtype=dtype)
                .unsqueeze(0)
                .expand(batch_size, 3, 3)
                .contiguous()
            )
            zeros = torch.zeros((batch_size, 1, 3), device=device, dtype=dtype)
            cached = (eye, zeros)
            self._identity_aug_cache[key] = cached
        return cached

    def sample_initial_noise(self, batch_size: int | None = None) -> torch.Tensor:
        """Gaussian noise scaled by σ at schedule start (uses current schedule if set)."""
        if self._schedule is None:
            self.build_schedule()
        init_sigma = self._schedule[0].sigma_tm
        n_atoms = int(self.atom_mask.shape[1])
        b = self.multiplicity if batch_size is None else int(batch_size)
        if b < 1:
            raise ValueError(f"batch_size must be >= 1; got {b}")
        return init_sigma * torch.randn(
            (b, n_atoms, 3), device=self.diffusion.device, dtype=torch.float32,
        )

    def _call_denoiser(
        self,
        x_noisy: torch.Tensor,
        sigma: torch.Tensor | float,
        *,
        batch_size: int,
    ) -> torch.Tensor:
        """Single denoiser evaluation at ``(x_noisy, sigma)``."""
        from tps_cofolding.evaluation.nfe_accounting import increment_nfe

        real_batch = int(batch_size)
        increment_nfe(real_batch)
        x_work, sigma_work, padded_batch = self._maybe_pad_denoiser_batch(
            x_noisy, sigma, real_batch,
        )
        x_work = coords_for_compiled_network(x_work)
        if sigma_work.dtype == torch.float64:
            sigma_work = sigma_work.to(dtype=torch.float32)
        sample_ids = torch.arange(padded_batch, device=x_work.device)
        if self.score_provider is not None:
            kw = dict(self.network_condition_kwargs)
            kw.pop("steering_args", None)
            kw.pop("multiplicity", None)
            kwargs = dict(multiplicity=sample_ids.numel(), **kw)
            with torch.no_grad():
                if hasattr(self.score_provider, "denoiser_x_hat_forward"):
                    out = self.score_provider.denoiser_x_hat_forward(
                        x_work,
                        sigma_work,
                        network_condition_kwargs=kwargs,
                    ).to(x_noisy.dtype)
                else:
                    out = self.score_provider.compute_denoiser(
                        x_work,
                        sigma_work,
                        atom_mask=self._batched_atom_mask(padded_batch, x_work.device),
                        network_condition_kwargs=kwargs,
                    ).to(x_noisy.dtype)
            return out[:real_batch]
        kw = self._forward_kwargs
        kwargs = dict(multiplicity=sample_ids.numel(), **kw)
        if self.inference_dtype is not None and x_work.device.type == "cuda":
            with torch.autocast("cuda", dtype=self.inference_dtype):
                out = self._call_preconditioned_network_forward(
                    x_work, sigma_work, network_condition_kwargs=kwargs
                )
            return out[:real_batch].to(x_noisy.dtype)
        out = self._call_preconditioned_network_forward(
            x_work, sigma_work, network_condition_kwargs=kwargs
        )
        return out[:real_batch]

    def _maybe_pad_denoiser_batch(
        self,
        x_noisy: torch.Tensor,
        sigma: torch.Tensor | float,
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Pad coordinates and sigma to ``compile_batch_pad`` when set.

        Dummy rows keep the compiled graph at one static leading dimension.
        """
        if isinstance(sigma, (int, float)):
            sigma_t = torch.full(
                (batch_size,),
                float(sigma),
                device=x_noisy.device,
                dtype=x_noisy.dtype,
            )
        else:
            sigma_t = sigma.to(device=x_noisy.device, dtype=x_noisy.dtype).reshape(-1)
            if sigma_t.shape[0] == 1 and batch_size > 1:
                sigma_t = sigma_t.expand(batch_size)
            elif sigma_t.shape[0] not in (1, batch_size):
                raise ValueError(
                    f"sigma batch {sigma_t.shape[0]} != coordinate batch {batch_size}"
                )
        target = self._pad_target_for_batch(batch_size)
        if target is None or batch_size >= target:
            return x_noisy, sigma_t, batch_size
        n_pad = target - batch_size
        x_pad = torch.cat(
            [x_noisy, x_noisy.new_zeros((n_pad, *x_noisy.shape[1:]))],
            dim=0,
        )
        sigma_pad = torch.cat(
            [sigma_t, sigma_t.new_zeros((n_pad,))],
            dim=0,
        )
        return x_pad, sigma_pad, target

    def _velocity_from_denoise(
        self,
        x_noisy: torch.Tensor,
        atom_coords_denoised: torch.Tensor,
        sigma: float,
    ) -> torch.Tensor:
        from tps_cofolding.backends.boltz.edm_sampler import boltz_denoised_velocity

        return boltz_denoised_velocity(x_noisy, atom_coords_denoised, sigma)

    def _stochastic_heun_forward_step(
        self,
        x: torch.Tensor,
        step_idx: int,
        *,
        eps: torch.Tensor | None,
        noise_scale: Scale,
        score_scale: Scale,
        schedule_power: float,
        mask: torch.Tensor,
        mask_3: torch.Tensor,
        random_r: torch.Tensor,
        random_tr: torch.Tensor,
        center_mean: torch.Tensor,
        extra_shift: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any], torch.Tensor, torch.Tensor]:
        """σ-time reverse SDE: ``v = 2 v_PF`` at λ=1, same ΔW in the Heun predictor."""
        from tps_cofolding.backends.boltz.reverse_sde_sampler import tempering_gate_value

        sch = self.schedule[step_idx]
        b = int(x.shape[0])
        sigma_k = float(sch.sigma_tm)
        sigma_kp1 = float(sch.sigma_t)
        gamma = score_scale
        c = noise_scale
        solver_name = str(self.sampling_solver)
        try:
            q_k = reverse_sde_step_variance(sigma_k, sigma_kp1)
        except ValueError:
            denoised = self._call_denoiser(x, max(sigma_k, sigma_kp1, 1e-6), batch_size=b)
            meta = {
                "sigma_tm": sigma_k,
                "sigma_t": sigma_kp1,
                "t_hat": sigma_k,
                "noise_var": 0.0,
                "step_scale": 1.0,
                "center_mean": center_mean,
                "log_w_k": 0.0,
                "noise_scale": c if not isinstance(c, torch.Tensor) else c.detach(),
                "score_scale": gamma if not isinstance(gamma, torch.Tensor) else gamma.detach(),
                "score_linear": 0.0,
                "score_quadratic": 0.0,
                "eps_quadratic": 0.0,
                "noise_dof": 0.0,
                "sampling_solver": solver_name,
            }
            return denoised, torch.zeros_like(x), random_r, random_tr, meta, denoised, x

        sigma_max = float(self.schedule[0].sigma_tm)
        sigma_min = float(self.schedule[-1].sigma_t)
        c_gate = tempering_gate_value(
            sigma_k,
            gate=self.tempering_gate,
            sigma_max=sigma_max,
            sigma_min=sigma_min,
            power=float(schedule_power),
        )
        denoised_i, tilt_direction = self._denoise_with_tilt_direction(
            x, sigma_k, sigma_kp1, c_gate=float(c_gate), mask_3=mask_3,
        )
        z: torch.Tensor | None
        if eps is None:
            z = None
        else:
            if eps.shape != x.shape:
                raise ValueError(f"eps shape {eps.shape} != expected {x.shape}")
            z = eps / sqrt(q_k)

        use_euler = (
            solver_name in REVERSE_SDE_EULER_SOLVERS
            or sigma_kp1 <= 0.0
            or step_idx >= self.num_sampling_steps - 1
        )
        shell_quadratic, virial = step_thermometer_stats(
            x, denoised_i, sigma_k, sigma_kp1, mask=mask,
        )
        thermometer = {
            "shell_quadratic": _stat_payload(shell_quadratic),
            "virial": _stat_payload(virial),
        }
        if self.tilt_placement == TILT_PLACEMENT_INNOVATION:
            out = self._heun_innovation_forward_step(
                x,
                denoised_i,
                sigma_k,
                sigma_kp1,
                q_k,
                z=z,
                use_euler=use_euler,
                noise_scale=c,
                score_scale=gamma,
                c_gate=float(c_gate),
                mask=mask,
                random_r=random_r,
                random_tr=random_tr,
                center_mean=center_mean,
                guide_mean=extra_shift,
                tilt_direction=tilt_direction,
            )
            out[4].update(thermometer)
            return out
        if tilt_direction is not None:
            raise ValueError(
                "a band-pass tilt needs tilt_placement=innovation: the legacy "
                "corrector placement has no exact weight for it",
            )
        if use_euler:
            x_next, base_eps, d_k, linear, quadratic = reverse_sde_euler_maruyama_step(
                x,
                denoised_i,
                sigma_k,
                sigma_kp1,
                score_scale=gamma,
                noise_scale=c,
                c_gate=float(c_gate),
                z=z,
                mask=mask,
                extra_shift=extra_shift,
            )
            atom_coords_denoised = denoised_i
            v_eff = reverse_sde_velocity(x, denoised_i, sigma_k)
        else:
            x_pred, v0, dW, h_sigma, q_k, z_out = reverse_sde_heun_predictor(
                x,
                denoised_i,
                sigma_k,
                sigma_kp1,
                noise_scale=c,
                z=z,
                mask=mask,
            )
            denoised_pred = self._call_denoiser(x_pred, sigma_kp1, batch_size=b)
            v1 = reverse_sde_velocity(x_pred, denoised_pred, sigma_kp1)
            x_next, base_eps, d_k, linear, quadratic = reverse_sde_heun_corrector(
                x,
                v0,
                v1,
                h_sigma,
                dW,
                q_k,
                score_scale=gamma,
                noise_scale=c,
                c_gate=float(c_gate),
                mask=mask,
                extra_shift=extra_shift,
            )
            atom_coords_denoised = denoised_pred
            v_eff = 0.5 * (v0 + v1)

        residual = x_next - (x + reverse_sde_sigma_increment(sigma_k, sigma_kp1) * v_eff)
        if extra_shift is not None:
            residual = residual - extra_shift * mask_3
        r_k = residual * mask_3
        eps_quadratic_t = (r_k * r_k).sum(dim=(-2, -1)) / max(q_k, 1e-12)
        noise_dof_t = 3.0 * mask.sum(dim=-1).to(dtype=r_k.dtype)
        log_w_k: float | torch.Tensor = 0.0
        c_for_w = c
        if isinstance(c_for_w, torch.Tensor) or (not isinstance(c_for_w, torch.Tensor) and float(c_for_w) != 1.0):
            if isinstance(c_for_w, torch.Tensor):
                c_b = c_for_w.to(device=eps_quadratic_t.device, dtype=eps_quadratic_t.dtype).reshape(-1)
                if int(c_b.numel()) == 1:
                    c_b = c_b.expand(int(eps_quadratic_t.shape[0]))
                log_w_tensor = noise_dof_t * torch.log(c_b) + 0.5 * (1.0 / (c_b * c_b) - 1.0) * eps_quadratic_t
            else:
                cf = float(c_for_w)
                if cf != 1.0:
                    log_w_tensor = noise_dof_t * log(cf) + 0.5 * (1.0 / (cf * cf) - 1.0) * eps_quadratic_t
                else:
                    log_w_tensor = None
            if log_w_tensor is not None:
                log_w_k = _stat_payload(log_w_tensor)
        meta = {
            "sigma_tm": sigma_k,
            "sigma_t": sigma_kp1,
            "t_hat": sigma_k,
            "noise_var": q_k,
            "step_scale": 1.0,
            "center_mean": center_mean,
            "log_w_k": log_w_k,
            "noise_scale": c if not isinstance(c, torch.Tensor) else c.detach(),
            "score_scale": gamma if not isinstance(gamma, torch.Tensor) else gamma.detach(),
            "score_linear": _stat_payload(linear),
            "score_quadratic": _stat_payload(quadratic),
            "eps_quadratic": _stat_payload(eps_quadratic_t),
            "noise_dof": _stat_payload(noise_dof_t),
            "sampling_solver": solver_name,
            "tilt_placement": self.tilt_placement,
            **thermometer,
        }
        if self.record_tilt_direction:
            meta["tilt_dir"] = d_k.detach()
            meta["tilt_shift"] = drift_shift_scale(
                score_scale=as_scale_tensor(gamma, batch=b, like=eps_quadratic_t),
                noise_scale=as_scale_tensor(c, batch=b, like=eps_quadratic_t),
            ).detach()
        if extra_shift is not None:
            a_shift = extra_shift * mask_3
            meta["guide_log_rn"] = log_rn_increment(a_shift, r_k, max(q_k, 1e-12))
        return x_next, base_eps, random_r, random_tr, meta, atom_coords_denoised, x

    def _denoise_with_tilt_direction(
        self,
        x: torch.Tensor,
        sigma_k: float,
        sigma_kp1: float,
        *,
        c_gate: float,
        mask_3: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """``D(x, sigma_k)`` and, for a band-pass rung, its gated tilt direction.

        The direction ``c_gate [D(x, sigma_k) - D(x, sigma_{k+1})]`` costs one
        more denoiser evaluation at the same input. It is skipped where the
        gate is zero and on the final step, since no network evaluates
        ``D(x, 0)``; both leave that step untilted. The two evaluations share
        one call when the compiled batch shape has room for ``2 B`` rows.
        """
        b = int(x.shape[0])
        if self.tempering_direction != TILT_DIRECTION_BANDPASS:
            return self._call_denoiser(x, sigma_k, batch_size=b), None
        if c_gate <= 0.0 or sigma_kp1 <= 0.0:
            denoised = self._call_denoiser(x, sigma_k, batch_size=b)
            return denoised, torch.zeros_like(x)
        pad = self.compile_batch_pad
        if pad is None or 2 * b <= int(pad):
            sigmas = torch.cat(
                [x.new_full((b,), float(sigma_k)), x.new_full((b,), float(sigma_kp1))],
            )
            both = self._call_denoiser(torch.cat([x, x], dim=0), sigmas, batch_size=2 * b)
            denoised, lower = both[:b], both[b:]
        else:
            # A compiled graph reuses its output buffer on the next call.
            denoised = self._call_denoiser(x, sigma_k, batch_size=b).clone()
            lower = self._call_denoiser(x, sigma_kp1, batch_size=b)
        return denoised, float(c_gate) * (denoised - lower) * mask_3

    def _heun_innovation_forward_step(
        self,
        x: torch.Tensor,
        denoised_i: torch.Tensor,
        sigma_k: float,
        sigma_kp1: float,
        q_k: float,
        *,
        z: torch.Tensor | None,
        use_euler: bool,
        noise_scale: Scale,
        score_scale: Scale,
        c_gate: float,
        mask: torch.Tensor,
        random_r: torch.Tensor,
        random_tr: torch.Tensor,
        center_mean: torch.Tensor,
        guide_mean: torch.Tensor | None,
        tilt_direction: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any], torch.Tensor, torch.Tensor]:
        """Stochastic Heun with the rung tilt and guide inside the innovation."""
        b = int(x.shape[0])
        denoise = None
        if not use_euler:
            denoise = lambda state, sigma: self._call_denoiser(  # noqa: E731
                state, sigma, batch_size=b,
            )
        step = reverse_sde_heun_innovation_step(
            x,
            denoised_i,
            sigma_k,
            sigma_kp1,
            denoise=denoise,
            score_scale=score_scale,
            noise_scale=noise_scale,
            c_gate=float(c_gate),
            z=z,
            mask=mask,
            guide_mean=guide_mean,
            tilt_direction=tilt_direction,
        )
        noise_dof_t = 3.0 * mask.sum(dim=-1).to(dtype=x.dtype)
        c_b = as_scale_tensor(noise_scale, batch=b, like=step.eps_quadratic)
        log_w_k: float | torch.Tensor = 0.0
        if bool((c_b != 1.0).any()):
            log_w_k = _stat_payload(
                noise_dof_t * torch.log(c_b)
                + 0.5 * (1.0 / (c_b * c_b) - 1.0) * step.eps_quadratic,
            )
        meta = {
            "sigma_tm": sigma_k,
            "sigma_t": sigma_kp1,
            "t_hat": sigma_k,
            "noise_var": q_k,
            "step_scale": 1.0,
            "center_mean": center_mean,
            "log_w_k": log_w_k,
            "noise_scale": (
                noise_scale if not isinstance(noise_scale, torch.Tensor)
                else noise_scale.detach()
            ),
            "score_scale": (
                score_scale if not isinstance(score_scale, torch.Tensor)
                else score_scale.detach()
            ),
            "score_linear": _stat_payload(step.linear),
            "score_quadratic": _stat_payload(step.quadratic),
            "eps_quadratic": _stat_payload(step.eps_quadratic),
            "noise_dof": _stat_payload(noise_dof_t),
            "sampling_solver": str(self.sampling_solver),
            "tilt_placement": self.tilt_placement,
            "tempering_direction": self.tempering_direction,
        }
        if self.record_tilt_direction:
            meta["tilt_dir"] = step.d_k.detach()
            meta["tilt_shift"] = drift_shift_scale(
                score_scale=as_scale_tensor(score_scale, batch=b, like=step.eps_quadratic),
                noise_scale=c_b,
            ).detach()
        if guide_mean is not None:
            mask_3 = mask.unsqueeze(-1)
            u = guide_mean * mask_3
            c3 = as_scale_tensor(noise_scale, batch=b, like=x).view(b, 1, 1)
            meta["guide_log_rn"] = log_rn_increment(
                u, u + c3 * step.base_eps, (c_b * c_b).to(dtype=x.dtype) * max(q_k, 1e-12),
            )
            meta["guide_noise_mean"] = u.detach()
        return step.x_next, step.base_eps, random_r, random_tr, meta, step.denoised, x

    def _single_forward_step_core(
        self,
        atom_coords: torch.Tensor,
        step_idx: int,
        eps: torch.Tensor | None = None,
        *,
        deterministic_identity: bool = False,
        noise_scale: Scale = 1.0,
        score_scale: Scale = 1.0,
        schedule_power: float = 2.0,
        extra_shift: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any], torch.Tensor, torch.Tensor]:
        """Shared forward-step implementation (with or without autograd).

        When ``eps`` is ``None``, samples Gaussian noise with variance ``noise_var``.
        Otherwise uses the provided noise tensor (trajectory replay for RL).

        When ``deterministic_identity`` is ``True``, the SE(3) augmentation is the
        identity (``R = I``, ``translation = 0``) instead of the random Haar
        rotation + translation, so the map is a deterministic function of
        coordinates.  The denoiser evaluation and the Euler/Heun update
        (including ``sampling_solver == "heun"``) are shared with the stochastic
        path.

        Returns
        -------
        x_next, eps, random_r, random_tr, meta, atom_coords_denoised, x_noisy
            ``x_noisy`` is the noisy state fed into the denoiser after any
            ``alignment_reverse_diff``. ``atom_coords_denoised`` is the network
            output before the EDM update to ``x_next``.
        """
        self._assert_coords_device(atom_coords)
        if self._schedule is None:
            self.build_schedule()
        sch = self.schedule[step_idx]
        b = atom_coords.shape[0]
        if deterministic_identity:
            random_r, random_tr = self._identity_augmentation(
                b, atom_coords.device, atom_coords.dtype,
            )
        else:
            random_r, random_tr = compute_random_augmentation(
                b, device=atom_coords.device, dtype=atom_coords.dtype
            )
        x, center_mean = self._center_and_com(atom_coords)
        x = apply_se3_augmentation(x, random_r, random_tr, identity=deterministic_identity)

        noise_var = sch.noise_var
        mask, mask_3 = self._step_mask(b, x.device, x.dtype)

        if self.sampling_solver in STOCHASTIC_HEUN_SOLVERS:
            return self._stochastic_heun_forward_step(
                x,
                step_idx,
                eps=eps,
                noise_scale=noise_scale,
                score_scale=score_scale,
                schedule_power=float(schedule_power),
                mask=mask,
                mask_3=mask_3,
                random_r=random_r,
                random_tr=random_tr,
                center_mean=center_mean,
                extra_shift=extra_shift,
            )
        if extra_shift is not None:
            raise ValueError(
                "extra_shift / guide_fn is only defined for stochastic_heun "
                f"(got sampling_solver={self.sampling_solver!r})"
            )
        if self.sampling_solver in AF3_SOLVERS:
            # Algorithm 18: the shared step of ``backends/af3``. The single-step
            # API always builds the direction, as the churn branch it replaces did.
            from tps_cofolding.backends.af3.segment import af3_direction_for_core, af3_gate_value
            from tps_cofolding.backends.af3.step import af3_step

            _mask, _mask_3, count = self._mask_terms(x.device, x.dtype)
            out = af3_step(
                atom_coords,
                sch,
                params=self.af3_params,
                denoise=lambda state, sigma: self._call_denoiser(state, sigma, batch_size=b),
                mask=mask,
                mask_3=mask_3,
                count=count,
                rotation=random_r,
                translation=random_tr,
                base_eps=eps,
                noise_scale=noise_scale,
                score_scale=score_scale,
                gate=af3_gate_value(self, sch.sigma_tm, schedule_power=float(schedule_power)),
                direction=af3_direction_for_core(self),
                prev_velocity=None,
                need_direction=True,
                record_tilt=self.record_tilt_direction,
            )
            return out.x_next, out.base_eps, random_r, random_tr, out.meta, out.denoised, out.x_noisy
        if self.tempering_direction != TILT_DIRECTION_DRIFT:
            raise ValueError(
                f"tempering_direction={self.tempering_direction!r} is only defined "
                f"for stochastic_heun (got sampling_solver={self.sampling_solver!r})"
            )

        c = noise_scale if isinstance(noise_scale, torch.Tensor) else float(noise_scale)
        if eps is None:
            from tps_cofolding.evaluation.tps.row_rng import fill_standard_normal

            z = torch.empty_like(x)
            fill_standard_normal(z)
            base_eps = sqrt(noise_var) * z
        else:
            if eps.shape != x.shape:
                raise ValueError(f"eps shape {eps.shape} != expected {x.shape}")
            base_eps = eps
            if noise_var > 0.0:
                z = base_eps / float(sqrt(noise_var))
            else:
                z = torch.zeros_like(base_eps)

        gamma = score_scale if isinstance(score_scale, torch.Tensor) else float(score_scale)
        # Joint (gamma, c) tempering draws the churn noise from
        # ``eta_k ~ N(s d_k, c^2 h_k I)`` with ``s = c^2 gamma - 1``. At c = 1
        # that is the score-tempering mean shift ``(gamma - 1) d_k``; on the
        # fluctuation-dissipation ladder ``gamma = 1/c^2`` the shift vanishes
        # and only the variance is tempered.
        shift = drift_shift_scale(score_scale=gamma, noise_scale=c)
        actual_eps = base_eps
        c_is_one = (
            bool(torch.allclose(c, torch.ones_like(c)))
            if isinstance(c, torch.Tensor)
            else float(c) == 1.0
        )
        if (not c_is_one) and noise_var > 0.0:
            if isinstance(c, torch.Tensor):
                c_b = c.to(device=base_eps.device, dtype=base_eps.dtype).reshape(-1)
                if int(c_b.numel()) == 1:
                    c_b = c_b.expand(int(base_eps.shape[0]))
                actual_eps = base_eps + (c_b.view(-1, 1, 1) - 1.0) * mask_3 * base_eps
            else:
                actual_eps = base_eps + (float(c) - 1.0) * mask_3 * base_eps

        score_linear: float | None = None
        score_quadratic: float | None = None
        eps_quadratic: float | None = None
        noise_dof: float | None = None
        eps_quadratic_t: torch.Tensor | None = None
        noise_dof_t: torch.Tensor | None = None
        always_score_stats = bool(
            getattr(self, "_always_record_score_tempering_stats", False),
        )
        if noise_var > 0.0 or always_score_stats:
            if noise_var > 0.0:
                from tps_cofolding.backends.boltz.reverse_sde_sampler import tempering_gate_value

                sigma_tm = float(sch.sigma_tm)
                sigma_max = float(self.schedule[0].sigma_tm)
                sigma_min = float(self.schedule[-1].sigma_t)
                denoised_pre = self._call_denoiser(x, sch.sigma_tm, batch_size=b)
                sig_sq = max(sigma_tm * sigma_tm, 1e-12)
                score = ((denoised_pre - x) / sig_sq) * mask_3
                c_gate = tempering_gate_value(
                    sigma_tm,
                    gate=self.tempering_gate,
                    sigma_max=sigma_max,
                    sigma_min=sigma_min,
                    power=float(schedule_power),
                )
                d_k = float(c_gate) * float(noise_var) * score
                if isinstance(shift, torch.Tensor):
                    shift_b = shift.to(device=d_k.device, dtype=d_k.dtype).reshape(-1)
                    if int(shift_b.numel()) == 1:
                        shift_b = shift_b.expand(int(d_k.shape[0]))
                    if bool((shift_b.abs() > 1e-15).any()):
                        actual_eps = actual_eps + shift_b.view(-1, 1, 1) * d_k
                elif abs(float(shift)) > 1e-15:
                    actual_eps = actual_eps + float(shift) * d_k
                h_safe = max(float(noise_var), 1e-12)
                r_k = actual_eps * mask_3
                linear = (r_k * d_k).sum(dim=(-2, -1)) / h_safe
                quadratic = (d_k * d_k).sum(dim=(-2, -1)) / h_safe
                eps_quadratic_t = (r_k * r_k).sum(dim=(-2, -1)) / h_safe
                noise_dof_t = 3.0 * mask.sum(dim=-1).to(dtype=r_k.dtype)
                score_linear = _stat_payload(linear)
                score_quadratic = _stat_payload(quadratic)
                eps_quadratic = _stat_payload(eps_quadratic_t)
                noise_dof = _stat_payload(noise_dof_t)
            else:
                # Deterministic step: no noise is injected, so every tempering
                # statistic is identically zero.
                score_linear = 0.0
                score_quadratic = 0.0
                eps_quadratic = 0.0
                noise_dof = 0.0

        log_w_k: float | torch.Tensor = 0.0
        if (not c_is_one) and eps_quadratic_t is not None and noise_dof_t is not None:
            # ``step_logw`` carries only the variance channel of the joint
            # weight; the drift channel stays in ``(L_k, Q_k)`` so that
            # score-tempering paths keep an all-zero ``step_logw`` and no
            # consumer double counts.
            if isinstance(c, torch.Tensor):
                c_b = c.to(device=eps_quadratic_t.device, dtype=eps_quadratic_t.dtype).reshape(-1)
                if int(c_b.numel()) == 1:
                    c_b = c_b.expand(int(eps_quadratic_t.shape[0]))
                log_w_tensor = (
                    noise_dof_t * torch.log(c_b)
                    + 0.5 * (1.0 / (c_b * c_b) - 1.0) * eps_quadratic_t
                )
            else:
                cf = float(c)
                log_w_tensor = (
                    noise_dof_t * log(cf)
                    + 0.5 * (1.0 / (cf * cf) - 1.0) * eps_quadratic_t
                )
            log_w_k = _stat_payload(log_w_tensor)

        x_noisy = x + actual_eps

        t_hat = sch.t_hat
        atom_coords_denoised = self._call_denoiser(x_noisy, t_hat, batch_size=b)

        if self.diffusion.alignment_reverse_diff:
            x_noisy = weighted_rigid_align(
                x_noisy.float(),
                atom_coords_denoised.float(),
                self.atom_mask.float(),
                self.atom_mask.float(),
            )
            x_noisy = x_noisy.to(atom_coords_denoised)

        step_scale = self.diffusion.step_scale
        sigma_t = sch.sigma_t
        use_heun = (
            self.sampling_solver == "heun"
            and step_idx < self.num_sampling_steps - 1
            and float(sigma_t) > 0.0
        )

        if use_heun:
            from tps_cofolding.backends.boltz.edm_sampler import heun_velocity_blend

            d_cur = self._velocity_from_denoise(
                x_noisy, atom_coords_denoised, t_hat,
            )
            sigma_mid = 0.5 * (float(t_hat) + float(sigma_t))
            x_mid = x_noisy + step_scale * (sigma_mid - float(t_hat)) * d_cur
            denoised_mid = self._call_denoiser(x_mid, sigma_mid, batch_size=b)
            if self.diffusion.alignment_reverse_diff:
                x_mid = weighted_rigid_align(
                    x_mid.float(),
                    denoised_mid.float(),
                    self.atom_mask.float(),
                    self.atom_mask.float(),
                ).to(denoised_mid.dtype)
            d_prime = self._velocity_from_denoise(
                x_mid, denoised_mid, sigma_mid,
            )
            denoised_over_sigma = heun_velocity_blend(d_cur, d_prime)
            x_next = x_noisy + step_scale * (sigma_t - t_hat) * denoised_over_sigma
        else:
            # Euler update. ``alignment_reverse_diff`` only affects ``x_noisy``
            # (handled above); the reverse step itself is identical either way.
            denoised_over_sigma = self._velocity_from_denoise(
                x_noisy, atom_coords_denoised, t_hat,
            )
            x_next = x_noisy + step_scale * (sigma_t - t_hat) * denoised_over_sigma

        meta = {
            "sigma_tm": sch.sigma_tm,
            "sigma_t": sigma_t,
            "t_hat": t_hat,
            "noise_var": noise_var,
            "step_scale": float(step_scale),
            "center_mean": center_mean,
            "log_w_k": log_w_k,
            # ``c`` may be a per-replica tensor under cross-replica batched
            # shooting; keep it tensor-safe like the stochastic-Heun cores above
            # (metadata only -- ``path_from_segment`` never reads this field).
            "noise_scale": c if not isinstance(c, torch.Tensor) else c.detach(),
            "score_scale": gamma,
        }
        if score_linear is not None:
            meta["score_linear"] = score_linear
        if score_quadratic is not None:
            meta["score_quadratic"] = score_quadratic
        if eps_quadratic is not None:
            meta["eps_quadratic"] = eps_quadratic
        if noise_dof is not None:
            meta["noise_dof"] = noise_dof
        return x_next, base_eps, random_r, random_tr, meta, atom_coords_denoised, x_noisy

    def single_forward_step_deterministic_identity(
        self,
        atom_coords: torch.Tensor,
        step_idx: int,
        *,
        eps: torch.Tensor | None = None,
        noise_scale: Scale = 1.0,
        score_scale: Scale = 1.0,
        schedule_power: float = 2.0,
        extra_shift: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any], torch.Tensor, torch.Tensor]:
        """Same physics as :meth:`single_forward_step` but with **identity** SE(3) aug.

        Uses ``R = I`` and ``translation = 0`` instead of random Haar/translation.
        Intended for probability-flow / Jacobian post-processing where the map
        must be a deterministic function of coordinates (no extra stochastic draws).

        Parameters
        ----------
        atom_coords
            (B, M, 3) coordinates before this step.
        step_idx
            Index into the sampling loop ``0 .. num_sampling_steps - 1``.
        eps
            Optional churn noise matching ``noise_var`` for this step.  If ``None``,
            draws the same Gaussian churn as the stochastic forward step.
        noise_scale, score_scale, schedule_power
            Joint tempering knobs, as on :meth:`single_forward_step`.

        Returns
        -------
        Same tuple as :meth:`_single_forward_step_core`.
        """
        return self._single_forward_step_core(
            atom_coords,
            step_idx,
            eps=eps,
            deterministic_identity=True,
            noise_scale=noise_scale,
            score_scale=score_scale,
            schedule_power=float(schedule_power),
            extra_shift=extra_shift,
        )

    def single_forward_step(
        self,
        atom_coords: torch.Tensor,
        step_idx: int,
        *,
        eps: torch.Tensor | None = None,
        noise_scale: Scale = 1.0,
        score_scale: Scale = 1.0,
        schedule_power: float = 2.0,
        extra_shift: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """One Boltz-2 reverse step (denoise toward lower sigma).

        Parameters
        ----------
        atom_coords
            (B, M, 3) coordinates before this step (B = multiplicity).
        step_idx
            Index into the sampling loop ``0 .. num_sampling_steps - 1``.
        noise_scale
            Per-replica churn-noise variance scale ``c`` (1.0 = base model).
        score_scale
            Score-tempering scale ``gamma`` via churn mean shift (1.0 = base).
        schedule_power
            Gate exponent for ``c(sigma)`` in score tempering.
        """
        x_next, eps, random_r, random_tr, meta, _, _ = self._single_forward_step_core(
            atom_coords,
            step_idx,
            eps=eps,
            noise_scale=noise_scale,
            score_scale=score_scale,
            schedule_power=float(schedule_power),
            extra_shift=extra_shift,
        )
        return x_next, eps, random_r, random_tr, meta

    def single_forward_step_trainable(
        self,
        atom_coords: torch.Tensor,
        step_idx: int,
        eps: torch.Tensor | None = None,
        *,
        noise_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any], torch.Tensor, torch.Tensor]:
        """Forward step with autograd through the score network (RL fine-tuning).

        Callers should run rollout under ``torch.no_grad`` and replay with stored
        ``eps`` and detached ``x_prev`` as appropriate.
        """
        return self._single_forward_step_core(
            atom_coords, step_idx, eps=eps, noise_scale=float(noise_scale),
        )


    @torch.inference_mode()
    def generate_segment(
        self,
        atom_coords: torch.Tensor,
        start_step: int,
        end_step: int,
        *,
        noise_scale: Scale = 1.0,
        score_scale: Scale = 1.0,
        schedule_power: float = 2.0,
        guide_fn: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
        eps_overrides: Sequence[torch.Tensor | None] | None = None,
        aug_overrides: Sequence[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
        prefix_velocity: torch.Tensor | None = None,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[dict[str, Any]]]:
        """Apply forward steps ``start_step .. end_step - 1`` inclusive."""
        if guide_fn is not None and self.sampling_solver not in STOCHASTIC_HEUN_SOLVERS:
            raise ValueError(
                "guide_fn is only defined for stochastic_heun "
                f"(got sampling_solver={self.sampling_solver!r})"
            )
        if self.sampling_solver in AF3_SOLVERS:
            from tps_cofolding.backends.af3.segment import af3_segment

            self._assert_coords_device(atom_coords)
            if self._schedule is None:
                self.build_schedule()
            return af3_segment(
                self,
                atom_coords,
                int(start_step),
                int(end_step),
                noise_scale=noise_scale,
                score_scale=score_scale,
                schedule_power=float(schedule_power),
                eps_overrides=eps_overrides,
                aug_overrides=aug_overrides,
                prefix_velocity=prefix_velocity,
            )
        if aug_overrides is not None or prefix_velocity is not None:
            raise ValueError("aug_overrides / prefix_velocity are Algorithm 18 replay inputs")
        n_steps = int(end_step) - int(start_step)
        if n_steps < 0:
            raise ValueError(f"end_step {end_step} < start_step {start_step}")
        # Stochastic Heun is a reverse-SDE integrator: Haar/translation aug
        # would make the Gaussian RN conditional on a random frame.
        identity_aug = self.sampling_solver in STOCHASTIC_HEUN_SOLVERS
        step_fn = (
            self.single_forward_step_deterministic_identity
            if identity_aug
            else self.single_forward_step
        )
        traj_buf = atom_coords.new_empty((n_steps + 1, *atom_coords.shape))
        traj_buf[0] = atom_coords
        eps_buf = atom_coords.new_empty((n_steps, *atom_coords.shape)) if n_steps else None
        r_buf: torch.Tensor | None = None
        t_buf: torch.Tensor | None = None
        meta_list: list[dict[str, Any]] = []
        x = atom_coords
        for i, s in enumerate(range(start_step, end_step)):
            extra_shift = None if guide_fn is None else guide_fn(x, s)
            if extra_shift is not None:
                extra_shift = extra_shift.detach().to(dtype=x.dtype, device=x.device)
                if (
                    self._preconditioned_pfn_compiled is not None
                    and _cudagraph_mark_step_begin is not None
                ):
                    _cudagraph_mark_step_begin()
            step_eps = None
            if eps_overrides is not None:
                if len(eps_overrides) != n_steps:
                    raise ValueError(
                        f"eps_overrides length {len(eps_overrides)} != "
                        f"segment length {n_steps}",
                    )
                step_eps = eps_overrides[i]
            out = step_fn(
                x,
                s,
                eps=step_eps,
                noise_scale=noise_scale,
                score_scale=score_scale,
                schedule_power=float(schedule_power),
                extra_shift=extra_shift,
            )
            x, eps, rr, tr, meta = out[:5]
            traj_buf[i + 1] = x
            if eps_buf is not None:
                eps_buf[i] = eps
            if not identity_aug:
                if r_buf is None:
                    r_buf = rr.new_empty((n_steps, *rr.shape))
                    t_buf = tr.new_empty((n_steps, *tr.shape))
                r_buf[i] = rr
                t_buf[i] = tr
            meta_list.append(meta)
        traj = [traj_buf[i] for i in range(n_steps + 1)]
        eps_list = [eps_buf[i] for i in range(n_steps)] if eps_buf is not None else []
        r_list = [r_buf[i] for i in range(n_steps)] if r_buf is not None else []
        t_list = [t_buf[i] for i in range(n_steps)] if t_buf is not None else []
        return traj, eps_list, r_list, t_list, meta_list
