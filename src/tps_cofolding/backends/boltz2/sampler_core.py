"""BoltzSamplerCore: Boltz-2 denoiser wrapper and Algorithm 18 diffusion steps.

Paper: Eq. (2) [eq:main-step], Eq. (4) [eq:main-seed], Eq. (14) [eq:main-tempering];
SI Alg. S1 [alg:iid-sampling], SI Alg. S5 [alg:score-temper].

:class:`BoltzSamplerCore` exposes the forward step path used by TPS
production: :meth:`single_forward_step`, :meth:`single_forward_step_trainable`,
:meth:`generate_segment`, and the deterministic-augmentation variant
:meth:`single_forward_step_deterministic_identity`.
"""

from __future__ import annotations

import logging
import os
import shutil
import sys
from collections.abc import Callable, Sequence
from typing import Any



import torch

try:
    from torch.compiler import cudagraph_mark_step_begin as _cudagraph_mark_step_begin
except ImportError:  # pragma: no cover - torch<2.4
    _cudagraph_mark_step_begin = None

from boltz.model.modules.utils import compute_random_augmentation

from tps_cofolding.diffusion.params import AF3Params, StepSchedule
from tps_cofolding.backends.boltz2.network_kwargs import boltz_network_kwargs as _kwargs_for_preconditioned_forward
from tps_cofolding.enhanced.tempering.distribution import (
    TILT_DIRECTION_DRIFT,
    TILT_PLACEMENT_INNOVATION,
    normalize_tilt_placement,
)
from tps_cofolding.enhanced.tempering.distribution import Scale
from tps_cofolding.backends.boltz2.einsum import einsum


def coords_for_compiled_network(x: torch.Tensor) -> torch.Tensor:
    """Cast float64 coords to float32 before the compiled / autocast denoiser.

    ``torch.autocast(..., dtype=bfloat16)`` does not downcast float64. A
    float64 state then hits bf16 Boltz weights and dies in einsum.
    """
    if x.dtype == torch.float64:
        return x.to(dtype=torch.float32)
    return x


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


from tps_cofolding.diffusion.params import AF3_SOLVERS  # noqa: E402  (boltz-free home of the solver names)
_KNOWN_SAMPLING_SOLVERS = AF3_SOLVERS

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

class BoltzSamplerCore:
    """Wraps :class:`boltz.model.modules.diffusionv2.AtomDiffusion` for TPS rollouts.

    Paper: Eq. (2) [eq:main-step], Eq. (14) [eq:main-tempering];
    SI Alg. S1 [alg:iid-sampling], SI Alg. S5 [alg:score-temper].

    An explicit :meth:`build_schedule` length is preserved until :meth:`build_schedule`
    is called again; :meth:`sample_initial_noise` does not reset the step count to
    the checkpoint default.

    ``quotient_space_sampling=True`` applies the horizontal projection in a
    mask-centered coordinate frame, removing rotational vertical motion.  The
    Boltz random translation is kept as an auxiliary stochastic draw in the
    extended path state rather than projected out as a CoM-free SE(3)
    coordinate.

    The production path runs it through :mod:`tps_cofolding.backends.boltz2.kernel` and the round loop of
    :mod:`tps_cofolding.tps`.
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
            Keep each stochastic-Heun step's tilt direction ``d_k`` and replica
            on the path. A replica ladder needs them to re-standardize stored
            noise when a swap moves a path to another replica; they cost one more
            trajectory-sized tensor, so untempered runs leave this off.
        tilt_placement : str
            Where the replica tilt enters a stochastic-Heun step. ``innovation``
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
            One round of replica exchange presents several batch sizes to the denoiser -- the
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
        # Algorithm 18: build the tilt direction on every path (some replica of
        # the ladder shifts along it). Builders clear it for shift-free ladders.
        self.always_direction = True
        # ``None`` keeps the legacy ramp driven by ``schedule_power``.
        self.tempering_gate: Any | None = None
        self.tempering_direction: str = TILT_DIRECTION_DRIFT
        # Keep masks on the same device as the score network (required for rigid align / batching).
        self.atom_mask = atom_mask.to(device=self.diffusion.device)
        self.network_condition_kwargs = network_condition_kwargs
        # Strip once. Reuse the same tensor objects on every NFE so compile
        # guards stay stable and we do not clone token_trans_bias per call.
        self._forward_kwargs = _kwargs_for_preconditioned_forward(
            dict(self.network_condition_kwargs),
        )
        from tps_cofolding.backends.boltz2.diffusion_accel import (
            AcceleratedPreconditionedDenoiser,
            boltz_diffusion_accel_enabled,
            boltz_diffusion_sdpa_enabled,
            is_boltz2_diffusion_module,
            prepare_accelerated_forward_kwargs,
        )

        score_model = getattr(self.diffusion, "score_model", None)
        self._use_diffusion_accel = bool(
            boltz_diffusion_accel_enabled() and is_boltz2_diffusion_module(score_model)
        )
        # Keep the raw denoiser on ``diffusion`` for trainable-finetuning paths (grad).
        pfn_raw = self.diffusion.preconditioned_network_forward
        self._preconditioned_pfn_grad: Any = pfn_raw
        if self._use_diffusion_accel:
            self._forward_kwargs = prepare_accelerated_forward_kwargs(
                score_model,
                self._forward_kwargs,
            )
            pfn_infer: Any = AcceleratedPreconditionedDenoiser(
                self.diffusion,
                use_sdpa=boltz_diffusion_sdpa_enabled(),
            )
        else:
            pfn_infer = pfn_raw
        self._preconditioned_pfn_uncompiled: Any = pfn_infer
        self._preconditioned_pfn_compiled: Any | None = None
        if compile_model:
            # torch.compile -> inductor -> Triton compiles driver.c with #include "cuda.h".
            # Conda PyTorch envs often lack toolkit headers under sys.prefix; system CUDA is
            # typically /usr/local/cuda/include, so expose it to gcc via CPATH.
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
                pfn_infer,
                mode=compile_mode,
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
        self._pad_buffer_cache: dict[
            tuple[int, int, torch.dtype, torch.device],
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
        uniform_sigma: bool = False,
    ) -> torch.Tensor:
        """Route to compiled/accelerated denoiser under inference (no autograd)."""
        if torch.is_grad_enabled():
            return self._preconditioned_pfn_grad(
                x_noisy, sigma_t_hat, network_condition_kwargs=network_condition_kwargs
            )
        extra = {"uniform_sigma": uniform_sigma} if self._use_diffusion_accel else {}
        if self._preconditioned_pfn_compiled is not None:
            self._hint_dynamic_batch(x_noisy, sigma_t_hat)
            _cudagraph_mark_step_begin()
            return self._preconditioned_pfn_compiled(
                x_noisy,
                sigma_t_hat,
                network_condition_kwargs=network_condition_kwargs,
                **extra,
            )
        return self._preconditioned_pfn_uncompiled(
            x_noisy,
            sigma_t_hat,
            network_condition_kwargs=network_condition_kwargs,
            **extra,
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
        """Sample initial Gaussian coordinates ``x_0 ~ N(0, sigma_0^2 I)`` (``[B, N_atom, 3]``).

        Paper: Eq. (4) [eq:main-seed]; SI Alg. S1 [alg:iid-sampling].
        """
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
        from tps_cofolding.io.compute_cost import increment_nfe

        real_batch = int(batch_size)
        increment_nfe(real_batch)
        uniform_sigma = isinstance(sigma, (int, float)) or (
            isinstance(sigma, torch.Tensor) and int(sigma.numel()) == 1
        )
        x_work, sigma_work, padded_batch = self._maybe_pad_denoiser_batch(
            x_noisy, sigma, real_batch,
        )
        x_work = coords_for_compiled_network(x_work)
        if sigma_work.dtype == torch.float64:
            sigma_work = sigma_work.to(dtype=torch.float32)
        if self.score_provider is not None:
            kw = dict(self.network_condition_kwargs)
            kw.pop("steering_args", None)
            kw.pop("multiplicity", None)
            kwargs = dict(multiplicity=padded_batch, **kw)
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
        kwargs = dict(multiplicity=padded_batch, **kw)
        if self.inference_dtype is not None and x_work.device.type == "cuda":
            with torch.autocast("cuda", dtype=self.inference_dtype):
                out = self._call_preconditioned_network_forward(
                    x_work,
                    sigma_work,
                    network_condition_kwargs=kwargs,
                    uniform_sigma=uniform_sigma,
                )
            res = out[:real_batch].to(x_noisy.dtype)
            return res.clone() if self._preconditioned_pfn_compiled is not None else res
        out = self._call_preconditioned_network_forward(
            x_work,
            sigma_work,
            network_condition_kwargs=kwargs,
            uniform_sigma=uniform_sigma,
        )
        res = out[:real_batch]
        return res.clone() if self._preconditioned_pfn_compiled is not None else res

    def _maybe_pad_denoiser_batch(
        self,
        x_noisy: torch.Tensor,
        sigma: torch.Tensor | float,
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Pad coordinates and sigma to ``compile_batch_pad`` using cached device buffers."""
        is_scalar_sigma = isinstance(sigma, (int, float))
        target = self._pad_target_for_batch(batch_size)
        if target is None or batch_size >= target:
            if is_scalar_sigma:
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
            return x_noisy, sigma_t, batch_size

        n_atoms = int(x_noisy.shape[1])
        buf_key = (int(target), n_atoms, x_noisy.dtype, x_noisy.device)
        pad_cache = getattr(self, "_pad_buffer_cache", None)
        if pad_cache is None:
            pad_cache = {}
            self._pad_buffer_cache = pad_cache
        cached = pad_cache.get(buf_key)
        if cached is None:
            buf_x = torch.zeros((target, n_atoms, int(x_noisy.shape[2])), device=x_noisy.device, dtype=x_noisy.dtype)
            buf_s = torch.zeros((target,), device=x_noisy.device, dtype=x_noisy.dtype)
            cached = (buf_x, buf_s)
            pad_cache[buf_key] = cached
        buf_x, buf_s = cached
        buf_x[:batch_size].copy_(x_noisy)
        buf_x[batch_size:].zero_()
        if is_scalar_sigma:
            buf_s.fill_(float(sigma))
        else:
            sigma_t = sigma.to(device=x_noisy.device, dtype=x_noisy.dtype).reshape(-1)
            if sigma_t.shape[0] == 1:
                buf_s.copy_(sigma_t.expand(target))
            elif sigma_t.shape[0] == batch_size:
                buf_s[:batch_size].copy_(sigma_t)
                buf_s[batch_size:].copy_(sigma_t[:1].expand(target - batch_size))
            else:
                raise ValueError(
                    f"sigma batch {sigma_t.shape[0]} != coordinate batch {batch_size}"
                )
        return buf_x, buf_s, target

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

        if extra_shift is not None:
            raise ValueError(
                "extra_shift / guide_fn is not supported: this release does not include the stochastic Heun "
                f"integrator (got sampling_solver={self.sampling_solver!r})"
            )
        if self.sampling_solver in AF3_SOLVERS:
            # Algorithm 18: the shared step of ``backends/af3``. The single-step
            # API always builds the direction, as the churn branch it replaces did.
            from tps_cofolding.diffusion.segment import af3_direction_for_core, af3_gate_value
            from tps_cofolding.diffusion.step import af3_step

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
        raise ValueError(f"unknown sampling_solver {self.sampling_solver!r}; expected one of {sorted(AF3_SOLVERS)}")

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
        if guide_fn is not None:
            raise ValueError(
                "guide_fn is not supported: this release does not include the stochastic Heun integrator "
                f"(got sampling_solver={self.sampling_solver!r})"
            )
        if self.sampling_solver in AF3_SOLVERS:
            from tps_cofolding.diffusion.segment import af3_segment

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
        raise ValueError(f"unknown sampling_solver {self.sampling_solver!r}; expected one of {sorted(AF3_SOLVERS)}")
