"""GPU acceleration levers for the OF3p diffusion denoiser.

The OF3p backend runs the denoiser in eager float32 with no ``torch.compile``,
while the Boltz-2 backend has carried compile, bf16 autocast, and static-shape
batch padding for some time (see
:class:`~tps_cofolding.backends.boltz.gpu_core.BoltzSamplerCore` and
``docs/oneopes_gpu_profile.md``). That gap matters for the ConforNet arm of the
ablation campaign, which spends 200 reverse-SDE Euler steps per round against
Boltz's 64 Heun steps -- roughly three times the network evaluations per round.

``boltz_compile: true`` already appears in the ConforNet campaign YAMLs but is
dead on this path: the OF3p kernel builder never reads it. This module is what
makes those flags mean something, and it keeps the levers separable so each can
be gated on its own numerical-parity check rather than switched on as a bundle.

Two further levers are exact or near-exact rather than precision trades:

* ``cache_conditioning`` routes the call through
  :class:`~tps_cofolding.backends.of3p.diffusion_cache.CachedOF3pDiffusion`,
  which computes the trunk-only pair conditioning and every block's pair bias
  once per trunk instead of on every denoiser call.
* ``matmul_precision="high"`` lets float32 matmuls use TF32 tensor cores inside
  the denoiser only; the trunk, CVs and bias stay on full float32.

Notes
-----
Zero-padding the batch onto a fixed compile bucket is only sound because the
diffusion module is independent across the sample axis -- attention mixes
tokens and atoms, never samples. The padded rows are discarded before return,
so they cannot influence the real ones.
"""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import torch

logger = logging.getLogger(__name__)

try:  # torch >= 2.4
    from torch.compiler import cudagraph_mark_step_begin as _cudagraph_mark_step_begin
except ImportError:  # pragma: no cover - older torch
    _cudagraph_mark_step_begin = None

__all__ = ["OF3pAccelConfig", "OF3pDenoiserAccel"]

#: Accepted ``system.of3p_inference_dtype`` values.
_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "half": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}

#: Accepted ``system.of3p_matmul_precision`` values (``torch`` spellings).
#: ``highest`` is plain float32; ``high`` allows TF32 tensor cores.
_MATMUL_PRECISIONS = frozenset({"highest", "high"})


def _build_compile_batch_buckets(
    pad: int,
    n_buckets: int,
    *,
    spacing: str = "halving",
) -> tuple[int, ...]:
    """Static compile-shape ladder up to ``pad`` (``'halving'`` or ``'linear'``).

    Identical to
    :meth:`~tps_cofolding.backends.boltz.gpu_core.BoltzSamplerCore._build_compile_batch_buckets`
    so the two backends pad to the same shapes for the same walker count.
    """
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


def _resolve_dtype(raw: Any) -> torch.dtype | None:
    """Map a config value to a torch dtype; ``float32``/``None`` mean "off"."""
    if raw is None:
        return None
    if isinstance(raw, torch.dtype):
        return None if raw is torch.float32 else raw
    key = str(raw).strip().lower()
    if key in ("", "none", "off"):
        return None
    if key not in _DTYPES:
        raise ValueError(
            f"system.of3p_inference_dtype must be one of "
            f"{sorted(set(_DTYPES))}; got {raw!r}",
        )
    dtype = _DTYPES[key]
    return None if dtype is torch.float32 else dtype


def _env_int(name: str) -> int | None:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else None


def _env_bool(name: str) -> bool | None:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return None
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean; got {raw!r}")


@dataclass(frozen=True)
class OF3pAccelConfig:
    """Which OF3p denoiser accelerations to enable.

    Attributes
    ----------
    compile_model :
        Wrap the diffusion module in ``torch.compile``.
    compile_mode :
        ``torch.compile`` mode; ``reduce-overhead`` enables CUDA graphs, which
        is where most of the win is for a small per-step kernel.
    compile_batch_pad :
        Pad the sample axis up to this many rows so the compiled graph sees one
        static leading dimension. ``None`` leaves the batch as-is, which costs
        a Dynamo recompile per distinct batch size.
    compile_batch_buckets :
        How many halving shapes below ``compile_batch_pad`` to allow.
    inference_dtype :
        Autocast dtype for the denoiser, or ``None`` for full float32. A
        campaign asking for a reduced-precision dtype must also set
        ``system.of3p_allow_reduced_precision``; the parity sweep rejected bf16
        on this backend (see :meth:`from_campaign`).
    high_precision_attention :
        Value of the module's ``use_high_precision_attention`` flag. Forced off
        when ``inference_dtype`` is set, since the flag would otherwise
        upcast the attention back to float32 and cancel the point of bf16.
    cache_conditioning :
        Compute the trunk-only pair conditioning and per-block pair biases once
        per trunk (:mod:`~tps_cofolding.backends.of3p.diffusion_cache`) rather
        than on every denoiser call.
    matmul_precision :
        ``torch.set_float32_matmul_precision`` value applied around each
        denoiser call: ``highest`` (plain float32) or ``high`` (TF32).
    """

    compile_model: bool = False
    compile_mode: str = "reduce-overhead"
    compile_batch_pad: int | None = None
    compile_batch_buckets: int = 4
    inference_dtype: torch.dtype | None = None
    high_precision_attention: bool = True
    cache_conditioning: bool = True
    matmul_precision: str = "highest"
    buckets: tuple[int, ...] = field(default_factory=tuple, compare=False)

    def __post_init__(self) -> None:
        if self.matmul_precision not in _MATMUL_PRECISIONS:
            raise ValueError(
                f"matmul_precision must be one of {sorted(_MATMUL_PRECISIONS)}; "
                f"got {self.matmul_precision!r}",
            )
        if self.compile_batch_pad is not None and int(self.compile_batch_pad) < 1:
            raise ValueError(
                f"compile_batch_pad must be >= 1; got {self.compile_batch_pad}",
            )
        if int(self.compile_batch_buckets) < 1:
            raise ValueError(
                f"compile_batch_buckets must be >= 1; got {self.compile_batch_buckets}",
            )
        resolved: tuple[int, ...] = ()
        if self.compile_batch_pad is not None:
            spacing = os.environ.get("TPS_COMPILE_BATCH_BUCKET_SPACING", "").strip() or "halving"
            resolved = _build_compile_batch_buckets(
                int(self.compile_batch_pad),
                int(self.compile_batch_buckets),
                spacing=spacing,
            )
        object.__setattr__(self, "buckets", resolved)

    @classmethod
    def from_campaign(cls, campaign_cfg: dict[str, Any]) -> OF3pAccelConfig:
        """Read the accel flags out of a campaign config.

        Uses ``system.boltz_compile`` / ``system.boltz_compile_mode`` rather
        than an OF3p-specific spelling, because those are the keys the existing
        ConforNet YAMLs already carry -- they were simply never honoured here.
        ``TPS_COMPILE_BATCH_PAD`` / ``TPS_COMPILE_BATCH_BUCKETS`` supply the
        padding, matching the Boltz core's environment contract.
        """
        system = (campaign_cfg or {}).get("system") or {}
        study = (campaign_cfg or {}).get("study") or {}

        def _pick(key: str, default: Any = None) -> Any:
            if key in system:
                return system[key]
            if key in study:
                return study[key]
            return default

        dtype = _resolve_dtype(_pick("of3p_inference_dtype"))
        if dtype is not None and not bool(_pick("of3p_allow_reduced_precision", False)):
            raise ValueError(
                f"system.of3p_inference_dtype={_pick('of3p_inference_dtype')!r} runs "
                "the OF3p denoiser in reduced precision, which the parity sweep "
                "rejected: bf16 moved the reverse-SDE score by 8.6% at sigma 1.2 "
                "against a 2% budget (outputs/profile/of3p_accel/"
                "pf0708_b2_sigma_sweep.json, docs/oneopes_gpu_profile.md). Re-run "
                "scripts/validate_of3p_accel_parity.py and set "
                "system.of3p_allow_reduced_precision: true to override.",
            )
        pad = _pick("compile_batch_pad")
        pad = int(pad) if pad is not None else _env_int("TPS_COMPILE_BATCH_PAD")
        buckets = _pick("compile_batch_buckets")
        if buckets is None:
            buckets = _env_int("TPS_COMPILE_BATCH_BUCKETS")
        env_compile = _env_bool("TPS_OF3P_COMPILE")
        return cls(
            compile_model=(
                env_compile
                if env_compile is not None
                else bool(_pick("boltz_compile", False))
            ),
            compile_mode=str(_pick("boltz_compile_mode", "reduce-overhead")),
            compile_batch_pad=pad,
            compile_batch_buckets=int(buckets) if buckets is not None else 4,
            inference_dtype=dtype,
            # bf16 and high-precision attention are mutually defeating.
            high_precision_attention=dtype is None,
            cache_conditioning=bool(_pick("of3p_cache_conditioning", True)),
            matmul_precision=str(_pick("of3p_matmul_precision", "highest")),
        )


class OF3pDenoiserAccel:
    """Apply compile / autocast / batch-padding around an OF3p diffusion module.

    The wrapper owns three things the raw ``denoise_net`` closure should not
    have to: which module object to call (compiled or eager), what static batch
    shape to present, and what dtype to run in. Call sites that need the real
    OF3p keyword signature go through :meth:`forward_flags` and the padding
    helpers instead of :meth:`__call__`; :meth:`__call__` exists for the simple
    ``(x_noisy, t_hat) -> denoised`` contract used in tests and benchmarks.
    """

    def __init__(
        self,
        module: Any,
        config: OF3pAccelConfig,
        cached_module: Any | None = None,
    ) -> None:
        self._config = config
        self._raw = module
        self._cached = cached_module
        self._eager = self._select_eager()
        self._compiled: Any | None = None
        if config.compile_model:
            self._compiled = torch.compile(self._eager, mode=config.compile_mode)
            logger.info(
                "OF3p denoiser compiled (mode=%s, batch_pad=%s, dtype=%s, "
                "cached_conditioning=%s, matmul_precision=%s)",
                config.compile_mode,
                config.compile_batch_pad,
                config.inference_dtype,
                self.uses_cached_conditioning,
                config.matmul_precision,
            )

    def _select_eager(self) -> Any:
        if self._config.cache_conditioning and self._cached is not None:
            return self._cached
        return self._raw

    # --- introspection ----------------------------------------------------

    @property
    def config(self) -> OF3pAccelConfig:
        return self._config

    @property
    def eager_module(self) -> Any:
        return self._eager

    @property
    def compiled_module(self) -> Any | None:
        return self._compiled

    @property
    def compile_batch_buckets(self) -> tuple[int, ...]:
        return self._config.buckets

    @property
    def raw_module(self) -> Any:
        """The OpenFold3 ``DiffusionModule`` itself, uncached."""
        return self._raw

    @property
    def cached_module(self) -> Any | None:
        return self._cached

    @property
    def uses_cached_conditioning(self) -> bool:
        """Whether calls go through the per-trunk conditioning cache."""
        return self._eager is self._cached and self._cached is not None

    def to(self, device: str | torch.device) -> OF3pDenoiserAccel:
        """Move the wrapped module(s); returns ``self`` for chaining."""
        for module in (self._raw, self._cached):
            if module is not None and hasattr(module, "to"):
                module.to(device)
        return self

    def set_compile(self, *, enabled: bool, mode: str | None = None) -> None:
        """Turn compilation on or off on an already-constructed wrapper.

        A numerical-parity probe has to compare compiled against eager output
        for the *same* weights, and loading the OF3p trunk takes minutes; this
        lets one loaded session serve both arms. Not used by the sampling path,
        which fixes the setting at construction.
        """
        if not enabled:
            self._compiled = None
            return
        resolved = str(mode or self._config.compile_mode)
        self._compiled = torch.compile(self._eager, mode=resolved)

    def set_inference_dtype(self, dtype: torch.dtype | None) -> None:
        """Swap the autocast dtype on a live wrapper, for the same reason."""
        object.__setattr__(self._config, "inference_dtype", dtype)
        object.__setattr__(self._config, "high_precision_attention", dtype is None)

    def set_cache_conditioning(self, enabled: bool) -> None:
        """Route calls through the cached or the raw module, for parity arms.

        Drops any compiled graph, since it was traced for the other module;
        call :meth:`set_compile` again afterwards if needed.
        """
        if enabled and self._cached is None:
            raise ValueError("no cached module was built for this wrapper")
        object.__setattr__(self._config, "cache_conditioning", bool(enabled))
        self._eager = self._select_eager()
        self._compiled = None

    def set_matmul_precision(self, precision: str) -> None:
        """Swap the float32 matmul precision on a live wrapper, for parity arms."""
        if precision not in _MATMUL_PRECISIONS:
            raise ValueError(
                f"matmul_precision must be one of {sorted(_MATMUL_PRECISIONS)}; "
                f"got {precision!r}",
            )
        object.__setattr__(self._config, "matmul_precision", precision)

    def active_module(self, *, grad_enabled: bool | None = None) -> Any:
        """The module to call now: compiled only while autograd is off.

        A ``reduce-overhead`` graph is captured for inference; routing a
        gradient-enabled call into it would either break capture or silently
        detach. Boltz makes the same distinction.
        """
        enabled = torch.is_grad_enabled() if grad_enabled is None else bool(grad_enabled)
        if self._compiled is not None and not enabled:
            return self._compiled
        return self._eager

    def forward_flags(self) -> dict[str, bool]:
        """Module keyword flags implied by the dtype choice."""
        return {
            "use_high_precision_attention": bool(
                self._config.high_precision_attention,
            ),
        }

    # --- shape and dtype plumbing ----------------------------------------

    def pad_target_for_batch(self, batch_size: int) -> int | None:
        """Smallest compile bucket at or above ``batch_size``, else ``None``."""
        pad = self._config.compile_batch_pad
        if pad is None or batch_size >= pad:
            return None
        for bucket in self._config.buckets:
            if bucket >= batch_size:
                return bucket
        return pad

    def coords_for_module(self, x: torch.Tensor) -> torch.Tensor:
        """Cast float64 coordinates to float32 before the module.

        ``torch.autocast(..., dtype=bfloat16)`` does not downcast float64, so a
        float64 state would reach bf16 weights and die in einsum. Same reason
        as :func:`~tps_cofolding.backends.boltz.gpu_core.coords_for_compiled_network`.
        """
        return x.to(dtype=torch.float32) if x.dtype == torch.float64 else x

    def pad_batch(
        self,
        x_noisy: torch.Tensor,
        t_hat: torch.Tensor | float,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Pad coordinates and sigma up to a compile bucket.

        Returns
        -------
        tuple
            ``(x_padded, sigma_padded, real_batch)``. Slice the module output
            back to ``real_batch`` with :meth:`unpad`.
        """
        batch_size = int(x_noisy.shape[0])
        if isinstance(t_hat, (int, float)):
            sigma = torch.full(
                (batch_size,),
                float(t_hat),
                device=x_noisy.device,
                dtype=x_noisy.dtype,
            )
        else:
            sigma = t_hat.to(device=x_noisy.device, dtype=x_noisy.dtype).reshape(-1)
            if sigma.shape[0] == 1 and batch_size > 1:
                sigma = sigma.expand(batch_size)
            elif sigma.shape[0] not in (1, batch_size):
                raise ValueError(
                    f"sigma batch {sigma.shape[0]} != coordinate batch {batch_size}",
                )
        target = self.pad_target_for_batch(batch_size)
        if target is None:
            return x_noisy, sigma, batch_size
        n_pad = target - batch_size
        x_padded = torch.cat(
            [x_noisy, x_noisy.new_zeros((n_pad, *x_noisy.shape[1:]))], dim=0,
        )
        # Pad with a real sigma, not zero: the module takes log(t / sigma_data),
        # so zero-sigma rows would be NaN (harmless to the real rows, but it
        # trips any finiteness check on the raw output).
        sigma_padded = torch.cat([sigma, sigma[:1].expand(n_pad)], dim=0)
        return x_padded, sigma_padded, batch_size

    @staticmethod
    def unpad(out: torch.Tensor, real_batch: int) -> torch.Tensor:
        """Drop padded rows."""
        return out[:real_batch] if out.shape[0] != real_batch else out

    def mark_step(self) -> None:
        """Open a new CUDA-graph step.

        ``reduce-overhead`` reuses its output buffers between replays, so each
        SDE step has to be marked or the previous step's output is overwritten
        while the trajectory still holds a reference to it.
        """
        if self._compiled is not None and _cudagraph_mark_step_begin is not None:
            _cudagraph_mark_step_begin()

    def autocast(self, device_type: str):
        """Autocast context for the configured dtype, or a no-op."""
        dtype = self._config.inference_dtype
        if dtype is None or device_type != "cuda":
            return torch.autocast(device_type, enabled=False)
        return torch.autocast(device_type, dtype=dtype)

    @contextlib.contextmanager
    def matmul_precision(self) -> Iterator[None]:
        """Apply the configured float32 matmul precision for one call.

        Scoped rather than process-wide so the trunk (re-run on every resume),
        the CVs and the bias keep full float32. Dynamo guards on this global,
        so a compiled graph is traced under the precision it runs with.
        """
        previous = torch.get_float32_matmul_precision()
        wanted = self._config.matmul_precision
        if previous == wanted:
            yield
            return
        torch.set_float32_matmul_precision(wanted)
        try:
            yield
        finally:
            torch.set_float32_matmul_precision(previous)

    @staticmethod
    def sigma_for_module(sigma: torch.Tensor, *, uniform: bool) -> torch.Tensor:
        """``(1, m)`` per-row sigma, or ``(1, 1)`` when every row shares it.

        A shared sigma lets the single conditioning (and every AdaLN projection
        of it) run once instead of once per walker, which is how OpenFold3's
        own sampler calls the module.
        """
        return sigma[:1].unsqueeze(0) if uniform else sigma.unsqueeze(0)

    # --- simple path ------------------------------------------------------

    def __call__(
        self,
        *,
        x_noisy: torch.Tensor,
        t_hat: torch.Tensor | float,
        **module_kwargs: Any,
    ) -> torch.Tensor:
        """Run the denoiser with every configured lever applied.

        Presents the ``(m, N, 3) -> (m, N, 3)`` contract; the module is called
        with the OF3p ``(1, m, N, 3)`` leading batch axis.
        """
        original_dtype = x_noisy.dtype
        x_work = self.coords_for_module(x_noisy)
        x_padded, sigma, real_batch = self.pad_batch(x_work, t_hat)
        uniform = isinstance(t_hat, (int, float)) or int(t_hat.numel()) == 1

        module = self.active_module()
        self.mark_step()
        xl = x_padded.unsqueeze(0)
        t = self.sigma_for_module(sigma, uniform=uniform)
        with self.autocast(x_padded.device.type), self.matmul_precision():
            out = module(
                xl_noisy=xl,
                t=t,
                **self.forward_flags(),
                **module_kwargs,
            )
        if out.ndim == 4:
            out = out.squeeze(0)
        out = self.unpad(out, real_batch)
        return out.to(dtype=original_dtype)
