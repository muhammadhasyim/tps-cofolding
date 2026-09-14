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

Notes
-----
Zero-padding the batch onto a fixed compile bucket is only sound because the
diffusion module is independent across the sample axis -- attention mixes
tokens and atoms, never samples. The padded rows are discarded before return,
so they cannot influence the real ones.
"""

from __future__ import annotations

import logging
import os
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


def _build_compile_batch_buckets(pad: int, n_buckets: int) -> tuple[int, ...]:
    """Halving ladder of static compile shapes up to ``pad``.

    Identical to
    :meth:`~tps_cofolding.backends.boltz.gpu_core.BoltzSamplerCore._build_compile_batch_buckets`
    so the two backends pad to the same shapes for the same walker count.

    Parameters
    ----------
    pad :
        Largest static batch shape, in samples.
    n_buckets :
        Number of distinct shapes to allow. Each additional bucket halves the
        previous one, trading one more Dynamo compile for less wasted compute
        on small batches.
    """
    if n_buckets < 1:
        raise ValueError(f"compile_batch_buckets must be >= 1; got {n_buckets}")
    if pad < 1:
        raise ValueError(f"compile_batch_pad must be >= 1; got {pad}")
    sizes: list[int] = [pad]
    size = pad
    for _ in range(n_buckets - 1):
        size = max(1, -(-size // 2))
        sizes.append(size)
    return tuple(sorted(set(sizes)))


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
    """

    compile_model: bool = False
    compile_mode: str = "reduce-overhead"
    compile_batch_pad: int | None = None
    compile_batch_buckets: int = 4
    inference_dtype: torch.dtype | None = None
    high_precision_attention: bool = True
    buckets: tuple[int, ...] = field(default_factory=tuple, compare=False)

    def __post_init__(self) -> None:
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
            resolved = _build_compile_batch_buckets(
                int(self.compile_batch_pad), int(self.compile_batch_buckets),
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

    def __init__(self, module: Any, config: OF3pAccelConfig) -> None:
        self._config = config
        self._eager = module
        self._compiled: Any | None = None
        if config.compile_model:
            self._compiled = torch.compile(module, mode=config.compile_mode)
            logger.info(
                "OF3p denoiser compiled (mode=%s, batch_pad=%s, dtype=%s)",
                config.compile_mode,
                config.compile_batch_pad,
                config.inference_dtype,
            )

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

    def to(self, device: str | torch.device) -> OF3pDenoiserAccel:
        """Move the wrapped module; returns ``self`` for chaining."""
        if hasattr(self._eager, "to"):
            self._eager.to(device)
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
        sigma_padded = torch.cat([sigma, sigma.new_zeros((n_pad,))], dim=0)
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

        module = self.active_module()
        self.mark_step()
        xl = x_padded.unsqueeze(0)
        t = sigma.unsqueeze(0)
        with self.autocast(x_padded.device.type):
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
