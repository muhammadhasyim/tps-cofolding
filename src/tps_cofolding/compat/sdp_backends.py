"""Scaled dot-product attention backend helpers for second-order autograd.

PyTorch's flash and memory-efficient SDPA kernels do not implement double
backward.  td_potential ASBS builds a graph through ``grad_energy_wrt_coords``
(``create_graph=True``) and the Boltz flash-IPA denoiser, then calls
``loss.backward()`` on the RAM loss — which requires second derivatives through
attention.  The flash-IPA trunk's ``nn.TransformerEncoder`` (``seq_tfmr``) uses
SDPA internally and triggers::

    RuntimeError: derivative for aten::_scaled_dot_product_efficient_attention_backward
    is not implemented

Force the math SDPA kernel for those training runs.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterator
from typing import Any, Mapping

logger = logging.getLogger(__name__)

_TD_POTENTIAL_CONTROL_PARAMS = frozenset(
    {"time_dependent_potential", "td_potential"},
)


def is_td_potential_control_param(control_param: str | None) -> bool:
    """Return True when the adapter trains the time-dependent potential control."""
    return str(control_param or "").lower() in _TD_POTENTIAL_CONTROL_PARAMS


def is_td_potential_campaign_cfg(cfg: Mapping[str, Any]) -> bool:
    """Detect td_potential ASBS from a loaded campaign YAML dict."""
    sde_cfg = cfg.get("adjoint_sde")
    if not isinstance(sde_cfg, Mapping):
        return False
    adapter = sde_cfg.get("control_adapter")
    if not isinstance(adapter, Mapping):
        return False
    return is_td_potential_control_param(str(adapter.get("control_param", "")))


def force_math_sdp_backends(*, reason: str) -> None:
    """Disable flash/mem-efficient SDPA; use the math kernel (supports double backward)."""
    import torch

    if torch.cuda.is_available():
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    logger.info(
        "Configured math-only SDPA backends (%s); required for td_potential "
        "second-order backward through flash-IPA seq_tfmr.",
        reason,
    )


def configure_sdp_for_campaign(cfg: Mapping[str, Any]) -> bool:
    """Apply math SDPA when the campaign needs second-order grads through the denoiser."""
    if not is_td_potential_campaign_cfg(cfg):
        return False
    force_math_sdp_backends(reason="td_potential campaign")
    return True


@contextlib.contextmanager
def math_sdpa_context() -> Iterator[None]:
    """Context manager forcing the math SDPA kernel (supports double backward)."""
    import torch.nn.attention as attn

    with attn.sdpa_kernel(backends=[attn.SDPBackend.MATH]):
        yield


__all__ = [
    "configure_sdp_for_campaign",
    "force_math_sdp_backends",
    "is_td_potential_campaign_cfg",
    "is_td_potential_control_param",
    "math_sdpa_context",
]
