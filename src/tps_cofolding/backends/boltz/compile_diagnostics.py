"""Report whether the denoiser is really compiled, graphed, and staying that way.

``system.boltz_compile`` only asks for ``torch.compile``. Whether the study then
runs a captured CUDA graph, or silently falls back to eager after a graph break,
or recompiles every round on a changing batch size, is invisible from the
config. These helpers read that state out of Dynamo and Inductor so it can be
logged once at study start and asserted in tests.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def cudagraphs_config_default() -> bool:
    """The global ``triton.cudagraphs`` default.

    This is what several eval entry points set to ``False``. It is *not* the
    whole story: ``torch.compile(mode="reduce-overhead")`` turns graphs on for
    its own compile without touching this global, so a ``False`` here does not
    prove graphs are off. Use :func:`cudagraphs_recorded` for the empirical
    answer.
    """
    try:
        import torch._inductor.config as inductor_config
    except ImportError:  # pragma: no cover - torch always ships inductor
        return False
    return bool(getattr(inductor_config.triton, "cudagraphs", False))


def cudagraphs_recorded() -> int:
    """Number of CUDA graphs Inductor has actually captured in this process.

    Reads the live cudagraph-tree manager rather than the config, so it answers
    "did graphs engage on the path we just ran" instead of "were they allowed".
    """
    try:
        import torch
        import torch._inductor.cudagraph_trees as cudagraph_trees
    except ImportError:  # pragma: no cover
        return 0
    if not torch.cuda.is_available():
        return 0
    total = 0
    for device_index in range(torch.cuda.device_count()):
        try:
            manager = cudagraph_trees.get_manager(
                device_index, create_if_none_exists=False,
            )
        except Exception:  # noqa: BLE001 - private API; never fail a probe
            continue
        if manager is None:
            continue
        # Each recorded root is one captured graph tree.
        roots = getattr(manager, "roots", None)
        if isinstance(roots, dict):
            total += sum(len(v) for v in roots.values())
        elif roots is not None:
            total += len(roots)
    return total


def dynamo_counters() -> dict[str, dict[str, int]]:
    """Snapshot of Dynamo's counters (frame compiles, graph breaks, and reasons)."""
    try:
        from torch._dynamo.utils import counters
    except ImportError:  # pragma: no cover
        return {}
    return {key: dict(value) for key, value in counters.items()}


def reset_dynamo_counters() -> None:
    """Clear Dynamo counters so a probe measures one window only."""
    try:
        from torch._dynamo.utils import counters
    except ImportError:  # pragma: no cover
        return
    counters.clear()


def graph_breaks(snapshot: dict[str, dict[str, int]] | None = None) -> dict[str, int]:
    """Graph-break reasons and their counts, newest snapshot by default."""
    counts = dynamo_counters() if snapshot is None else snapshot
    return dict(counts.get("graph_break", {}))


def recompile_count(snapshot: dict[str, dict[str, int]] | None = None) -> int:
    """How many times Dynamo re-entered compilation after the first capture."""
    counts = dynamo_counters() if snapshot is None else snapshot
    frames = counts.get("frames", {})
    total = int(frames.get("total", 0))
    ok = int(frames.get("ok", 0))
    # ``ok`` counts successful captures; anything beyond the first per frame is a
    # recompile. Fall back to the raw total when the shape is unfamiliar.
    return max(ok - 1, 0) if ok else max(total - 1, 0)


def compile_status(core: Any) -> dict[str, Any]:
    """What a sampler core will actually run for the denoiser.

    Duck-typed so one diagnostic covers both backends:
    :class:`~tps_cofolding.backends.boltz.gpu_core.BoltzSamplerCore` holds the
    compiled callable on ``_preconditioned_pfn_compiled`` and its settings as
    plain attributes, while
    :class:`~tps_cofolding.backends.of3p.denoiser_accel.OF3pDenoiserAccel`
    exposes ``compiled_module`` and keeps its settings on a ``config``
    dataclass. Attributes on the object itself always win, so the Boltz
    reading is unchanged.
    """
    compiled = getattr(core, "_preconditioned_pfn_compiled", None)
    if compiled is None:
        compiled = getattr(core, "compiled_module", None)
    config = getattr(core, "config", None)

    def _setting(name: str) -> Any:
        if hasattr(core, name):
            return getattr(core, name)
        return getattr(config, name, None)

    return {
        "compile_requested": compiled is not None,
        "compile_mode": _setting("compile_mode"),
        "compile_dynamic_batch": _setting("compile_dynamic_batch"),
        "compile_batch_pad": _setting("compile_batch_pad"),
        "cudagraphs_config_default": cudagraphs_config_default(),
        "cudagraphs_recorded": cudagraphs_recorded(),
        "sampling_solver": _setting("sampling_solver"),
        "inference_dtype": str(_setting("inference_dtype")),
        "num_sampling_steps": getattr(core, "_num_sampling_steps", None),
    }


def format_compile_status(status: dict[str, Any]) -> str:
    """One-line, greppable summary for the study log."""
    if not status.get("compile_requested"):
        return "boltz denoiser: eager (boltz_compile off)"
    recorded = int(status.get("cudagraphs_recorded") or 0)
    graphs = f"{recorded} cuda-graph(s) captured" if recorded else "no cuda-graphs captured yet"
    return (
        f"boltz denoiser: compiled mode={status.get('compile_mode')}, {graphs}, "
        f"solver={status.get('sampling_solver')}, dtype={status.get('inference_dtype')}"
    )


def log_compile_status(core: Any) -> dict[str, Any]:
    """Log and return the denoiser compile status."""
    status = compile_status(core)
    logger.info("%s", format_compile_status(status))
    return status


__all__ = [
    "compile_status",
    "cudagraphs_config_default",
    "cudagraphs_recorded",
    "dynamo_counters",
    "format_compile_status",
    "graph_breaks",
    "log_compile_status",
    "recompile_count",
    "reset_dynamo_counters",
]
