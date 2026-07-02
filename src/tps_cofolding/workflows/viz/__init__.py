"""Training / inference visualization runners (optional submodules)."""

from __future__ import annotations

try:
    from tps_cofolding.workflows.viz.gpu import main as main_gpu
except ImportError:
    main_gpu = None  # type: ignore[assignment,misc]

try:
    from tps_cofolding.workflows.viz.loss import main as main_loss
except ImportError:
    main_loss = None  # type: ignore[assignment,misc]

try:
    from tps_cofolding.workflows.viz.timings import main as main_timings
except ImportError:
    main_timings = None  # type: ignore[assignment,misc]

try:
    from tps_cofolding.workflows.viz.progress import main as main_progress
except ImportError:
    main_progress = None  # type: ignore[assignment,misc]

__all__ = ["main_loss", "main_gpu", "main_progress", "main_timings"]
