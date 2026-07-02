"""Shared OpenMM resilience utilities for energy teachers.

Provides a SIGALRM-based timeout guard and a per-teacher failure tracker that
both :class:`~tps_cofolding.physics.openmm.amoeba_implicit_teacher.AmoebaImplicitOpenMMTeacher`
and :class:`~tps_cofolding.physics.amber.amber_gb_teacher.AmberGBCudaTeacher` use,
keeping the two implementations in sync without code duplication.

No OpenMM imports at module level — safe to import from config/runner code that
does not have openmm installed.
"""

from __future__ import annotations

import logging
import signal
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, TypeVar

_T = TypeVar("_T")

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# SIGALRM timeout
# ---------------------------------------------------------------------------


class AlarmTimeout(Exception):
    """Raised by the SIGALRM handler when a per-call wall-clock limit is exceeded."""


def run_with_sigalarm(fn: Callable[[], _T], timeout_s: float) -> _T:
    """Run ``fn()`` and raise :exc:`AlarmTimeout` if it takes longer than ``timeout_s``.

    SIGALRM is delivered to the main thread and interrupts C extensions at the
    next Python checkpoint — the only reliable way to kill stalled OpenMM calls
    (``addHydrogens`` L-BFGS, AMOEBA dipole iterations) that thread-based
    timeouts cannot cancel.

    No-op when any of the following hold:
    - ``timeout_s <= 0``
    - ``signal.alarm`` is unavailable (non-Unix systems)
    - called from a non-main thread (SIGALRM can only be set on the main thread)

    Parameters
    ----------
    fn:
        Zero-argument callable to run under the timeout.
    timeout_s:
        Wall-clock budget in seconds.  Truncated to ``int`` for ``signal.alarm``.

    Returns
    -------
    _T
        Whatever ``fn()`` returns.

    Raises
    ------
    AlarmTimeout
        If ``fn`` does not complete within ``timeout_s`` seconds.
    """
    if timeout_s <= 0 or not hasattr(signal, "alarm"):
        return fn()
    if threading.current_thread() is not threading.main_thread():
        logger.warning(
            "run_with_sigalarm: skipping timeout (%.1fs) off main thread; "
            "OpenMM calls in background workers may hang without interruption.",
            timeout_s,
        )
        return fn()

    timeout_int = int(timeout_s)

    def _handler(signum: int, frame: object) -> None:  # noqa: ARG001
        raise AlarmTimeout(f"OpenMM call timed out after {timeout_int}s")

    old_handler = signal.signal(signal.SIGALRM, _handler)
    signal.alarm(timeout_int)
    try:
        result = fn()
        signal.alarm(0)  # cancel pending alarm on success
        return result
    except AlarmTimeout:
        signal.alarm(0)
        raise
    finally:
        signal.signal(signal.SIGALRM, old_handler)


# ---------------------------------------------------------------------------
# Per-call failure tracker
# ---------------------------------------------------------------------------


@dataclass
class OpenMMFailureTracker:
    """Tracks call counts, failures, and context health for an OpenMM teacher.

    Shared between AMOEBA and AMBER teachers to keep resilience logic
    consistent.  All fields are mutable; teachers own a single instance.

    Attributes
    ----------
    n_calls:
        Total number of scoring calls.
    n_failures:
        Total number of failed scoring calls.
    consecutive_failures:
        Number of failures in an unbroken run (reset to 0 on success).
    setup_complete:
        Set to ``True`` by the teacher after the first successful context build.
        Until then, scoring exceptions are propagated as fatal so callers see
        ``ImportError`` / platform errors immediately.
    needs_position_reset:
        Set to ``True`` after a transient single failure to signal that the
        context should receive a fresh ``setPositions`` before the next
        evaluation.
    """

    n_calls: int = 0
    n_failures: int = 0
    consecutive_failures: int = 0
    setup_complete: bool = False
    needs_position_reset: bool = False

    def record_success(self) -> None:
        """Reset consecutive failure counter and clear the position-reset flag."""
        self.consecutive_failures = 0
        self.needs_position_reset = False

    def record_failure(self, max_consecutive: int) -> bool:
        """Increment counters.

        Parameters
        ----------
        max_consecutive:
            When ``consecutive_failures`` reaches this threshold the context
            should be fully invalidated and rebuilt.

        Returns
        -------
        bool
            ``True`` if the context should now be invalidated
            (``consecutive_failures >= max_consecutive``).
        """
        self.n_failures += 1
        self.consecutive_failures += 1
        if self.consecutive_failures >= max_consecutive:
            self.consecutive_failures = 0
            return True
        self.needs_position_reset = True
        return False

    def stats(self) -> dict[str, Any]:
        return {
            "n_calls": self.n_calls,
            "n_failures": self.n_failures,
            "consecutive_failures": self.consecutive_failures,
            "setup_complete": self.setup_complete,
        }
