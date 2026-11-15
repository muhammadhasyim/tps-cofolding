"""Time-only display thinning; never used by estimators or event selection."""
import numpy as np

EARLY_MARKERS = 512
LATE_MARKERS = 1536


def trace_indices(length, late=False):
    """Evenly spaced round indices, independent of values, acceptance or basin."""
    count = min(length, LATE_MARKERS if late else EARLY_MARKERS)
    return np.linspace(0, length - 1, count, dtype=int) if count else np.array([], dtype=int)
