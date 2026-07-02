"""Round 4 WS1: gb99dms_fes CV array validation."""

from __future__ import annotations

import numpy as np
import pytest

from tps_cofolding.evaluation.gb99dms_fes import estimate_fes_from_cv_arrays


def test_estimate_fes_from_cv_arrays_requires_matching_lengths() -> None:
    with pytest.raises(ValueError, match="same length"):
        estimate_fes_from_cv_arrays(
            np.ones(10),
            np.ones(5),
            "demo",
            methods=("histogram",),
        )
