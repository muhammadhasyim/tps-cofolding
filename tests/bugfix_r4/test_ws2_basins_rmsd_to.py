"""Round 4 WS2: rmsd_to_* CV names must not require cv_reference_state."""

from __future__ import annotations

import numpy as np

from tps_cofolding.evaluation.suite.basins import compute_case_cv_values
from tps_cofolding.evaluation.suite.config import BenchmarkCase, ReferenceSpec


def test_compute_case_cv_values_rmsd_to_only_without_cv_reference_state() -> None:
    ref = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    terminal = ref.copy()[None]
    case = BenchmarkCase(
        id="demo",
        tier="multistate",
        references={"A": ReferenceSpec(native_x1_npz="unused.npz")},
        cv=("rmsd_to_A",),
        cv_reference_state=None,
    )
    out = compute_case_cv_values(terminal, case, references={"A": ref})
    assert "rmsd_to_A" in out
    assert out["rmsd_to_A"].shape == (1,)
