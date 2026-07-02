"""Round 4 WS16: suite_run native reference resolution."""

from __future__ import annotations

import numpy as np
import pytest

from tps_cofolding.cli.suite_run import _resolve_native_reference_state
from tps_cofolding.evaluation.suite.config import BenchmarkCase, ReferenceSpec


def _case(**overrides: object) -> BenchmarkCase:
    base = dict(
        id="mdd_1a9u_pli_leakage",
        tier="pli_leakage",
        references={"bound": ReferenceSpec(native_x1_npz="cache/bound.npz")},
        cv=("ligand_rmsd", "ligand_contacts"),
        cv_reference_state="bound",
        target_state="bound",
    )
    base.update(overrides)
    return BenchmarkCase(**base)  # type: ignore[arg-type]


def test_resolve_native_reference_state_prefers_cv_reference_state() -> None:
    refs = {"bound": np.zeros((4, 3)), "apo": np.ones((4, 3))}
    case = _case(cv_reference_state="apo", target_state="bound")
    assert _resolve_native_reference_state(case, refs) == "apo"


def test_resolve_native_reference_state_falls_back_to_target_state() -> None:
    """Bug: baseline imported missing helper; target_state fallback was unreachable."""
    refs = {"bound": np.zeros((4, 3))}
    case = _case(cv_reference_state=None, target_state="bound")
    assert _resolve_native_reference_state(case, refs) == "bound"


def test_resolve_native_reference_state_requires_known_state() -> None:
    refs = {"bound": np.zeros((4, 3))}
    case = _case(cv_reference_state=None, target_state=None)
    with pytest.raises(ValueError, match="cv_reference_state or target_state"):
        _resolve_native_reference_state(case, refs)
