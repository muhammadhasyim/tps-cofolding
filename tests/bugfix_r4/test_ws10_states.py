"""Round 4 WS10: reactivity predicates on empty trajectories."""

from __future__ import annotations

import torch

from tps_cofolding.backends.boltz.reactivity import check_reactive_sigma
from tps_cofolding.backends.boltz.states import check_reactive


def test_check_reactive_returns_false_for_empty_sigmas() -> None:
    """Bug: empty sigma tensors raised IndexError instead of False."""
    result = check_reactive(torch.tensor([]), (0.0, 1.0), (0.0, 1.0))
    assert bool(result) is False


def test_check_reactive_sigma_returns_false_for_empty_list() -> None:
    assert check_reactive_sigma([], 0.0, 1.0, 0.0, 1.0) is False
