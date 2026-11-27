"""The live MBAR heights read each replica's bias at its committed collective variables."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tps_cofolding.enhanced.opes.live_heights import _replica_bias_kbt


class _ConstantBias:
    """A bias of 2.5 kT everywhere, with the interface ``evaluate_bias_kbt`` reads."""

    kbt = 2.5

    def evaluate(self, cv):  # noqa: ARG002
        return torch.tensor(2.5 * self.kbt)


def test_replica_bias_is_read_from_the_bias_at_the_committed_cvs():
    replica = SimpleNamespace(explore_bias=_ConstantBias(), cv_committed=torch.tensor([0.3, 0.7]))
    assert _replica_bias_kbt(replica, leading_ndim=None) == pytest.approx(2.5)


def test_replica_without_a_bias_or_committed_cvs_has_none():
    assert _replica_bias_kbt(SimpleNamespace(explore_bias=None, cv_committed=torch.zeros(2)), leading_ndim=None) == 0.0
    assert _replica_bias_kbt(SimpleNamespace(explore_bias=_ConstantBias(), cv_committed=None), leading_ndim=None) == 0.0
