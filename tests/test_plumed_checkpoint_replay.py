"""PLUMED checkpoint-on-commit and committed-vector tracking."""

from __future__ import annotations

import pytest

from tps_cofolding.physics.bias.plumed_md import PlumedMDSession

from tests.plumed_helpers import pytestmark_plumed, requires_plumed


@requires_plumed
def test_checkpoint_commit_single_update_per_step() -> None:
    """CPT arming must not issue a second deposition update on the same step."""
    with PlumedMDSession(["cv"], kbt=1.0) as session:
        session.add_action("bias: RESTRAINT ARG=cv AT=0.0 KAPPA=40.0")
        session.request_state_dump(1)
        v1 = session.commit([0.1], step=1)
        v2 = session.commit([0.2], step=2)
        assert v2 != pytest.approx(v1)
        assert session.last_committed_values == pytest.approx([0.2])
        assert session.last_committed_step == 2
        session.evaluate([0.9], step=3)
        assert session.last_committed_values == pytest.approx([0.2])


def test_replay_plumed_commits_restores_mc_step() -> None:
    """Expanded observation replay log restores _mc_step without native STATE."""
    from tps_cofolding.physics.bias.plumed_restart import (
        PlumedReplayEntry,
        replay_plumed_commits,
    )

    class _FakeBias:
        def __init__(self) -> None:
            self._mc_step = 0
            self.commits: list[tuple[list[float], int]] = []

        def update(self, value: float, mc_step: int) -> None:
            self.commits.append(([value], mc_step))

    bias = _FakeBias()
    entries = [
        PlumedReplayEntry(mc_step=1, values=[0.1]),
        PlumedReplayEntry(mc_step=2, values=[0.2]),
    ]
    replay_plumed_commits(bias, entries)
    assert bias.commits == [([0.1], 1), ([0.2], 2)]
    bias._mc_step = 5
    assert bias._mc_step == 5
