"""Workstream B bugs 9, 11: checkpoint flush without extra deposition; nker logging."""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from tps_cofolding.physics.bias.plumed_bias import PlumedBias
from tps_cofolding.physics.bias.plumed_md import PlumedMDSession


def test_trigger_checkpoint_skips_update_when_already_committed() -> None:
    session = MagicMock(spec=PlumedMDSession)
    real = PlumedMDSession.__new__(PlumedMDSession)
    real._last_step = 5
    real._updated_this_step = True
    real._p = MagicMock()

    PlumedMDSession.trigger_checkpoint(real)

    cmd_names = [c[0][0] for c in real._p.cmd.call_args_list]
    assert "doCheckPoint" in cmd_names
    assert "update" in cmd_names
    assert "prepareCalc" not in cmd_names


def test_trigger_checkpoint_calls_update_when_not_yet_committed() -> None:
    real = PlumedMDSession.__new__(PlumedMDSession)
    real._last_step = 3
    real._updated_this_step = False
    real._p = MagicMock()

    PlumedMDSession.trigger_checkpoint(real)

    cmd_names = [c[0][0] for c in real._p.cmd.call_args_list]
    assert "prepareCalc" in cmd_names
    assert "update" in cmd_names


def test_plumed_bias_nker_getter_logs_on_failure(caplog: pytest.LogCaptureFixture) -> None:
    session = MagicMock()
    session.load_module = MagicMock()
    session.add_action = MagicMock()
    session.add_getter = MagicMock(side_effect=RuntimeError("nker unavailable"))

    with caplog.at_level(logging.WARNING):
        with patch(
            "tps_cofolding.physics.bias.plumed_bias.default_opes_module_path",
            return_value=Path("/fake/Opes.so"),
        ):
            with patch("pathlib.Path.exists", return_value=True):
                bias = PlumedBias(
                    ["cv0"],
                    kbt=1.0,
                    method="opes_metad",
                    params={"barrier": 5.0},
                    session=session,
                )
    assert bias._n_kernels_getter is None
    assert any("nker" in rec.message.lower() for rec in caplog.records)
