"""Gate: batched OneOPES cannot run with multithermal replicas."""

from __future__ import annotations

import pytest

from tps_cofolding.evaluation.tps.studies.oneopes import run_oneopes_study

from tests.test_replica_exchange import MockBias
from tests.test_tps_loop import LoopFakeKernel, _terminal_x_cv


def test_n_walkers_multithermal_raises() -> None:
    campaign = {
        "system": {"boltz_yaml": "data/boltz_yamls/torchmd/chignolin.yaml"},
        "bias": {
            "engine": "torch",
            "method": "opes_explore",
            "cvs": ["d_asp3n_gly7o", "d_asp3n_thr8o"],
            "kbt": 2.4943398,
            "pace": 1,
            "params": {"barrier": 50.0},
        },
        "replicas": {
            "exchange_interval": 10,
            "configs": [
                {"kbt": 2.4943398},
                {"kbt": 2.4943398, "multithermal_temp_max": 310},
            ],
        },
    }
    with pytest.raises(ValueError, match="n_walkers>1 with multithermal"):
        run_oneopes_study(
            campaign,
            kernel=LoopFakeKernel(),
            cv_fn=_terminal_x_cv,
            energy_fn=_terminal_x_cv,
            n_rounds=1,
            n_walkers=2,
            output_dir="/tmp/unused",
        )
