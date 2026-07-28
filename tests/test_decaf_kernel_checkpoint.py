"""DeCAF score-tempering kernel must not treat OneOPES checkpoint dict as a path."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch


from tps_cofolding.evaluation.tps.studies._kernel_build import (
    build_live_decaf_score_tempering_kernel,
)


def test_decaf_ignores_study_checkpoint_block() -> None:
    campaign = {
        "system": {"diffusion_steps": 32},
        "study": {
            "checkpoint": {
                "enabled": True,
                "interval_rounds": 5000,
                "resume": "auto",
            },
            "decaf_run_dir": "outputs/decaf_prep",
        },
    }
    yaml_path = Path("data/boltz_yamls/mdd/tps_panel/1a9u.yaml")
    with patch(
        "tps_cofolding.backends.decaf.session.build_decaf_session",
    ) as mock_build:
        mock_build.return_value = MagicMock(
            session=MagicMock(),
            boltz_atom_keys=[("A", 1, "CA")],
            use_reverse_sde=False,
        )
        build_live_decaf_score_tempering_kernel(
            campaign,
            yaml_path=yaml_path,
            device="cpu",
        )
        _args, kwargs = mock_build.call_args
        assert kwargs.get("checkpoint") is None
