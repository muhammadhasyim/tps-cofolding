"""Round 4 WS3: TPS study driver validation and logging bugs."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from tps_cofolding.evaluation.tps.studies import funnel_metad, opes_explore_compare


def test_sample_cvs_to_terminals_rejects_width_mismatch() -> None:
    with pytest.raises(ValueError, match="sample_cvs width"):
        opes_explore_compare._sample_cvs_to_terminals(
            np.array([1.0, 2.0, 3.0], dtype=np.float64),
            ("cv_x", "cv_y"),
        )


def test_funnel_metad_logs_when_kernel_fes_runtime_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    bias = MagicMock()
    bias.__class__.__name__ = "PlumedBias"

    with patch.object(
        funnel_metad,
        "_plumed_bias",
        return_value=bias,
    ), patch.object(
        funnel_metad,
        "_torch_opes_bias",
        return_value=None,
    ), patch.object(
        funnel_metad,
        "estimate_kernel_fes_from_bias",
        side_effect=RuntimeError("need more kernels"),
    ):
        caplog.set_level("WARNING")
        result = funnel_metad._estimate_binding_dg(
            bias,
            target_name="trypsin",
            study_config=funnel_metad.FunnelMetadStudyConfig(),
            sample_cvs=None,
            output_dir=None,
            device="cpu",
        )

    assert result == (None, None, None)
    assert any("need more kernels" in rec.message for rec in caplog.records)
