"""Non-score-tempering OneOPES must dispatch kernels by model_id/backend."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


@pytest.mark.parametrize(
    ("backend", "patched"),
    [
        ("boltz2", "build_live_boltz_kernel"),
        ("decaf_boltz1", "build_live_decaf_score_tempering_kernel"),
        ("protenix", "build_live_protenix_score_tempering_kernel"),
        ("of3p", "build_live_of3p_score_tempering_kernel"),
    ],
)
def test_backend_dispatch_used_when_score_tempering_false(
    backend: str,
    patched: str,
    tmp_path: Path,
) -> None:
    """Regression: opes sampler must not hard-code Boltz for non-boltz backends."""
    from tps_cofolding.evaluation.tps.studies import _kernel_build as kb

    campaign = {"system": {"diffusion_steps": 8}, "study": {}}
    yaml_path = tmp_path / "c.yaml"
    yaml_path.write_text("name: t\n", encoding="utf-8")
    fake = (MagicMock(), {"session": MagicMock()})

    with patch.object(kb, patched, return_value=fake) as mock_builder:
        kernel, ctx = kb.build_live_kernel_for_backend(
            campaign,
            yaml_path=yaml_path,
            device="cpu",
            backend=backend,
            score_tempering=False,
            model_id="dummy",
        )
    mock_builder.assert_called_once()
    assert kernel is fake[0]
    assert ctx is fake[1]
