"""Round 4 WS17: denoiser registry config parsing."""

from __future__ import annotations

import pytest

from tps_cofolding.models.registry import parse_denoiser_variant_config, resolve_denoiser_variant


def test_parse_denoiser_variant_config_rejects_empty_variant_string() -> None:
    """Bug: empty variant string slipped through until build_score_model."""
    with pytest.raises(ValueError, match="variant"):
        parse_denoiser_variant_config({"variant": ""})


def test_resolve_denoiser_variant_rejects_non_dict_boltz_ipa_endpoint() -> None:
    """Bug: truthy non-dict boltz_ipa_endpoint crashed in dict(ipa)."""
    with pytest.raises(ValueError, match="boltz_ipa_endpoint"):
        resolve_denoiser_variant({"boltz_ipa_endpoint": [1, 2]})
