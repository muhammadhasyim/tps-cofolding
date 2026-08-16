"""DeCAF must consume system.boltz_yaml, not the OneOPES campaign YAML."""

from __future__ import annotations

from pathlib import Path

from tps_cofolding.evaluation.tps.studies._kernel_build import resolve_decaf_input_yaml
from tps_cofolding.paths import repo_root


def test_resolve_decaf_input_yaml_uses_system_boltz_yaml() -> None:
    campaign = {
        "system": {
            "boltz_yaml": "data/boltz_yamls/torchmd/chignolin.yaml",
        }
    }
    campaign_path = Path("data/campaigns/studies/oneopes_chignolin_score_tempering_stage_b.yaml")
    resolved = resolve_decaf_input_yaml(campaign, campaign_path)
    assert resolved == repo_root() / "data/boltz_yamls/torchmd/chignolin.yaml"
    assert resolved.name == "chignolin.yaml"
    assert "campaigns/studies" not in str(resolved)


def test_resolve_decaf_input_yaml_falls_back_to_yaml_path(tmp_path: Path) -> None:
    boltz_yaml = tmp_path / "seq.yaml"
    boltz_yaml.write_text("sequences: []\n")
    assert resolve_decaf_input_yaml({}, boltz_yaml) == boltz_yaml
