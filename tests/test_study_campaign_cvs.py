"""Validate CV names referenced in study campaign YAML files."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tps_cofolding.backends.boltz.cv_factory import SINGLE_CV_NAMES
from tps_cofolding.physics.bias.cv_registry import is_rmsd_to_state_cv_name

# Campaign-only CVs resolved outside SINGLE_CV_NAMES (alanine dihedrals,
# chignolin Hill distances, paper HLDA placeholder).
_CAMPAIGN_CV_ALLOWLIST: frozenset[str] = frozenset(
    {
        "hlda",
        "phi",
        "psi",
        "d1",
        "d2",
        "d3",
        "d_asp3n_gly7o",
        "d_asp3n_thr8o",
    },
)

_VALID_CAMPAIGN_CVS: frozenset[str] = frozenset(SINGLE_CV_NAMES) | _CAMPAIGN_CV_ALLOWLIST


def _collect_bias_cv_names(bias: dict) -> list[str]:
    names: list[str] = []
    for cv in bias.get("cvs") or ():
        names.append(str(cv))
    for wall in bias.get("walls") or ():
        if isinstance(wall, dict) and "cv" in wall:
            names.append(str(wall["cv"]))
    return names


@pytest.mark.parametrize(
    "yaml_path",
    sorted(Path("data/campaigns/studies").glob("*.yaml")),
    ids=lambda p: p.name,
)
def test_study_campaign_bias_cvs_are_registered(yaml_path: Path) -> None:
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    assert isinstance(cfg, dict), f"{yaml_path}: root must be a mapping"
    bias = cfg.get("bias")
    if not isinstance(bias, dict):
        pytest.skip(f"{yaml_path.name} has no bias block")
    for cv_name in _collect_bias_cv_names(bias):
        assert cv_name in _VALID_CAMPAIGN_CVS or is_rmsd_to_state_cv_name(cv_name), (
            f"{yaml_path.name}: unknown bias CV {cv_name!r}; "
            f"expected one of registered SINGLE_CV_NAMES (or allowlist {_CAMPAIGN_CV_ALLOWLIST})"
        )
