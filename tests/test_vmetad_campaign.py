"""Campaign YAML and study-config parsing tests for Volume MetaD."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tps_cofolding.evaluation.tps.studies.vmetad import (
    VmetadStudyConfig,
    load_vmetad_study_config,
    resolve_vmetad_campaign_path,
)
from tps_cofolding.physics.bias.factory import bias_config_from_campaign


@pytest.mark.parametrize(
    "name",
    ["vmetad_1a9u.yaml", "vmetad_trypsin.yaml"],
)
def test_vmetad_campaign_yaml_parses(name: str) -> None:
    path = Path("data/campaigns/studies") / name
    assert path.is_file(), f"missing campaign {path}"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    bias = bias_config_from_campaign(cfg)
    assert bias.cvs == ("ligand_rho", "ligand_theta", "ligand_phi")
    assert len(bias.walls) == 1
    assert bias.walls[0].cv == "ligand_rho"
    assert bias.walls[0].kind == "upper"
    study = load_vmetad_study_config(cfg)
    assert study.reweight_cv_x == "ligand_rho"
    assert study.reweight_cv_y == "ligand_contacts"
    assert study.rho_s_a > 0.0


def test_resolve_vmetad_campaign_path() -> None:
    path = resolve_vmetad_campaign_path("1a9u")
    assert path.name == "vmetad_1a9u.yaml"
    assert path.is_file()


def test_vmetad_study_config_defaults() -> None:
    cfg = VmetadStudyConfig.from_dict({})
    assert cfg.extract_pathways is False
    assert cfg.pathway_threshold_kbt == pytest.approx(3.0)
