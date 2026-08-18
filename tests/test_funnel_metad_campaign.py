"""Campaign YAML and study-config parsing tests for Funnel MetaD."""

from __future__ import annotations

import pytest
import yaml

from tps_cofolding.evaluation.tps.studies.funnel_metad import (
    FunnelMetadStudyConfig,
    composite_cv_names_for_bias,
    funnel_binding_params_from_config,
    load_funnel_metad_study_config,
    resolve_funnel_metad_campaign_path,
)
from tps_cofolding.physics.bias.factory import bias_config_from_campaign, build_bias_from_config


@pytest.mark.parametrize(
    "name",
    ["funnel_metad_1a9u.yaml", "funnel_metad_trypsin.yaml"],
)
def test_funnel_metad_campaign_yaml_parses(name: str) -> None:
    from tests.conftest import require_repo_path

    path = require_repo_path(f"data/campaigns/studies/{name}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    bias = bias_config_from_campaign(cfg)
    assert bias.cvs == ("funnel_proj", "funnel_radial")
    assert len(bias.walls) == 1
    assert bias.walls[0].cv == "funnel_wall"
    assert bias.walls[0].kind == "upper"
    assert bias.walls[0].at == pytest.approx(0.0)

    study = load_funnel_metad_study_config(cfg)
    assert study.zcc_a == pytest.approx(18.0)
    assert study.rcyl_a == pytest.approx(2.0)

    cv_names = composite_cv_names_for_bias(bias)
    assert cv_names == ("funnel_proj", "funnel_radial", "funnel_wall")

    params = funnel_binding_params_from_config(study)
    assert params["bound_hi"] == pytest.approx(study.bound_hi_nm)
    assert params["rcyl_a"] == pytest.approx(study.rcyl_a)


def test_resolve_funnel_metad_campaign_path() -> None:
    path = resolve_funnel_metad_campaign_path("1a9u")
    assert path.name == "funnel_metad_1a9u.yaml"
    assert path.is_file()


def test_build_bias_accepts_funnel_wall_derived_cv() -> None:
    bias = build_bias_from_config(
        {
            "engine": "torch",
            "method": "opes_metad",
            "kbt": 2.4943398,
            "pace": 1,
            "cvs": ["funnel_proj", "funnel_radial"],
            "params": {"sigma": 0.2, "barrier": 50.0, "biasfactor": 10.0},
            "walls": [{"cv": "funnel_wall", "at": 0.0, "kappa": 100.0, "kind": "upper"}],
        },
        device="cpu",
    )
    from tps_cofolding.physics.bias.walls import CompositeBias

    assert isinstance(bias, CompositeBias)
    assert bias.main_ndim == 2
    assert bias.cv_names == ("funnel_proj", "funnel_radial", "funnel_wall")


def test_funnel_metad_study_config_defaults() -> None:
    cfg = FunnelMetadStudyConfig.from_dict({})
    assert cfg.n_grid_points == 80
    assert cfg.funnel_alpha == pytest.approx(0.55)
