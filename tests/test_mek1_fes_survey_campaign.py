"""Guardrails for the MEK1 100 kBT FES survey cells (settings only)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tps_cofolding.physics.bias.cv_registry import _ANGSTROM_TO_NM

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "data/campaigns/studies"
LOCAL = ROOT / "scripts/run_mek1_fes_survey_local.sh"
SLURM = ROOT / "scripts/slurm/submit_mek1_fes_survey.sh"
GEOM = STUDIES / "oneopes_mek1_fzc_shoot_edm_mw_geom.yaml"

EXPLORE = "oneopes_mek1_fzc_fes_survey_explore.yaml"
METAD = "oneopes_mek1_fzc_fes_survey_metad.yaml"
BLOG_CVS = ("ligand_rmsd", "ligand_pocket_dist")
KBT = 2.4943398
DUMP_SIGMA_NM = 0.02
SIGMA_MAX_NM = 0.05
SIGMA_RMSD_NM = 0.05
SIGMA_POCKET_NM = 0.02
# Post-Silverman floor = intended Boltz-clump bandwidth (keep Silverman on).
SIGMA_MIN_NM = [SIGMA_RMSD_NM, SIGMA_POCKET_NM]
COMPRESSION_THRESHOLD = 1.0
EXPLORE_GAMMA = 50.0
EXPLORE_SIGMA_NM = [
    SIGMA_RMSD_NM / (EXPLORE_GAMMA ** 0.5),
    SIGMA_POCKET_NM / (EXPLORE_GAMMA ** 0.5),
]
METAD_SIGMA_NM = [SIGMA_RMSD_NM, SIGMA_POCKET_NM]


def _load(name: str) -> dict:
    path = STUDIES / name
    assert path.is_file(), f"missing campaign YAML {path}"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _state_floor_kbt(params: dict, *, explore: bool, kbt: float) -> float:
    """OPES STATE epsilon floor in kBT (see opes_gpu.py module docstring)."""
    gamma = float(params["biasfactor"])
    prefactor = (gamma - 1.0) if explore else (1.0 - 1.0 / gamma)
    sf = gamma if explore else 1.0
    return sf * float(params["barrier"]) / (prefactor * kbt)


def test_survey_yamls_exist() -> None:
    missing = [name for name in (EXPLORE, METAD) if not (STUDIES / name).is_file()]
    assert missing == [], missing


def test_survey_explore_uses_unbiased_sigma_predivided_by_sqrt_gamma() -> None:
    campaign = _load(EXPLORE)
    params = campaign["bias"]["params"]
    assert campaign["name"] == "oneopes_mek1_fzc_fes_survey_explore"
    assert campaign["bias"]["method"] == "opes_explore"
    assert tuple(campaign["bias"]["cvs"]) == BLOG_CVS
    assert float(campaign["study"]["reshuffle_prob"]) == 0.5
    assert params["sigma"] != "ADAPTIVE"
    assert [float(x) for x in params["sigma"]] == pytest.approx(EXPLORE_SIGMA_NM, abs=5e-4)
    assert float(params["biasfactor"]) == pytest.approx(EXPLORE_GAMMA)
    assert [float(x) for x in params["sigma_min"]] == pytest.approx(SIGMA_MIN_NM)
    assert params["sigma_max"] == [SIGMA_MAX_NM, SIGMA_MAX_NM]
    assert float(params["compression_threshold"]) == pytest.approx(COMPRESSION_THRESHOLD)
    assert params.get("fixed_sigma_no_shrink", False) is False
    assert _state_floor_kbt(params, explore=True, kbt=KBT) >= 100.0


def test_survey_metad_uses_unbiased_fixed_sigma() -> None:
    campaign = _load(METAD)
    params = campaign["bias"]["params"]
    assert campaign["name"] == "oneopes_mek1_fzc_fes_survey_metad"
    assert campaign["bias"]["method"] == "opes_metad"
    assert tuple(campaign["bias"]["cvs"]) == BLOG_CVS
    assert float(campaign["study"]["reshuffle_prob"]) == 0.5
    assert params["sigma"] != "ADAPTIVE"
    assert [float(x) for x in params["sigma"]] == pytest.approx(METAD_SIGMA_NM, rel=0.05)
    assert [float(x) for x in params["sigma_min"]] == pytest.approx(SIGMA_MIN_NM)
    assert params["sigma_max"] == [SIGMA_MAX_NM, SIGMA_MAX_NM]
    assert float(params["compression_threshold"]) == pytest.approx(COMPRESSION_THRESHOLD)
    assert params.get("fixed_sigma_no_shrink", False) is False
    assert _state_floor_kbt(params, explore=False, kbt=KBT) >= 100.0


def test_survey_dump_grids_cover_20a() -> None:
    for name in (EXPLORE, METAD):
        fes = _load(name)["study"]["fes"]
        assert fes["dump_cvs"][:2] == list(BLOG_CVS), name
        assert float(fes["dump_grid_max"][0]) >= 2.0, name
        assert float(fes["dump_grid_max"][1]) >= 2.0, name
        assert float(fes["grid_max"]) >= 2.0, name
        assert fes["dump_sigma"] == [DUMP_SIGMA_NM, DUMP_SIGMA_NM], name


def test_survey_occupancy_bins_keep_025a_width() -> None:
    for name in (EXPLORE, METAD):
        campaign = _load(name)
        fes = campaign["study"]["fes"]
        freeze = campaign["study"]["occupancy_freeze"]
        bin_nm = float(fes["grid_max"]) / float(freeze["n_bins"])
        assert bin_nm == pytest.approx(0.025)
        assert freeze["enabled"] is True


def test_survey_keeps_shoot_edm_mw_stack() -> None:
    geom = yaml.safe_load(GEOM.read_text(encoding="utf-8"))
    for name in (EXPLORE, METAD):
        campaign = _load(name)
        assert campaign["study"]["shoot_index_mode"] == "edm", name
        assert campaign["replicas"]["bias_sharing"] == "global", name
        assert campaign["bias"]["params"]["deposit_weight_mode"] == "path_weight", name
        assert campaign["replicas"]["mode"] == "mw", name
        assert int(campaign["replicas"]["configs"][0]["n_walkers"]) == 10, name
        assert campaign["replicas"]["configs"] == geom["replicas"]["configs"], name
        assert campaign["rollout"]["integrator"] == "stochastic_heun", name
        assert int(campaign["rollout"]["recycling_steps"]) == 1, name


def test_survey_launcher_uses_fresh_root_and_never_resumes() -> None:
    text = LOCAL.read_text(encoding="utf-8")
    assert EXPLORE in text
    assert METAD in text
    assert "outputs/mek1_fes_survey_100kbt_fixedsigma_pathweight_journal_v3" in text
    assert 'RESUME="${RESUME:-never}"' in text
    assert "--resume" in text
    assert "gpu_burn.py" in text
    assert _ANGSTROM_TO_NM == 0.1


def test_survey_slurm_submitter_uses_fresh_root_and_never_resumes() -> None:
    assert SLURM.is_file(), f"missing {SLURM}"
    text = SLURM.read_text(encoding="utf-8")
    assert EXPLORE in text
    assert METAD in text
    assert "outputs/mek1_fes_survey_100kbt_fixedsigma_pathweight_journal_v3_slurm" in text
    assert 'RESUME="${RESUME:-never}"' in text
    assert "mek1fes_replay" in text
    assert "mek1fes_metad" in text
    assert "gpu168" in text
    assert 'RESHUFFLE_PROB="${RESHUFFLE_PROB:-0.5}"' in text
    assert 'CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-50}"' in text
