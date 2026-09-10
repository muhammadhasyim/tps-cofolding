"""Guardrails for MEK1 promising long runs (top-5 cut-short continuation)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "data/campaigns/studies"
LOCAL_LAUNCH = ROOT / "scripts/run_mek1_promising_long_top2_local.sh"
SLURM_SUBMIT = ROOT / "scripts/slurm/submit_mek1_promising_long_slurm.sh"
PERGROUP = "oneopes_mek1_fzc_fes_survey_metad_pergroup_vanilla.yaml"
SURVEY_METAD = "oneopes_mek1_fzc_fes_survey_metad.yaml"

NEW_LOCAL_OUT = (
    "outputs/mek1_opes_composite_pt_v1_long",
    "outputs/mek1_fes_survey_fixedsigma_metad_pergroup_long",
)
NEW_SLURM_OUT = (
    "outputs/mek1_fes_survey_fixedsigma_replay_long_slurm",
    "outputs/mek1_fes_survey_pathweight_metad_long_slurm",
    "outputs/mek1_opes_composite_pt_v1_metad_long_slurm",
)
FORBIDDEN_DEFAULT_OUT = (
    "outputs/mek1_opes_composite_pt_v1/",
    "outputs/mek1_fes_survey_100kbt_fixedsigma/",
    "outputs/mek1_metad_reshuffle_g25_g400_r0x10",
    "outputs/mek1_fes_survey_100kbt_fixedsigma_pathweight_journal_v3",
)


def _load(name: str) -> dict:
    path = STUDIES / name
    assert path.is_file(), f"missing campaign YAML {path}"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_pergroup_vanilla_metad_yaml() -> None:
    campaign = _load(PERGROUP)
    params = campaign["bias"]["params"]
    assert campaign["name"] == "oneopes_mek1_fzc_fes_survey_metad_pergroup_vanilla"
    assert campaign["replicas"]["bias_sharing"] == "per_group"
    assert params.get("deposit_weight_mode") == "vanilla"
    assert float(params["sigma_min"][0]) == pytest.approx(0.05)
    assert float(params["sigma_max"][0]) == pytest.approx(0.05)


def test_pergroup_fork_matches_survey_metad_bias_stack() -> None:
    base = _load(SURVEY_METAD)
    fork = _load(PERGROUP)
    assert fork["bias"]["method"] == base["bias"]["method"]
    assert float(fork["bias"]["params"]["barrier"]) == pytest.approx(
        float(base["bias"]["params"]["barrier"])
    )
    assert float(fork["bias"]["params"]["biasfactor"]) == pytest.approx(
        float(base["bias"]["params"]["biasfactor"])
    )


def test_local_launcher_fresh_roots_and_guards() -> None:
    assert LOCAL_LAUNCH.is_file()
    text = LOCAL_LAUNCH.read_text(encoding="utf-8")
    assert '_refuse_if_run_artifacts_present' in text
    assert 'RESUME="${RESUME:-never}"' in text
    assert PERGROUP in text
    assert "oneopes_mek1_fzc_opes_composite_pt_explore.yaml" in text
    for out in NEW_LOCAL_OUT:
        assert out in text
    assert "scancel" not in text
    assert "_kill_gpu_burn" in text
    assert "PAUSE" in text
    for forbidden in FORBIDDEN_DEFAULT_OUT:
        assert forbidden not in text.replace("#", "")


def test_slurm_submitter_fresh_roots_and_guards() -> None:
    assert SLURM_SUBMIT.is_file()
    text = SLURM_SUBMIT.read_text(encoding="utf-8")
    assert "_run_artifacts_present" in text
    assert 'RESUME="${RESUME:-never}"' in text
    assert "mek1long_replay" in text
    assert "mek1long_metad_pw" in text
    assert "mek1long_comp_metad" in text
    for out in NEW_SLURM_OUT:
        assert out in text
    for forbidden in FORBIDDEN_DEFAULT_OUT:
        assert forbidden not in text
