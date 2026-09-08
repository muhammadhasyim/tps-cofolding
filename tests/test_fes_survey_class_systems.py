"""Guardrails for multi-system FES survey (MEK1 OPES recipe transfer)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "data/campaigns/studies"
SUBMIT = ROOT / "scripts/slurm/submit_fes_survey_class_systems.sh"

EXPLORE_GAMMA = 50.0
METAD_GAMMA = 10.0
KBT = 2.4943398
COMPRESSION = 1.0
SQRT50 = math.sqrt(EXPLORE_GAMMA)

# system -> (source shoot YAML, explore survey, metad survey, intended sigma)
SYSTEMS: dict[str, tuple[str, str, str, list[float]]] = {
    "chignolin": (
        "oneopes_chignolin_shoot_edm_mw.yaml",
        "oneopes_chignolin_fes_survey_explore.yaml",
        "oneopes_chignolin_fes_survey_metad.yaml",
        [0.05, 0.05],
    ),
    "cryptic": (
        "oneopes_cryptic_shoot_edm_mw.yaml",
        "oneopes_cryptic_fes_survey_explore.yaml",
        "oneopes_cryptic_fes_survey_metad.yaml",
        [0.15, 0.08],
    ),
    "kinase": (
        "oneopes_kinase_dfg_shoot_edm_mw.yaml",
        "oneopes_kinase_dfg_fes_survey_explore.yaml",
        "oneopes_kinase_dfg_fes_survey_metad.yaml",
        [0.12, 0.12],
    ),
    "1a9u": (
        "oneopes_mdd_1a9u_shoot_edm_mw.yaml",
        "oneopes_mdd_1a9u_fes_survey_explore.yaml",
        "oneopes_mdd_1a9u_fes_survey_metad.yaml",
        [0.15, 5.0],
    ),
    "mek1": (
        "oneopes_mek1_fzc_shoot_edm_mw_geom.yaml",
        "oneopes_mek1_fzc_fes_survey_explore.yaml",
        "oneopes_mek1_fzc_fes_survey_metad.yaml",
        [0.05, 0.02],
    ),
}


def _load(name: str) -> dict:
    path = STUDIES / name
    assert path.is_file(), f"missing campaign YAML {path}"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _state_floor_kbt(params: dict, *, explore: bool, kbt: float) -> float:
    gamma = float(params["biasfactor"])
    pref = (gamma - 1.0) if explore else (1.0 - 1.0 / gamma)
    sf = gamma if explore else 1.0
    return sf * float(params["barrier"]) / (pref * kbt)


def _assert_recipe(params: dict, *, explore: bool) -> None:
    assert float(params["barrier"]) == pytest.approx(250.0)
    assert float(params["biasfactor"]) == pytest.approx(
        EXPLORE_GAMMA if explore else METAD_GAMMA
    )
    assert float(params["compression_threshold"]) == pytest.approx(COMPRESSION)
    assert params["recursive_merge_off"] is True
    assert params["deposit_weight_mode"] == "path_weight"
    assert params.get("fixed_sigma_no_shrink", False) is False
    assert _state_floor_kbt(params, explore=explore, kbt=KBT) >= 100.0


@pytest.mark.parametrize("system", sorted(SYSTEMS))
def test_survey_yamls_exist(system: str) -> None:
    _, explore, metad, _ = SYSTEMS[system]
    assert (STUDIES / explore).is_file()
    assert (STUDIES / metad).is_file()


@pytest.mark.parametrize("system", sorted(k for k in SYSTEMS if k != "mek1"))
def test_survey_keeps_source_bias_cvs(system: str) -> None:
    source, explore, metad, _ = SYSTEMS[system]
    src_cvs = _load(source)["bias"]["cvs"]
    for name in (explore, metad):
        assert _load(name)["bias"]["cvs"] == src_cvs, name


@pytest.mark.parametrize("system", sorted(k for k in SYSTEMS if k != "mek1"))
def test_survey_explore_sigma_predivided_and_floored(system: str) -> None:
    _, explore, _, intended = SYSTEMS[system]
    doc = _load(explore)
    params = doc["bias"]["params"]
    assert doc["bias"]["method"] == "opes_explore"
    assert int(doc["bias"]["pace"]) == 1
    assert float(doc["study"]["reshuffle_prob"]) == pytest.approx(0.5)
    assert doc["replicas"]["bias_sharing"] == "global"
    _assert_recipe(params, explore=True)
    expected = [s / SQRT50 for s in intended]
    assert [float(x) for x in params["sigma"]] == pytest.approx(
        expected, rel=1e-4, abs=1e-5
    )
    assert [float(x) for x in params["sigma_min"]] == pytest.approx(intended)
    assert [float(x) for x in params["sigma_max"]] == pytest.approx(intended)


@pytest.mark.parametrize("system", sorted(k for k in SYSTEMS if k != "mek1"))
def test_survey_metad_sigma_matches_intended(system: str) -> None:
    _, _, metad, intended = SYSTEMS[system]
    doc = _load(metad)
    params = doc["bias"]["params"]
    assert doc["bias"]["method"] == "opes_metad"
    assert int(doc["bias"]["pace"]) == 1
    assert float(doc["study"]["reshuffle_prob"]) == pytest.approx(0.5)
    assert doc["replicas"]["bias_sharing"] == "global"
    _assert_recipe(params, explore=False)
    assert [float(x) for x in params["sigma"]] == pytest.approx(intended)
    assert [float(x) for x in params["sigma_min"]] == pytest.approx(intended)
    assert [float(x) for x in params["sigma_max"]] == pytest.approx(intended)


@pytest.mark.parametrize("system", sorted(k for k in SYSTEMS if k != "mek1"))
def test_survey_metad_matches_explore_except_method_gamma_sigma(system: str) -> None:
    _, explore_name, metad_name, _ = SYSTEMS[system]
    explore = _load(explore_name)
    metad = _load(metad_name)
    assert explore["bias"]["cvs"] == metad["bias"]["cvs"]
    assert explore["replicas"]["configs"] == metad["replicas"]["configs"]
    assert explore["system"] == metad["system"]
    assert explore["study"]["shoot_index_mode"] == metad["study"]["shoot_index_mode"]
    assert explore["bias"]["method"] == "opes_explore"
    assert metad["bias"]["method"] == "opes_metad"
    assert explore["bias"]["params"]["biasfactor"] != metad["bias"]["params"]["biasfactor"]
    assert explore["bias"]["params"]["sigma"] != metad["bias"]["params"]["sigma"]


def test_mek1_survey_reuse_keeps_recipe() -> None:
    explore = _load(SYSTEMS["mek1"][1])
    metad = _load(SYSTEMS["mek1"][2])
    assert explore["bias"]["method"] == "opes_explore"
    assert metad["bias"]["method"] == "opes_metad"
    _assert_recipe(explore["bias"]["params"], explore=True)
    _assert_recipe(metad["bias"]["params"], explore=False)
    assert explore["replicas"]["bias_sharing"] == "global"
    assert metad["replicas"]["bias_sharing"] == "global"
    # MEK1 CVs are the survey pose CVs (not the shoot-geom pocket/contacts pair).
    assert explore["bias"]["cvs"] == ["ligand_rmsd", "ligand_pocket_dist"]


def test_submitter_covers_all_systems_unsteered_only() -> None:
    assert SUBMIT.is_file(), f"missing {SUBMIT}"
    text = SUBMIT.read_text(encoding="utf-8")
    assert "outputs/fes_survey_100kbt_pathweight_journal_v3_slurm" in text
    assert 'RESUME="${RESUME:-never}"' in text
    assert 'RESHUFFLE_PROB="${RESHUFFLE_PROB:-0.5}"' in text
    assert 'CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-50}"' in text
    assert "unsteered only" in text.lower()
    assert 'jname="fesv3_${sys}_${flavor}"' in text
    for system in SYSTEMS:
        assert f"[{system}]=" in text or f'"{system}"' in text
        _, explore, metad, _ = SYSTEMS[system]
        assert explore in text
        assert metad in text
    assert "_steer" not in text
