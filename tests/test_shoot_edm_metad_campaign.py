"""Guardrails for shoot-EDM class-ladder cells that use OPES METAD."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "data/campaigns/studies"
SUBMIT = ROOT / "scripts/slurm/submit_shoot_edm_class_ladder.sh"

EXPLORE_UNSTEERED = {
    "chignolin": "oneopes_chignolin_shoot_edm_mw.yaml",
    "mek1": "oneopes_mek1_fzc_shoot_edm_mw_geom.yaml",
    "cryptic": "oneopes_cryptic_shoot_edm_mw.yaml",
    "1a9u": "oneopes_mdd_1a9u_shoot_edm_mw.yaml",
    "kinase": "oneopes_kinase_dfg_shoot_edm_mw.yaml",
}
EXPLORE_STEER = {
    "chignolin": "oneopes_chignolin_shoot_edm_mw_steer.yaml",
    "mek1": "oneopes_mek1_fzc_shoot_edm_mw_geom_steer.yaml",
    "cryptic": "oneopes_cryptic_shoot_edm_mw_steer.yaml",
    "1a9u": "oneopes_mdd_1a9u_shoot_edm_mw_steer.yaml",
    "kinase": "oneopes_kinase_dfg_shoot_edm_mw_steer.yaml",
}


def _metad_name(explore_name: str) -> str:
    return explore_name.replace(".yaml", "_metad.yaml")


def _all_pairs() -> list[tuple[str, str, str]]:
    pairs: list[tuple[str, str, str]] = []
    for sys, name in EXPLORE_UNSTEERED.items():
        pairs.append((sys, "unsteered", name))
    for sys, name in EXPLORE_STEER.items():
        pairs.append((sys, "steer", name))
    return pairs


def test_metad_yamls_exist_for_all_class_ladder_cells() -> None:
    missing = [
        _metad_name(explore)
        for _, _, explore in _all_pairs()
        if not (STUDIES / _metad_name(explore)).is_file()
    ]
    assert missing == [], missing


def test_metad_yamls_use_opes_metad_and_keep_shoot_edm_knobs() -> None:
    for sys, cfg, explore_name in _all_pairs():
        path = STUDIES / _metad_name(explore_name)
        campaign = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert campaign["bias"]["method"] == "opes_metad", f"{sys}/{cfg}"
        assert campaign["bias"]["engine"] == "torch", f"{sys}/{cfg}"
        study = campaign["study"]
        assert float(study["tube_prob"]) == 0.0, f"{sys}/{cfg}"
        assert float(study["reshuffle_prob"]) == 0.0, f"{sys}/{cfg}"
        assert study["shoot_index_mode"] == "edm", f"{sys}/{cfg}"
        assert campaign["replicas"]["bias_sharing"] == "per_group", f"{sys}/{cfg}"
        expected_lambda = 1.0 if cfg == "steer" else 0.0
        assert float(study.get("opes_steer_lambda", 0.0)) == expected_lambda, f"{sys}/{cfg}"


def test_metad_yamls_match_explore_siblings_except_method_and_name() -> None:
    for sys, cfg, explore_name in _all_pairs():
        explore = yaml.safe_load((STUDIES / explore_name).read_text(encoding="utf-8"))
        metad = yaml.safe_load(
            (STUDIES / _metad_name(explore_name)).read_text(encoding="utf-8")
        )
        assert metad["name"] == f"{explore['name']}_metad", f"{sys}/{cfg}"
        explore["name"] = metad["name"]
        explore["bias"]["method"] = "opes_metad"
        assert metad == explore, f"{sys}/{cfg} drifted from explore sibling"


def test_submit_script_supports_metad_flavor() -> None:
    text = SUBMIT.read_text(encoding="utf-8")
    assert "OPES_FLAVOR" in text
    assert "shoot_edm_class_ladder_metad" in text
    assert "shedm" in text
    assert "_metad.yaml" in text
    assert "RESHUFFLE_PROB=0.0" in text
    assert "RESUME:-never" in text
