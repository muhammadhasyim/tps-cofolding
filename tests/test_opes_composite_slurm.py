"""Guardrails for multi-system OPES-composite SLURM submits."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "data/campaigns/studies"
SUBMIT = ROOT / "scripts/slurm/submit_opes_composite_systems.sh"

SYSTEMS = {
    "chignolin": (
        "oneopes_chignolin_opes_composite_pt_explore.yaml",
        "oneopes_chignolin_opes_composite_pt_metad.yaml",
        20,
    ),
    "cryptic": (
        "oneopes_cryptic_opes_composite_pt_explore.yaml",
        "oneopes_cryptic_opes_composite_pt_metad.yaml",
        67,
    ),
    "kinase": (
        "oneopes_kinase_dfg_opes_composite_pt_explore.yaml",
        "oneopes_kinase_dfg_opes_composite_pt_metad.yaml",
        67,
    ),
    "1a9u": (
        "oneopes_mdd_1a9u_opes_composite_pt_explore.yaml",
        "oneopes_mdd_1a9u_opes_composite_pt_metad.yaml",
        148,
    ),
}


def test_submitter_covers_explore_and_metad_for_class_systems() -> None:
    assert SUBMIT.is_file(), f"missing {SUBMIT}"
    text = SUBMIT.read_text(encoding="utf-8")
    assert 'FLAVORS=(${FLAVORS:-explore metad})' in text
    assert 'SYSTEMS=(${SYSTEMS:-chignolin cryptic kinase 1a9u})' in text
    assert 'jname="opesc_${sys}_${flavor}"' in text
    assert "TPS_CROSS_REPLICA_SHOOT_BATCH" in text
    assert "TPS_COMPILE_BATCH_PAD" in text
    assert 'COLLECT_INTERVAL="${COLLECT_INTERVAL:-1}"' in text
    assert 'N_ROUNDS="${N_ROUNDS:-100000}"' in text
    assert "opes_composite" in text
    for system, (explore, metad, shoot_batch) in SYSTEMS.items():
        assert f"[{system}]=" in text
        assert explore in text
        assert metad in text
        assert f"[{system}]={shoot_batch}" in text


def test_composite_yamls_exist_for_slurm_systems() -> None:
    for system, (explore, metad, _) in SYSTEMS.items():
        for name, kernel in ((explore, "opes_explore"), (metad, "opes_metad")):
            path = STUDIES / name
            assert path.is_file(), path
            doc = yaml.safe_load(path.read_text(encoding="utf-8"))
            assert doc["bias"]["method"] == "opes_composite", name
            assert doc["bias"]["params"]["kernel_method"] == kernel, name
            assert doc["replicas"]["preset"] == "score", name
            assert doc["replicas"]["bias_sharing"] == "per_group", name
            assert int(doc["replicas"]["configs"][0]["n_walkers"]) == 10, name
            assert "opes" in doc["study"]["fes"]["estimators"], name
