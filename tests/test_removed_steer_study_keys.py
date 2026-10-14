"""The removed FKC/OPES coordinate steering: inert config leftovers stay loadable.

235 campaign YAMLs under ``data/campaigns`` were written while the feature
existed and carry ``study.opes_steer_lambda: 0.0``; Slurm jobs queued against
them must keep loading. A value that would have switched the steering on is
an error, because the sampler can no longer honour it.
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from ablation_5x11_campaigns import apply_iid_arm, apply_single_rung_opes
from generate_stochastic_heun_dense_yamls import (
    derive_pcn_mw_pocket_plddt_campaign,
    load_dense_campaign,
)
from tps_cofolding.evaluation.tps.studies.oneopes import (
    REMOVED_STEER_STUDY_KEYS,
    main as oneopes_main,
    reject_removed_steer_study_keys,
)
from tps_cofolding.paths import repo_root

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "data" / "campaigns" / "studies"
#: A live campaign that still carries the inert key.
INERT_YAML = STUDIES / "oneopes_chignolin_shoot_edm_mw.yaml"


@pytest.mark.parametrize(
    "study",
    [
        {},
        {"opes_steer_lambda": 0.0},
        {"opes_steer_lambda": 0},
        {"opes_steer_lambda": 0.0, "steer_cv_names": []},
        {"opes_steer_lambda": None, "steer_cv_names": None},
        {"steer_cv_names": ()},
    ],
)
def test_inert_leftovers_are_accepted(study: dict) -> None:
    reject_removed_steer_study_keys(study)
    reject_removed_steer_study_keys(None)


@pytest.mark.parametrize(
    ("study", "match"),
    [
        ({"opes_steer_lambda": 1.0}, "opes_steer_lambda"),
        ({"opes_steer_lambda": 0.1}, "opes_steer_lambda"),
        ({"opes_steer_lambda": -0.5}, "opes_steer_lambda"),
        ({"opes_steer_lambda": "nan"}, "opes_steer_lambda"),
        ({"opes_steer_lambda": "on"}, "opes_steer_lambda"),
        ({"steer_cv_names": ["ligand_rmsd", "ligand_pocket_dist"]}, "steer_cv_names"),
        ({"steer_cv_names": "ligand_rmsd"}, "steer_cv_names"),
    ],
)
def test_live_values_are_refused(study: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        reject_removed_steer_study_keys(study)


def test_the_checked_keys_are_the_ones_the_yamls_carry() -> None:
    assert set(REMOVED_STEER_STUDY_KEYS) == {"opes_steer_lambda", "steer_cv_names"}


def test_a_shipped_campaign_with_the_inert_key_loads() -> None:
    campaign = yaml.safe_load(INERT_YAML.read_text(encoding="utf-8"))
    study = campaign["study"]
    assert "opes_steer_lambda" in study, "fixture lost its inert leftover"
    assert float(study["opes_steer_lambda"]) == 0.0
    reject_removed_steer_study_keys(study)


def test_every_shipped_campaign_passes_the_check() -> None:
    """No YAML under data/campaigns may still ask for the removed steering."""
    paths = sorted((ROOT / "data" / "campaigns").rglob("*.yaml"))
    assert paths
    offenders = []
    for path in paths:
        try:
            doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError:
            continue
        if not isinstance(doc, dict):
            continue
        try:
            reject_removed_steer_study_keys(doc.get("study"))
        except ValueError:
            offenders.append(path.relative_to(ROOT))
    assert offenders == []


def test_dry_run_accepts_inert_and_refuses_live(tmp_path: Path, capsys) -> None:
    """``oneopes --dry-run`` is the Slurm validate-and-exit path."""
    rc = oneopes_main(["--yaml", str(INERT_YAML), "--dry-run"])
    assert rc == 0
    capsys.readouterr()

    campaign = yaml.safe_load(INERT_YAML.read_text(encoding="utf-8"))
    campaign["study"]["opes_steer_lambda"] = 1.0
    live = tmp_path / "live_steer.yaml"
    live.write_text(yaml.safe_dump(campaign, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="opes_steer_lambda"):
        oneopes_main(["--yaml", str(live), "--dry-run"])


def test_generators_no_longer_emit_the_keys() -> None:
    src = {
        "name": "x",
        "bias": {"method": "opes_composite", "cvs": ["a"], "params": {}},
        "study": {"reshuffle_prob": 0.5, "pcn_prob": 0.1},
        "replicas": {
            "mode": "mw",
            "bias_sharing": "per_group",
            "exchange_interval": 1,
            "configs": [{"kbt": 2.4943398, "score_scale": 1.0, "n_walkers": 10}],
        },
    }
    for doc in (
        apply_single_rung_opes(copy.deepcopy(src), method="opes_explore"),
        apply_iid_arm(copy.deepcopy(src)),
    ):
        for key in REMOVED_STEER_STUDY_KEYS:
            assert key not in doc["study"]
        reject_removed_steer_study_keys(doc["study"])


@pytest.mark.parametrize("system", ["mek1", "1a9u"])
def test_dense_derivations_no_longer_emit_the_keys(system: str) -> None:
    dense = load_dense_campaign(root=repo_root(), system=system)
    derived = derive_pcn_mw_pocket_plddt_campaign(dense, system=system, base_walkers=10)
    assert "steer_cv_names" not in derived["study"]
    # The dense parent may still carry the inert leftover; the derivation
    # must not add one and must stay loadable either way.
    assert float(derived["study"].get("opes_steer_lambda", 0.0)) == 0.0
    reject_removed_steer_study_keys(derived["study"])
