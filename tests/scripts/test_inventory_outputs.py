"""Classify top-level outputs names into taxonomy buckets."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

_REPO = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO / "scripts" / "inventory_outputs.py"


def _load():
    spec = importlib.util.spec_from_file_location("inventory_outputs", _SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def inv():
    return _load()


def test_hard_blocklist_stays_at_root(inv) -> None:
    for name in ("gates", "ablation_smoke", "ablation_5x11", "profile", "analysis"):
        rec = inv.classify_name(name)
        assert rec.status == "protected"
        assert rec.proposed_path is None
        assert rec.protected_reason


def test_archive_suffixes_go_to_archive(inv) -> None:
    rec = inv.classify_name("showcase_prod_euler_archive_20260810")
    assert rec.category == "archive/showcase"
    assert rec.proposed_path == "archive/showcase/showcase_prod_euler_archive_20260810"
    rec = inv.classify_name("mek1_fes_survey_100kbt_fixedsigma_pathweight_poisoned_20260901_190829")
    assert rec.category == "archive/mek1"
    rec = inv.classify_name("mek1_opes_composite_pt_pg_multicv_v1_crash_r2_20260909")
    assert rec.category == "archive/mek1"


def test_class_ladder_and_mek1_prefix_maps(inv) -> None:
    rec = inv.classify_name("shoot_edm_class_ladder")
    assert rec.category == "campaigns/class_ladder"
    assert rec.proposed_path == "campaigns/class_ladder/shoot_edm_class_ladder"
    rec = inv.classify_name("mek1_fes_survey_100kbt")
    assert rec.category == "campaigns/mek1"
    rec = inv.classify_name("tube_regrow_bf16_pad")
    assert rec.category == "campaigns/class_ladder"
    rec = inv.classify_name("tube_mw_local")
    assert rec.category == "campaigns/mek1"


def test_scratch_and_prep_and_smoke(inv) -> None:
    assert inv.classify_name("_tmp_cv_umbrella_test").category == "scratch"
    assert inv.classify_name("_phi_check_tmp").category == "scratch"
    assert inv.classify_name("hero_prep").category == "prep"
    assert inv.classify_name("smoke_matrix").category == "smoke"
    assert inv.classify_name("ablation_smoke").category != "smoke"


def test_benchmarks_and_showcase(inv) -> None:
    assert inv.classify_name("paper").proposed_path == "benchmarks/paper"
    assert inv.classify_name("hero").proposed_path == "benchmarks/hero"
    assert inv.classify_name("ref_fes").category == "benchmarks/ref_fes"
    assert inv.classify_name("showcase_prod").category == "campaigns/showcase"
    assert inv.classify_name("oneopes").category == "campaigns/oneopes"


def test_loose_files(inv) -> None:
    rec = inv.classify_name("mbar_fes_running_summary.json", kind="file")
    assert rec.proposed_path == "analysis/mbar_fes_running_summary.json"
    rec = inv.classify_name("oneopes_funnel_mbar_index.json", kind="file")
    assert rec.proposed_path == "analysis/oneopes_funnel_mbar_index.json"
    rec = inv.classify_name("smoke_boltz2_amaro.log", kind="file")
    assert rec.category == "smoke"


def test_skip_generated_and_bucket_roots(inv) -> None:
    for name in (
        "README.md",
        "_inventory.json",
        "_inventory.md",
        "_migrations.log",
        "campaigns",
        "archive",
        "scratch",
    ):
        rec = inv.classify_name(name)
        assert rec.status == "skip"


def test_override_can_mark_finished(inv) -> None:
    rec = inv.classify_name(
        "showcase_prod",
        overrides={"finished": ["showcase_prod"]},
    )
    assert rec.status == "finished"
    rec = inv.classify_name(
        "shoot_edm_class_ladder",
        overrides={"protected": ["shoot_edm_class_ladder"]},
    )
    assert rec.status == "protected"


def test_historical_campaigns_default_finished(inv) -> None:
    rec = inv.classify_name("showcase_prod")
    assert rec.status == "finished"
    rec = inv.classify_name("focused_paper")
    assert rec.status == "finished"
    rec = inv.classify_name("oneopes")
    assert rec.status == "finished"
    rec = inv.classify_name("tube_mw_local")
    assert rec.status == "finished"


def test_archive_names_default_finished(inv) -> None:
    rec = inv.classify_name("showcase_prod_frozen8k_archive")
    assert rec.status == "finished"


def test_inventory_writes_json_and_md(inv, tmp_path: Path) -> None:
    root = tmp_path / "outputs"
    root.mkdir()
    (root / "gates").mkdir()
    (root / "_tmp_cv_umbrella_test").mkdir()
    (root / "mbar_fes_running_summary.json").write_text("{}", encoding="utf-8")
    report = inv.build_inventory(root, skip_size=True, skip_activity=True)
    json_path = root / "_inventory.json"
    md_path = root / "_inventory.md"
    inv.write_inventory(report, json_path, md_path)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    names = {row["name"] for row in payload["entries"]}
    assert "gates" in names
    assert "_tmp_cv_umbrella_test" in names
    assert "mbar_fes_running_summary.json" in names
    text = md_path.read_text(encoding="utf-8")
    assert "gates" in text
    assert "protected" in text


def test_repo_overrides_keep_only_gate_surface_protected(inv) -> None:
    overrides = inv.load_overrides(_REPO / "data" / "outputs_inventory_overrides.yaml")
    rec = inv.classify_name("mek1_fes_survey_100kbt", overrides=overrides)
    assert rec.status == "finished"
    rec = inv.classify_name("tube_mw_local", overrides=overrides)
    assert rec.status == "finished"
    rec = inv.classify_name("showcase_prod", overrides=overrides)
    assert rec.status == "finished"
    rec = inv.classify_name("gates", overrides=overrides)
    assert rec.status == "protected"
    rec = inv.classify_name("ablation_smoke", overrides=overrides)
    assert rec.status == "protected"


def test_load_overrides_yaml(inv, tmp_path: Path) -> None:
    path = tmp_path / "overrides.yaml"
    path.write_text(
        yaml.safe_dump({"finished": ["class_ladder_dense"], "protected": ["oneopes"]}),
        encoding="utf-8",
    )
    overrides = inv.load_overrides(path)
    assert "class_ladder_dense" in overrides["finished"]
    assert "oneopes" in overrides["protected"]
