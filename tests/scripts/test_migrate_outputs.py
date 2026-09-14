"""Move finished output trees into bucket directories."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_INV = _REPO / "scripts" / "inventory_outputs.py"
_MIG = _REPO / "scripts" / "migrate_outputs.py"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mig():
    _load(_INV, "inventory_outputs")
    return _load(_MIG, "migrate_outputs")


def _seed_outputs(root: Path) -> None:
    (root / "gates" / "sde_convergence").mkdir(parents=True)
    (root / "gates" / "sde_convergence" / "alive.txt").write_text("keep", encoding="utf-8")
    (root / "_tmp_cv_umbrella_test").mkdir()
    (root / "_tmp_cv_umbrella_test" / "note.txt").write_text("scratch", encoding="utf-8")
    (root / "showcase_prod_frozen8k_archive").mkdir()
    (root / "showcase_prod_frozen8k_archive" / "old.txt").write_text("arch", encoding="utf-8")
    (root / "hero_prep").mkdir()
    (root / "hero_prep" / "native.pdb").write_text("ATOM", encoding="utf-8")
    (root / "shoot_edm_class_ladder").mkdir()
    (root / "shoot_edm_class_ladder" / "cell.txt").write_text("ladder", encoding="utf-8")
    (root / "mek1_fes_survey_100kbt").mkdir()
    (root / "mek1_fes_survey_100kbt" / "fes.txt").write_text("old", encoding="utf-8")
    (root / "showcase_prod").mkdir()
    (root / "showcase_prod" / "run.txt").write_text("live", encoding="utf-8")


def test_dry_run_does_not_move(mig, tmp_path: Path) -> None:
    root = tmp_path / "outputs"
    _seed_outputs(root)
    actions = mig.plan_migrations(root, skip_activity=True)
    names = {a.name for a in actions}
    assert "_tmp_cv_umbrella_test" in names
    assert "showcase_prod_frozen8k_archive" in names
    assert "gates" not in names
    assert "showcase_prod" in names
    mig.apply_migrations(actions, dry_run=True)
    assert (root / "_tmp_cv_umbrella_test").is_dir()
    assert not (root / "_tmp_cv_umbrella_test").is_symlink()


def test_apply_moves_without_alias(mig, tmp_path: Path) -> None:
    root = tmp_path / "outputs"
    _seed_outputs(root)
    actions = [
        a
        for a in mig.plan_migrations(root, skip_activity=True)
        if a.name == "_tmp_cv_umbrella_test"
    ]
    assert len(actions) == 1
    log_path = root / "_migrations.log"
    mig.apply_migrations(actions, dry_run=False, log_path=log_path)
    dest = root / "scratch" / "_tmp_cv_umbrella_test"
    assert dest.is_dir()
    assert (dest / "note.txt").read_text(encoding="utf-8") == "scratch"
    assert not (root / "_tmp_cv_umbrella_test").exists()
    assert "mv" in log_path.read_text(encoding="utf-8")


def test_drop_aliases_unlinks_only_symlinks(mig, tmp_path: Path) -> None:
    root = tmp_path / "outputs"
    dest = root / "campaigns" / "class_ladder" / "shoot_edm_class_ladder"
    dest.mkdir(parents=True)
    (dest / "cell.txt").write_text("ladder", encoding="utf-8")
    alias = root / "shoot_edm_class_ladder"
    alias.symlink_to(Path("campaigns/class_ladder/shoot_edm_class_ladder"))
    (root / "gates").mkdir()
    drops = mig.plan_alias_drops(root)
    assert {p.name for p in drops} == {"shoot_edm_class_ladder"}
    mig.drop_aliases(drops, dry_run=False, log_path=root / "_migrations.log")
    assert not alias.exists()
    assert dest.is_dir()
    assert (root / "gates").is_dir()


def test_protected_and_sentinel_never_in_plan(mig, tmp_path: Path) -> None:
    root = tmp_path / "outputs"
    _seed_outputs(root)
    (root / "_tmp_cv_umbrella_test" / ".outputs_active").write_text("pin\n", encoding="utf-8")
    actions = mig.plan_migrations(root, skip_activity=True)
    names = {a.name for a in actions}
    assert "gates" not in names
    assert "_tmp_cv_umbrella_test" not in names


def test_wave_filter(mig, tmp_path: Path) -> None:
    root = tmp_path / "outputs"
    _seed_outputs(root)
    scratch = mig.plan_migrations(root, skip_activity=True, wave="scratch")
    assert {a.name for a in scratch} == {"_tmp_cv_umbrella_test"}
    archive = mig.plan_migrations(root, skip_activity=True, wave="archive")
    assert {a.name for a in archive} == {"showcase_prod_frozen8k_archive"}
    prep = mig.plan_migrations(root, skip_activity=True, wave="prep")
    assert {a.name for a in prep} == {"hero_prep"}


def test_recent_checkpoint_blocks_move(mig, tmp_path: Path) -> None:
    root = tmp_path / "outputs"
    _seed_outputs(root)
    cell = root / "shoot_edm_class_ladder"
    (cell / "oneopes_summary.json").write_text("{}", encoding="utf-8")
    actions = mig.plan_migrations(root, skip_activity=False, recent_days=7)
    names = {a.name for a in actions}
    assert "shoot_edm_class_ladder" not in names


