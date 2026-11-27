"""The ``tps-cofolding`` command line: ``run``, ``analyze``, ``doctor``."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from tps_cofolding.cli.main import app


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def test_help_lists_the_three_commands(runner: CliRunner) -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0, result.output
    for command in ("run", "analyze", "doctor"):
        assert command in result.output


def test_run_help_names_the_launch_options(runner: CliRunner) -> None:
    # Rich colours the help on CI runners (GITHUB_ACTIONS forces a terminal) and splits option names with escape
    # codes; read the text without them.
    result = runner.invoke(app, ["run", "--help"], terminal_width=200, env={"NO_COLOR": "1", "TERM": "dumb"})
    assert result.exit_code == 0, result.output
    text = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    for option in ("--output", "--rounds", "--seed", "--walkers-per-call", "--resume", "--device", "--root"):
        assert option in text, option


def test_run_help_does_not_import_torch() -> None:
    code = (
        "import sys\n"
        "from typer.testing import CliRunner\n"
        "from tps_cofolding.cli.main import app\n"
        "result = CliRunner().invoke(app, ['run', '--help'])\n"
        "assert result.exit_code == 0, result.output\n"
        "heavy = [m for m in ('torch', 'boltz', 'openmm', 'matplotlib') if m in sys.modules]\n"
        "assert not heavy, heavy\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]


def test_run_forwards_its_options_to_the_study_driver(runner: CliRunner) -> None:
    captured: list[list[str]] = []
    seen: dict[str, str | None] = {}

    def fake_main(argv: list[str]) -> int:
        captured.append(list(argv))
        seen.update({name: os.environ.get(name) for name in ("TPS_CROSS_REPLICA_SHOOT_BATCH", "TPS_COMPILE_BATCH_PAD")})
        return 0

    # the command sets variables of this process; patch.dict puts the environment back as it was
    with patch.dict(os.environ, {"TPS_CROSS_REPLICA_SHOOT_BATCH": "8"}):
        os.environ.pop("TPS_COMPILE_BATCH_PAD", None)
        with patch("tps_cofolding.campaign.driver.main", side_effect=fake_main):
            result = runner.invoke(
                app,
                ["run", "campaigns/c.yaml", "--output", "runs/c", "--rounds", "3", "--seed", "7", "--walkers", "148",
                 "--resume", "never", "--device", "cpu", "--root", "/data/release", "--dry-run"],
            )
    assert result.exit_code == 0, result.output
    assert captured == [[
        "--yaml", "campaigns/c.yaml", "--output", "runs/c", "--n-rounds", "3", "--root", "/data/release",
        "--seed", "7", "--resume", "never", "--dry-run", "--device", "cpu",
    ]]
    assert seen == {"TPS_CROSS_REPLICA_SHOOT_BATCH": "148", "TPS_COMPILE_BATCH_PAD": "148"}


def test_run_rejects_an_unknown_resume_policy(runner: CliRunner) -> None:
    result = runner.invoke(app, ["run", "c.yaml", "-o", "out", "-n", "1", "--resume", "maybe"])
    assert result.exit_code != 0
    assert "Traceback" not in result.output


def test_run_missing_campaign_is_a_clean_error_naming_the_places_tried(runner: CliRunner, tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    result = runner.invoke(
        app, ["run", "missing_campaign.yaml", "-o", str(tmp_path / "out"), "-n", "1", "--root", str(root), "--dry-run"],
    )
    assert result.exit_code == 2, result.output
    assert "Traceback" not in result.output
    assert "missing_campaign.yaml" in result.output
    assert str(root) in result.output.replace("\n", "")


def test_run_dry_run_prints_the_layout_of_a_campaign_found_under_the_root(runner: CliRunner, tmp_path: Path) -> None:
    import yaml

    campaign = {
        "name": "tiny",
        "bias": {"engine": "torch", "method": "none", "kbt": 2.5, "pace": 1, "cvs": ["d01"], "params": {}},
        "replicas": {"mode": "mw", "bias_sharing": "global", "exchange_interval": 0,
                     "configs": [{"kbt": 2.5, "score_scale": 1.0, "n_walkers": 3}]},
        "study": {"reshuffle_prob": 1.0},
    }
    (tmp_path / "defs").mkdir()
    (tmp_path / "defs" / "tiny.yaml").write_text(yaml.safe_dump(campaign))
    result = runner.invoke(
        app, ["run", "defs/tiny.yaml", "-o", "out", "-n", "1", "--root", str(tmp_path), "--dry-run"],
    )
    assert result.exit_code == 0, result.output
    assert '"n_slots": 3' in result.output
    assert not (tmp_path / "out").exists()


def test_doctor_reports_versions_and_where_the_weights_are_looked_for(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BOLTZ_CACHE", str(tmp_path / "weights"))
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0, result.output
    for word in ("python", "torch", "boltz", "optional parts", str(tmp_path / "weights"), "BOLTZ_CACHE"):
        assert word in result.output, word


def test_doctor_fails_only_on_a_real_problem(monkeypatch: pytest.MonkeyPatch) -> None:
    from tps_cofolding.cli import doctor

    lines, problems = doctor.report()
    assert problems == []
    monkeypatch.setattr(doctor, "MIN_PYTHON", (99, 0))
    _, problems = doctor.report()
    assert len(problems) == 1 and "Python 99.0" in problems[0]


def test_doctor_names_the_extras_of_the_project() -> None:
    """The optional parts ``doctor`` reports are the extras ``pyproject.toml`` declares, with the same packages."""
    import re
    import tomllib

    from tps_cofolding.cli import doctor

    project = tomllib.loads((Path(__file__).resolve().parents[2] / "pyproject.toml").read_text())["project"]
    declared = {
        extra: sorted(re.split(r"[<>=!~\[; ]", requirement, maxsplit=1)[0].lower() for requirement in requirements)
        for extra, requirements in project["optional-dependencies"].items()
        if extra != "dev"
    }
    reported = {extra: sorted(dist for _, dist in parts) for extra, parts in doctor.EXTRAS.items()}
    assert reported == declared
    core = sorted(re.split(r"[<>=!~\[; ]", requirement, maxsplit=1)[0].lower() for requirement in project["dependencies"])
    assert sorted(dist for _, dist in doctor.CORE_MODULES) == core
    assert doctor.MIN_PYTHON == tuple(int(v) for v in project["requires-python"].removeprefix(">=").split("."))
    from tps_cofolding.backends.boltz2.cache_dir import BOLTZ_VERSION

    assert project["optional-dependencies"]["boltz2"] == [f"boltz=={BOLTZ_VERSION}"]
