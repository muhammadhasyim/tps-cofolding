"""``scripts/tempering_pilot_report.py`` on a directory of pilot cells."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from tests.test_tempering_pilot_gates import _amaro, _hot, _model, _shell, _structure

REPO = Path(__file__).resolve().parents[2]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _LegacyNames:
    """The reverse-SDE pilot's cell names, as the report script still builds them.

    The generator now writes Algorithm 18 cells; the legacy root layout these
    tests exercise is the report script's own fallback.
    """

    def __init__(self, script):
        self.TARGETS = script.LEGACY_TARGETS
        self.FLOORS = script.LEGACY_FLOORS
        self.cell_name = script.legacy_name
        self.control_name = script.legacy_control_name


@pytest.fixture(scope="module")
def script():
    return _load("tempering_pilot_report")


@pytest.fixture(scope="module")
def generator(script):
    return _LegacyNames(script)


def _write_cell(
    root: Path,
    name: str,
    *,
    floor: float,
    direction: str,
    rungs: int,
    collapse: bool = False,
    with_model: bool = True,
    with_amaro: bool = True,
) -> None:
    shell = _shell(floor, direction)
    shell["implied_rungs"]["cell_tilt"] = rungs
    if collapse:
        _hot(shell)["shell_by_band"][5] = 0.4
    cell = root / name
    (cell / "thermometry").mkdir(parents=True)
    (cell / "thermometry" / "shell.json").write_text(json.dumps(shell))
    (cell / "thermometry" / "structure.json").write_text(
        json.dumps(_structure(floor, direction)),
    )
    if with_model:
        (cell / "thermometry" / "model.json").write_text(json.dumps(_model(floor)))
    if with_amaro:
        (cell / "posthoc_cvs").mkdir()
        (cell / "posthoc_cvs" / "amaro_boltzmann_report.json").write_text(
            json.dumps(_amaro()),
        )


def _pilot(root: Path, generator, *, bandpass_rungs: int = 10) -> Path:
    """Drift passes from floor 0.3 up on mek1 and everywhere on chignolin."""
    for target in generator.TARGETS:
        for floor in generator.FLOORS:
            _write_cell(
                root,
                generator.cell_name(target, "drift", floor),
                floor=floor,
                direction="drift",
                rungs=40,
                collapse=target == "mek1_fzc" and floor < 0.3,
            )
            if floor >= 0.3:
                _write_cell(
                    root,
                    generator.cell_name(target, "bandpass", floor),
                    floor=floor,
                    direction="bandpass",
                    rungs=bandpass_rungs,
                )
    return root


def test_report_gives_the_floor_and_direction_the_cells_support(
    script, generator, tmp_path, capsys,
) -> None:
    root = _pilot(tmp_path / "pilot", generator)
    assert script.main([str(root)]) == 0
    report = json.loads((root / "pilot_report.json").read_text())
    assert report["decision"]["floor"] == {"drift": 0.3, "bandpass": 0.3}
    assert report["decision"]["direction"] == "bandpass"
    assert report["decision"]["targets_not_run"] == []
    by_name = {cell["name"]: cell for cell in report["cells"]}
    failing = by_name[generator.cell_name("mek1_fzc", "drift", 0.1)]
    assert failing["status"] == "evaluated"
    assert failing["passed"] is False and failing["failed"] == ["P1"]
    assert by_name[generator.cell_name("chignolin", "drift", 0.0)]["passed"] is True
    missing = by_name[generator.cell_name("chignolin", "bandpass", 0.0)]
    assert missing["status"] == "not run"
    printed = capsys.readouterr().out
    assert "floor 0.3" in printed and "bandpass" in printed


def test_report_keeps_the_drift_direction_when_bandpass_saves_too_little(
    script, generator, tmp_path,
) -> None:
    root = _pilot(tmp_path / "pilot", generator, bandpass_rungs=30)
    script.main([str(root)])
    report = json.loads((root / "pilot_report.json").read_text())
    assert report["decision"]["direction"] == "drift"
    assert report["decision"]["floor"]["drift"] == 0.3


def test_report_marks_cells_without_every_report_as_incomplete(
    script, generator, tmp_path,
) -> None:
    root = tmp_path / "pilot"
    name = generator.cell_name("chignolin", "drift", 0.3)
    _write_cell(root, name, floor=0.3, direction="drift", rungs=40)
    (root / name / "thermometry" / "structure.json").unlink()
    script.main([str(root)])
    report = json.loads((root / "pilot_report.json").read_text())
    cell = next(c for c in report["cells"] if c["name"] == name)
    assert cell["passed"] is False
    assert cell["incomplete"] == ["P2", "P4"]
    assert report["decision"]["direction"] is None


def test_report_holds_the_legacy_control_against_its_thermal_twin(
    script, generator, tmp_path, capsys,
) -> None:
    root = tmp_path / "pilot"
    twin = generator.cell_name("chignolin", "drift", 0.0)
    control = generator.control_name("chignolin")
    _write_cell(root, twin, floor=0.0, direction="drift", rungs=40)
    _write_cell(root, control, floor=0.0, direction="drift", rungs=40)
    script.main([str(root)])
    report = json.loads((root / "pilot_report.json").read_text())
    assert report["control"]["passed"] is True
    assert report["control"]["value"] == pytest.approx(0.0, abs=1e-12)
    # One target is not a decision: the floor has to hold on every target.
    assert report["decision"]["targets_not_run"] == ["mek1_fzc"]
    assert "provisional" in capsys.readouterr().out

    shell_path = root / control / "thermometry" / "shell.json"
    shell = json.loads(shell_path.read_text())
    _hot(shell)["virial_temperature"] *= 1.2
    shell_path.write_text(json.dumps(shell))
    script.main([str(root)])
    report = json.loads((root / "pilot_report.json").read_text())
    assert report["control"]["passed"] is False
    assert report["control"]["value"] == pytest.approx(0.2)


def test_an_empty_directory_is_reported_not_crashed_on(script, tmp_path, capsys) -> None:
    root = tmp_path / "pilot"
    root.mkdir()
    assert script.main([str(root)]) == 1
    assert "no pilot cell" in capsys.readouterr().err
