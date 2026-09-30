"""``scripts/slurm/submit_tempering_pilot.sh`` in dry-run mode.

A dry run prints the ``sbatch`` line of every cell it would submit and calls
neither ``sbatch`` nor ``squeue``, so the launcher is tested without Slurm.
"""

from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SUBMIT = REPO / "scripts" / "slurm" / "submit_tempering_pilot.sh"
RUN = REPO / "scripts" / "slurm" / "run_oneopes_campaign.slurm"
ANALYSIS = REPO / "scripts" / "slurm" / "run_tempering_pilot_analysis.slurm"
PILOT = REPO / "data" / "campaigns" / "studies" / "tempering_pilot"


def _dry_run(tmp_path: Path, **env: str) -> list[list[str]]:
    """Argument lists of the ``sbatch`` calls a dry run announces."""
    run_root = tmp_path / "run_root"
    run_root.mkdir(exist_ok=True)
    full_env = {
        **os.environ,
        "DRY_RUN": "1",
        "RUN_ROOT": str(run_root),
        **env,
    }
    done = subprocess.run(
        ["bash", str(SUBMIT)],
        env=full_env,
        capture_output=True,
        text=True,
        check=True,
        cwd=tmp_path,
    )
    return [
        shlex.split(line.removeprefix("DRY_RUN: sbatch "))
        for line in done.stderr.splitlines()
        if line.startswith("DRY_RUN: sbatch ")
    ]


def _exports(call: list[str]) -> dict[str, str]:
    (export,) = [arg for arg in call if arg.startswith("--export=")]
    pairs = export.removeprefix("--export=").split(",")
    assert pairs[0] == "ALL"
    return dict(pair.split("=", 1) for pair in pairs[1:])


def _cells(calls: list[list[str]]) -> list[list[str]]:
    return [call for call in calls if call[-1] == str(RUN)]


def test_stage_one_is_every_chignolin_drift_floor_and_the_control(tmp_path) -> None:
    calls = _dry_run(tmp_path)
    cells = _cells(calls)
    names = [Path(_exports(call)["YAML"]).stem for call in cells]
    assert names == [
        "oneopes_chignolin_pilot_drift_floor0",
        "oneopes_chignolin_pilot_drift_floor0p1",
        "oneopes_chignolin_pilot_drift_floor0p3",
        "oneopes_chignolin_pilot_drift_floor1",
        "oneopes_chignolin_pilot_legacy_control",
    ]
    for call, name in zip(cells, names, strict=True):
        exports = _exports(call)
        assert Path(exports["YAML"]) == PILOT / f"{name}.yaml"
        assert Path(exports["YAML"]).is_file()
        assert exports["OUTPUT"] == str(tmp_path / "run_root" / "outputs" / "tempering_pilot" / name)
        assert exports["CODE_ROOT"] == str(REPO)
        assert exports["RUN_ROOT"] == str(tmp_path / "run_root")
        assert exports["N_ROUNDS"] == exports["CHECKPOINT_INTERVAL"] == "8"
        assert exports["STRUCTURE_DUMP_INTERVAL"] == "1"
        # A cell with no checkpoint starts afresh under auto, killed or new.
        assert exports["RESUME"] == "auto"
        # One batch holds every walker of the cell, the chignolin budget.
        assert exports["SHOOT_BATCH"] == "4292"
        assert f"--job-name=tp_{name.removeprefix('oneopes_')}" in call
        assert any(arg.startswith("--output=" + str(tmp_path / "run_root" / "logs")) for arg in call)


def test_stage_two_is_mek1_with_the_floors_and_directions_asked_for(tmp_path) -> None:
    calls = _dry_run(tmp_path, STAGE="2", DIRECTIONS="drift bandpass", FLOORS="0 0p3")
    cells = _cells(calls)
    names = [Path(_exports(call)["YAML"]).stem for call in cells]
    assert names == [
        "oneopes_mek1_fzc_pilot_drift_floor0",
        "oneopes_mek1_fzc_pilot_drift_floor0p3",
        "oneopes_mek1_fzc_pilot_bandpass_floor0",
        "oneopes_mek1_fzc_pilot_bandpass_floor0p3",
    ]
    assert {_exports(call)["SHOOT_BATCH"] for call in cells} == {"148"}


def test_the_analysis_job_waits_for_the_cells_it_reads(tmp_path) -> None:
    calls = _dry_run(tmp_path, STAGE="2", FLOORS="0p3")
    (analysis,) = [call for call in calls if call[-1] == str(ANALYSIS)]
    assert "--dependency=afterany:DRY_RUN_JOBID" in analysis
    exports = _exports(analysis)
    out_root = tmp_path / "run_root" / "outputs" / "tempering_pilot"
    assert exports["OUT_ROOT"] == str(out_root)
    assert exports["CELLS"] == "oneopes_mek1_fzc_pilot_drift_floor0p3"
    assert exports["CODE_ROOT"] == str(REPO)


def test_no_analysis_job_when_it_is_switched_off(tmp_path) -> None:
    calls = _dry_run(tmp_path, ANALYSIS="0")
    assert not [call for call in calls if call[-1] == str(ANALYSIS)]


def test_a_cell_that_finished_is_not_run_again(tmp_path) -> None:
    done = tmp_path / "run_root" / "outputs" / "tempering_pilot"
    generation = (
        done / "oneopes_chignolin_pilot_drift_floor0p1" / "checkpoints"
        / "step_000000000008-0123456789ab" / "rank_000"
    )
    generation.mkdir(parents=True)
    (generation / "state.pt").write_bytes(b"")
    names = [Path(_exports(call)["YAML"]).stem for call in _cells(_dry_run(tmp_path))]
    assert "oneopes_chignolin_pilot_drift_floor0p1" not in names
    assert len(names) == 4


def test_a_cell_whose_job_was_killed_is_run_again(tmp_path) -> None:
    """Structures are dumped every round under checkpoints/, the checkpoint
    itself only after the last one. A killed job leaves the first without the
    second."""
    killed = tmp_path / "run_root" / "outputs" / "tempering_pilot"
    dumps = (
        killed / "oneopes_chignolin_pilot_drift_floor0p1" / "checkpoints"
        / "step_000000000003" / "structures"
    )
    dumps.mkdir(parents=True)
    (dumps / "all_walkers.npz").write_bytes(b"")
    names = [Path(_exports(call)["YAML"]).stem for call in _cells(_dry_run(tmp_path))]
    assert "oneopes_chignolin_pilot_drift_floor0p1" in names
    assert len(names) == 5


def test_an_unknown_cell_is_refused(tmp_path) -> None:
    with pytest.raises(subprocess.CalledProcessError) as raised:
        _dry_run(tmp_path, FLOORS="0p7")
    assert "no campaign" in raised.value.stderr


def test_the_job_script_takes_its_environment_and_its_code_from_two_checkouts() -> None:
    text = RUN.read_text()
    assert 'ROOT="${RUN_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"' in text
    assert 'PYTHONPATH="${CODE_ROOT}/src' in text
