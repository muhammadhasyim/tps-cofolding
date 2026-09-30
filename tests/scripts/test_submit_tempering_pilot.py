"""``scripts/slurm/submit_tempering_pilot.sh`` in dry-run mode.

A dry run prints the ``sbatch`` line of every cell it would submit and calls
neither ``sbatch`` nor ``squeue``, so the launcher is tested without Slurm.
"""

from __future__ import annotations

import json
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


def _names(calls: list[list[str]]) -> list[str]:
    return [Path(_exports(call)["YAML"]).stem for call in _cells(calls)]


def _manifest_names(slug: str) -> list[str]:
    rows = json.loads((PILOT / "pilot_manifest.json").read_text())["cells"]
    return [row["name"] for row in rows if row["slug"] == slug]


def test_stage_one_is_the_six_chignolin_cells_of_the_af3_pilot(tmp_path) -> None:
    calls = _dry_run(tmp_path)
    cells = _cells(calls)
    names = _names(calls)
    assert names == [
        "oneopes_chignolin_pilot_af3_noise_nodir_g0_all",
        "oneopes_chignolin_pilot_af3_noise_nodir_g3_all",
        "oneopes_chignolin_pilot_af3_tilt_pv_g0_all",
        "oneopes_chignolin_pilot_af3_tilt_pv_g3_all",
        "oneopes_chignolin_pilot_af3_tilt_pns_g0_all",
        "oneopes_chignolin_pilot_af3_tilt_pns_g3_all",
    ]
    assert sorted(names) == sorted(_manifest_names("chignolin"))
    for call, name in zip(cells, names, strict=True):
        exports = _exports(call)
        assert Path(exports["YAML"]) == PILOT / f"{name}.yaml"
        assert Path(exports["YAML"]).is_file()
        assert exports["OUTPUT"] == str(tmp_path / "run_root" / "outputs" / "tempering_pilot_af3" / name)
        assert exports["CODE_ROOT"] == str(REPO)
        assert exports["RUN_ROOT"] == str(tmp_path / "run_root")
        assert exports["N_ROUNDS"] == exports["CHECKPOINT_INTERVAL"] == "8"
        assert exports["STRUCTURE_DUMP_INTERVAL"] == "1"
        # A cell with no checkpoint starts afresh under auto, killed or new.
        assert exports["RESUME"] == "auto"
        # One batch holds every walker of the cell, 148 for both targets.
        assert exports["SHOOT_BATCH"] == "148"
        assert f"--job-name=tp_{name.removeprefix('oneopes_')}" in call
        assert any(arg.startswith("--output=" + str(tmp_path / "run_root" / "logs")) for arg in call)


def test_stage_two_is_the_six_mek1_cells_at_the_same_budget(tmp_path) -> None:
    calls = _dry_run(tmp_path, STAGE="2")
    names = _names(calls)
    assert sorted(names) == sorted(_manifest_names("mek1_fzc"))
    assert len(names) == 6 and all("_mek1_fzc_pilot_af3_" in name for name in names)
    assert {_exports(call)["SHOOT_BATCH"] for call in _cells(calls)} == {"148"}


def test_knobs_and_gates_filter_the_cells(tmp_path) -> None:
    assert _names(_dry_run(tmp_path, KNOBS="noise")) == [
        "oneopes_chignolin_pilot_af3_noise_nodir_g0_all",
        "oneopes_chignolin_pilot_af3_noise_nodir_g3_all",
    ]
    assert _names(_dry_run(tmp_path, STAGE="2", KNOBS="tilt", GATES="g3")) == [
        "oneopes_mek1_fzc_pilot_af3_tilt_pv_g3_all",
        "oneopes_mek1_fzc_pilot_af3_tilt_pns_g3_all",
    ]
    assert _names(_dry_run(tmp_path, KNOBS="noise tilt", GATES="g0", DIRS="pns")) == [
        "oneopes_chignolin_pilot_af3_noise_nodir_g0_all",
        "oneopes_chignolin_pilot_af3_tilt_pns_g0_all",
    ]


def test_the_analysis_job_waits_for_the_cells_it_reads(tmp_path) -> None:
    calls = _dry_run(tmp_path, STAGE="2", KNOBS="tilt", GATES="g3", DIRS="pv")
    (analysis,) = [call for call in calls if call[-1] == str(ANALYSIS)]
    assert "--dependency=afterany:DRY_RUN_JOBID" in analysis
    exports = _exports(analysis)
    out_root = tmp_path / "run_root" / "outputs" / "tempering_pilot_af3"
    assert exports["OUT_ROOT"] == str(out_root)
    assert exports["CELLS"] == "oneopes_mek1_fzc_pilot_af3_tilt_pv_g3_all"
    assert exports["CODE_ROOT"] == str(REPO)
    assert Path(exports["MANIFEST"]) == PILOT / "pilot_manifest.json"


def test_out_root_can_be_moved(tmp_path) -> None:
    calls = _dry_run(tmp_path, OUT_ROOT=str(tmp_path / "elsewhere"), KNOBS="noise", GATES="g0")
    (call,) = _cells(calls)
    assert _exports(call)["OUTPUT"] == str(
        tmp_path / "elsewhere" / "oneopes_chignolin_pilot_af3_noise_nodir_g0_all",
    )


def test_no_analysis_job_when_it_is_switched_off(tmp_path) -> None:
    calls = _dry_run(tmp_path, ANALYSIS="0")
    assert not [call for call in calls if call[-1] == str(ANALYSIS)]


def test_a_cell_that_finished_is_not_run_again(tmp_path) -> None:
    done = tmp_path / "run_root" / "outputs" / "tempering_pilot_af3"
    generation = (
        done / "oneopes_chignolin_pilot_af3_tilt_pv_g0_all" / "checkpoints"
        / "step_000000000008-0123456789ab" / "rank_000"
    )
    generation.mkdir(parents=True)
    (generation / "state.pt").write_bytes(b"")
    calls = _dry_run(tmp_path)
    names = _names(calls)
    assert "oneopes_chignolin_pilot_af3_tilt_pv_g0_all" not in names
    assert len(names) == 5
    # It is still read by the analysis job.
    (analysis,) = [call for call in calls if call[-1] == str(ANALYSIS)]
    assert "oneopes_chignolin_pilot_af3_tilt_pv_g0_all" in _exports(analysis)["CELLS"].split()


def test_a_cell_whose_job_was_killed_is_run_again(tmp_path) -> None:
    """Structures are dumped every round under checkpoints/, the checkpoint
    itself only after the last one. A killed job leaves the first without the
    second."""
    killed = tmp_path / "run_root" / "outputs" / "tempering_pilot_af3"
    dumps = (
        killed / "oneopes_chignolin_pilot_af3_tilt_pv_g0_all" / "checkpoints"
        / "step_000000000003" / "structures"
    )
    dumps.mkdir(parents=True)
    (dumps / "all_walkers.npz").write_bytes(b"")
    names = _names(_dry_run(tmp_path))
    assert "oneopes_chignolin_pilot_af3_tilt_pv_g0_all" in names
    assert len(names) == 6


@pytest.mark.parametrize(
    "env",
    [{"GATES": "g7"}, {"KNOBS": "floor"}, {"DIRS": "drift"}, {"STAGE": "3"}],
)
def test_an_unknown_cell_is_refused(tmp_path, env) -> None:
    with pytest.raises(subprocess.CalledProcessError) as raised:
        _dry_run(tmp_path, **env)
    assert raised.value.returncode == 2


def test_the_analysis_job_reads_the_manifest_and_keeps_the_report_cli() -> None:
    text = ANALYSIS.read_text()
    assert "pilot_manifest.json" in text
    assert 'tempering_pilot_report.py" "${OUT_ROOT}"' in text


def test_the_job_script_takes_its_environment_and_its_code_from_two_checkouts() -> None:
    text = RUN.read_text()
    assert 'ROOT="${RUN_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"' in text
    assert 'PYTHONPATH="${CODE_ROOT}/src' in text
