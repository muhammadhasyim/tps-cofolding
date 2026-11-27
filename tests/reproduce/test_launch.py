"""The launch files: every cell renders a run command with the settings of its cell list and the index, the
one-GPU command checks three campaigns with ``tps-cofolding run --dry-run``, and the Slurm template takes its site
settings from a site file. CPU only; no scheduler is needed."""
from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
LAUNCH = ROOT / "reproduce" / "launch"
sys.path.insert(0, str(LAUNCH))
import cell as C  # noqa: E402

CELLS = yaml.safe_load((ROOT / "reproduce" / "index.yaml").read_text())["cells"]


def _env(**extra) -> dict:
    env = dict(os.environ, PYTHON=sys.executable, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), env.get("PYTHONPATH", "")])
    env.update(extra)
    return env


@pytest.mark.parametrize("c", CELLS, ids=[f"{c['case']}/{c['target']}/{c['method']}" for c in CELLS])
def test_every_cell_renders_its_command(c):
    s = C.settings(c["case"], c["target"], c["method"])
    with (LAUNCH / "cells" / f"{c['case']}.tsv").open() as fh:
        [row] = [r for r in csv.DictReader(fh, delimiter="\t") if (r["target"], r["method"]) == (c["target"], c["method"])]
    cmd = C.command(s)
    assert cmd[:3] == ["tps-cofolding", "run", c["campaign"]]
    assert (ROOT / c["campaign"]).is_file()
    assert cmd[cmd.index("--seed") + 1] == str(c["seed"])
    assert cmd[cmd.index("--walkers-per-call") + 1] == row["shoot_batch"]
    assert cmd[cmd.index("--rounds") + 1] == (row["n_rounds_target"] if row["n_rounds_target"] != "null" else "5000")
    assert cmd[cmd.index("--output") + 1] == f"runs/{c['case']}/{c['target']}/{c['method']}"
    if c["analysed_round"] is not None:
        assert c["analysed_round"] <= int(cmd[cmd.index("--rounds") + 1])


@pytest.mark.parametrize("cell", [("matrix", "chignolin", "composite_metad"), ("eftu_inputs", "eftu_ternary", "opes_metad"),
                                  ("runs_n_poses", "rnp_8cjg", "composite_metad")])
def test_run_cell_dry_run(cell, tmp_path):
    out = subprocess.run([str(LAUNCH / "run_cell.sh"), *cell], cwd=ROOT, env=_env(DRY_RUN="1", OUTPUT_ROOT=str(tmp_path)),
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    assert "mw layout" in out.stdout
    assert f"--output {tmp_path}/{'/'.join(cell)}" in out.stdout


def test_submit_renders_sbatch_with_the_site_settings(tmp_path):
    site = tmp_path / "site.env"
    site.write_text('SBATCH_ARGS="--account=acct0 --partition=part0"\nTIME=1-00:00:00\nSETUP="true"\n')
    out = subprocess.run([str(LAUNCH / "submit.sh"), "--case", "activation"], cwd=ROOT,
                         env=_env(DRY_RUN="1", SITE_ENV=str(site), LOG_DIR=str(tmp_path / "logs")),
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    lines = [line for line in out.stdout.splitlines() if line.startswith("sbatch")]
    assert len(lines) == 2
    for line in lines:
        assert "--account=acct0 --partition=part0" in line and "--time 1-00:00:00" in line
        assert "TPS_CELL_JOB=1" in line and line.rstrip().endswith("opes_metad")
    text = (LAUNCH / "submit.sh").read_text()
    assert "--partition=" not in "\n".join(l for l in text.splitlines() if l.startswith("#SBATCH"))
