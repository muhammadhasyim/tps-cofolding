"""Decode table and resume-flag construction for the 5x11 ablation launcher."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO / "scripts" / "ablation_matrix.py"
_SLURM = _REPO / "scripts" / "slurm" / "run_oneopes_ablation_array.slurm"
_SUBMIT = _REPO / "scripts" / "slurm" / "submit_ablation_matrix.sh"

METHODS = (
    "iid",
    "opes_metad",
    "opes_explore",
    "composite_metad",
    "composite_explore",
)
BOLTZ_TARGETS = ("chignolin", "mek1", "1a9u", "kinase", "cryptic")
OF3P_TARGETS = ("PF0708", "OCC_13226", "TSIB_1728", "TM_1701", "mdfA", "ptsG")
TARGETS = BOLTZ_TARGETS + OF3P_TARGETS

TARGET_SLUGS = {
    "chignolin": "chignolin",
    "mek1": "mek1_fzc",
    "1a9u": "mdd_1a9u",
    "kinase": "kinase_dfg",
    "cryptic": "cryptic",
    "PF0708": "confornets_PF0708",
    "OCC_13226": "confornets_OCC_13226",
    "TSIB_1728": "confornets_TSIB_1728",
    "TM_1701": "confornets_TM_1701",
    "mdfA": "confornets_mdfA",
    "ptsG": "confornets_ptsG",
}
METHOD_YAML_SUFFIX = {
    "iid": "iid",
    "opes_metad": "opes_metad",
    "opes_explore": "opes_explore",
    "composite_metad": "opes_composite_pt_metad",
    "composite_explore": "opes_composite_pt_explore",
}


def _load():
    spec = importlib.util.spec_from_file_location("ablation_matrix", _SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def matrix():
    return _load()


def test_matrix_is_exact_5x11_product(matrix) -> None:
    cells = matrix.all_cells()
    assert len(cells) == 55
    assert [c.index for c in cells] == list(range(55))
    pairs = [(c.target, c.method) for c in cells]
    assert pairs == [(t, m) for t in TARGETS for m in METHODS]
    assert len(set(pairs)) == 55
    assert cells[0].target == "chignolin" and cells[0].method == "iid"
    assert cells[54].target == "ptsG" and cells[54].method == "composite_explore"


def test_decode_index_matches_product_order(matrix) -> None:
    assert matrix.decode_cell(0).label == "chignolin:iid"
    assert matrix.decode_cell(4).label == "chignolin:composite_explore"
    assert matrix.decode_cell(5).label == "mek1:iid"
    assert matrix.decode_cell(25).label == "PF0708:iid"
    assert matrix.decode_cell(54).label == "ptsG:composite_explore"
    with pytest.raises(IndexError):
        matrix.decode_cell(55)
    with pytest.raises(IndexError):
        matrix.decode_cell(-1)


def test_yaml_pixi_output_mapping(matrix) -> None:
    for cell in matrix.all_cells():
        slug = TARGET_SLUGS[cell.target]
        suffix = METHOD_YAML_SUFFIX[cell.method]
        assert cell.yaml_path == Path(
            f"data/campaigns/studies/ablation_5x11/oneopes_{slug}_{suffix}.yaml"
        )
        assert cell.output_dir == Path(f"outputs/ablation_5x11/{cell.target}/{cell.method}")
        if cell.target in BOLTZ_TARGETS:
            assert cell.pixi_env == "default"
            assert cell.model_id == "boltz2"
            assert cell.query_json is None
            assert cell.family == "boltz"
        else:
            assert cell.pixi_env == "of3p"
            assert cell.model_id == "of3p_confornet_pf0708"
            assert cell.query_json == Path(
                f"data/of3p_queries/confornets/{cell.target}.json"
            )
            assert cell.family == "of3p"


def test_resume_auto_cli_continues_from_latest_without_resume_from(matrix) -> None:
    cell = matrix.decode_cell(0)
    argv = matrix.oneopes_cli_args(cell, resume="auto", n_rounds=10_000)
    assert argv.count("--resume") == 1
    assert argv[argv.index("--resume") + 1] == "auto"
    assert "--resume-from" not in argv
    assert argv[argv.index("--yaml") + 1] == str(cell.yaml_path)
    assert argv[argv.index("--output") + 1] == str(cell.output_dir)
    assert argv[argv.index("--n-rounds") + 1] == "10000"
    assert argv[argv.index("--device") + 1] == "cuda:0"
    assert argv[argv.index("--seed") + 1] == "20260724"
    assert argv[argv.index("--model-id") + 1] == "boltz2"
    of3p = matrix.decode_cell(25)
    of3p_argv = matrix.oneopes_cli_args(of3p, resume="auto", n_rounds=10_000)
    assert of3p_argv[of3p_argv.index("--resume") + 1] == "auto"
    assert "--resume-from" not in of3p_argv
    assert of3p_argv[of3p_argv.index("--query-json") + 1] == str(of3p.query_json)
    assert of3p_argv[of3p_argv.index("--model-id") + 1] == "of3p_confornet_pf0708"


def test_parse_squeue_array_task_ids(matrix) -> None:
    ids = matrix.parse_squeue_array_task_ids(
        [
            "12345_3",
            "12345_[0-2]",
            "999_[10,12-14]",
        ]
    )
    assert ids == {0, 1, 2, 3, 10, 12, 13, 14}
    assert matrix.parse_squeue_array_task_ids([]) == set()


def test_slurm_array_spec_omits_percent_when_unlimited(matrix) -> None:
    assert matrix.slurm_array_spec(range(55), throttle=0) == "0-54"
    assert matrix.slurm_array_spec([0, 2, 5], throttle=0) == "0,2,5"
    assert matrix.slurm_array_spec(range(55), throttle=8) == "0-54%8"
    # Full matrix. Cluster QOS still limits how many GPUs actually start.
    assert matrix.slurm_array_spec(range(55)) == "0-54%55"
    assert matrix.DEFAULT_ARRAY_THROTTLE == 55


def test_slurm_array_header_and_resume_wiring() -> None:
    text = _SLURM.read_text(encoding="utf-8")
    assert "#SBATCH --array=0-54%55\n" in text
    assert "#SBATCH --requeue\n" in text
    assert "l40s_public" in text and "h200_public" in text and "#SBATCH --partition=" in text
    assert "#SBATCH --open-mode=append" in text
    assert "#SBATCH --gres=gpu:1" in text
    assert not any(
        line.startswith("#SBATCH") and "gpu:l40s" in line
        for line in text.splitlines()
    )
    assert "QOSMaxGRESPerUser" in text
    assert "JobArrayTaskLimit" in text
    assert "QOSGrpGRES" in text
    assert "#SBATCH --qos=gpu48" in text
    assert "#SBATCH --time=47:00:00" in text
    assert 'RESUME="${RESUME:-auto}"' in text
    assert '--resume "${RESUME}"' in text
    assert "--resume-from" not in text
    assert "scripts/ablation_matrix.py" in text
    assert "missing campaign YAML" in text
    assert "set -euo pipefail" in text
    assert 'TPS_CROSS_REPLICA_SHOOT_BATCH="${SHOOT_BATCH}"' in text
    assert "TPS_COMPILE_BATCH_PAD" in text
    assert "N_WALKERS" in text
    assert "SHOOT_BATCH" in text


def test_recommended_shoot_batch_is_one_call_per_of3p_cell(matrix) -> None:
    """OF3p shoots a cell's walkers in one call, up to the family ceiling."""
    from ablation_5x11_campaigns import ABLATION_VRAM_MAX_WALKERS, ablation_slot_count

    ceiling = ABLATION_VRAM_MAX_WALKERS["of3p"]
    assert matrix.recommended_shoot_batch("mek1") == matrix.DEFAULT_BOLTZ_SHOOT_BATCH
    # Without a walker count it sizes to the target's single-rung cell.
    assert matrix.recommended_shoot_batch("PF0708") == ablation_slot_count("PF0708")
    assert matrix.recommended_shoot_batch("PF0708", 148) == 148
    assert matrix.recommended_shoot_batch("OCC_13226", 7) == min(7, ceiling)
    assert matrix.recommended_shoot_batch("mdfA", 10_000) == ceiling


def test_shoot_batch_from_summary_csv(matrix, tmp_path: Path) -> None:
    root = tmp_path / "profile"
    root.mkdir()
    (root / "summary.csv").write_text(
        "target,method,shoot_batch,peak_alloc_gib,gpu_busy_fraction,wall_ms_per_round,util_gate_pass,notes\n"
        "TM_1701,composite_metad,32,,,,true,ok\n"
        "TM_1701,iid,16,,,,true,ok\n"
        "mdfA,iid,,,,,false,fail\n",
        encoding="utf-8",
    )
    assert matrix._shoot_batch_from_summary_csv("TM_1701", profile_root=root) == 32
    assert matrix._shoot_batch_from_summary_csv("mdfA", profile_root=root) is None


def test_export_shell_includes_shoot_batch(matrix) -> None:
    boltz = matrix.decode_cell(0)
    of3p = matrix.decode_cell(25)
    boltz_env = matrix.export_shell(boltz)
    of3p_env = matrix.export_shell(of3p)
    assert f"SHOOT_BATCH={matrix.DEFAULT_BOLTZ_SHOOT_BATCH}\n" in boltz_env
    assert "SHOOT_BATCH=119\n" in of3p_env
    # Chignolin is capped at ABLATION_MAX_WALKERS (inverse-atom count 4292).
    assert "N_WALKERS=148\n" in boltz_env
    assert "N_WALKERS=119\n" in of3p_env


def test_export_shell_emits_inverse_atom_walkers_and_vram_shoot_batch(matrix) -> None:
    chig = matrix.decode_pair("chignolin", "iid")
    env = dict(
        line.split("=", 1)
        for line in matrix.export_shell(chig).splitlines()
        if "=" in line
    )
    assert env["N_WALKERS"] == "148"
    assert env["SHOOT_BATCH"] == str(matrix.recommended_shoot_batch("chignolin"))
    pf = matrix.decode_pair("PF0708", "iid")
    pf_env = dict(
        line.split("=", 1)
        for line in matrix.export_shell(pf).splitlines()
        if "=" in line
    )
    assert pf_env["N_WALKERS"] == "119"
    assert pf_env["SHOOT_BATCH"] == "119"
    pf_comp = matrix.decode_pair("PF0708", "composite_metad")
    pf_comp_env = dict(
        line.split("=", 1)
        for line in matrix.export_shell(pf_comp).splitlines()
        if "=" in line
    )
    assert pf_comp_env["N_WALKERS"] == "148"
    assert pf_comp_env["SHOOT_BATCH"] == "148"


def test_ablation_jobs_keep_one_checkpoint() -> None:
    slurm = _SLURM.read_text(encoding="utf-8")
    submit = _SUBMIT.read_text(encoding="utf-8")
    assert 'CHECKPOINT_KEEP_LAST="${CHECKPOINT_KEEP_LAST:-1}"' in slurm
    assert '--checkpoint-keep-last "${CHECKPOINT_KEEP_LAST}"' in slurm
    assert 'CHECKPOINT_KEEP_LAST="${CHECKPOINT_KEEP_LAST:-1}"' in submit
    assert 'CHECKPOINT_KEEP_LAST="${CHECKPOINT_KEEP_LAST}"' in submit


def test_submitter_guards_and_dry_run() -> None:
    text = _SUBMIT.read_text(encoding="utf-8")
    assert "_cell_done" in text
    assert "_cell_queued" in text
    assert 'DRY_RUN="${DRY_RUN:-0}"' in text
    assert "scripts/ablation_matrix.py" in text
    assert "run_oneopes_ablation_array.slurm" in text
    assert 'ARRAY_THROTTLE="${ARRAY_THROTTLE:-55}"' in text
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        assert not stripped.startswith("scancel")
        assert "sbatch" not in stripped or "DRY_RUN" in text


def test_active_run_root_and_submitter_default_are_the_af3_run_set(matrix) -> None:
    """Run set 3 (AF3 Algorithm 18 on every arm) writes to its own root."""
    assert Path("outputs/ablation_5x11_af3") == matrix.ACTIVE_ABLATION_RUN_ROOT
    text = _SUBMIT.read_text(encoding="utf-8")
    assert 'OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/ablation_5x11_af3}"' in text
    assert "outputs/ablation_5x11}" not in text


def test_cell_meta_records_the_campaign_integrator() -> None:
    text = _SLURM.read_text(encoding="utf-8")
    assert '"integrator": "${INTEGRATOR}"' in text


def test_submitter_dry_run_reports_the_af3_out_root(tmp_path: Path) -> None:
    """DRY_RUN=1 prints the run set 3 root and never calls sbatch."""
    shim_dir = tmp_path / "bin"
    shim_dir.mkdir()
    pixi = shim_dir / "pixi"
    # ``pixi run --frozen -e default python ARGS...`` -> the test interpreter.
    pixi.write_text(f'#!/usr/bin/env bash\nshift 5\nexec "{sys.executable}" "$@"\n')
    pixi.chmod(0o755)
    for name in ("sbatch", "squeue"):
        stub = shim_dir / name
        stub.write_text("#!/usr/bin/env bash\nexit 99\n")
        stub.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k not in {"OUT_ROOT", "MODE"}}
    env["PATH"] = f"{shim_dir}{os.pathsep}{env.get('PATH', '')}"
    env["DRY_RUN"] = "1"
    src = str(_REPO / "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        ["bash", str(_SUBMIT)],
        cwd=_REPO,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert f"out_root={_REPO}/outputs/ablation_5x11_af3\n" in proc.stdout
    # The stub sbatch exits 99; a dry run must never reach it.
    assert "Submitted DRY_RUN_JOBID" in proc.stdout
