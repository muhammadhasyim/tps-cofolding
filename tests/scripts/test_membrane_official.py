"""Unit tests for the 15-protein membrane diversity submit path."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def targets():
    references = _REPO / "third_party" / "confornets" / "assets" / "membrane" / "references.csv"
    if not references.is_file():
        pytest.skip("confornets membrane assets not checked out")
    return _load(_REPO / "scripts" / "membrane_targets.py", "membrane_targets")


def test_fifteen_separate_targets(targets) -> None:
    cases = targets.membrane_test_cases(_REPO)
    assert len(cases) == 15
    assert "TM_0287v2" in cases
    assert "PF0708" in cases
    assert cases.count("TM_0287v2") == 1


def test_others_skip_running_tm0287v2(targets) -> None:
    others = targets.other_membrane_test_cases(_REPO)
    assert "TM_0287v2" not in others
    assert len(others) == 14
    assert others[0] == "PF0708"
    assert targets.state_refs("PF0708", _REPO) == ("6FHZ_A", "3VVS_A")


def test_official_query_has_sequence(targets) -> None:
    path = targets.official_query_json("PF0708", _REPO)
    if not path.is_file():
        pytest.skip("confornets membrane assets not checked out")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["chains"][0]["sequence"]


def test_prep_stages_all_without_deleting_existing_batch(tmp_path: Path, targets) -> None:
    prep = _load(
        _REPO / "scripts" / "prep_membrane_official_batches.py",
        "prep_membrane_official_batches",
    )
    src = _REPO / "third_party" / "confornets" / "assets" / "membrane" / "test_cases"
    if not (src / "PF0708").is_dir():
        pytest.skip("confornets membrane assets not checked out")
    dest = tmp_path / "assets"
    batch = dest / "membrane" / "batch"
    batch.mkdir(parents=True)
    keep = batch / "TM_0287v2.pt"
    keep.write_bytes(b"keep")
    dest_mem = prep.stage_all_membrane_assets(_REPO, dest)
    assert keep.is_file()
    assert keep.read_bytes() == b"keep"
    refs = (dest_mem / "references.csv").read_text(encoding="utf-8")
    assert "PF0708,6FHZ_A,3VVS_A" in refs
    assert "TM_0287v2,4Q4A_B,6QV1_B" in refs
    if (src / ".." / "transfer_ladder.csv").resolve().is_file() or (
        _REPO / "third_party" / "confornets" / "assets" / "membrane" / "transfer_ladder.csv"
    ).is_file():
        assert "OCC_13226,PF0708IF_A,PF0708OF_A" in refs
    assert (dest_mem / "test_cases" / "PF0708" / "query" / "PF0708.json").is_file()
    assert (dest / "config.yaml").is_file()


def test_submit_others_not_tm0287v2_array() -> None:
    text = (_REPO / "scripts" / "submit_membrane_official.sh").read_text(encoding="utf-8")
    assert "PF0708" in text or "other_membrane_test_cases" in text
    assert "--array=0-19" in text
    assert "NUM_RECYCLES:-0" in text
    assert "dist_cdf_mse" in text
    assert "run_membrane_diversity.slurm" in text
    assert "of3p python missing" in text
    runner = (_REPO / "scripts" / "run_membrane_official_diversity.sh").read_text(
        encoding="utf-8"
    )
    assert 'TEST_CASE="${TEST_CASE:?TEST_CASE is required}"' in runner
    assert "--confornet-path" not in runner
    assert "--k-confornets 2" in runner
    assert 'ROOT="$(cd "${_SCRIPT_DIR}/.." && pwd)"' in runner
    assert 'ROOT="${ROOT:-' not in runner
    assert 'CKPT="${ROOT}/.cache/openfold/of3-p2-155k.pt"' in runner
    assert 'if [[ "${MODE}" == "diversity" && ! -f "${CKPT}" ]]' in runner
    assert "--export=ALL" not in text
    assert "SKIP_MSA" in text
    assert "batches=local" in text
    assert "ROOT=%s" in text
    slurm_files = (
        "run_membrane_batches.slurm",
        "run_membrane_diversity.slurm",
        "run_membrane_eval.slurm",
    )
    for name in slurm_files:
        slurm = (_REPO / "scripts" / "slurm" / name).read_text(encoding="utf-8")
        assert "resolve_membrane_job_root.sh" in slurm
        assert 'ROOT="$(cd "${_SCRIPT_DIR}/../.." && pwd)"' not in slurm


def _source_job_root(env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    helper = _REPO / "scripts" / "slurm" / "lib" / "resolve_membrane_job_root.sh"
    return subprocess.run(
        [
            "bash",
            "-c",
            f'source "{helper}" && printf "%s" "$ROOT"',
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_job_root_uses_submit_dir_not_slurm_spool(tmp_path: Path) -> None:
    """Greene copies the #SBATCH file under /opt/slurm/data; ROOT must stay the checkout."""
    repo = tmp_path / "checkout"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts" / "run_membrane_official_diversity.sh").write_text(
        "#!/bin/bash\n", encoding="utf-8"
    )
    (repo / "scripts" / "membrane_targets.py").write_text("", encoding="utf-8")
    env = os.environ.copy()
    env["SLURM_SUBMIT_DIR"] = str(repo)
    env.pop("ROOT", None)
    env.pop("WT", None)
    proc = _source_job_root(env)
    assert proc.returncode == 0, proc.stderr
    assert Path(proc.stdout).resolve() == repo.resolve()


def test_job_root_uses_exported_root_when_submit_dir_is_spool(tmp_path: Path) -> None:
    repo = tmp_path / "checkout"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts" / "run_membrane_official_diversity.sh").write_text(
        "#!/bin/bash\n", encoding="utf-8"
    )
    (repo / "scripts" / "membrane_targets.py").write_text("", encoding="utf-8")
    env = os.environ.copy()
    env["SLURM_SUBMIT_DIR"] = "/opt/slurm/data"
    env["ROOT"] = str(repo)
    env.pop("WT", None)
    proc = _source_job_root(env)
    assert proc.returncode == 0, proc.stderr
    assert Path(proc.stdout).resolve() == repo.resolve()


def test_job_root_rejects_spool_without_checkout() -> None:
    env = os.environ.copy()
    env["SLURM_SUBMIT_DIR"] = "/opt/slurm/data"
    env["ROOT"] = "/opt/slurm/data"
    env["WT"] = "/opt/slurm/data"
    proc = _source_job_root(env)
    assert proc.returncode == 2
    assert "cannot find tps-cofolding checkout" in proc.stderr
    assert "spool" in proc.stderr


def test_runner_ignores_leaked_root_and_skips_ckpt_outside_diversity(
    tmp_path: Path,
) -> None:
    env = os.environ.copy()
    env["ROOT"] = str(tmp_path / "tps-cofolding-git-ops")
    env["WT"] = str(tmp_path / "tps-cofolding-git-ops")
    env["CKPT"] = str(tmp_path / "missing.pt")
    env["OF3P_PY"] = str(tmp_path / "missing-python")
    env["MODE"] = "not-a-mode"
    env["TEST_CASE"] = "PF0708"
    proc = subprocess.run(
        ["bash", str(_REPO / "scripts" / "run_membrane_official_diversity.sh")],
        cwd=_REPO,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "MODE must be batches|diversity|eval" in proc.stderr
    assert "checkpoint missing" not in proc.stderr
    assert "of3p python missing" not in proc.stderr


def test_fetch_keeps_shallow_slc39_when_not_strict() -> None:
    fetch = _load(
        _REPO / "scripts" / "fetch_membrane_colabfold_msa.py",
        "fetch_membrane_colabfold_msa",
    )
    msa = _REPO / "cache" / "of3p_msa" / "confornets" / "slc39" / "query_msa.json"
    if not msa.is_file():
        pytest.skip("slc39 ColabFold cache not present")
    result = fetch.fetch_one(
        _REPO,
        "slc39",
        min_rows=1024,
        force=False,
        skip_preflight=True,
        settings_yaml=None,
        write_query_only=False,
        strict_min_rows=False,
    )
    assert result["n_sequences"] < 1024
    assert result["shallow"] is True
    with pytest.raises(SystemExit):
        fetch.fetch_one(
            _REPO,
            "slc39",
            min_rows=1024,
            force=False,
            skip_preflight=True,
            settings_yaml=None,
            write_query_only=False,
            strict_min_rows=True,
        )


def test_submit_defaults_dist_and_test_cases_filter() -> None:
    text = (_REPO / "scripts" / "submit_membrane_official.sh").read_text(encoding="utf-8")
    assert 'OBJECTIVE="${OBJECTIVE:-dist_cdf_mse}"' in text
    assert "membrane_paper_colabfold_dist" in text
    assert "TEST_CASES" in text
    assert "coord_mse" not in text or 'OBJECTIVE="${OBJECTIVE:-coord_mse}"' not in text


def test_one_seed_requires_test_case() -> None:
    text = (_REPO / "scripts" / "run_membrane_diversity_one_seed.py").read_text(
        encoding="utf-8"
    )
    assert "--test-case" in text
    assert "run_diversity_seed" in text


def _one_seed_args(*extra: str):
    mod = _load(
        _REPO / "scripts" / "run_membrane_diversity_one_seed.py",
        "run_membrane_diversity_one_seed",
    )
    return mod.parse_args(
        [
            "--checkpoint",
            "ckpt.pt",
            "--assets-dir",
            "/tmp/assets",
            "--output-dir",
            "/tmp/out",
            "--test-case",
            "PF0708",
            "--seed",
            "0",
            *extra,
        ]
    )


def test_one_seed_parse_args_has_confidence_flags_default_off() -> None:
    args = _one_seed_args()
    assert hasattr(args, "compute_confidence")
    assert hasattr(args, "save_full_confidence")
    assert args.compute_confidence is False
    assert args.save_full_confidence is False


def test_one_seed_save_full_confidence_implies_compute() -> None:
    args = _one_seed_args("--save-full-confidence")
    assert args.save_full_confidence is True
    assert args.compute_confidence is True
