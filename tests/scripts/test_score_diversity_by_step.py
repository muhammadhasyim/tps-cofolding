"""Tests for per-step / per-ConforNet diversity scoring."""

from __future__ import annotations

import importlib.util
import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO / "scripts" / "score_diversity_by_step.py"
_COORD_PKL = _REPO / "outputs" / "tm0287v2_paper_colabfold" / "eval" / "diversity.pkl"


def _load():
    spec = importlib.util.spec_from_file_location("score_diversity_by_step", _SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _synthetic_results() -> SimpleNamespace:
    samples = [
        SimpleNamespace(step=5, confornet_idx=0),
        SimpleNamespace(step=5, confornet_idx=0),
        SimpleNamespace(step=5, confornet_idx=1),
        SimpleNamespace(step=10, confornet_idx=1),
    ]
    rmsd = np.array(
        [
            [1.5, 5.0],
            [1.8, 4.5],
            [4.0, 1.9],
            [6.0, 3.0],
        ],
        dtype=np.float64,
    )
    tc = SimpleNamespace(
        references=["4Q4A_B", "6QV1_B"],
        samples=samples,
        rmsd=rmsd,
    )
    return SimpleNamespace(test_cases={"TM_0287v2": tc})


def test_score_eval_results_splits_step_and_confornet() -> None:
    score = _load()
    summary = score.score_eval_results(_synthetic_results(), tau=2.0)
    assert summary["test_case"] == "TM_0287v2"
    assert summary["n"] == 4
    assert summary["tau_a"] == 2.0
    assert summary["references"] == ["4Q4A_B", "6QV1_B"]
    pooled = summary["pooled"]
    assert pooled["n"] == 4
    assert pooled["min_rmsd"] == pytest.approx([1.5, 1.9])
    assert pooled["frac_le_tau"] == pytest.approx([0.5, 0.25])
    bins = {(row["step"], row["confornet_idx"]): row for row in summary["by_step"]}
    assert bins[(5, 0)]["n"] == 2
    assert bins[(5, 0)]["frac_le_tau"] == pytest.approx([1.0, 0.0])
    assert bins[(5, 1)]["frac_le_tau"] == pytest.approx([0.0, 1.0])
    assert bins[(10, 1)]["min_rmsd"] == pytest.approx([6.0, 3.0])


def test_write_summary_json(tmp_path: Path) -> None:
    score = _load()
    out = tmp_path / "by_step.json"
    summary = score.score_eval_results(_synthetic_results(), tau=2.0)
    score.write_summary_json(summary, out)
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["n"] == 4
    assert loaded["pooled"]["n"] == 4


def test_cli_writes_json_from_pickle(tmp_path: Path) -> None:
    score = _load()
    pkl = tmp_path / "diversity.pkl"
    with pkl.open("wb") as fh:
        pickle.dump(_synthetic_results(), fh)
    out = tmp_path / "by_step.json"
    rc = score.main(["--eval-pkl", str(pkl), "--output", str(out)])
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["test_case"] == "TM_0287v2"
    assert payload["n"] == 4


@pytest.mark.skipif(not _COORD_PKL.is_file(), reason="TM_0287v2 diversity.pkl missing")
def test_scores_tm0287v2_coord_pickle() -> None:
    score = _load()
    summary = score.score_eval_pickle(_COORD_PKL, tau=2.0)
    assert summary["n"] == 800
    assert summary["references"][1] == "6QV1_B"
    assert summary["pooled"]["frac_le_tau"][1] == pytest.approx(0.0)
    keys = {(row["step"], row["confornet_idx"]) for row in summary["by_step"]}
    assert (5, 0) in keys
    assert (20, 1) in keys


def test_eval_runner_calls_score_by_step() -> None:
    text = (_REPO / "scripts" / "run_membrane_official_diversity.sh").read_text(
        encoding="utf-8"
    )
    assert "score_diversity_by_step.py" in text
    assert "diversity_by_step.json" in text
