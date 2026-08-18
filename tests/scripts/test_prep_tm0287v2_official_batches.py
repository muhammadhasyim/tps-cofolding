"""Unit tests for official TM_0287v2 batch staging (no OF3 featurization)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[2]
_PREP = _REPO / "scripts" / "prep_tm0287v2_official_batches.py"
_PLOT = _REPO / "scripts" / "plot_tm0287v2_official_fes.py"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def prep():
    return _load(_PREP, "prep_tm0287v2_official_batches")


@pytest.fixture(scope="module")
def plot():
    return _load(_PLOT, "plot_tm0287v2_official_fes")


def test_build_query_msa_points_at_a3m_not_stockholm(prep, tmp_path: Path) -> None:
    a3m = tmp_path / "bfd_uniref_hits.a3m"
    a3m.write_text(">q\nACDE\n", encoding="utf-8")
    payload = prep.build_query_msa("ACDE", a3m)
    query = payload["queries"]["TM_0287v2"]
    assert query["use_msas"] is True
    assert query["chains"][0]["main_msa_file_paths"] == [str(a3m)]
    assert payload["seeds"] == [42]


def test_resolve_a3m_rejects_missing(prep, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="a3m"):
        prep.resolve_a3m(tmp_path / "missing.a3m", tmp_path)


def test_resolve_a3m_accepts_explicit_file(prep, tmp_path: Path) -> None:
    a3m = tmp_path / "hits.a3m"
    a3m.write_text(">q\n" + ("A" * 80) + "\n", encoding="utf-8")
    assert prep.resolve_a3m(a3m, tmp_path) == a3m.resolve()


def test_stage_writes_tm0287v2_only_references(prep, tmp_path: Path) -> None:
    root = _REPO
    src = root / "third_party" / "confornets" / "assets" / "membrane" / "test_cases" / "TM_0287v2"
    if not src.is_dir():
        pytest.skip("confornets membrane assets not checked out")
    dest = tmp_path / "assets"
    dest_mem = prep.stage_membrane_assets(root, dest)
    refs = (dest_mem / "references.csv").read_text(encoding="utf-8")
    assert "TM_0287v2,4Q4A_B,6QV1_B" in refs
    assert "TT_C0976" not in refs
    assert (dest / "config.yaml").is_file()
    query = json.loads(
        (dest_mem / "test_cases" / "TM_0287v2" / "query" / "TM_0287v2.json").read_text(
            encoding="utf-8"
        )
    )
    assert "sequence" in query["chains"][0]


def test_two_state_fractions_and_fes(plot) -> None:
    rng = np.random.default_rng(0)
    inward = np.column_stack([rng.normal(1.2, 0.2, 20), rng.normal(5.4, 0.2, 20)])
    outward = np.column_stack([rng.normal(5.4, 0.2, 20), rng.normal(1.2, 0.2, 20)])
    rmsd = np.vstack([inward, outward])
    f0, f1 = plot.two_state_fractions(rmsd, tau=2.0)
    assert f0 > 0.0 and f1 > 0.0
    assert plot.diversity_index(f0, f1) > 0.5
    fes = plot.estimate_rmsd_plane_fes(rmsd, grid_max=11.0, n_bins=20)
    assert fes.energy.shape == fes.counts.shape
    assert float(np.min(fes.energy)) == pytest.approx(0.0)
    summary = plot.score_cloud(rmsd, label="diversity")
    assert summary["both_boxes"] is True


def test_ensure_usalign_returns_existing(prep, tmp_path: Path) -> None:
    dest = tmp_path / "third_party" / "confornets" / "packages" / "USalign"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"USalign" * 200)
    dest.chmod(0o755)
    assert prep.ensure_usalign(tmp_path) == dest


def test_one_seed_mem_save_flag() -> None:
    spec = importlib.util.spec_from_file_location(
        "run_tm0287v2_diversity_one_seed",
        _REPO / "scripts" / "run_tm0287v2_diversity_one_seed.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_tm0287v2_diversity_one_seed"] = mod
    spec.loader.exec_module(mod)
    args = mod.parse_args(
        [
            "--checkpoint",
            "x.pt",
            "--assets-dir",
            "a",
            "--output-dir",
            "o",
            "--seed",
            "0",
            "--mem-save",
        ]
    )
    assert args.mem_save is True


def test_transfer_control_json_is_one_state() -> None:
    path = _REPO / "data" / "benchmarks" / "confornets" / "membrane" / "tm0287v2_transfer_control.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["frac_state_0"] == 0.0
    assert payload["both_boxes"] is False
    assert "6QV1_B" in payload["confornet_ckpt"]


def test_launchers_default_wt_to_this_repo() -> None:
    stale = "worktrees/tps-cofolding-tm0287v2-diversity"
    paths = [
        _REPO / "scripts" / "run_tm0287v2_official_diversity.sh",
        _REPO / "scripts" / "submit_tm0287v2_official.sh",
        _REPO / "scripts" / "slurm" / "run_tm0287v2_diversity.slurm",
        _REPO / "scripts" / "slurm" / "run_tm0287v2_baseline.slurm",
        _REPO / "scripts" / "slurm" / "run_tm0287v2_eval.slurm",
    ]
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert stale not in text, path
        assert 'WT="${WT:-${ROOT}}"' in text, path


def test_memsave_slurm_is_l40s_sequential() -> None:
    path = _REPO / "scripts" / "slurm" / "run_tm0287v2_diversity_memsave.slurm"
    text = path.read_text(encoding="utf-8")
    assert "#SBATCH --partition=l40s_public" in text
    assert "#SBATCH --gres=gpu:l40s:1" in text
    assert "MEM_SAVE=1" in text
    assert "h200_public" not in text
    assert 'WT="${WT:-${ROOT}}"' in text


def test_submit_has_memsave_and_paper_gate() -> None:
    text = (_REPO / "scripts" / "submit_tm0287v2_official.sh").read_text(encoding="utf-8")
    assert "memsave)" in text
    assert "run_tm0287v2_diversity_memsave.slurm" in text
    assert 'paper)' in text
    assert "paper-dist)" in text


def test_submit_paper_matches_lee2026_membrane() -> None:
    """Lee et al. 2026 Sec. 3.2 + Table R=1: 20 seeds, k=2, 5 rollouts, R=1."""
    text = (_REPO / "scripts" / "submit_tm0287v2_official.sh").read_text(encoding="utf-8")
    assert "--array=0-19" in text
    assert "NUM_RECYCLES=0" in text
    assert "NUM_SEEDS=160" in text
    assert "NUM_SAMPLES=5" in text
    assert "outputs/tm0287v2_paper_colabfold" in text
    assert "dist_cdf_mse" in text
    runner = (_REPO / "scripts" / "run_tm0287v2_official_diversity.sh").read_text(
        encoding="utf-8",
    )
    assert "--confornet-path" not in runner
    assert "of3-p2-155k.pt" in runner
    assert 'OBJECTIVE="${OBJECTIVE:-coord_mse}"' in runner
    assert '--objective "${OBJECTIVE}"' in runner
    assert "--k-confornets 2" in runner
    assert "--max-steps 21" in runner
    assert "--save-steps 5 10 15 20" in runner
    assert 'NUM_RECYCLES="${NUM_RECYCLES:-0}"' in runner


def test_count_colabfold_npz_rows(prep, tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    path = tmp_path / "colabfold_main.npz"
    msa = np.array([["A", "C"], ["A", "D"], ["G", "C"]], dtype="<U1")
    np.savez(path, colabfold_main={"msa": msa, "deletion_matrix": np.zeros_like(msa, dtype=int)})
    assert prep.count_colabfold_npz_rows(path) == 3


def test_count_a3m_sequences(prep, tmp_path: Path) -> None:
    a3m = tmp_path / "hits.a3m"
    a3m.write_text(">q\nACDE\n>s1\nACDE\n>s2\nACDE\n", encoding="utf-8")
    assert prep.count_a3m_sequences(a3m) == 3


def test_resolve_colabfold_a3m_rejects_shallow(prep, tmp_path: Path) -> None:
    a3m = tmp_path / "colabfold_main.a3m"
    a3m.write_text(">q\nACDE\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="1024"):
        prep.resolve_colabfold_a3m(a3m, tmp_path, min_rows=1024)


def test_resolve_colabfold_a3m_accepts_deep(prep, tmp_path: Path) -> None:
    a3m = tmp_path / "colabfold_main.a3m"
    lines = [f">s{i}\nACDE\n" for i in range(1024)]
    a3m.write_text("".join(lines), encoding="utf-8")
    assert prep.resolve_colabfold_a3m(a3m, tmp_path, min_rows=1024) == a3m.resolve()


def test_colabfold_species_cap_is_above_redraw() -> None:
    prep = _load(_PREP, "prep_tm0287v2_official_batches_cap")
    assert prep.COLABFOLD_MAX_SEQ_PER_SPECIES >= 1024
    assert prep.COLABFOLD_MAX_SEQ_PER_SPECIES >= prep.MIN_COLABFOLD_ROWS


def test_colabfold_submit_and_slurm() -> None:
    submit = (_REPO / "scripts" / "submit_tm0287v2_colabfold.sh").read_text(encoding="utf-8")
    assert "msa)" in submit
    assert "db)" in submit
    assert "run_tm0287v2_colabfold_msa.slurm" in submit
    assert "setup_colabfold_databases.slurm" in submit
    msa = (_REPO / "scripts" / "slurm" / "run_tm0287v2_colabfold_msa.slurm").read_text(
        encoding="utf-8"
    )
    assert "#SBATCH --partition=cs" in msa
    assert "fetch_tm0287v2_colabfold_msa.py" in msa
    assert "--msa-source colabfold" in msa
    db = (_REPO / "scripts" / "slurm" / "setup_colabfold_databases.slurm").read_text(
        encoding="utf-8"
    )
    assert "SKIP_TEMPLATES" in db
    assert "genai-tps" in db
    assert "colabfold_setup_databases.sh" in db
    runner = (_REPO / "scripts" / "run_tm0287v2_official_diversity.sh").read_text(
        encoding="utf-8"
    )
    assert "--msa-source colabfold" in runner
    assert "ALLOW_AF2_MSA" in runner


def test_require_both_boxes_blocks_one_state(plot) -> None:
    with pytest.raises(SystemExit):
        plot.require_both_boxes({"both_boxes": False, "diversity_index": 0.0})
    plot.require_both_boxes({"both_boxes": True, "diversity_index": 0.8})
