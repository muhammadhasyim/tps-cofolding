"""Readers of a run folder (``tps_cofolding.analysis.cell``) on hand-made folders and on the paper's campaigns."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tps_cofolding.analysis import (
    PlaneSpec,
    bias_scale_by_replica,
    cell_kind,
    checkpoint_generations,
    deposit_journal_path,
    newest_cv_dump,
    newest_state,
    plane_columns,
    plane_spec,
    read_cv_dump,
    read_deposit_journal,
    read_multithermal_journal,
)

ROOT = Path(__file__).resolve().parents[2]


def generation(run: Path, name: str, *files: str) -> Path:
    folder = run / "checkpoints" / name
    for f in files:
        (folder / f).parent.mkdir(parents=True, exist_ok=True)
        (folder / f).write_text("{}")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


# ------------------------------------------------------------------------------------------- locating
def test_newest_dump_is_the_all_replica_dump_of_the_highest_round(tmp_path: Path) -> None:
    generation(tmp_path, "step_000000000090-aaaa", "all_replicas_cv_dump.json")
    new = generation(tmp_path, "step_000000000100-bbbb", "all_replicas_cv_dump.json", "replica0_cv_dump.json")
    generation(tmp_path, "step_000000000110-cccc", "replica0_cv_dump.json")  # newer, but no all-replica dump
    (tmp_path / "all_replicas_cv_dump.json").write_text("{}")
    assert newest_cv_dump(tmp_path) == new / "all_replicas_cv_dump.json"
    assert [step for step, _ in checkpoint_generations(tmp_path)] == [90, 100, 110]


def test_newest_dump_falls_back_to_replica0_then_to_the_run_folder(tmp_path: Path) -> None:
    assert newest_cv_dump(tmp_path) is None
    (tmp_path / "all_replicas_cv_dump.json").write_text("{}")
    assert newest_cv_dump(tmp_path) == tmp_path / "all_replicas_cv_dump.json"
    generation(tmp_path, "step_000000000010-aaaa", "manifest.json")  # a generation without a dump
    assert newest_cv_dump(tmp_path) == tmp_path / "all_replicas_cv_dump.json"
    old = generation(tmp_path, "step_000000000020-bbbb", "replica0_cv_dump.json")
    assert newest_cv_dump(tmp_path) == old / "replica0_cv_dump.json"


def test_two_generations_of_one_round_latest_wins(tmp_path: Path) -> None:
    a = generation(tmp_path, "step_000000000040-zzzz", "all_replicas_cv_dump.json")
    b = generation(tmp_path, "step_000000000040-aaaa", "all_replicas_cv_dump.json")
    assert newest_cv_dump(tmp_path) == a / "all_replicas_cv_dump.json"  # by name
    (tmp_path / "checkpoints" / "LATEST").write_text(b.name + "\n")
    assert newest_cv_dump(tmp_path) == b / "all_replicas_cv_dump.json"  # the one LATEST names


def test_newest_state(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        newest_state(tmp_path)
    a = generation(tmp_path, "step_000000000010-aaaa", "rank_000/state.pt")
    b = generation(tmp_path, "step_000000000020-bbbb", "rank_000/state.pt")
    assert newest_state(tmp_path) == b / "rank_000" / "state.pt"
    (tmp_path / "checkpoints" / "LATEST").write_text(a.name)
    assert newest_state(tmp_path) == a / "rank_000" / "state.pt"
    (tmp_path / "checkpoints" / "LATEST").write_text("step_000000000030-gone")  # points at nothing
    assert newest_state(tmp_path) == b / "rank_000" / "state.pt"


def test_journals_from_file_or_from_the_state_payload(tmp_path: Path) -> None:
    state = generation(tmp_path, "step_000000000002-aaaa", "rank_000/state.pt") / "rank_000" / "state.pt"
    assert read_deposit_journal(state) == [] and read_multithermal_journal(state) == []
    row = {"cv": [0.5, 1.5], "sigma": [0.1, 0.1], "mc_step": 2, "replica_idx": 0, "walker_idx": 3,
           "explore_bias_kbt": -1.25, "bias_scale": 1.0, "score_scale": 1.0, "noise_scale": 1.0}
    inside = read_deposit_journal(state, {"deposit_journal": [row]})
    assert [(r.mc_step, r.walker_idx, r.explore_bias_kbt) for r in inside] == [(2, 3, -1.25)]
    (state.parent / "deposit_journal.jsonl").write_text(json.dumps({**row, "walker_idx": 4}) + "\n")
    on_disk = read_deposit_journal(state, {"deposit_journal": [row]})  # the file wins
    assert [r.walker_idx for r in on_disk] == [4] and on_disk[0].cv == (0.5, 1.5)
    dump = state.parent.parent / "all_replicas_cv_dump.json"
    assert deposit_journal_path(dump) == state.parent / "deposit_journal.jsonl"


# ------------------------------------------------------------------------------------------- the dump
def test_read_cv_dump_as_arrays(tmp_path: Path) -> None:
    path = tmp_path / "all_replicas_cv_dump.json"
    path.write_text(json.dumps({
        "stored_cv_names": ["a", "b", "c"], "dump_cvs": ["a", "b"], "tempering_mode": "score",
        "bias_sharing": "Per_Group",
        "replica_ladder": [{"replica_idx": 0, "bias_scale": 1.0}, {"replica_idx": 1, "bias_scale": 0.5}, {"gamma": 1}],
        "samples": [
            {"replica_idx": 0, "walker_idx": 2, "mc_step": 7, "cv": [1.0, 2.0, 3.0], "explore_bias_kbt": -0.5},
            {"replica_idx": 1, "walker_idx": 0, "mc_step": 8, "cv": [4.0, 5.0, None], "explore_bias_kbt": 0.25,
             "frozen_bias_kbt": 0.25, "multithermal_bias_kbt": 1.5, "frozen_total_bias_kbt": 1.75,
             "log_path_weight": -2.0},
        ],
    }).replace("null", "NaN"))
    dump = read_cv_dump(path)
    assert dump.cv_names == ("a", "b", "c") and dump.tempering_mode == "score" and dump.bias_sharing == "per_group"
    assert dump.bias_scale == {0: 1.0, 1: 0.5} and "samples" not in dump.meta
    rows = dump.arrays()
    assert rows.round.tolist() == [7, 8] and rows.walker.tolist() == [2, 0] and rows.replica.tolist() == [0, 1]
    assert rows.column("b").tolist() == [2.0, 5.0] and np.isnan(rows.column("c")[1])
    assert rows.explore_bias.tolist() == [-0.5, 0.25]
    np.testing.assert_array_equal(rows.frozen_bias, [np.nan, 0.25])
    np.testing.assert_array_equal(rows.multithermal_bias, [np.nan, 1.5])
    np.testing.assert_array_equal(rows.frozen_total_bias, [np.nan, 1.75])
    np.testing.assert_array_equal(rows.log_path_weight, [np.nan, -2.0])
    assert bias_scale_by_replica(None) == {}


# --------------------------------------------------------------------------------------- the campaign
def test_plane_spec_and_its_defaults() -> None:
    spec = plane_spec({"study": {"fes": {"cv_names": ["b", "a"], "dump_cvs": ["a", "b", "c"], "burnin_fraction": 0.25,
                                         "dump_grid_min": [0, 1, 2], "dump_grid_max": [3, 4, 5],
                                         "dump_n_bins": [10, 20, 30], "dump_sigma": [0.1, 0.2, 0.3]}}})
    assert spec == PlaneSpec(cv_names=("b", "a"), dump_cvs=("a", "b", "c"), burnin_fraction=0.25,
                             grid_min=(0.0, 1.0, 2.0), grid_max=(3.0, 4.0, 5.0), n_bins=(10, 20, 30),
                             sigma=(0.1, 0.2, 0.3))
    bare = plane_spec({"study": {"fes": {"dump_cvs": ["a", "b"]}}})
    assert bare.cv_names == ("a", "b") and bare.burnin_fraction == 0.4 and bare.grid_min is None
    assert plane_spec({}).cv_names == ()


def test_plane_columns() -> None:
    spec = PlaneSpec(cv_names=("b", "a"), dump_cvs=("a", "b", "c"), burnin_fraction=0.4)
    assert plane_columns(["a", "b", "c"], spec) == (1, 0, "b", "a")  # by name, whatever the column order
    assert plane_columns(["a", "x", "c"], spec) == (0, 1, "a", "x")  # an older dump keeps its own first two
    assert plane_columns([], spec) == (0, 1, "a", "b")  # unnamed columns: the campaign's stored CVs
    with pytest.raises(ValueError):
        plane_columns([], PlaneSpec(cv_names=(), dump_cvs=("a",), burnin_fraction=0.4))


def test_cell_kind_from_the_bias() -> None:
    assert cell_kind({"bias": {"method": "opes_composite"}}) == "composite"
    assert cell_kind({"bias": {"method": "opes_metad"}}) == "opes"
    assert cell_kind({"bias": {"method": "opes_explore"}}) == "opes"
    assert cell_kind({"bias": {"method": "none"}, "study": {"reshuffle_prob": 1.0}}) == "independent"
    with pytest.raises(ValueError, match="unbiased chain"):
        cell_kind({"bias": {"method": "none"}, "study": {"reshuffle_prob": 0.0}})
    with pytest.raises(ValueError):
        cell_kind({"bias": {"method": "metad"}})


def test_kind_and_plane_of_every_cell_of_the_paper() -> None:
    """Every campaign of ``reproduce/index.yaml``: the kind agrees with the method the index lists, and the plane
    is spanned by two of the CVs the run stores."""
    import yaml

    index = ROOT / "reproduce" / "index.yaml"
    if not index.is_file():
        pytest.skip("no reproduce/index.yaml in this tree")
    cells = yaml.safe_load(index.read_text())["cells"]
    assert cells
    for cell in cells:
        campaign = ROOT / cell["campaign"]
        method = cell["method"]
        want = "independent" if method == "iid" else ("composite" if method.startswith("composite") else "opes")
        assert cell_kind(campaign) == want, campaign
        spec = plane_spec(campaign)
        assert len(spec.cv_names) >= 2 and set(spec.cv_names[:2]) <= set(spec.dump_cvs), campaign
        assert 0.0 <= spec.burnin_fraction < 1.0
