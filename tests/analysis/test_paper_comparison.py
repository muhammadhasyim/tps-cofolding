"""The paper package of the comparison of methods: the file of histories, and its driver from histories and sample
tables to the documents behind the figures, on made-up runs of two of the paper's targets."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from tests.analysis import comparison_cases as cases
from tests.analysis import mock_runs
from tps_cofolding.analysis.coverage import CellHistory
from tps_cofolding.analysis.settings import ComparisonSettings
from tps_cofolding_paper.landscapes.targets import PaperCell
from tps_cofolding_paper.methods_comparison import (
    ComparisonTarget,
    comparison_targets,
    driver,
    gather_target,
    histories_file,
    read_histories,
    write_histories,
)
from tps_cofolding_paper.settings import PaperPaths

ROOT = Path(__file__).resolve().parents[2]
REPRODUCE = ROOT / "reproduce"
REFERENCE = Path(__file__).parent / "reference" / "comparison"
#: made-up method of the walkers -> the cell of the paper it stands for
STANDS_FOR = {"iid": "iid", "walk": "opes_metad", "slow": "opes_explore"}


def same_history(a: CellHistory, b: CellHistory) -> None:
    for name in ("density", "bin_ess", "histogram", "rounds", "first", "densities", "bin_ess_rounds", "compute"):
        assert np.array_equal(getattr(a, name), getattr(b, name), equal_nan=True), name
    assert (a.last_round, a.estimator) == (b.last_round, b.estimator)


def test_histories_are_kept_in_one_file_and_the_first_stored_files_are_read_too(tmp_path):
    cells, unit = cases.synthetic_target(cases.synthetic_walkers())
    paths = PaperPaths(runs=tmp_path / "runs", analysis=tmp_path / "analysis", reproduce=REPRODUCE)
    path = histories_file(paths, "made_up")
    assert path == tmp_path / "analysis" / "methods_comparison" / "histories" / "made_up.npz"
    write_histories(path, cells, unit)
    again, unit_again = read_histories(path)
    assert unit_again == unit and list(again) == list(cells)
    for m in cells:
        same_history(again[m], cells[m])
    # the names of the first stored files
    old = {"u": np.asarray(unit)}
    for m, c in cells.items():
        for theirs, mine in (("final", c.density), ("bin_ess", c.bin_ess), ("raw", c.histogram), ("rounds", c.rounds),
                             ("gh", c.compute), ("first", c.first), ("H", c.densities), ("BE", c.bin_ess_rounds),
                             ("r_end", c.last_round), ("estimator", "mbar" if m == "walk" else "snis")):
            old[f"{m}::{theirs}"] = np.asarray(mine)
    np.savez_compressed(tmp_path / "old.npz", **old)
    stored, unit_stored = read_histories(tmp_path / "old.npz")
    assert unit_stored == unit and stored["walk"].estimator == "epoch_mbar" and stored["iid"].estimator == "snis"
    assert np.array_equal(stored["slow"].densities, cells["slow"].densities, equal_nan=True)


@pytest.mark.slow
def test_a_target_is_gathered_from_its_run_folders(runs, tmp_path):
    """The five golden mock runs as the cells of one target, through the paper package."""
    root = runs["iid"][0].parent
    cells = tuple(PaperCell(target="mock", method=m, campaign=f"{m}.campaign.yaml", stored_target="mock",
                            stored_method=m, archived_run=m, analysed_round=cases.MOCK_LAST_ROUND[m], n_samples=0)
                  for m in mock_runs.GOLDEN)
    target = ComparisonTarget(name="mock", stored_name="mock", plane=cases.MOCK_PLANE, x_range=cases.MOCK_X,
                              y_range=cases.MOCK_Y, unit_hours=1.0, narrow_domain=False, broad_map=False, tracked=(),
                              cells=cells)
    paths = PaperPaths(runs=root, analysis=tmp_path, reproduce=root / "reproduce")
    gathered = gather_target(paths, target, cases.MOCK_SETTINGS)
    assert histories_file(paths, "mock").is_file() and list(gathered) == list(mock_runs.GOLDEN)
    with np.load(REFERENCE / "mock_target.npz") as z:
        for m, h in gathered.items():
            assert np.array_equal(h.first, z[f"{m}/first"]) and np.array_equal(h.rounds, z[f"{m}/rounds"])
            np.testing.assert_allclose(h.densities, z[f"{m}/H"], rtol=1e-10, atol=1e-12, equal_nan=True)
            assert np.isnan(h.compute).all()  # the table of compute does not know this target
    # a second call reads the file
    for m, h in gather_target(paths, target, cases.MOCK_SETTINGS).items():
        same_history(h, gathered[m])


@pytest.fixture(scope="module")
def made_up_products(tmp_path_factory):
    """Two targets of the paper with made-up walkers in place of their runs: histories on their grids and sample
    tables in their run folders."""
    tmp = tmp_path_factory.mktemp("comparison")
    paths = PaperPaths(runs=tmp / "runs", analysis=tmp / "analysis", reproduce=REPRODUCE)
    targets = {k: v for k, v in comparison_targets(REPRODUCE).items() if k in ("chignolin", "map2k1")}
    rng = np.random.default_rng(0)
    for i, t in enumerate(targets.values()):
        tables = cases.synthetic_walkers(seed=20 + i)
        cells, _ = cases.synthetic_target(tables)
        named = {}
        for made_up, method in STANDS_FOR.items():
            c = cells[made_up]
            named[method] = CellHistory(**{**c.__dict__, "compute": c.compute * t.unit_hours})
            table = tables[made_up]
            lo, hi = cases.SYNTHETIC_RANGE
            # the walkers on the plane of the target, and a tracked variable the walk does not drive
            columns = {"mc_step": table["mc_step"],
                       t.plane[0]: t.x_range[0] + (table["cx"] - lo) / (hi - lo) * (t.x_range[1] - t.x_range[0]),
                       t.plane[1]: t.y_range[0] + (table["cy"] - lo) / (hi - lo) * (t.y_range[1] - t.y_range[0])}
            for name in t.tracked:
                columns[name] = rng.standard_normal(len(table["mc_step"]))
            folder = paths.run_dir(t.cell(method).archived_run)
            folder.mkdir(parents=True)
            with (folder / "samples.csv").open("w") as fh:
                fh.write(",".join(columns) + "\n")
                for row in zip(*columns.values()):
                    fh.write(",".join(repr(v.item()) for v in row) + "\n")
        write_histories(histories_file(paths, t.stored_name), named, t.unit_hours)
    return paths, targets


def test_the_driver_from_histories_to_the_documents_of_the_laws(made_up_products):
    paths, targets = made_up_products
    settings = cases.SYNTHETIC_SETTINGS
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        all_scores, histories = driver.scores(paths, targets, settings)
        docs = driver.laws(paths, targets, all_scores, histories, settings)
    out = paths.methods_comparison_dir
    assert list(all_scores) == ["chignolin", "mek1"]  # under the names of the stored products
    assert driver.read_scores(paths, targets)["mek1"].as_dict() == all_scores["mek1"].as_dict()
    for name in ("exponents", "coverage_law", "stationary_law", "exponent_parts", "stationary_law_campaign_parameters",
                 "exponent_parts_campaign_parameters", "filled_heights", "trade_off", "closed_forms"):
        assert json.loads((out / f"{name}.json").read_text()) == json.loads(json.dumps(docs[name]))
    # chignolin counts as narrow: it is left out of the second median of the error exponent
    medians = docs["exponents"]["medians"]
    assert medians["err_exp"]["iid"]["n"] == 2 and medians["err_exp_broad"]["iid"]["n"] == 1
    assert medians["cov_exp"]["composite_metad"] is None  # no such cell among the made-up ones
    # the law of independent generation is evaluated with the walkers of the paper's table
    assert docs["coverage_law"]["chignolin"]["walkers"] == 148 and docs["coverage_law"]["mek1"]["N"][0] == 148 * 3
    # with the paper's parameters and with the campaign's: the barrier differs for the Explore cell of chignolin
    # (the made-up landscape is too shallow for either barrier to saturate, so the laws themselves agree here)
    used, campaign = docs["stationary_law"], docs["stationary_law_campaign_parameters"]
    assert used["chignolin"]["opes_explore"]["beta_dE"] == pytest.approx(40.0 / 2.49434)
    assert campaign["chignolin"]["opes_explore"]["beta_dE"] == pytest.approx(30.0 / 2.49434)
    assert used["chignolin"]["opes_metad"] == campaign["chignolin"]["opes_metad"] and used["mek1"] == campaign["mek1"]
    # the broad target has filled heights and the spread of its walkers
    assert set(docs["filled_heights"]["cells"]) == {"mek1:iid", "mek1:opes_metad", "mek1:opes_explore"}
    assert set(docs["exponent_parts"]["spread"]) == {"mek1"} and docs["exponent_parts"]["broad_medians"]["opes_metad"]["n"] == 1
    trade = docs["trade_off"]
    assert trade["budget"] == 1000.0 and len(trade["grid"]) == 100 and set(trade["curves"]) == {"coverage", "error"}
    assert set(docs["closed_forms"]["targets"]) == {"chignolin", "mek1"}
    assert 0 < docs["closed_forms"]["targets"]["mek1"]["exact_exponent"] < 1


def test_the_driver_from_sample_tables_to_the_documents_of_the_walks(made_up_products):
    paths, targets = made_up_products
    settings = cases.SYNTHETIC_SETTINGS
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        all_scores, histories = driver.scores(paths, targets, settings)
        docs = driver.walks(paths, targets, all_scores, histories, settings, cases.SYNTHETIC_WALK)
    out = paths.methods_comparison_dir
    # the cells of the table that belong to the two targets
    assert set(docs["occupation_walk"]) == set(docs["error_curves"]) == {"mek1:iid", "mek1:opes_metad"}
    assert set(docs["memory_time"]) == set(docs["height_walk"]) == {"mek1:opes_metad"}
    assert sorted(p.name for p in (out / "blocks").glob("*.csv")) == ["mek1__iid.csv", "mek1__opes_metad.csv"]
    table = np.genfromtxt(out / "blocks" / "mek1__opes_metad.csv", delimiter=",", names=True)
    assert len(table) == docs["occupation_walk"]["mek1:opes_metad"]["blocks_scored"] > 10
    assert table["v_fp"] == pytest.approx(2 * table["E_tau"] + 1 - table["inv_pi"])
    # counts in three dimensions: every tracked variable of both targets, every cell that has a table
    assert set(docs["count_dimensions"]["cases"]) == {"chignolin:rg", "chignolin:end_to_end", "mek1:ligand_contacts",
                                                      "mek1:rmsd_to_bound", "mek1:lddt_pli_xtal"}
    assert set(docs["count_dimensions"]["cases"]["chignolin:rg"]["cells"]) == {"iid", "opes_metad", "opes_explore"}
    assert set(docs["count_dimensions"]["cases"]["mek1:rmsd_to_bound"]["cells"]) == {"iid", "opes_metad"}
    summary = docs["walk_summary"]
    assert json.loads((out / "walk_summary.json").read_text())["count_cells"] == summary["count_cells"] == {"OPES": 3, "iid": 2}
    # the made-up walkers with memory wait longer for a bin than draws without memory would
    assert summary["E_tau_rounds"]["mek1:opes_metad"] > 2 * summary["memoryless_first_passage_rounds"]["mek1:opes_metad"]
    assert summary["E_tau_rounds"]["mek1:iid"] == pytest.approx(summary["memoryless_first_passage_rounds"]["mek1:iid"], rel=0.3)
    assert summary["memory_time"]["mek1:opes_metad"]["gaussian_closure"] > 3
    assert "mek1" in summary["floors_iid"] and summary["error_last_decade"]["n"] > 0


def test_settings_of_the_paper_are_the_defaults():
    st = ComparisonSettings()
    assert (st.n_bins, st.threshold, st.sigma, st.min_reference, st.min_cell, st.cap, st.n_points) == (120, 25.0, 1.5, 20, 5, 5.0, 14)
