"""The paper package of the landscapes: its table of cells against the index, cell files, orders, paths and
the chances it quotes. Everything here is exact."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from tps_cofolding.analysis import cell_kind, count_chance, plane_spec
from tps_cofolding_paper.landscapes import (
    MARKS,
    REGIONS,
    RNP_PLANE,
    Region,
    cell_order,
    chance_text,
    load_cells,
    paper_cells,
    paper_targets,
    read_cell_file,
    reading_order,
    region_chance,
    scale,
    state_chances,
    weighted_region_chance,
    write_cell_file,
)
from tps_cofolding_paper.settings import MissingPaperData, PaperPaths, add_root_options

ROOT = Path(__file__).resolve().parents[2]
REPRODUCE = ROOT / "reproduce"
REFERENCE = Path(__file__).parent / "reference" / "landscapes"


def test_every_cell_of_the_table_is_a_cell_of_the_index_with_its_campaign():
    index = {(c["target"], c["method"]): c for c in yaml.safe_load((REPRODUCE / "index.yaml").read_text())["cells"]}
    cells = paper_cells(REPRODUCE)
    assert len(cells) == 41 and len({(c.target, c.method) for c in cells}) == 41
    for c in cells:
        assert (ROOT / c.campaign).is_file() and c.campaign == index[(c.target, c.method)]["campaign"]
        assert cell_kind(ROOT / c.campaign) == {"iid": "independent"}.get(c.method, "opes" if c.method.startswith("opes") else "composite")
        assert not Path(c.archived_run).is_absolute() and c.archived_run.endswith(c.method)
        assert c.analysed_round > 0 and c.n_samples > 0


def test_targets_and_what_is_particular_to_them():
    targets = paper_targets(REPRODUCE)
    assert list(targets) == ["chignolin", "map2k1", "src", "eftu_cryptic", "p38a_sb203580", "p38a_4fpp",
                             "p38a_sb203580_4fpp", "p38a_apo", "rnp_8a3a", "rnp_8c3u", "rnp_8cjg"]
    assert [len(t.cells) for t in targets.values()] == [5, 5, 5, 5, 5, 5, 5, 3, 1, 1, 1]
    # the OPES cells of p38alpha with SB203580 are the reruns without the occupancy freeze
    p38 = targets["p38a_sb203580"]
    assert p38.stored_name == "1a9u"
    for method in ("opes_metad", "opes_explore"):
        c = p38.cell(method)
        assert c.stored_method == f"{method}_nofreeze" and "nofreeze" in c.campaign and "nofreeze" in c.archived_run
        assert p38.cell(f"{method}_nofreeze") is c
    assert all(c.stored_method == c.method for t in targets.values() if t is not p38 for c in t.cells)
    # the Runs N' Poses complexes: one cell, a plane of their own whose variables their runs store
    for name in ("rnp_8a3a", "rnp_8c3u", "rnp_8cjg"):
        t = targets[name]
        assert t.single_method and t.plane == RNP_PLANE
        assert set(RNP_PLANE) <= set(plane_spec(ROOT / t.cells[0].campaign).dump_cvs)
    assert targets["chignolin"].plane is None and not targets["chignolin"].single_method
    with pytest.raises(KeyError):
        targets["p38a_apo"].cell("opes_metad")  # in the index, not in the landscapes


def test_units_and_orders():
    assert scale("rmsd_to_dfg_in") == 10.0 and scale("ligand_rmsd_xtal") == 1.0 and scale("d_asp3n_gly7o") == 1.0
    p38 = paper_targets(REPRODUCE)["p38a_sb203580"]
    assert [c.stored_method for c in cell_order(list(p38.cells))] == [
        "composite_explore", "composite_metad", "iid", "opes_explore_nofreeze", "opes_metad_nofreeze"]
    # readings are taken in the order of their surface files, where "_nofreeze_surface" sorts before "_surface"
    assert reading_order(["opes_explore", "iid", "opes_explore_nofreeze", "composite_metad"]) == [
        "composite_metad", "iid", "opes_explore_nofreeze", "opes_explore"]


def test_paths_name_every_file(tmp_path):
    paths = PaperPaths(runs="runs", analysis=tmp_path, reproduce=str(REPRODUCE))
    assert paths.run_dir("case/1a9u/iid") == Path("runs") / "case" / "1a9u" / "iid"
    assert paths.indexed("reproduce/index.yaml") == REPRODUCE / "index.yaml"
    assert paths.cell_dir == tmp_path / "landscape_cells"
    assert paths.cell_file("1a9u", "iid") == tmp_path / "landscape_cells" / "1a9u__iid.npz"
    assert paths.document("1a9u_core_pooled") == tmp_path / "landscape_states" / "1a9u_core_pooled.json"
    assert paths.surface("1a9u") == tmp_path / "landscape_states" / "1a9u_surface.npz"
    assert paths.methods_comparison_dir == tmp_path / "methods_comparison" and paths.figure1_dir == tmp_path / "figure1"
    # the folders are names under the root of the analysis products, and a name can be changed
    flat = paths.with_(landscapes=".", cells="cells")
    assert flat.document("1a9u") == tmp_path / "1a9u.json" and flat.cell_file("1a9u", "iid").parent == tmp_path / "cells"


def test_the_command_lines_take_their_roots_over_the_environment(monkeypatch, tmp_path):
    def parse(*argv: str) -> PaperPaths:
        parser = argparse.ArgumentParser()
        add_root_options(parser)
        return PaperPaths.from_options(parser.parse_args(argv))

    for name in ("RUNS", "ANALYSIS", "REPRODUCE", "CELLS"):
        monkeypatch.delenv(f"TPS_PAPER_{name}", raising=False)
    paths = parse("--analysis", str(tmp_path / "given"))
    assert paths.analysis == tmp_path / "given" and paths.runs is None and paths.reproduce == REPRODUCE
    with pytest.raises(MissingPaperData, match="TPS_PAPER_RUNS"):
        paths.run_dir("case/1a9u/iid")
    with pytest.raises(MissingPaperData, match="TPS_PAPER_ANALYSIS"):
        parse().cell_file("1a9u", "iid")
    monkeypatch.setenv("TPS_PAPER_RUNS", str(tmp_path / "runs"))
    monkeypatch.setenv("TPS_PAPER_ANALYSIS", str(tmp_path / "from_env"))
    monkeypatch.setenv("TPS_PAPER_CELLS", "cells_v2")
    assert parse().cell_dir == tmp_path / "from_env" / "cells_v2" and parse().runs == tmp_path / "runs"
    paths = parse("--analysis", str(tmp_path / "given"), "--reproduce", str(tmp_path / "inputs"))
    assert paths.cell_dir == tmp_path / "given" / "cells_v2" and paths.indexed("a/b.yaml") == tmp_path / "a" / "b.yaml"


def test_cell_file_round_trip_scales_in_single_precision(tmp_path):
    rng = np.random.default_rng(0)
    cv = rng.random((50, 3))
    lw = rng.normal(size=50)
    lw[7] = -np.inf  # a sample without weight is dropped on reading
    path = tmp_path / "cells" / "t__opes_metad.npz"
    write_cell_file(path, cv=cv, log_weights=lw, round=np.arange(50) // 5, walker=np.arange(50) % 5,
                    names=("rg", "other", "ligand_rmsd_xtal"), cv_x="rg", cv_y="ligand_rmsd_xtal", estimator="snis",
                    run="case/t/opes_metad")
    with np.load(path) as z:
        assert z["cv"].dtype == np.float32 and str(z["cell"]) == "case/t/opes_metad" and json.loads(str(z["estimator"])) == "snis"
    cell = read_cell_file(path, "opes_metad")
    keep = np.isfinite(lw)
    assert cell.n == 49 and (cell.cv_x, cell.cv_y, cell.estimator) == ("rg", "ligand_rmsd_xtal", "snis")
    # rg is stored in nm: times ten in single precision, then widened
    assert np.array_equal(cell.xy[:, 0], (cv[keep, 0].astype(np.float32) * 10.0).astype(np.float64))
    assert np.array_equal(cell.xy[:, 1], cv[keep, 2].astype(np.float32).astype(np.float64))
    assert cell.w.sum() == pytest.approx(1.0) and np.array_equal(cell.round, (np.arange(50) // 5)[keep])


def test_load_cells_reads_the_files_of_a_target_in_file_order(tmp_path):
    target = paper_targets(REPRODUCE)["p38a_apo"]
    loc = PaperPaths(runs=tmp_path, analysis=tmp_path, reproduce=REPRODUCE)
    with pytest.raises(FileNotFoundError):
        load_cells(target, loc)
    for c in target.cells:
        write_cell_file(loc.cell_file(c.stored_target, c.stored_method), cv=np.random.default_rng(1).random((20, 2)),
                        log_weights=np.zeros(20), round=np.arange(20), walker=np.zeros(20, dtype=int),
                        names=("rmsd_to_lipid_open", "rmsd_to_atp_holo"), cv_x="rmsd_to_lipid_open",
                        cv_y="rmsd_to_atp_holo", estimator="uniform", run=c.archived_run)
    assert [c.method for c in load_cells(target, loc)] == ["composite_explore", "composite_metad", "iid"]


def test_regions_cut_variables_that_the_runs_store():
    index = {(c["target"], c["method"]): c for c in yaml.safe_load((REPRODUCE / "index.yaml").read_text())["cells"]}
    for region in REGIONS:
        method = "composite_metad" if region.target.startswith("rnp_") else "iid"
        stored = plane_spec(ROOT / index[(region.target, method)]["campaign"]).dump_cvs
        assert region.cv in stored, (region.target, region.name)
    assert MARKS["chignolin"] == {"frayed": (4.5, 6.9), "extended": (15.2, 17.6)}


def test_region_chances():
    closed = next(r for r in REGIONS if r.target == "eftu_gdp" and r.name == "closed switch")
    values = np.array([0.35, 0.45, 0.39, 0.41, 0.2, 0.9])  # nm; the cut is 4 A
    round_ = np.array([10, 20, 30, 40, 3000, 3000])  # the last two are after the analysed round
    assert closed.mask(values, round_).tolist() == [True, False, True, False, False, False]
    assert region_chance(closed, values, round_) == count_chance(2, 4)
    with pytest.raises(ValueError):
        region_chance(closed, values)
    pose = Region("t", "pose", "ligand_rmsd_xtal", high=2.0)
    assert region_chance(pose, np.array([0.5, 1.9, 2.0, 7.0])) == count_chance(2, 4)
    band = Region("t", "state 1", "ligand_rmsd_xtal", low=22.55, high=26.75)
    c = weighted_region_chance(band, np.array([20.0, 23.0, 25.0, 30.0, np.nan]), np.array([1.0, 2.0, 2.0, 5.0, 9.0]))
    assert (c.p, c.n_in, c.ess) == (0.4, 2, 2.0)  # the sample without a value is left out of the total as well


def test_state_chances_and_how_the_paper_prints_them():
    doc = {"cells": [{"method": "iid", "n": 1_480_000}, {"method": "opes_metad", "n": 888_000}],
           "states": [{"id": 1, "iid_count": 1_479_963, "population_pooled": 0.99997, "population_basin": 0.99998},
                      {"id": 2, "iid_count": 30, "population_pooled": 2.0e-5, "population_basin": 1.3e-5},
                      {"id": 3, "iid_count": 0, "population_pooled": 4.0e-12, "population_basin": 4.0e-12}]}
    chances = state_chances(doc)
    assert chances[1]["source"] == "independent draws" and chances[1]["chance"] == 1_479_963 / 1_480_000
    assert chances[1]["sigma"] == count_chance(1_479_963, 1_480_000).sigma and chances[2]["n_in"] == 30
    assert chances[3] == {"chance": 4.0e-12, "source": "pooled surface", "population_basin": 4.0e-12}
    # leaving the first basin: every draw that is not in it
    assert chance_text(1_480_000 - 1_479_963, 1_480_000) == "0.0025%"
    assert chance_text(7, 100_000) == "0.007%" and chance_text(60132, 760720) == "7.9%"
    # a target without independent draws: the mass of the basin on the pooled surface
    merged = json.loads((REFERENCE / "rnp_8cjg_uv3.json").read_text())["documents"]["rnp_8cjg_uv3"]
    rnp = state_chances(merged)
    assert all(v["source"] == "pooled surface" for v in rnp.values())
    assert [rnp[s["id"]]["chance"] for s in merged["states"]] == [s["population_basin"] for s in merged["states"]]
