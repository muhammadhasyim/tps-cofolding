"""The tables of the paper's comparison of methods and of its first figure against the reproduction inputs.

The paper package says, as tables, which cells were compared, on which grid, at which compute and with which
parameters the coverage laws were evaluated. Here they are checked against ``reproduce/index.yaml`` and the
campaigns: every cell exists, the scoring grid is the plane the campaign biases, the compute is given at the
scoring rounds of the last analysed round, and the law parameters are the campaign's, except where the paper's
numbers used other values. Those exceptions are asserted one by one, so that they stay visible.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
REPRODUCE = ROOT / "reproduce"
PAPER_ANALYSIS = REPRODUCE / "paper_analysis"
if str(PAPER_ANALYSIS) not in sys.path:
    sys.path.insert(0, str(PAPER_ANALYSIS))

pytestmark = pytest.mark.skipif(not (REPRODUCE / "index.yaml").is_file(), reason="the reproduction inputs are not in this tree")

TARGETS = ["chignolin", "map2k1", "p38a_sb203580", "src", "eftu_cryptic", "p38a_4fpp", "p38a_sb203580_4fpp", "p38a_apo"]
#: walkers of the untempered replica of the composite cells, per target, as the campaigns set them
COMPOSITE_WALKERS = {"chignolin": 129, "map2k1": 37, "p38a_sb203580": 35, "src": 21, "eftu_cryptic": 30,
                     "p38a_4fpp": 35, "p38a_sb203580_4fpp": 35, "p38a_apo": 35}


@pytest.fixture(scope="module")
def index() -> dict:
    cells = yaml.safe_load((REPRODUCE / "index.yaml").read_text())["cells"]
    return {(c["target"], c["method"]): c for c in cells}


@pytest.fixture(scope="module")
def targets():
    from tps_cofolding_paper.methods_comparison import comparison_targets

    return comparison_targets(REPRODUCE)


def test_the_eight_targets_and_their_cells(targets, index):
    from tps_cofolding_paper.methods_comparison import METHODS

    assert list(targets) == TARGETS
    assert [len(t.cells) for t in targets.values()] == [5, 5, 5, 5, 5, 5, 5, 3]
    for t in targets.values():
        assert [c.method for c in t.cells] == [m for m in METHODS if m in t.methods]
        assert t.cells[0].independent and all((t.name, c.method) in index for c in t.cells)
        assert t.x_range[0] < t.x_range[1] and t.y_range[0] < t.y_range[1] and 0 < t.unit_hours < 1
    # the two OPES cells of p38alpha without a ligand were not part of the comparison
    assert targets["p38a_apo"].methods == ("iid", "composite_metad", "composite_explore")
    assert [t.name for t in targets.values() if t.narrow_domain] == ["chignolin", "p38a_4fpp"]
    assert [t.name for t in targets.values() if t.broad_map] == ["map2k1", "p38a_sb203580", "src", "eftu_cryptic"]


def test_the_scoring_grid_is_the_plane_the_campaign_names(targets):
    from tps_cofolding.analysis import plane_spec

    for t in targets.values():
        for c in t.cells:
            spec = plane_spec(ROOT / c.campaign)
            assert tuple(spec.cv_names[:2]) == t.plane and spec.burnin_fraction == 0.4
            assert set(t.tracked) <= set(spec.dump_cvs) and not set(t.tracked) & set(t.plane)


def test_compute_is_given_at_the_scoring_rounds_of_every_cell(targets):
    from tps_cofolding.analysis.coverage import scoring_rounds
    from tps_cofolding_paper.methods_comparison import stored_compute

    compute = stored_compute()
    assert len(compute) == 38 and set(compute) == {(t.name, c.method) for t in targets.values() for c in t.cells}
    for t in targets.values():
        for c in t.cells:
            hours = compute[(t.name, c.method)]
            rounds = scoring_rounds(c.analysed_round).tolist()
            assert sorted(hours) == rounds and len(rounds) == 14
            values = [hours[r] for r in rounds]
            assert all(b > a > 0 for a, b in zip(values, values[1:]))
            cost = values[-1] / t.unit_hours / rounds[-1]  # equivalent rounds per round of the cell
            if c.independent:
                assert cost == pytest.approx(1.0, abs=0.01)
            else:
                assert 0.3 < cost < 0.65  # a round of a biased cell costs less than a round of independent draws


def test_law_parameters_are_the_campaigns_except_where_the_paper_used_other_values(targets, index):
    from tps_cofolding_paper.methods_comparison import campaign_parameters, law_parameters

    used = law_parameters()
    assert set(used) == {(t.name, c.method) for t in targets.values() for c in t.cells}
    for (target, method), p in used.items():
        campaign = campaign_parameters(REPRODUCE, target, method)
        assert campaign.walkers == index[(target, method)]["walkers_base_replica"]
        if method.startswith("composite"):
            # the paper's stationary laws count 10 draws per round for the untempered replica of every ladder
            assert p.walkers == 10 and campaign.walkers == COMPOSITE_WALKERS[target]
        else:
            assert p.walkers == campaign.walkers
        if method == "iid":
            assert p.barrier_kj_mol is None and campaign.barrier_kj_mol is None
        elif target == "chignolin" and method.endswith("explore"):
            # ... and a barrier of 40 kJ/mol for the two Explore cells of chignolin, whose campaigns set 30
            assert p.barrier_kj_mol == 40.0 and campaign.barrier_kj_mol == 30.0
        else:
            assert p.barrier_kj_mol == campaign.barrier_kj_mol
            assert p.barrier_kj_mol == (250.0 if target in ("chignolin", "map2k1") and method.endswith("metad") else 40.0)


def test_the_bias_factor_of_every_biased_campaign_is_the_one_of_the_laws(targets):
    from tps_cofolding.analysis.settings import ScalingSettings, WalkSettings

    for t in targets.values():
        for c in t.cells:
            campaign = yaml.safe_load((ROOT / c.campaign).read_text())
            if not c.independent:
                assert campaign["bias"]["params"]["biasfactor"] == ScalingSettings().biasfactor
            assert campaign["study"]["fes"]["burnin_fraction"] == WalkSettings().burnin_fraction


def test_the_cells_read_one_walker_at_a_time(targets):
    from tps_cofolding_paper.methods_comparison import walk_cells

    cells = walk_cells()
    assert len(cells) == 11 and len({(t, m) for t, m, _ in cells}) == 11
    kinds = {"occupation", "error", "memory", "height", "count"}
    for target, method, analyses in cells:
        assert analyses <= kinds and analyses and targets[target].cell(method) and method in ("iid", "opes_metad", "opes_explore")
        assert targets[target].tracked  # every one of them enters the counts in three dimensions
        if "height" in analyses:
            assert method != "iid" and "memory" in analyses
    assert sum("occupation" in a for _, _, a in cells) == 8 and sum("height" in a for _, _, a in cells) == 5
    assert sum("memory" in a for _, _, a in cells) == 6 and sum("count" in a for _, _, a in cells) == 11


def test_the_runs_of_the_gaussian_model():
    from tps_cofolding.analysis.settings import WalkModelSettings
    from tps_cofolding_paper.methods_comparison import model_runs

    default = WalkModelSettings()
    coverage = model_runs("coverage")
    assert list(coverage) == ["edm_d2", "single_d2", "edm_d1", "edm_d3", "edm_d2_v1", "edm_d2_v25",
                              "edm_d2_gamma30_dE100", "edm_d2_dE100"]
    assert coverage["edm_d2"] == default and coverage["single_d2"].mode == "single"
    assert (coverage["edm_d3"].dimensions, coverage["edm_d3"].n_cells) == (3, 20000)
    assert (coverage["edm_d2_gamma30_dE100"].biasfactor, coverage["edm_d2_gamma30_dE100"].barrier) == (30.0, 100.0)
    assert [len(model_runs(a)) for a in ("first_passage", "levels", "memory", "capture")] == [7, 3, 4, 6]
    assert all(s.rounds - s.burn in (8000, 10000) for a in ("first_passage", "levels", "memory", "capture")
               for s in model_runs(a).values())
    assert model_runs("first_passage")["1"].seed == 1 and model_runs("levels")["gamma5_nocap"].biasfactor == 5.0


def test_the_cells_and_the_grid_of_the_first_figure(index):
    from tps_cofolding_paper.figure1 import figure1
    from tps_cofolding_paper.settings import PaperPaths

    spec = figure1(REPRODUCE)
    assert spec.target.name == "eftu_cryptic"
    cells = {spec.ladder_cell, spec.bias_cell, *spec.landscape_cells, *spec.visit_cells}
    assert all((spec.target.name, m) in index for m in cells)
    # the ladder the figure shows: 119 replicas, as its caption says
    assert index[("eftu_cryptic", spec.ladder_cell)]["replicas"] == 119
    assert len(spec.grid_x) == 132 and len(spec.grid_y) == 111 and spec.bias_rounds == (10, 150, 1500)
    assert spec.grid_x[0] == 0.0 and spec.grid_x[-1] == 1.65 and spec.grid_y[0] == 2.05 and spec.grid_y[-1] == 2.42
    run_dir, campaign = spec.run(PaperPaths(runs=Path("runs"), reproduce=REPRODUCE), spec.ladder_cell)
    assert run_dir == Path("runs") / "ablation_5x11_af3" / "cryptic" / "composite_explore" and campaign.is_file()
