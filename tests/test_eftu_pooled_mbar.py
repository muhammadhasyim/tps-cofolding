"""Cross-method MBAR pooling (scripts/analysis/eftu_pooled_mbar) on a synthetic landscape with a known answer."""
from __future__ import annotations

import numpy as np

from tps_cofolding.physics.mbar import mbar_log_weights, solve_mbar_free_energies
from tests.local_data import needs_local

GRID = np.linspace(-3.0, 3.0, 241)
# three wells; the right one is rare (about 1e-5 of the mass) and is what the biased methods find
F_TRUE = 4.0 * (GRID**2 - 1.0) ** 2 * (GRID < 1.6) + (11.0 - 2.0 * np.exp(-((GRID - 2.3) ** 2) / 0.05)) * (GRID >= 1.6)


def _draw(log_p: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    p = np.exp(log_p - log_p.max())
    return rng.choice(GRID.size, size=n, p=p / p.sum())


def _methods(rng: np.random.Generator):
    """i.i.d. draws, plus two 'biased methods' whose bias grows over epochs (each epoch a static state)."""
    samples, states, biases = [], [], []
    samples.append(_draw(-F_TRUE, 20_000, rng))
    states.append(np.zeros(20_000, dtype=int))
    biases.append(np.zeros(GRID.size))
    k = 1
    for gamma, n_epochs in ((0.9, 5), (0.6, 5)):  # two methods, flattening the landscape progressively
        for e in range(n_epochs):
            v = -(1.0 - (1.0 - gamma) ** (e + 1)) * F_TRUE * gamma  # bias V_e (in kT), not the target's -F
            samples.append(_draw(-F_TRUE - v, 4_000, rng))
            states.append(np.full(4_000, k))
            biases.append(v)
            k += 1
    return np.concatenate(samples), np.concatenate(states), np.stack(biases)


def _pooled(idx, state, bias):
    u = bias[:, idx]  # u_k(x_n) = beta V_k(s_n) for every sample under every state
    n_k = np.bincount(state, minlength=bias.shape[0]).astype(float)
    sol = solve_mbar_free_energies(u, n_k, backend="numpy")
    return mbar_log_weights(u, n_k, sol.free_energies, backend="numpy")


def test_pooled_mbar_recovers_rare_well_that_iid_misses():
    rng = np.random.default_rng(7)
    idx, state, bias = _methods(rng)
    log_w = _pooled(idx, state, bias)
    w = np.exp(log_w - log_w.max())
    p = np.bincount(idx, weights=w, minlength=GRID.size)
    p /= p.sum()
    true = np.exp(-F_TRUE)
    true /= true.sum()
    rare = GRID >= 1.6
    assert abs(np.log(p[rare].sum()) - np.log(true[rare].sum())) < 0.15
    iid = np.bincount(idx[state == 0], minlength=GRID.size)
    assert iid[rare].sum() <= 5  # the i.i.d. draws alone barely see it


def test_pooled_mbar_is_accurate_across_the_landscape():
    """Over the main wells, the median bin is within 0.1 of the true -ln p (pooled normalisation)."""
    rng = np.random.default_rng(11)
    idx, state, bias = _methods(rng)
    log_w = _pooled(idx, state, bias)
    w = np.exp(log_w - log_w.max())
    p_mbar = np.bincount(idx, weights=w, minlength=GRID.size) + 1e-300
    true = np.exp(-F_TRUE)
    sel = (GRID > -1.5) & (GRID < 1.5)
    err_mbar = np.abs(np.log(p_mbar[sel] / p_mbar[sel].sum()) - np.log(true[sel] / true[sel].sum()))
    assert np.median(err_mbar) < 0.1


def test_single_state_and_iid_reductions():
    rng = np.random.default_rng(3)
    idx = _draw(-F_TRUE, 5_000, rng)
    u = np.zeros((1, idx.size))
    lw = mbar_log_weights(u, np.array([idx.size], float), np.zeros(1), backend="numpy")
    assert np.allclose(lw, lw[0])  # i.i.d. only: uniform weights
    v = 0.5 * F_TRUE
    u1 = v[idx][None, :]
    lw1 = mbar_log_weights(u1, np.array([idx.size], float), np.zeros(1), backend="numpy")
    snis = v[idx] - np.log(np.exp(v[idx] - v[idx].max()).sum()) - v[idx].max()
    assert np.allclose(lw1 - lw1.max(), snis - snis.max())  # one biased state: MBAR == SNIS


def test_unresolved_minimum_needs_sample_support():
    from scripts.analysis.eftu_pooled_mbar.run_pairs import unresolved_minima

    n = 30
    xe = ye = np.linspace(0.0, 30.0, n + 1)
    x = 0.5 * (xe[1:] + xe[:-1])
    X, Y = np.meshgrid(x, x, indexing="ij")
    F = 20.0 - 4.0 * np.exp(-((X - 8.5) ** 2 + (Y - 8.5) ** 2) / 4.0) - 4.0 * np.exp(-((X - 22.5) ** 2 + (Y - 22.5) ** 2) / 4.0)
    counts = np.zeros_like(F)
    counts[8, 8] = 1.0  # one heavily weighted sample: a dip, not a basin
    counts[20:25, 20:25] = 4.0  # 100 samples
    sup = np.zeros_like(F, dtype=bool)
    err = np.full_like(F, 10.0)
    stat = np.full_like(F, 0.3)
    args = (F, err, sup, np.ones_like(sup), xe, ye, 2.0)
    assert len(unresolved_minima(*args, stat_err=stat)) == 2
    kept = unresolved_minima(*args, stat_err=stat, counts=counts)
    assert [b["xy"] for b in kept] == [[22.5, 22.5]]
    assert kept[0]["n_samples_5x5"] >= 10


def _audit_row(**kw):
    row = dict(cls="rejected", why_class="other", open=False, n5=20.0, persistence=2.0, stat_err=0.1, in_sup=True, ess=100.0,
               xy=[1.0, 2.0], F=8.0)
    return {**row, **kw}


def test_basin_audit_merge_tree_persistence_and_islands():
    from scripts.analysis.eftu_pooled_mbar.basin_audit import merge_tree

    x, y = np.meshgrid(np.arange(40.0), np.arange(40.0), indexing="ij")
    F = 6.0 - 6.0 * np.exp(-((x - 10) ** 2 + (y - 10) ** 2) / 18) - 4.0 * np.exp(-((x - 24) ** 2 + (y - 10) ** 2) / 18)
    F[35:, :] = np.nan
    F[37:, :] = 3.0  # a detached island: no finite rim
    F[38, 20] = 2.5
    by_bin = {tuple(m["bin"]): m for m in merge_tree(F)}
    assert np.isinf(by_bin[(10, 10)]["persistence"])  # deepest minimum of the main region
    well = by_bin[(24, 10)]
    assert 0.5 < well["persistence"] < 4.0
    saddle = F[10:25, 10].max()
    assert abs(well["persistence"] - (saddle - F[24, 10])) < 1e-9
    assert np.isinf(by_bin[(38, 20)]["persistence"])


def test_labels_v7_rules_keep_the_merge_floor():
    from scripts.analysis.eftu_pooled_mbar.labels_v7 import added_unresolved_row, is_shallow_candidate

    assert added_unresolved_row(_audit_row())["depth"] == 2.0
    assert added_unresolved_row(_audit_row(persistence=float("inf")))["depth"] is None
    assert added_unresolved_row(_audit_row(cls="state")) is None
    assert added_unresolved_row(_audit_row(open=True)) is None
    assert added_unresolved_row(_audit_row(n5=7.0)) is None
    assert added_unresolved_row(_audit_row(persistence=0.8)) is None  # below the floor: not a label of this kind
    assert added_unresolved_row(_audit_row(why_class="depth")) is None
    assert is_shallow_candidate(_audit_row(why_class="depth", persistence=0.7))
    assert not is_shallow_candidate(_audit_row(why_class="depth", persistence=0.7, in_sup=False))
    assert not is_shallow_candidate(_audit_row(why_class="depth", persistence=0.4))
    assert not is_shallow_candidate(_audit_row(why_class="depth", persistence=0.7, stat_err=0.3))
    assert not is_shallow_candidate(_audit_row(why_class="depth", persistence=0.7, ess=20.0))


def _double_well_surface(nb=60):
    x, y = np.meshgrid(np.arange(float(nb)), np.arange(float(nb)), indexing="ij")
    F = 6.0 - 6.0 * np.exp(-((x - 15) ** 2 + (y - 30) ** 2) / 60) - 3.0 * np.exp(-((x - 38) ** 2 + (y - 30) ** 2) / 60)
    return F - F.min()


@needs_local("scripts/analysis/eftu_allpairs_20261101", "scripts/analysis/eftu_multicv_20261101", "scripts/paper/eftu_biochemical_figure.py")
def test_shallow_state_rule_needs_only_the_floor_as_reason():
    from scripts.analysis.eftu_pooled_mbar.shallow_connect import is_shallow_state

    assert is_shallow_state(_audit_row(why_class="depth", persistence=0.05, stat_err=0.01))
    assert not is_shallow_state(_audit_row(why_class="depth", persistence=0.05, stat_err=0.03))  # within the noise
    assert not is_shallow_state(_audit_row(why_class="depth+curvature", persistence=0.7))  # not a true minimum
    assert not is_shallow_state(_audit_row(why_class="depth", persistence=0.7, in_sup=False))
    assert not is_shallow_state(_audit_row(cls="state", why_class="", persistence=0.7))


@needs_local("scripts/analysis/eftu_allpairs_20261101", "scripts/analysis/eftu_multicv_20261101", "scripts/paper/eftu_biochemical_figure.py")
def test_shallow_state_on_string_or_branch_never_gets_a_saddle():
    from scripts.analysis.eftu_multicv_20261101.surface_and_topology import AnalysisConfig
    from scripts.analysis.eftu_pooled_mbar.shallow_connect import connect_plane, string_through

    nb = 60
    F = _double_well_surface(nb)
    edges = np.arange(nb + 1, dtype=np.float64)
    S = {"xe": edges, "ye": edges, "F": F, "sup": np.ones_like(F, dtype=bool), "err": np.zeros_like(F), "ess": np.full_like(F, 1e3)}
    cfg = AnalysisConfig(nb=nb)
    deep = {"id": 1, "label": "S1", "bin": [15, 30], "u": [15.0, 30.0], "F": float(F[15, 30]), "component": 1}
    well = {"bin": [38, 30], "u": [38.0, 30.0], "xy": [38.5, 30.5], "F": float(F[38, 30]), "depth": 0.7}
    # no string on the plane: a branch from the deep state, walking out to the well
    wells, branches = connect_plane(S, F, S["sup"], [well], [deep], [], cfg, first_id=2)
    conn = wells[0]["connection"]
    assert conn["type"] == "branch" and conn["join"] == "state" and conn["join_ref"] == 1
    assert wells[0]["shallow"] and wells[0]["label"] == "S2"
    b = branches[0]
    assert (b["from"], b["to"]) == (1, 2) and b["transition_states"] == []
    assert np.hypot(*(np.array(b["string_u"][0]) - [15, 30])) < 1e-6 and np.hypot(*(np.array(b["string_u"][-1]) - [38, 30])) < 1e-6
    # a string through the well: it stays on that string, first string in catalogue order wins
    through = {"path_id": "S1__S3_rank1", "string_u": [[float(i), 30.0] for i in range(15, 50)]}
    other = {"path_id": "S1__S4_rank1", "string_u": [[float(i), 31.0] for i in range(15, 50)]}
    assert string_through([38.0, 30.0], [through, other])[0] is through
    wells, branches = connect_plane(S, F, S["sup"], [well], [deep], [through, other], cfg, first_id=4)
    assert wells[0]["connection"]["type"] == "on_string" and wells[0]["connection"]["path_id"] == "S1__S3_rank1" and not branches


@needs_local("scripts/analysis/eftu_allpairs_20261101", "scripts/analysis/eftu_multicv_20261101", "scripts/paper/eftu_biochemical_figure.py")
def test_route_images_count_the_gap_between_runs():
    from scripts.analysis.eftu_pooled_mbar.gallery import route_images

    e = lambda name, n: {"src": [None] + [(name, j) for j in range(n - 1)], "string_xy": [[0.0, 0.0]] * n}
    st = lambda a, b: {"from": a, "to": b}
    out = route_images([e("a", 5), e("b", 4)], [st(-1000, -1001), st(-1002, -1003)])
    assert out["a:0"] == 1 and out["a:3"] == 4 and out["b:0"] == 7 and out["b:2"] == 9


def _line(path_id, pts, n=60):
    pts = np.asarray(pts, dtype=np.float64)
    seg = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    t = np.linspace(0.0, seg[-1], n)
    u = np.column_stack([np.interp(t, seg, pts[:, 0]), np.interp(t, seg, pts[:, 1])])
    return {"path_id": path_id, "string_u": u.tolist(), "string_xy": u.tolist(), "F": np.abs(u[:, 0] - 30.0).tolist()}


def test_route_hub_and_spoke_becomes_one_line_with_no_stretch_twice():
    from scripts.analysis.eftu_pooled_mbar.route_tree import build_route, max_double_count, route_length

    # deepest state S1 in the middle of one valley: S1-S2 to the right, S1-S3 to the left, S2-S3 back through S1
    marks = {"S1": [30.0, 30.0], "S2": [50.0, 30.0], "S3": [10.0, 30.0]}
    strings = [_line("S1__S2", [[30, 30], [50, 30]]), _line("S1__S3", [[30, 30], [10, 30]]), _line("S2__S3", [[50, 30], [10, 30]])]
    runs = build_route(strings, marks)
    assert len(runs) == 1
    assert runs[0]["marks"] in (["S2", "S1", "S3"], ["S3", "S1", "S2"])  # linear; S1 is not the start
    assert abs(route_length(runs) - 40.0) < 1.5
    assert max_double_count(runs) == 0


def test_route_shared_stretch_and_side_valley_walk_once():
    from scripts.analysis.eftu_pooled_mbar.route_tree import build_route, max_double_count, route_length

    # S1-S2 and S1-S4 share the valley to (30, 30); S4 parts there. Hub-and-spoke would walk 30 bins twice
    marks = {"S1": [10.0, 30.0], "S2": [60.0, 30.0], "S4": [30.0, 55.0]}
    strings = [_line("S1__S2", [[10, 30], [60, 30]]), _line("S1__S4", [[10, 30], [30, 30], [30, 55]])]
    runs = build_route(strings, marks)
    assert len(runs) == 2  # a Y cannot be one line: the rest comes once, walking outward from the junction
    assert abs(route_length(runs) - 75.0) < 3.5  # 50 + 25, not 95
    assert max_double_count(runs) == 0
    side = np.asarray(runs[1]["string_u"])
    assert np.hypot(*(side[0] - [30, 30])) < 3.0 or np.hypot(*(side[-1] - [30, 30])) < 3.0
    # images keep their source string, so frames tagged on it land on the route
    sources = {s[0] for run in runs for s in run["src"] if s}
    assert sources == {"S1__S2", "S1__S4"}


def test_route_string_doubling_back_on_itself_is_cut():
    from scripts.analysis.eftu_pooled_mbar.route_tree import build_route, route_length

    marks = {"S1": [10.0, 30.0], "S2": [40.0, 30.0]}
    runs = build_route([_line("S1__S2", [[10, 30], [50, 30], [40, 30]])], marks)
    assert route_length(runs) < 45.0  # of 50: the 10 bins back from (50, 30) are not walked again


def test_route_crossing_strings_stay_whole():
    from scripts.analysis.eftu_pooled_mbar.route_tree import build_route, route_length

    strings = [_line("A", [[10, 30], [50, 30]]), _line("B", [[30, 10], [30, 50]])]
    runs = build_route(strings, {"S1": [10.0, 30.0], "S2": [50.0, 30.0], "S3": [30.0, 10.0], "S4": [30.0, 50.0]})
    assert route_length(runs) > 70.0


def test_paper_route_branches_become_independent_paths_without_walking_back(tmp_path, monkeypatch):
    import json

    from scripts.paper import eftu_complexes as E

    monkeypatch.setattr(E, "OUT", tmp_path)
    arm = lambda a, b, pts: dict(_line("x", pts), **{"from": a, "to": b})
    edges = [arm(1, 2, [[0, 30], [30, 30]]), arm(2, 3, [[30, 30], [60, 30]]), arm(2, 4, [[30, 30], [30, 60]])]
    (tmp_path / "t.json").write_text(json.dumps({"edges": edges}))
    st = lambda a, b, **kw: dict({"edge": [min(a, b), max(a, b)], "forward": a < b, "from": a, "to": b, "transition_states": []}, **kw)
    route = {"start": 1, "order": ["S1", "S2", "S4", "S3"], "prev": {},
             "steps": [st(1, 2), st(2, 4), st(4, 2, retrace=True), st(2, 3)]}
    new = E.independent_path_steps("t", route)
    assert not any(s.get("retrace") for s in new["steps"])  # never back along a string
    assert new["independent_paths"] == 2
    assert [(s["from"], s["to"]) for s in new["steps"] if s["path"] == 2] in ([(2, 4)], [(2, 3)], [(2, 1)])
    assert len(new["steps"]) == 3  # each string once
    assert new["label_order"] == ["S1", "S2", "S4", "S3"]  # the numbers the text uses
    # a plain chain is left exactly as it was
    chain = {"start": 1, "order": ["S1", "S2", "S3"], "prev": {}, "steps": [st(1, 2), st(2, 3)]}
    assert E.independent_path_steps("t", chain) == chain


def test_independent_paths_split_at_route_breaks():
    from scripts.paper.case_figure_draw import independent_paths

    xy = np.array([[0.0, 0.0], [1.0, 0.0], [np.nan, np.nan], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]])
    assert [p.tolist() for p in independent_paths({"xy": xy})] == [[0, 1], [3, 4, 5]]


def test_route_path_starts_a_branch_at_its_junction_and_a_component_after_a_gap():
    from scripts.paper.case_figure_draw import height_on_route, independent_paths, route_path

    xe = np.arange(0.0, 121.0)
    S = {"xe": xe, "ye": xe}
    edge = lambda a, b, pts: dict(_line("x", pts, n=21), **{"from": a, "to": b, "plateaus": []})
    edges = [edge(1, 2, [[10, 30], [30, 30]]), edge(2, 3, [[30, 30], [50, 30]]), edge(-2, 4, [[30, 30], [30, 50]]), edge(-5, 5, [[80, 80], [90, 80]])]
    step = lambda e: {"edge": [e["from"], e["to"]], "forward": True, "from": e["from"], "to": e["to"]}
    marks = {"S1": {"xy": [10.0, 30.0]}, "S4": {"xy": [30.0, 50.0]}}
    D = {"doc": {"edges": edges}, "S": S, "route": {"steps": [step(e) for e in edges], "order": ["S1", "S4"]}, "marks": marks}
    path = route_path(D)
    main, branch, island = independent_paths(path)
    assert len(path["s"]) == 21 + 21 + 1 + 21 + 1 + 21  # image rows unchanged: AMBER and AMARO stay aligned by index
    assert abs(path["s"][main[-1]] - 40.0) < 1e-6
    assert abs(path["s"][branch[0]] - 20.0) < 1.0 and abs(path["s"][branch[-1]] - 40.0) < 1.0  # leaves path 1 at s = 20
    assert path["anchors"][1] is not None and path["anchors"][2] is None
    assert path["s"][island[0]] > 40.0  # no junction: after a gap
    assert abs(path["at"]["S4"] - path["s"][branch[-1]]) < 1e-6
    assert height_on_route(path, marks["S4"]["xy"]) == path["F"][branch[-1]]


def test_condition_outliers_catch_a_failed_relaxation_off_every_string() -> None:
    from scripts.analysis.eftu_pooled_mbar.amber_report import condition_outliers

    e = {("iid", i): -59000.0 + 10.0 * (i % 7) for i in range(100)}
    e[("iid", 272205)] = 2.7e7
    assert condition_outliers(e) == {("iid", 272205)}
    assert condition_outliers({}) == set()


def test_report_keeps_a_scored_frame_when_a_later_file_has_it_rejected(tmp_path) -> None:
    import json

    from scripts.analysis.eftu_pooled_mbar.amber_report import scored

    good = {"status": "ok", "total": -59000.0}
    bad = {"status": "rejected", "reason": "OpenMMException: No compatible CUDA device is available"}
    d = tmp_path / "results" / "gdp"
    d.mkdir(parents=True)
    (d / "shard_a.jsonl").write_text(json.dumps(dict(method="iid", row=1, protein_amber=good, assembly_amber=good)) + "\n")
    (d / "shard_b.jsonl").write_text(json.dumps(dict(method="iid", row=1, protein_amber=good, assembly_amber=bad)) + "\n")
    assert list(scored("gdp", tmp_path)) == [("iid", 1)]
