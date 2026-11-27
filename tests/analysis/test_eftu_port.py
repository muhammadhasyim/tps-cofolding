"""The generic parts of the EF-Tu analyses: strings to shallow hollows, routes, rigid motions, close contacts.

The references under ``reference/eftu/`` were computed once with the research code, which ran
the original scripts on the made-up inputs of ``eftu_cases.py`` and on slimmed stored documents; the comparisons on
the full stored products are recorded in ``reference/eftu/real_data_comparison.json``.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tests.analysis import eftu_cases as cases
from tps_cofolding.analysis import (
    HollowSettings,
    OverlapSettings,
    RouteSettings,
    best_fit,
    body_motion,
    chain_links,
    connect_shallow_hollows,
    continuous_route,
    independent_paths,
    mean_structure,
    overlapping_pairs,
    residues_in_contact,
    rigid_turn,
    rmsd_to_reference,
    rotation_angle,
    screw_axis,
    select_atoms,
    shared_images,
    state_numbers,
    superpose,
    thin_route,
    walk_states,
)

REFERENCE = Path(__file__).parent / "reference" / "eftu"
EVERY_STATE = RouteSettings(f_max=float("inf"))


def close(a, b, tol=1e-9) -> bool:
    """Two JSON-like values equal within ``tol`` (numbers), exactly otherwise; 1 and 1.0 are the same id."""
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(close(a[k], b[k], tol) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return bool(np.isclose(a, b, rtol=0, atol=tol, equal_nan=True))
    return a == b


def renamed(edges):
    """The hollow strings of the original name their iteration count ``iterations``."""
    out = []
    for e in edges:
        e = dict(e)
        if "iterations" in e:
            e["string_iterations"] = e.pop("iterations")
        out.append(e)
    return out


# ---------------------------------------------------------------------------------------------- shallow hollows
def test_hollows_reproduce_the_original():
    ref = json.loads((REFERENCE / "hollows.json").read_text())
    surface = cases.hollow_surface()
    strict = cases.hollow_document(surface)
    new, outcomes = connect_shallow_hollows(strict, surface)
    doc = new.to_dict()
    assert close(doc["states"], ref["states"], 1e-8)
    assert close(renamed(doc["edges"]), renamed(ref["edges"]), 1e-8)
    assert [[o.state, o.joined_to, o.why] for o in outcomes] == ref["outcomes"]
    assert len(strict["states"]) == 2 and not strict["edges"], "the input document is not changed"


def test_which_hollows_become_states():
    surface = cases.hollow_surface()
    strict = cases.hollow_document(surface)
    new, outcomes = connect_shallow_hollows(strict, surface)
    assert len(outcomes) == 3, "a hollow that only two methods reproduce is not looked at"
    behind_ridge, flat, at_state = outcomes
    assert behind_ridge.state == 3 and behind_ridge.joined_to == 1 and behind_ridge.why is None
    assert flat.state is None and "flat land" in flat.why
    assert at_state.state is None and at_state.why == "already a state"
    state = new.states[-1]
    edge = new.edges[-1]
    assert state.shallow is True and state.extras["promoted_hollow"] is True and state.population_pooled == 0.0 and state.iid_count is None
    assert (edge.start, edge.end) == (1, 3) and edge.valid and edge.extras["to_shallow_hollow"] is True
    assert isinstance(edge.start, int), "state ids stay integers in the document"
    ridge = edge.extras["ridge"]
    assert ridge["above_to"] >= HollowSettings().min_ridge and np.isclose(ridge["F"], max(edge.F))
    assert set(edge.extras["ridge_by_method"]) == set(cases.METHODS)
    assert np.isclose(edge.extras["ridge_by_method"]["m2"]["ridge"] - edge.extras["ridge_by_method"]["m1"]["ridge"], 0.25)
    # the rules are settings
    none, out = connect_shallow_hollows(strict, surface, hollows=HollowSettings(min_ridge=50.0))
    assert len(none.states) == 2 and all(o.state is None for o in out)
    four, out = connect_shallow_hollows(strict, surface, hollows=HollowSettings(min_methods=2))
    assert len(out) == 4
    untouched, out = connect_shallow_hollows({**strict, "shallow_hollows": []}, surface)
    assert not out and len(untouched.states) == 2


# ---------------------------------------------------------------------------------------------- routes
@pytest.fixture(scope="module")
def route_references():
    return json.loads((REFERENCE / "routes.json").read_text())


def test_routes_reproduce_the_original(route_references):
    assert {"tree", "tree_same", *cases.ROUTE_PLANES} <= set(route_references)
    for name, ref in route_references.items():
        doc = ref.get("document") or cases.tree_document()
        shown, full = thin_route(continuous_route(walk_states(doc, ref["same_as"], EVERY_STATE), doc, None, EVERY_STATE), EVERY_STATE)
        assert close(shown, ref["route"]), name
        assert (full is None) == (ref["route_full"] is None), name
        if full is not None:
            assert close(full, ref["route_full"]), name


def test_route_of_a_branching_landscape():
    doc = cases.tree_document()
    first = walk_states(doc, settings=EVERY_STATE)
    assert first["start"] == 2 and first["order"][0] == "S2", "the walk starts at the most populated state"
    assert first["order"][-1] == "S8" and first["unreached"] == [], "a state no string reaches comes last"
    assert set(k for k in first["order"] if k.startswith("S")) == {f"S{i}" for i in range(1, 9)}
    route = continuous_route(first, doc, None, EVERY_STATE)
    steps = route["steps"]
    assert route["independent_paths"] == 3 and {s["path"] for s in steps} == {1, 2, 3}
    assert not any(s.get("retrace") for s in steps), "no stretch is walked back"
    path1 = [s for s in steps if s["path"] == 1]
    assert len(path1) == 4 and all(a["to"] == b["from"] for a, b in zip(path1, path1[1:])), "path 1 is the longest chain"
    assert {path1[0]["from"], path1[-1]["to"]} == {4, 6}
    walked = {path1[0]["from"]} | {s["to"] for s in path1}
    for number in (2, 3):
        (branch,) = [s for s in steps if s["path"] == number]
        assert branch["from"] in walked and branch["to"] not in walked, "a branch starts at a state an earlier path passed"
        assert 0 < branch["first_image"] < 58, "and on its string where that leaves what was walked"
        walked.add(branch["to"])
    numbers = state_numbers(route)
    assert numbers == {k: i + 1 for i, k in enumerate(route["label_order"])}
    assert sorted(numbers.values()) == list(range(1, 9))
    # a ceiling on the landscape leaves high states out
    low = walk_states(doc, settings=RouteSettings(f_max=4.5))
    assert "S7" not in low["order"] and "S6" not in low["order"]
    # a state that is the conformation of another is left out with its strings
    assert "S7" not in walk_states(doc, ["S7"], EVERY_STATE)["order"]


def test_a_chain_is_not_split_and_a_long_route_is_thinned():
    doc = cases.tree_document()
    chain = {**doc, "states": [s for s in doc["states"] if s["id"] <= 4], "edges": [e for e in doc["edges"] if e["to"] <= 4]}
    route = continuous_route(walk_states(chain, settings=EVERY_STATE), chain, None, EVERY_STATE)
    assert "independent_paths" not in route and [s.get("path") for s in route["steps"]] == [None] * 3
    states = [k for k in route["order"] if k.startswith("S")]
    assert states in (["S1", "S2", "S3", "S4"], ["S4", "S3", "S2", "S1"])
    assert independent_paths(route, chain) == route
    shown, full = thin_route(route, replace(EVERY_STATE, max_marks=3))
    assert full == route and shown["order"] == states and all(not s["transition_states"] for s in shown["steps"])
    assert shown["prev"] == {b: a for a, b in zip(states, states[1:])}
    assert thin_route(route, EVERY_STATE) == (route, None)


def test_shared_images():
    line = np.column_stack([np.arange(40.0), np.zeros(40)])
    assert shared_images(line, line).all() and not shared_images(line, np.empty((0, 2))).any()
    crossing = np.column_stack([np.full(41, 20.0), np.arange(-20.0, 21.0)])
    assert not shared_images(crossing, line, RouteSettings(overlap_bins=0.5, min_overlap_images=3)).any(), "a crossing is not shared"
    start_together = np.vstack([line[:10], np.column_stack([np.arange(10.0, 40.0), np.arange(1.0, 31.0) * 2])])
    mask = shared_images(start_together, line)
    assert mask[:10].all() and not mask[-10:].any()


# ---------------------------------------------------------------------------------------------- rigid motion
def test_rigid_motion_reproduces_the_original():
    ref = json.loads((REFERENCE / "motions.json").read_text())
    body = cases.turning_body()
    R, t = best_fit(body["moving_0"], body["moving_1"])
    angle, axis, point = screw_axis(R, t, body["moving_0"].mean(0))
    assert np.isclose(angle, ref["angle"], atol=1e-9) and np.allclose(axis, ref["axis"], atol=1e-9)
    assert np.allclose(point, ref["point"], atol=1e-7)
    fit, measure = np.arange(0, 20), np.arange(15, 40)
    assert np.allclose(rmsd_to_reference(body["ensemble"], body["moving_0"], fit, measure), ref["rmsd_to_reference"], atol=1e-10)


def test_turn_of_a_part_in_the_frame_of_another():
    body = cases.turning_body()
    moved = superpose(body["moving_1"], body["fixed_1"], body["fixed_0"])
    turn = rigid_turn(body["moving_0"], moved)
    assert abs(turn.angle - 37.0) < 0.3 and turn.residual < 0.15
    assert abs(abs(turn.axis @ (np.array([1.0, 2.0, 2.0]) / 3.0)) - 1.0) < 1e-3
    # the hinge passes the point the body was turned about
    to_point = np.array([12.0, -3.0, 4.0]) - turn.point
    assert np.linalg.norm(to_point - (to_point @ turn.axis) * turn.axis) < 0.5
    motion = body_motion(body["moving_0"], moved)
    assert np.isclose(motion.turn, turn.angle) and np.isclose(motion.internal, turn.residual) and motion.rmsd > motion.internal
    assert np.isclose(motion.shift, np.linalg.norm(moved.mean(0) - body["moving_0"].mean(0)))
    assert np.isclose(rotation_angle(np.eye(3)), 0.0)
    same = body_motion(body["moving_0"], body["moving_0"] + np.array([1.0, 2.0, 2.0]))
    assert np.isclose(same.shift, 3.0) and same.turn < 1e-5 and same.internal < 1e-9
    mu, rmsf = mean_structure(body["ensemble"], body["moving_0"], np.arange(40))
    assert mu.shape == (40, 3) and rmsf.shape == (40,) and 0.5 < rmsf.mean() < 1.2


# ---------------------------------------------------------------------------------------------- close contacts
def test_overlaps_and_contacts():
    keys = [("A", 1, "C"), ("A", 2, "N"), ("A", 2, "CA"), ("A", 3, "N"), ("B", 9, "O3'"), ("E", 1, "C"), ("E", 1, "CA"), ("A", 7, "NZ")]
    x = np.array([[0, 0, 0], [1.33, 0, 0], [2.6, 0.5, 0], [10, 0, 0], [20, 0, 0], [21.5, 0, 0], [21.2, 1.2, 0], [22.0, -1.3, 0.6]], dtype=float)
    residue = [(c, n) for c, n, _a in keys]
    links = chain_links(keys, ("C", "N"))
    assert links == {(0, 1)}
    every = overlapping_pairs(x, residue)
    assert {(i, j) for i, j, _d in every} == {(0, 1), (4, 5), (5, 7), (4, 6)}
    assert all(d < OverlapSettings().overlap for _i, _j, d in every) and every == sorted(every, key=lambda p: p[2])
    kept = overlapping_pairs(x, residue, links | {(4, 5)})
    assert {(i, j) for i, j, _d in kept} == {(5, 7), (4, 6)}, "bonded pairs are not overlaps; atoms of one residue never are"
    assert overlapping_pairs(x, residue, settings=OverlapSettings(overlap=1.0)) == []
    near = residues_in_contact(x, residue, [5, 6], among=[0, 1, 2, 3, 7])
    assert near == [("A", 7)]
    assert residues_in_contact(x, residue, [5, 6]) == [("B", 9), ("A", 7)]


def test_atoms_selected_by_chain():
    atoms, xyz = cases.complex_atoms()
    keys = [(c, n, a) for c, n, _r, a, _e in atoms]
    names = {(c, n): r for c, n, r, _a, _e in atoms}
    chain = np.array([c for c, *_ in atoms])
    assert (select_atoms("chains:B,E", keys, names, xyz) == np.isin(chain, ["B", "E"])).all()
    by_number = select_atoms("protein", keys, names, xyz)
    assert by_number[chain == "E"].all(), "by residue name alone the Phe of the aminoacyl-tRNA is protein"
    only_a = select_atoms("protein", keys, names, xyz, protein_chains=("A",))
    assert (only_a == (chain == "A")).all()
    assert (select_atoms("ligand", keys, names, xyz, protein_chains=("A",)) == (chain != "A")).all()
    ca = select_atoms("protein_ca", keys, names, xyz, protein_chains=("A",))
    assert ca.sum() == len(cases.RESIDUES)
    domain = select_atoms(((211, 403),), keys, names, xyz, protein_chains=("A",))
    assert domain.sum() == 6 * 4 and not domain[chain != "A"].any()
    assert (select_atoms("protein", keys, names, xyz, protein_chains=None) == by_number).all()


def test_rows_with_an_incomplete_structure(tmp_path):
    pytest.importorskip("gemmi")
    from tps_cofolding.analysis import TerminalEnsemble

    run = cases.write_complex_runs(tmp_path)["iid"]
    arrays = dict(np.load(run / "tps_terminal_ensemble.npz"))
    arrays["coords"][5, 2, 1] = np.nan
    arrays["coords"][9, -1, 0] = np.inf  # padding beyond the atoms of the template does not count
    np.savez(run / "tps_terminal_ensemble.npz", **arrays)
    ok = TerminalEnsemble(run).finite_rows()
    assert ok.dtype == bool and len(ok) == cases.ROUNDS * cases.WALKERS and list(np.flatnonzero(~ok)) == [5]
