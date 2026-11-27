"""Agreement across methods, on analytic surfaces that stand for the methods' own readings.

Every "method" reads a double well with its own barrier height (the methods agree on where the features are and
differ in their heights), on one grid. Counts, labels and reasons must be exact; heights within ``5e-3``.
"""
from __future__ import annotations

import numpy as np
import pytest

from tests.analysis import analytic_landscapes as L
from tps_cofolding.analysis import Consensus, cluster, consensus, merge_scales, plain

BARRIERS = {"a": 4.0, "b": 4.4, "c": 3.7}


HOLLOW = (1.0, 1.2)


def far_well(p, depth=3.5):
    """A third hollow up the wall of the right well: 1.1 deep at ``depth`` 3.5, 0.5 deep at 2.8."""
    return -depth * np.exp(-((p[0] - HOLLOW[0]) ** 2 + (p[1] - HOLLOW[1]) ** 2) / (2 * 0.15 ** 2))


def readings_of(extra: dict[str, float] | None = None, names=BARRIERS):
    """Per method the reading of its double well; ``extra`` gives methods a third hollow of that depth."""
    xe, ye, X, Y = L.grid(80, (-2.03, 1.99), (-1.52, 1.47))
    P = np.array([X, Y])
    out = {}
    for m, barrier in names.items():
        F = L.double_well(barrier=barrier, tilt=0.0)(P)
        if extra and m in extra:
            F = F + far_well(P, extra[m])
        out[m] = L.reading_of(L.surface_of(F, xe, ye))
    return out


def samples_everywhere(surface) -> list[np.ndarray]:
    """Two samples at the centre of every bin: at least eight within one bin of any point."""
    xc, yc = 0.5 * (surface.xe[1:] + surface.xe[:-1]), 0.5 * (surface.ye[1:] + surface.ye[:-1])
    return [np.array([(x, y) for x in xc for y in yc for _ in range(2)])]


def agree(readings, samples=None, pooled="a", **kw) -> Consensus:
    r = readings[pooled]  # any reading serves as the pooled one here: it gives the grid and the basin masses
    samples = samples_everywhere(r.surface) if samples is None else samples
    return consensus(r.document, r.surface, {m: x.document for m, x in readings.items()},
                     {m: x.surface for m, x in readings.items()}, samples, **kw)


def test_cluster_groups_one_record_per_method_within_the_radius():
    items = [("b", {"u": [10.0, 10.0], "F": 0.2}), ("a", {"u": [11.0, 10.0], "F": 0.5}),
             ("a", {"u": [10.5, 10.0], "F": 0.1}), ("iid", {"u": [30.0, 5.0], "F": 9.0}),
             ("b", {"u": [31.0, 5.0], "F": 1.0}), ("c", {"u": [50.0, 50.0], "F": 0.0})]
    out = cluster(items, 3.0)
    # the independent draws seed first, then from the lowest F up; a second record of a method starts a new cluster
    assert [(c["u"], sorted(c["by"])) for c in out] == [
        ([30.0, 5.0], ["b", "iid"]), ([50.0, 50.0], ["c"]), ([10.5, 10.0], ["a", "b"]), ([11.0, 10.0], ["a"])]
    assert [sorted(c["by"]) for c in cluster(items, 0.4)] == [["iid"], ["c"], ["a"], ["b"], ["a"], ["b"]]


def test_states_and_transition_state_that_three_methods_reproduce():
    doc = agree(readings_of())
    assert doc.readings == ["a", "b", "c"]
    assert [(s.id, s.methods, s.shallow, s.layer) for s in doc.states] == [
        (1, ["a", "b", "c"], False, "biased consensus"), (2, ["a", "b", "c"], False, "biased consensus")]
    assert not doc.rejected_minima and not doc.shallow_hollows
    for s in doc.states:  # symmetric wells: both at the zero of every method
        assert s.F == pytest.approx(0.0, abs=5e-3) and s.F_range == pytest.approx([0.0, 0.0], abs=5e-3)
        assert abs(abs(s.xy[0]) - 1.0) < 0.02 and abs(s.xy[1]) < 0.02
        assert s.iid_count is None  # no independent draws among the cells
    assert sum(s.population_basin for s in doc.states) == pytest.approx(1.0)
    assert [s.population_pooled for s in doc.states] == [s.population_basin for s in doc.states]
    (edge,) = doc.edges
    assert (edge.start, edge.end) in ((1, 2), (2, 1)) and edge.readings == ["a", "b", "c"] and edge.valid
    (ts,) = edge.transition_states
    assert ts.methods == ["a", "b", "c"] and abs(ts.xy[0]) < 0.02
    assert ts.F_by_method == pytest.approx(BARRIERS, abs=5e-3)
    assert ts.F == pytest.approx(4.0, abs=5e-3)  # the median over the methods
    assert ts.F_range == pytest.approx([3.7, 4.4], abs=5e-3)
    for end in (str(edge.start), str(edge.end)):  # heights within each method, as a range
        assert ts.height_above[end] == pytest.approx(4.0, abs=5e-3)
        assert ts.height_range[end] == pytest.approx([3.7, 4.4], abs=5e-3)


def test_a_transition_state_must_lie_where_samples_are():
    doc = agree(readings_of(), samples=[])
    (edge,) = doc.edges
    assert not edge.transition_states
    assert [r.why for r in edge.rejected_maxima] == ["in an unsampled gap (0 samples within one bin)"]


def test_a_minimum_of_one_method_alone_is_not_a_state():
    doc = agree(readings_of(extra={"b": 3.5}))
    assert len(doc.states) == 2
    (lone,) = doc.rejected_minima
    assert lone.methods == ["b"] and lone.why == "a candidate of b only"
    assert abs(lone.xy[0] - HOLLOW[0]) < 0.05 and abs(lone.xy[1] - HOLLOW[1]) < 0.1


def test_two_methods_suffice_and_the_independent_draws_suffice_alone():
    two = agree(readings_of(extra={"a": 3.5, "c": 3.5}))
    assert [s.methods for s in two.states] == [["a", "b", "c"], ["a", "b", "c"], ["a", "c"]]
    up = next(e for e in two.edges if 3 in (e.start, e.end))  # the string to the third state, on two surfaces
    assert up.readings == ["a", "c"] and [t.methods for t in up.transition_states] == [["a", "c"]]
    # with independent draws among the methods, a state of their own reading stands without a second method
    names = {"iid": 4.0, "b": 4.4, "c": 3.7}
    alone = agree(readings_of(extra={"iid": 3.5}, names=names), pooled="iid")
    assert [s.methods for s in alone.states] == [["b", "c", "iid"], ["b", "c", "iid"], ["iid"]]
    assert alone.states[2].layer == "iid-supported" and not alone.rejected_minima
    # heights are quoted from the independent draws where they hold the feature
    ts = [t for e in alone.edges for t in e.transition_states if t.methods == ["b", "c", "iid"]]
    assert ts and all(t.F == pytest.approx(t.F_by_method["iid"]) for t in ts)
    # the same hollow on a biased method alone does not stand
    biased = agree(readings_of(extra={"b": 3.5}, names=names), pooled="iid")
    assert len(biased.states) == 2 and [m.methods for m in biased.rejected_minima] == [["b"]]


def test_a_shallow_hollow_that_three_methods_reproduce_is_kept_as_shallow():
    doc = agree(readings_of(extra={"a": 2.8, "b": 2.8, "c": 2.8}))
    assert len(doc.states) == 2 and not doc.rejected_minima  # reproduced by all three, but less than merge deep
    (hollow,) = doc.shallow_hollows
    assert hollow.methods == ["a", "b", "c"] and abs(hollow.xy[1] - HOLLOW[1]) < 0.1
    assert 0.5 < hollow.barrier_to_merge < 1.0  # the barrier at which it merged into the right well
    right = next(s for s in doc.states if s.xy[0] > 0)
    assert hollow.merged_into_u == pytest.approx(right.u, abs=0.01)


def test_with_several_cells_the_full_scale_stands_alone_in_the_merge():
    readings = readings_of()
    full = plain(agree(readings))
    full["cells"] = [{"method": m, "n": 1, "ess": 1.0, "estimator": None, "last_round": 0} for m in BARRIERS]
    merged = merge_scales(agree(readings, core_scale=True), full, [r.document for r in readings.values()])
    assert merged.core_view is None and merged.merged_from is OMIT_
    assert [s.scale for s in merged.states] == ["full", "full"] and [e.scale for e in merged.edges] == ["full"]
    back = plain(merged)
    for key in ("states", "edges"):
        for record in back[key]:
            del record["scale"]
    del back["core_view"]
    assert back == full  # nothing else changes


from tps_cofolding.analysis import OMIT as OMIT_  # noqa: E402
