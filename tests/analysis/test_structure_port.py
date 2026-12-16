"""The ported structure analyses reproduce what the original scripts produce.

``tests/analysis/reference/structures/`` holds what the original scripts gave on inputs small enough to keep
(computed once with the research code, which is not part of this repository; these tests do not need it):

* three structures that a chignolin run dumped, with their features; sixty rows of a chignolin terminal ensemble
  with their per-sample features; the forty-three C-alpha traces of the misfolded region and the three surfaces
  the mark is read on, with the mark and the continued string;
* the independent draws of the strip of chignolin's ring section (ninety samples) with the section's wells;
* what the originals chose and computed on the made-up target of ``structure_cases.py`` and on made-up tables
  rebuilt here from a seed: the representative structures, the pocket coverage and its step, the surfaces with
  and without the spreading, the census of a stereocentre;
* a made-up molecule with its stereocentres and double bond, and the audit of variants of it.

``real_data_comparison.json`` records the comparisons that need the full inputs (old code against new code
against the stored product of the paper, and for ensembles that were read remotely new code against the stored
product); the last test asserts what it records.

Tolerances. Choices (rows, cells, names, counts) must be equal. Numbers computed in the same order of operations
are equal to the last bit on the machine that wrote the references; the tests allow ``RTOL = 1e-10``.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from tests.analysis import structure_cases as cases
from tps_cofolding.analysis import (
    ContactSettings,
    EnsembleCell,
    PooledSurface,
    SpreadingSettings,
    TerminalEnsemble,
    bonded_neighbours,
    central_structure,
    coverage_steps,
    extend_string,
    extension_edge,
    lowest_pass,
    mark_levels,
    persistent_minima,
    pick_mark_structures,
    plain_surface,
    reading_field,
    reference_handedness,
    residue_ligand_distances,
    section_surface,
    sign_census,
    signed_volumes,
    spread_surface,
    stereo_geometry,
    two_wells,
)
from tps_cofolding.analysis.handedness import audit, signed_volume
from tps_cofolding.analysis.sections import basin_below, lowest_in_box
from tps_cofolding.analysis.spreading import box_kernel, profile, profile_minima, spread_profile
from tps_cofolding.analysis.structure_features import dihedral

gemmi = pytest.importorskip("gemmi")

REFERENCE = Path(__file__).parent / "reference" / "structures"
RTOL, ATOL = 1e-10, 1e-12


def load(name: str):
    if name.endswith(".json"):
        return json.loads((REFERENCE / name).read_text())
    with np.load(REFERENCE / name) as z:
        return {k: z[k] for k in z.files}


def close(a, b) -> bool:
    return np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=RTOL, atol=ATOL, equal_nan=True)


# ----------------------------------------------------------------------------------------------------- chignolin
def test_features_of_dumped_chignolin_structures():
    from tps_cofolding_paper.chignolin_misfold import hairpin_features
    from tps_cofolding_paper.chignolin_misfold.tables import region

    ref = load("chignolin_features.json")
    assert len(ref) == 3
    for name, want in ref.items():
        got = hairpin_features(REFERENCE / name)
        assert got["ca"].shape == (10, 3)
        for key, value in want.items():
            if key != "region":
                assert close(got[key], value), (name, key)
        assert region(got["N3_O7"], got["N3_O8"]) == want["region"]


def test_features_of_every_sample_of_an_ensemble():
    from tps_cofolding_paper.chignolin_misfold import ensemble_features

    ref = load("chignolin_ring_features.npz")
    atoms = [tuple(a) for a in load("chignolin_atoms.json")]
    got = ensemble_features(ref["coords"], atoms)
    old = {k[4:]: v for k, v in ref.items() if k.startswith("old_")}
    assert set(old) == set(got) and len(ref["rows"]) == 60
    for key, value in old.items():
        assert got[key].dtype == value.dtype, key
        if key in ("n_clash", "same_side"):
            assert np.array_equal(got[key], value), key
        else:
            # float32 norms and atan2f dihedrals differ by 1 ULP (~8e-6 deg) between AVX-512 and AVX2 SIMD paths
            assert np.allclose(got[key], value, rtol=1e-5, atol=1e-4), key
    # the rows were taken from every named region: native, misfolded, open, state 2, and structures with clashes
    assert (got["N3_O8"][:12] < 3.5).all() and (got["ring_dist"][12:24] > 7.5).all() and (got["n_clash"][48:] > 0).all()
    assert got["same_side"][12:24].mean() < 0.5 < got["same_side"][:12].mean()  # opposite faces in the misfolded hairpin


def test_clashes_count_overlapping_atoms_of_distant_residues():
    from tps_cofolding.analysis.structure_features import clash_pairs, count_clashes

    residue, element = [1, 1, 2, 3, 3, 4], ["C", "N", "C", "O", "C", "N"]
    ii, jj, limit = clash_pairs(residue, element, ContactSettings())
    pairs = set(zip(ii.tolist(), jj.tolist()))
    assert (3, 0) in pairs and (4, 1) in pairs and (5, 1) not in pairs  # N-N is polar, two residues apart counts
    assert all(residue[i] - residue[j] >= 2 for i, j in pairs)
    x = np.zeros((2, 6, 3), dtype=np.float32)
    x[:, :, 0] = np.arange(6) * 10.0
    x[1, 4] = x[1, 0] + np.array([2.9, 0, 0], dtype=np.float32)  # two carbons 2.9 apart: 3.4 - 0.4 = 3.0 is the limit
    assert count_clashes(x, (ii, jj, limit)).tolist() == [0, 1]


def test_share_of_broken_peptide_links():
    from tps_cofolding.analysis.structure_features import chain_break_share

    x = np.zeros((3, 7, 3))
    x[:, :, 0] = np.arange(7) * 3.8  # six atoms in a row, the seventh is not a C-alpha
    x[1, 3:, 0] += 1.0  # one link of 4.8
    x[2, 5, 0] += 30.0  # the link between residues 5 and 7 is no consecutive pair
    share = chain_break_share(x, [0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 7])
    assert np.allclose(share, [0.0, 0.25, 0.0]) and (share > ContactSettings().chain_break_share).tolist() == [False, True, False]
    assert chain_break_share(x, [0, 2], [1, 3]).tolist() == [0.0, 0.0, 0.0]


def test_sample_table_joins_the_block_of_the_cell_file():
    from tps_cofolding_paper.chignolin_misfold import sample_table

    n_w, rounds = 4, 6
    step = np.repeat(np.arange(1, rounds + 1), n_w)
    cv = np.random.default_rng(0).uniform(3, 9, size=(len(step), 2)).astype(np.float32)
    feats = {"N3_O7": cv[:, 0].copy(), "N3_O8": cv[:, 1].copy()}
    cell = {"step": step[2 * n_w:], "cv": cv[2 * n_w:], "lw": np.arange(len(step) - 2 * n_w, dtype=float), "estimator": "{}"}
    cell["step"] = np.concatenate([cell["step"], [7, 7, 7, 7]])  # the cell file runs past the ensemble
    cell["cv"] = np.concatenate([cell["cv"], cv[:4]])
    cell["lw"] = np.concatenate([cell["lw"], [0.0] * 4])
    t = sample_table(feats, cv, ["d_asp3n_gly7o", "d_asp3n_thr8o"], step.astype(float), cell)
    assert np.isnan(t["lw"][:2 * n_w]).all() and np.array_equal(t["lw"][2 * n_w:], np.arange(len(step) - 2 * n_w))
    assert t["walker"].tolist() == list(range(n_w)) * rounds and t["step"].dtype == np.int32
    with pytest.raises(ValueError, match="stored variables"):
        sample_table({"N3_O7": feats["N3_O7"] + 0.01, "N3_O8": feats["N3_O8"]}, cv, ["d_asp3n_gly7o", "d_asp3n_thr8o"], step.astype(float), cell)
    cell["step"] = cell["step"] + 1
    with pytest.raises(ValueError, match="block of consecutive rounds"):
        sample_table(feats, cv, ["d_asp3n_gly7o", "d_asp3n_thr8o"], step.astype(float), cell)


def test_mark_at_the_misfolded_hairpin_and_the_continued_string():
    A, J = load("chignolin_mark.npz"), load("chignolin_mark.json")
    assert len(A["ca"]) == J["count"] == 43
    k, R = central_structure(list(A["ca"]))
    assert Path(J["files"][k]).name == Path(J["mark"]["rep"]).name and J["files"][k].endswith(J["mark"]["rep"].split("chignolin/")[1])
    assert R.shape == (43, 43) and np.allclose(np.diag(R), 0, atol=1e-6)
    xy = [float(np.median(A["N3_O7"])), float(np.median(A["N3_O8"]))]
    assert close(xy, J["mark"]["xy"])
    shape = A["F_iid"].shape
    S = PooledSurface(F=np.zeros(shape), ess=np.zeros(shape), sup=np.ones(shape, bool), err=np.zeros(shape), spread=np.zeros(shape),
                      iid_ok=np.ones(shape, bool), xe=A["xe"], ye=A["ye"], per_method={}, excluded={})
    fields = {m: reading_field({"F": A[f"F_{m}"], "sup": A[f"sup_{m}"]}) for m in ("iid", "opes_explore", "composite_explore")}
    own, anchored = mark_levels(fields, S, xy, J["state_2"]["xy"], J["state_2"]["F"])
    for m in fields:
        assert close(own[m], J["mark"]["F_by_method"][m]) and close(anchored[m], J["mark"]["F_anchored_at_state_2"][m]), m
    assert close(own["iid"], J["mark"]["F"])
    ext = extend_string(fields[J["reading"]], S.bin_coordinates(J["string_to_state_2_end"]), S.bin_coordinates(xy))
    assert ext.is_descent_line and ext.converged and ext.rises and ext.off_descent < 0.5 and ext.descent_end < 0.5
    edge = extension_edge(ext, S, start=2, mark="M", reading=J["reading"], levels=own, start_levels=J["start_levels"], note=J["edge"]["note"])
    want = J["edge"]
    assert set(edge) == set(want)
    for key in ("from", "to", "valid", "reading", "readings", "extension", "string_converged", "string_iterations", "note"):
        assert edge[key] == want[key], key
    for key in ("string_xy", "F", "s", "length_bins"):
        assert close(edge[key], want[key]), key
    assert edge["transition_states"] == [] and close(list(edge["F_ends_by_method"]["to"].values()), list(want["F_ends_by_method"]["to"].values()))
    # what the paper's supplement says of the continued string: F rises from 12.1 to 14.1 over 1.9 angstrom
    length = float(np.hypot(*np.diff(np.array(edge["string_xy"]), axis=0).T).sum())
    assert round(edge["F"][0], 1) == 12.1 and round(edge["F"][-1], 1) == 14.1 and round(length, 1) == 1.9


def test_a_string_that_does_not_descend_into_the_state_is_reported():
    A, J = load("chignolin_mark.npz"), load("chignolin_mark.json")
    fld = reading_field({"F": A["F_iid"], "sup": A["sup_iid"]})
    dx, dy = A["xe"][1] - A["xe"][0], A["ye"][1] - A["ye"][0]
    u2 = np.array([(J["string_to_state_2_end"][0] - A["xe"][0]) / dx - 0.5, (J["string_to_state_2_end"][1] - A["ye"][0]) / dy - 0.5])
    ext = extend_string(fld, u2 + np.array([25.0, -30.0]), u2)  # towards the minimum, not away from it: F falls
    assert not ext.rises and not ext.is_descent_line


# ------------------------------------------------------------------------------------------------------ sections
def test_section_of_the_independent_draws_of_the_strip():
    from tps_cofolding_paper.chignolin_misfold import tables as T

    A, want = load("section_independent.npz"), load("section_independent.json")
    n, k = int(A["n"]), len(A["x"])
    x, r = np.full(n, 20.0, dtype=np.float32), np.full(n, 20.0, dtype=np.float32)
    x[:k], r[:k] = A["x"], A["r"]
    inside = np.zeros(n, dtype=bool)
    inside[:k] = True
    S = section_surface(x, r, np.zeros(n), inside, T.SECTION_X_EDGES, T.SECTION_RING_EDGES, independent=True)
    w = two_wells(S, T.SECTION_BOXES["2"], T.SECTION_BOXES["m"])
    assert w["samples_in_strip"] == want["samples_in_strip"] == 90
    for mine, theirs in (("a", "state2"), ("b", "m")):
        assert list(w[mine]["xy"]) == want[theirs]["xy"] and close(w[mine]["F"], want[theirs]["F"]) and close(w[mine]["ess"], want[theirs]["ess"])
    assert w["pass"]["xy"] is None and w["pass"]["F"] == np.inf and close(w["b_above_a"], want["m_above_state2"])
    # with the support of a biased cell little of ninety draws is left, and nothing at the misfolded hairpin
    biased = section_surface(x, r, np.zeros(n), inside, T.SECTION_X_EDGES, T.SECTION_RING_EDGES)
    assert 0 < np.isfinite(biased.F).sum() < np.isfinite(S.F).sum() / 4 and not np.isfinite(biased.F[lowest_in_box(S, T.SECTION_BOXES["m"])])


def test_section_wells_pass_and_basin_of_a_made_up_table():
    from tps_cofolding_paper.chignolin_misfold import tables as T

    ref, z = load("section_synthetic.npz"), cases.strip_samples()
    strip = (z["N3_O8"] > T.SECTION_STRIP[0]) & (z["N3_O8"] < T.SECTION_STRIP[1])
    S = section_surface(z["N3_O7"], z["ring_dist"], z["lw"], strip, T.SECTION_X_EDGES, T.SECTION_RING_EDGES)
    assert S.n == int(ref["n"]) and np.array_equal(np.isfinite(S.F), np.isfinite(ref["F"]))
    assert close(S.F, ref["F"]) and close(S.ess, ref["ess"])
    q2, qm = lowest_in_box(S, T.SECTION_BOXES["2"]), lowest_in_box(S, T.SECTION_BOXES["m"])
    assert q2 == tuple(ref["q2"]) and qm == tuple(ref["qm"])
    level, saddle = lowest_pass(S.F, q2, qm)
    assert close(level, ref["level"]) and saddle == tuple(ref["saddle"]) and level > max(S.F[q2], S.F[qm])
    assert np.array_equal(basin_below(S.F, qm, min(level, S.F[qm] + 3.0)), ref["basin"])
    assert lowest_pass(np.where(np.arange(S.F.shape[1])[None] == saddle[1], np.nan, S.F), q2, qm) == (float("inf"), None)


# ---------------------------------------------------------------------------------- structures of the marks
@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    return cases.write_runs(tmp_path_factory.mktemp("structure_runs"))


def ensemble_cells(runs, methods=tuple(cases.METHODS)):
    out = []
    for m in methods:
        e = TerminalEnsemble(runs[m])
        out.append(EnsembleCell(m, e, np.column_stack([e.column(cases.PLANE[0]), e.column(cases.PLANE[1])]), cases.LAST_ROUND[m],
                                run=f"{cases.TARGET}/{m}"))
    return out


def check_marks(picked, cells, reference_marks):
    assert [p.mark["key"] for p in picked] == [m["key"] for m in reference_marks]
    for p, want in zip(picked, reference_marks):
        got = p.to_dict(cells)
        got.pop("cif", None)
        assert set(got) == set(want), p.mark["key"]
        for key, value in want.items():
            if key == "ident":
                assert got["ident"]["row"] == value["row"] and got["ident"]["round"] == value["round"] and got["ident"]["walker"] == value["walker"]
                assert close(list(got["ident"]["cv"].values()), list(value["cv"].values())) and list(got["ident"]["cv"]) == list(value["cv"])
            elif isinstance(value, float):
                assert close(got[key], value), (p.mark["key"], key)
            else:
                assert got[key] == value, (p.mark["key"], key)


def test_representative_structures_of_the_made_up_target(runs, tmp_path):
    ref = load("pick_synthetic.json")
    cells = ensemble_cells(runs)
    picked = pick_mark_structures(cases.document(), cells, cases.FOCUS, cases.CORE)
    check_marks(picked, cells, ref["marks"])
    by = {p.mark["key"]: p for p in picked}
    # every branch of the choice is taken: independent draws, the cell with the most draws, no draw, the same conformation
    assert cells[by["S1"].cell].method == "iid" and cells[by["S2"].cell].method != "iid" and by["S4"].cell is None
    assert by["S3"].same_as is None and "I1-2-1" not in by and by["T1-2-0"].n < 120
    for key, p in by.items():
        if p.cell is None:
            continue
        e = cells[p.cell].ensemble
        out = e.write_structure(p.row, tmp_path / f"{key}.cif")
        st = gemmi.read_structure(str(out))
        xyz = np.array([[a.pos.x, a.pos.y, a.pos.z] for ch in st[0] for r in ch for a in r])
        assert np.allclose(xyz, e.coords([p.row])[0][:len(xyz)], atol=2e-3)  # mmCIF keeps three decimals
        if gemmi.__version__ == ref["gemmi"]:
            assert hashlib.sha256(out.read_bytes()).hexdigest() == ref["sha256"][f"{cases.TARGET}_{key}"], key
    assert e.round[p.row] <= cases.LAST_ROUND[cells[p.cell].method]


def test_one_cell_and_states_that_are_one_conformation(runs):
    ref = load("one_cell_synthetic.json")
    cells = ensemble_cells(runs, ("composite_metad",))
    picked = pick_mark_structures(cases.document(("composite_metad",)), cells, cases.FOCUS, cases.CORE)
    check_marks(picked, cells, ref["marks"])
    s3 = next(p for p in picked if p.mark["key"] == "S3")
    assert s3.same_as == "S1" and s3.same_max_displacement < 1.0


def test_an_uncompressed_ensemble_is_memory_mapped_and_gives_the_same_structures(runs, tmp_path):
    mapped = cases.write_runs(tmp_path, compressed=False, methods=("opes_metad",))["opes_metad"]
    a, b = TerminalEnsemble(runs["opes_metad"]), TerminalEnsemble(mapped)
    assert isinstance(b.all_coords(), np.memmap) and not isinstance(a.all_coords(), np.memmap)
    rows = [0, 17, 1199]
    assert np.array_equal(a.coords(rows), b.coords(rows)) and a.coords(rows).dtype == np.float64
    assert a.names == list(cases.CV_NAMES) and np.array_equal(a.walker[:31], [*range(30), 0]) and len(a) == 1200
    assert a.ident(31, "run")["cell"] == "run" and a.ident(31)["round"] == 2 and a.ident(31)["walker"] == 1
    assert a.atom_index()[("B", 1, "C1")] == 57 and a.residue_names()[("B", 1)] == "LG1" and a.elements()[0] == "N"


def test_atom_selections():
    from tps_cofolding.analysis import select_atoms

    atoms, x0 = cases.base_structure()
    keys = [(c, n, a) for c, n, _r, a, _e in atoms]
    names = {(c, n): r for c, n, r, _a, _e in atoms}
    sel = {spec: select_atoms(spec, keys, names, x0) for spec in ("all", "protein", "protein_ca", "ligand", "near:6", "ligand+near:6")}
    assert sel["all"].sum() == 63 and sel["ligand"].sum() == 6 and sel["protein"].sum() == 57 and sel["protein_ca"].sum() == 12
    assert 0 < sel["near:6"].sum() < 57 and (sel["ligand+near:6"] == (sel["ligand"] | sel["near:6"])).all()
    near = {keys[i][1] for i in np.flatnonzero(sel["near:6"])}
    assert all(sel["near:6"][i] for i, k in enumerate(keys) if k[0] == "A" and k[1] in near)  # whole residues
    assert select_atoms((3, 5), keys, names, x0).sum() == sum(1 for c, n, _a in keys if c == "A" and 3 <= n <= 5)
    assert (select_atoms(((1, 2), (11, 12)), keys, names, x0) == (select_atoms((1, 2), keys, names, x0) | select_atoms((11, 12), keys, names, x0))).all()
    with pytest.raises(ValueError):
        select_atoms("pocket", keys, names, x0)


# ------------------------------------------------------------------------------------------------------ spreading
def test_surfaces_and_profiles_with_and_without_the_spreading():
    ref, s = load("spreading_synthetic.npz"), cases.score_samples()
    w = s["w"] / np.nansum(s["w"])
    gauss = SpreadingSettings(fraction=0.5, kernel="gauss")
    got = {"plain": plain_surface(s["x"], s["y"], w, s["xe"], s["ye"]),
           "box": spread_surface(s["x"], s["y"], w, s["step"], s["xe"], s["ye"]),
           "gauss": spread_surface(s["x"], s["y"], w, s["step"], s["xe"], s["ye"], gauss),
           "profile": profile(s["x"], w, s["xe"]), "profile_box": spread_profile(s["x"], w, s["step"], s["xe"]),
           "profile_gauss": spread_profile(s["x"], w, s["step"], s["xe"], gauss)}
    for key, value in got.items():
        assert np.array_equal(np.isfinite(value), np.isfinite(ref[key])) and close(value, ref[key]), key
    for k, width in (("0", 0.4), ("1", 1.0), ("2", 2.5), ("3", 3.0)):
        assert close(box_kernel(width), ref[f"kernel_{k}"]) and abs(box_kernel(width).sum() - 1) < 1e-12
    assert profile_minima(got["profile"]) == ref["minima_plain"].tolist() and profile_minima(got["profile_box"]) == ref["minima_box"].tolist()
    for key in ("plain", "box"):
        mine = np.array(persistent_minima(got[key]))
        assert mine.shape == ref[f"persistent_{key}"].shape and close(mine, ref[f"persistent_{key}"]), key
    # three levels of one pose one step apart: separate minima of the plain profile, one after the spreading
    assert len(profile_minima(got["profile"])) > len(profile_minima(got["profile_box"])) >= 1
    assert len(persistent_minima(got["plain"])) > len(persistent_minima(got["box"]))


def test_pocket_coverage_and_step_of_the_made_up_target(runs, tmp_path):
    from tps_cofolding_paper.runs_n_poses import table

    ref = load("spreading_synthetic.npz")
    e = TerminalEnsemble(runs["composite_metad"])
    keys = list(e.atom_index())
    residue = np.full(e.all_coords().shape[1], -1)
    residue[:len(keys)] = [0 if c == "B" else n for c, n, _a in keys]
    dmin, rid = residue_ligand_distances(e.all_coords(), residue)
    # single-precision distances from matrix products: their last digits depend on the CPU's code path (5e-6 A
    # between MKL's AVX-512 and AVX2 paths), so they are compared to 1e-4 A
    assert np.array_equal(rid, ref["scores_rid"]) and dmin.dtype == np.float32 and np.allclose(dmin, ref["scores_dmin"], rtol=0, atol=1e-4)
    pockets = json.loads(cases.write_training_pockets(tmp_path).read_text())["references"]
    covered = np.array([np.isin(rid, [q[1] for q in r["covered_query_residues"]]) for r in pockets])
    col = {"score": e.column("sucos_shape_pocket_qcov"), "rmsd": e.column("ligand_rmsd_xtal"), "coverage": e.column("pocket_qcov"),
           "reference": e.column("sucos_ref"), "shape": e.column("sucos_shape")}
    weights = np.asarray(np.load(e.path)["weights"], dtype=float)
    got = table(ref["scores_dmin"], covered, col, weights, log=lambda m: None)
    want = {k[7:]: v for k, v in ref.items() if k.startswith("scores_") and k not in ("scores_dmin", "scores_rid")}
    assert set(got) == set(want) | {"w"}
    for key, value in want.items():
        assert np.array_equal(np.isfinite(got[key]), np.isfinite(value)) and close(got[key], value), key
    c = coverage_steps(ref["scores_dmin"], covered, col["score"], col["reference"])
    n = (ref["scores_dmin"] < 6.0).sum(1)
    assert np.array_equal(c["n_hard"], n) and (c["q_hard"] <= c["q_hard_max"] + 1e-15).all() and (c["q_hard_max"] <= 1).all()
    ok = np.isfinite(c["step"])
    assert close(c["step"][ok] * n[ok] * c["q_hard"][ok], col["score"][ok])  # step = shape / n, score = shape * coverage


def test_spread_landscape_keeps_the_support_and_moves_profiles_by_the_same_change():
    from tps_cofolding.analysis import spread_landscape
    from tps_cofolding.analysis.spreading import interpolate

    s = cases.score_samples()
    w = s["w"] / np.nansum(s["w"])
    plain = plain_surface(s["x"], s["y"], w, s["xe"], s["ye"])
    F0 = np.where(plain < 14, plain, np.nan)
    L = spread_landscape(F0, s["x"], s["y"], w, s["step"], s["xe"], s["ye"])
    assert np.array_equal(np.isfinite(L.F), np.isfinite(F0)) and np.nanmin(L.F) == 0 and np.nanmax(L.F) <= np.nanmax(F0)
    assert close(L.delta, np.where(np.isfinite(L.plain) & np.isfinite(L.spread), L.spread - L.plain, 0.0))
    xy = np.array([[0.85, 0.3], [0.81, 0.3], [0.7, 1.2], [np.nan, 1.0]])
    F = np.array([0.0, 1.0, 9.0, 3.0])
    new = L.shifted_profile(xy, F, s["xe"], s["ye"])
    assert close(new[:3] - F[:3], interpolate(L.delta, s["xe"], s["ye"], xy[:3]) - L.shift) and new[3] == 3.0


# ------------------------------------------------------------------------------------------- the drawn landscape
def test_drawn_landscape_of_made_up_surfaces():
    from tps_cofolding.analysis import DrawnSurfaceSettings, drawn_surface

    readings = cases.method_surfaces()
    order = sorted(readings, key=lambda m: f"{m}_surface.npz")  # the order of the surface files
    F = drawn_surface({m: readings[m] for m in order})
    ref = load("drawn_synthetic.npz")["F"]
    assert np.array_equal(np.isfinite(F), np.isfinite(ref)) and close(F, ref) and np.nanmin(F) == 0
    assert np.array_equal(np.isfinite(F), np.any([r["sup"] for r in readings.values()], axis=0))  # drawn wherever a method has support
    iid = readings["iid"]
    deep = iid["sup"] & (iid["ess"] > 200)

    def off(G: np.ndarray) -> float:  # mean distance to the surface of the independent draws where they are many
        return float(np.abs((G - G[14, 17]) - iid["F"])[deep].mean())

    biased = drawn_surface({m: readings[m] for m in order if m != "iid"})
    never = drawn_surface({m: readings[m] for m in order}, DrawnSurfaceSettings(takeover=1e12))  # they never take over
    assert off(F) < off(never) and off(F) < off(biased)


# ----------------------------------------------------------------------------------------------------- handedness
def test_stereocentres_and_double_bonds_of_a_made_up_molecule():
    Chem = pytest.importorskip("rdkit.Chem")
    ref = load("handedness_synthetic.json")
    mol = Chem.MolFromMolBlock(ref["molblock"])
    for at, name in zip(mol.GetAtoms(), ref["names"]):
        at.SetProp("name", name)
    centres, bonds = stereo_geometry(mol)
    assert [[c.index, c.name, list(c.neighbours)] for c in centres] == ref["centres"] and len(centres) == 3
    assert [[*b.atoms, b.name] for b in bonds] == ref["bonds"] and len(bonds) == 1
    x0 = np.array(ref["variants"]["reference"]["xyz"])
    reference = reference_handedness(x0, centres, bonds)
    seen = set()
    for label, v in ref["variants"].items():
        x = np.array(v["xyz"])
        mirrored, flipped = audit(x, centres, bonds, reference)
        assert (mirrored, flipped) == (v["centres"], v["bonds"]), label
        assert close([signed_volume(x, c) for c in centres], v["volumes"]) and close([float(dihedral(*(x[k] for k in b.atoms))) for b in bonds], v["dihedrals"])
        seen.add((len(mirrored), len(flipped)))
    assert audit(x0, centres, bonds, reference) == ([], []) and {(0, 0), (3, 0), (1, 0), (2, 0), (0, 1), (3, 1)} <= seen
    # a reflection mirrors every centre and leaves every double bond on its side
    for label in ("reference", "one_centre", "bond"):
        a, b = ref["variants"][label], ref["variants"][f"{label}_reflected"]
        assert sorted(a["centres"] + b["centres"]) == sorted(c.name for c in centres) and a["bonds"] == b["bonds"]


def test_census_of_a_stereocentre_in_the_states_of_the_made_up_target(runs):
    from tps_cofolding_paper.handedness import census_of

    ref = load("one_cell_synthetic.json")
    e = TerminalEnsemble(runs["composite_metad"])
    rows = {m["key"]: m["ident"]["row"] for m in ref["marks"] if m["key"] in ("S1", "S2", "S3") and "ident" in m}
    keys = list(e.atom_index())
    atoms = [(n, "LIG" if c == "B" else "ALA", a, "C") for c, n, a in keys]
    x1 = e.coords([rows["S1"]])[0][:len(keys)]
    weights = np.asarray(np.load(e.path)["weights"], dtype=float)
    got = census_of(x1, atoms, cases.CENTRE, e.all_coords(), weights, e.column("ligand_rmsd_xtal"), cases.BANDS, rows, ("R", "S"))
    want = ref["census"]
    assert got["centre"] == want["centre"] and got["neighbours"] == want["neighbours"] == ["C2", "C3", "C4"]
    assert got["samples"] == want["samples"] and got["sign_of_representative"] == want["sign_of_representative"]
    for state, s in want["states"].items():
        assert got["states"][state]["n"] == s["n"]
        for key in ("chance_of_state", "ess", "chance_R", "chance_S", "unweighted_R"):
            assert close(got["states"][state][key], s[key]), (state, key)
    assert close(sum(s["chance_of_state"] for s in got["states"].values()), 1.0)
    assert close(got["chance_R"], sum(s["chance_of_state"] * s["chance_R"] for s in want["states"].values()))
    # the generic census: the neighbours read from the coordinates, and both signs occur in every state
    idx = e.atom_index()
    lig = [i for k, i in idx.items() if k[0] == "B"]
    nb = bonded_neighbours(x1, idx[("B", 1, "C1")], lig, [k[2] for k in keys])
    sign = np.sign(signed_volumes(e.all_coords(), idx[("B", 1, "C1")], nb))
    c = sign_census(sign, weights, e.column("ligand_rmsd_xtal"), cases.BANDS, sign[rows["S1"]])
    assert all(0 < s["chance_as_reference"] < 1 and close(s["chance_as_reference"] + s["chance_other"], 1) for s in c["states"].values())


# --------------------------------------------------------------------------- comparisons recorded on the full inputs
def test_recorded_comparisons_on_real_data_show_no_difference():
    """What the comparison found with the real inputs: old code, new code, stored product."""
    R = load("real_data_comparison.json")
    f = R["chignolin_features"]
    assert f["structures"] == 5403 and f["port_against_original"] < 1e-12 and f["port_against_stored"] < 1e-12
    assert f["regions_equal_original"] and f["regions_equal_stored"] and f["misfolded"] == 43
    assert round(100 * f["misfolded_opposite_faces"]) == 84  # the share the paper's supplement quotes
    m = R["chignolin_mark"]
    for against in ("port_against_original", "port_against_stored"):
        assert m[against]["document"] == m[against]["mark"] == m[against]["structures_mark"] == 0.0 and m[against]["medoid_file_equal"]
        assert (m[against]["count_in_reference"], m[against]["count_in_port"]) == (2, 43)  # the original stored a wrong count
    assert m["medoid_structure_equal_original"] and m["medoid_structure_equal_stored"]
    ring = R["chignolin_ring"]
    assert set(ring["samples"]) == {"iid", "opes_explore"}
    for s in ring["samples"].values():
        assert s["rows"] == 1443000 and s["port_against_original"] == s["port_against_stored"] == 0.0 and s["text_arrays_equal"]
    assert ring["sections"]["port_against_original"] == 0.0 and set(ring["sections"]["port_against_stored"].values()) == {0.0}
    assert ring["amaro"]["port_against_original"] == ring["amaro"]["port_against_stored"] == 0.0
    p = R["pick"]
    assert p["rnp_8cjg"]["port_against_original"]["largest"] == p["rnp_8cjg"]["port_against_stored"]["largest"] == 0.0
    assert p["rnp_8cjg"]["files_equal_original"] and len(p["rnp_8cjg"]["files_equal_stored"]) == 3
    assert p["synthetic"]["atom_selections"] == [13, 13]  # every focus and core of the paper's table selects the same atoms
    c = p["chignolin"]  # two of its five ensembles were fetched: the marks that do not need the others
    assert c["port_against_original"]["largest"] == 0.0 and c["files_equal_original"] and c["cells_with_ensembles"] == ["iid", "opes_explore"]
    assert c["files_equal_stored"] == ["chignolin_I1-2-0", "chignolin_S1", "chignolin_S2", "chignolin_T1-2-0"]
    sp = R["spreading"]
    assert max(sp["scores"]["rnp_8cjg_uv3"]["port_against_original"].values()) == max(sp["scores"]["rnp_8cjg_uv3"]["port_against_stored"].values()) == 0.0
    for name, n_minima in (("rnp_8a3a_kyr", 2), ("rnp_8cjg_uv3", 2), ("rnp_8c3u_t9c", 3)):
        s = sp["spread"][name]
        assert s["surface_port_against_original"] < 1e-12 and s["surface_port_against_stored"] < 1e-12
        assert s["minima_port_against_original"] == s["minima_port_against_stored"] == 0.0 and s["minima"] == n_minima
    assert sp["spread"]["rnp_8a3a_kyr"]["state_2_port_against_stored"] == 0.0
    assert [s[:2] for s in sp["spread"]["rnp_8a3a_kyr"]["states"]] == [["S1", "1"], ["S4", "2"]]
    land = R["chignolin_ring_landscape"]  # the port on the stored tables of all five cells: fifteen documents
    assert len(land["documents"]) == 15 and all(land["cells_equal_stored"].values())
    assert all(d["document_differences"] == 0 and d["surface_arrays_differing"] == [] for d in land["documents"].values())
    # ensembles that are only in the public dataset, read once as a stream: new code against the stored products
    for name, n_marks in (("rnp_8a3a_kyr", 6), ("rnp_8c3u_t9c", 5)):
        r = R["remote"][name]
        assert r["scores_same_arrays"] and max(r["scores_port_against_stored"].values()) == 0.0
        assert r["pick_port_against_stored"]["largest"] == 0.0 and len(r["pick_port_against_stored"]["rows_equal"]) == n_marks
        assert r["files_not_equal_or_not_on_disk"] == [] or name == "rnp_8a3a_kyr"  # not every stored 8A3A structure is on disk
    assert R["remote"]["rnp_8a3a_kyr"]["same_as"] == {"S3": "S2"}
    assert R["remote"]["rnp_8c3u_t9c"]["census_port_against_stored"] == 0.0
    five = R["remote_pick"]["chignolin"]  # all five chignolin cells, three of them read remotely
    assert five["port_against_stored"]["largest"] == 0.0 and len(five["files_equal_stored"]) == 5 and five["chosen"]["S3"][0] == "composite_explore"
    d = R["drawn"]  # the landscape the figures draw, on the stored surfaces of nine targets at both scales
    assert sum(1 for v in d.values() if isinstance(v, dict) and v.get("port_against_original") == 0.0) == 18
    assert round(d["chignolin_levels"]["at_state_2"], 1) == 13.5 and round(d["chignolin_levels"]["at_mark"], 1) == 18.2  # as the supplement quotes
    h = R["handedness"]
    assert h["aurodox"]["port_against_original"] == h["aurodox"]["port_against_stored"] == 0.0
    assert h["aurodox"]["frames"] == 15002 and h["aurodox"]["median_centres"] == 5.0 and h["aurodox"]["centres"] == 11
    assert h["rnp_8cjg_uv3"]["port_against_original"] == h["rnp_8cjg_uv3"]["port_against_stored"] == 0.0
