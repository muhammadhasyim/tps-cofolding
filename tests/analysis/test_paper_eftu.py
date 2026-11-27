"""The paper package of the EF-Tu study: its tables, its cell files, its stages and what they write.

The stages are run on the made-up complex of ``eftu_cases.py``, laid out like the run folders of the EF-Tu cells,
and the cache of a cell on a mock run. The comparisons with the stored products of the paper are recorded in
``reference/eftu/real_data_comparison.json``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tests.analysis import eftu_cases as cases
from tps_cofolding.analysis import INDEPENDENT
from tps_cofolding_paper import eftu
from tps_cofolding_paper.eftu import cells as eftu_cells_module
from tps_cofolding_paper.eftu import numbers, tables
from tps_cofolding_paper.settings import PaperPaths

gemmi = pytest.importorskip("gemmi")

ROOT = Path(__file__).resolve().parents[2]
REPRODUCE = ROOT / "reproduce"
REFERENCE = Path(__file__).parent / "reference" / "eftu"


# ------------------------------------------------------------------------------------------------- tables
def test_every_cell_is_a_cell_of_the_index_with_its_campaign():
    cells = eftu.eftu_cells(REPRODUCE)
    assert len(cells) == 25 and len({(c.target, c.method) for c in cells}) == 25
    for c in cells:
        assert tables.INPUTS[c.input] == c.target and c.method in eftu.METHODS
        assert (ROOT / c.campaign).is_file(), c.campaign
        assert 0 < c.analysed_round <= 5000 and c.n_samples > 0 and c.finished_on in ("cluster", "cloud")
        assert c.independent == (c.method == INDEPENDENT)
    assert sum(c.finished_on == "cloud" for c in cells) == 9
    assert {c.input for c in cells if c.analysed_round < 5000 and not c.independent} == {"apo", "ternary", "aurodox"}


def test_planes_use_stored_variables():
    names = {v[0] for v in eftu.STORED_CVS.values()}
    for input, planes in eftu.PLANES.items():
        assert planes[0] == ("swing", "dom_1tui", "dom_1exm"), "every cell biases the two domain variables"
        for short, x, y in planes:
            assert {x, y} <= names and eftu.plane_of(f"{input}-{short}") == (input, short, x, y)
            focus, core = eftu.atoms_of(f"{input}-{short}")
            assert core in (((1, 210),), ((211, 403),)) and focus
    assert set(eftu.PAPER_PLANES) <= set(eftu.plane_names())
    assert len(eftu.plane_names()) == 21 and eftu.plane_names(["gdp"], ["couple"]) == ["gdp-couple"]
    assert eftu.atoms_of("ternary-trna")[0] == "chains:B,E" and eftu.atoms_of("aurodox-antibiotic")[0] == "ligand+near:6"
    with pytest.raises(KeyError):
        eftu.plane_of("gdp-antibiotic")
    for r in eftu.REGIONS:
        assert r.input in eftu.INPUTS and r.cv in names and float(r.printed) > 0
    assert {a for a, _b in tables.AURODOX_BRANCHES} <= set(tables.AURODOX_PATH_1), "every branch leaves path 1"
    assert tables.CRYSTAL == {"apo": "1EXM", "gnp": "1EXM", "ternary": "1TTT", "gdp": "1TUI", "aurodox": "1HA3"}


def test_cuts_agree_with_those_of_the_landscape_package():
    """The two cuts on the GDP input are also listed, on the stored variables, with the regions of the landscapes."""
    from tps_cofolding_paper.landscapes import REGIONS as LANDSCAPE_REGIONS

    theirs = {(r.cv, r.high): r for r in LANDSCAPE_REGIONS if r.target == "eftu_gdp"}
    analysed = {c.input: c.analysed_round for c in eftu.eftu_cells(REPRODUCE) if c.independent}
    for mine in (r for r in eftu.REGIONS if r.input == "gdp"):
        stored, factor = next((k, f) for k, (name, f) in eftu.STORED_CVS.items() if name == mine.cv)
        other = theirs[(stored, mine.high)]
        assert other.unit_scale == factor and other.last_round == analysed["gdp"]


def test_stored_variables_in_angstrom():
    names, cv = eftu.in_angstrom(["rmsd_to_gdp_form", "unknown", "trna_rmsd_xtal"], np.array([[3.6, 9.0, 2.5], [0.1, 9.0, 4.0]]))
    assert names == ["dom_1tui", "trna_1ttt"] and cv.dtype == np.float32
    assert np.allclose(cv, [[36.0, 2.5], [1.0, 4.0]])


def test_products_lie_below_the_folder_of_the_planes(tmp_path):
    paths = PaperPaths(analysis=tmp_path, runs=tmp_path / "runs", reproduce=REPRODUCE)
    pp = eftu.plane_paths(paths)
    assert pp.document("gdp-couple") == paths.eftu_plane_dir / "gdp-couple.json"
    assert pp.structure("gdp-couple", "S1") == paths.eftu_plane_dir / "structures" / "gdp-couple_S1.cif"
    assert eftu.cell_file(paths, "gdp", "iid") == paths.eftu_plane_dir / "cells" / "gdp__iid.npz"
    assert [c.method for c in eftu.cells_of("gdp", paths)] == list(eftu.METHODS)


# ------------------------------------------------------------------------------------------------- the cache
def test_cache_of_a_cell_from_its_run(runs, tmp_path, monkeypatch):
    stored = {"d01": ("dom_1tui", 10.0), "d02": ("dom_1exm", 10.0)}
    monkeypatch.setattr(eftu_cells_module, "STORED_CVS", stored)
    paths = PaperPaths(analysis=tmp_path / "analysis", runs=tmp_path / "runs", reproduce=REPRODUCE)
    for method in ("iid", "opes_explore"):
        run, campaign = runs[method]
        link = paths.tree_run("eftu_cells", "eftu_gnp", method)
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(run)
        cell = tables.EftuCell("eftu_gnp", method, "gnp", str(campaign), 40, 0, "cluster")
        path = eftu.cache_cell(cell, paths)
        z = eftu_cells_module.read_columns(path, ("dom_1tui", "dom_1exm"))
        from tps_cofolding.analysis import load_cell

        s = load_cell(run, campaign)
        assert np.array_equal(z["lw"], s.log_weights) and np.array_equal(z["step"], s.round)
        assert np.allclose(z["dom_1tui"], s.cv[:, 0] * 10.0, rtol=1e-6) and z["dom_1tui"].dtype == np.float32
        with np.load(path) as f:
            assert str(f["cv_x"]) == "dom_1tui" and str(f["cv_y"]) == "dom_1exm" and str(f["cell"]) == f"eftu_switch_af3/eftu_gnp/{method}"
        assert eftu.cache_cell(cell, paths) == path, "an existing file is kept"
    # independent generation that went on is cut at the analysed round; any other method is refused
    run, campaign = runs["iid"]
    early = tables.EftuCell("eftu_gnp", "iid", "gnp", str(campaign), 25, 0, "cluster")
    z = eftu_cells_module.read_columns(eftu.cache_cell(early, paths, overwrite=True), ("dom_1exm",))
    full = load_cell(run, campaign)
    assert z["step"].max() == 25 and len(z["lw"]) == int((full.round <= 25).sum()) < full.n
    run, campaign = runs["opes_explore"]
    with pytest.raises(ValueError, match="newest"):
        eftu.cache_cell(tables.EftuCell("eftu_gnp", "opes_explore", "gnp", str(campaign), 25, 0, "cluster"), paths, overwrite=True)


# ------------------------------------------------------------------------------------------------- the stages
@pytest.fixture(scope="module")
def made_up(tmp_path_factory):
    """Run folders and cell files of the made-up ternary complex, analysed: the paths and what the stages returned."""
    root = tmp_path_factory.mktemp("eftu")
    paths = PaperPaths(analysis=root / "analysis", runs=root / "runs", reproduce=REPRODUCE, data=root / "data")
    cases.write_complex_runs(paths.runs)
    for method, seed in cases.RUN_METHODS.items():
        arrays = cases.complex_ensemble(method)
        names, cv = eftu.in_angstrom(arrays["cv_names"], arrays["sample_cvs"])
        rng = np.random.default_rng(seed)
        lw = np.zeros(len(cv)) if method == INDEPENDENT else 0.5 * rng.normal(size=len(cv))
        f = eftu.cell_file(paths, "ternary", method)
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, cv=cv, lw=lw, step=arrays["sample_times"].astype(int), walker=np.tile(np.arange(cases.WALKERS), cases.ROUNDS),
                 names=np.array(names), cv_x="dom_1tui", cv_y="dom_1exm", estimator=json.dumps("made up"), cell=method)
    log: list[str] = []
    products, document, outcomes = eftu.analyze_plane("ternary-trna", paths, log=log.append)
    structures, picked, cells = eftu.pick("ternary-trna", paths, log=log.append)
    return paths, products, document, structures, picked, log


def test_cells_of_a_plane_come_in_file_order(made_up):
    paths = made_up[0]
    cells = eftu.load_plane_cells("ternary-trna", paths)
    assert [c.method for c in cells] == ["composite_metad", "iid", "opes_metad"], "sorted by file name; a method without a file is left out"
    assert cells[0].cv_x == "dom_1exm" and cells[0].cv_y == "trna_1ttt" and cells[0].xy.dtype == np.float64
    with pytest.raises(FileNotFoundError):
        eftu.load_plane_cells("gdp-couple", paths)


def test_analysis_writes_the_documents_of_a_plane(made_up):
    paths, products, document, *_ = made_up
    folder = paths.eftu_plane_dir
    for name in ("ternary-trna", "ternary-trna_strict", "ternary-trna_pooled", "ternary-trna_full", "ternary-trna_core",
                 "ternary-trna_m_iid", "ternary-trna_core_m_opes_metad"):
        assert (folder / f"{name}.json").is_file(), name
    assert (folder / "ternary-trna_surface.npz").is_file()
    strict = json.loads((folder / "ternary-trna_strict.json").read_text())
    stored = json.loads((folder / "ternary-trna.json").read_text())
    assert strict == json.loads(json.dumps(products.merged.to_dict(), default=float))
    assert len(stored["states"]) >= len(strict["states"]) >= 1 and stored["cv_x"] == "dom_1exm" and stored["cv_y"] == "trna_1ttt"
    first = min(stored["states"], key=lambda s: s["F"])
    assert np.allclose(first["xy"], cases.STATES[0][0], atol=0.2), "the dominant state lies where most samples are"


def test_structures_and_route_of_a_plane(made_up):
    paths, _products, document, structures, picked, _log = made_up
    folder = paths.eftu_plane_dir
    assert json.loads((folder / "ternary-trna_structures.json").read_text()) == json.loads(json.dumps(structures, default=float))
    marks = {m["key"]: m for m in structures["marks"]}
    assert set(marks) >= {f"S{s['id']}" for s in document["states"] if not s.get("shallow")}
    s1 = marks["S1"]
    assert s1["cif"] == "eftu_expanded/structures/ternary-trna_S1.cif" and (paths.analysis / s1["cif"]).is_file()
    assert paths.find_structure(s1["cif"]) == paths.analysis / s1["cif"]
    assert s1["method"] == INDEPENDENT and s1["ident"]["cell"] == "eftu_switch_af3/eftu_ternary/iid"
    assert set(s1["ident"]["cv"]) == {"dom_1tui", "dom_1exm", "sw1_1exm", "sw1_1tui", "trna_1ttt", "acceptor_1ttt", "lig_gnp"}
    assert np.allclose([s1["ident"]["cv"]["dom_1exm"], s1["ident"]["cv"]["trna_1ttt"]], s1["xy"], atol=1.0)
    written = gemmi.read_structure(str(paths.analysis / s1["cif"]))
    assert [ch.name for ch in written[0]] == ["A", "B", "C", "E"]
    route = json.loads((folder / "ternary-trna_route.json").read_text())
    assert route["target"] == "ternary-trna" and route["order"][0] == f"S{route['start']}" or route["order"]
    assert {k for k in route["order"] if k.startswith("S")} == {f"S{s['id']}" for s in document["states"]}
    assert eftu.route("ternary-trna", paths, write=False, log=lambda _m: None) == route


def test_rows_marked_incomplete_are_not_chosen(made_up, tmp_path):
    paths, _products, document, structures, picked, _log = made_up
    chosen = next(p for p in picked if p.mark["key"] == "S1")
    mask = np.ones(cases.ROUNDS * cases.WALKERS, dtype=bool)
    mask[chosen.row] = False
    other = paths.with_(analysis=tmp_path)
    (other.eftu_plane_dir / "valid").mkdir(parents=True)
    np.save(other.eftu_plane_dir / "valid" / "eftu_ternary__iid.npy", mask)
    cells = eftu.ensemble_cells("ternary-trna", document, other, log=lambda _m: None)
    iid = next(c for c in cells if c.method == INDEPENDENT)
    assert np.isnan(iid.xy[chosen.row]).all() and np.isfinite(iid.xy).all(1).sum() == mask.sum()
    again = next(p for p in eftu.pick_structures("ternary-trna", document, cells) if p.mark["key"] == "S1")
    assert again.row != chosen.row


def test_numbers_of_a_plane(made_up):
    paths, _products, document, structures, _picked, _log = made_up
    ch = numbers.chances(paths, ["ternary"], write=False, log=lambda _m: None)
    states = ch["planes"]["ternary-trna"]
    assert set(states) == {f"S{s['id']}" for s in document["states"]}
    n_iid = cases.ROUNDS * cases.WALKERS
    counted = [s for s in states.values() if s["source"] == "independent draws"]
    assert counted and all(s["n"] == n_iid for s in counted) and sum(s["n_in"] for s in counted) <= n_iid
    assert sorted(s["shown_as"] for s in states.values()) == list(range(1, len(states) + 1))
    assert ch["regions"] == [], "no cut is listed for the ternary input"
    co = numbers.contacts(paths, write=False, log=lambda _m: None)
    rec = co["structures"]["ternary-trna_S1"]
    atoms, _xyz = cases.complex_atoms()
    assert rec["n_heavy_atoms"] == len(atoms)
    pairs = [tuple(p["atoms"]) for p in rec["overlaps"]]
    assert ("B:A76:O3'", "E:PHE1:C") not in pairs, "the ester bond is not an overlap"
    assert all(a.split(":")[:2] != b.split(":")[:2] for a, b in pairs)
    assert all(name[:3] == "Ala" and 207 <= int(name[3:]) <= 218 for name in rec["phe_contacts"]), "numbered as in the paper"
    marks = {m["key"]: m for m in structures["marks"]}
    if "S2" in marks:
        mo = numbers.motions(paths, ["ternary"], write=False, log=lambda _m: None)["ternary-trna"]
        assert mo["domain_I_turn_deg"] >= 0 and mo["domain_I_ca_max_A"] >= mo["domain_I_ca_rms_A"] > 1.0
        assert 205 <= mo["most_displaced_residue"] <= 210


def test_accuracy_of_the_independent_ensemble(tmp_path):
    paths = PaperPaths(analysis=tmp_path / "analysis", runs=tmp_path / "runs", reproduce=REPRODUCE, data=tmp_path / "data")
    case = cases.write_accuracy_case(paths.runs, paths.data)
    log: list[str] = []
    out = numbers.accuracy(paths, ["gnp", "gdp"], log=log.append)
    assert set(out) == {"eftu_gnp"} and any("gdp: no dumped structures" in line for line in log)
    rec = out["eftu_gnp"]
    assert rec["crystal"] == "1EXM" and rec["own_crystal"] and rec["n_structures"] == case["n"], "only the untempered replica is read"
    assert rec["n_ca_resolved"] == 399 and rec["nucleotide_rows"] is None
    m = {k: v[1] for k, v in rec["metrics"].items()}
    assert set(m) == {"fold of domain I", "fold of domain II", "fold of domain III", "switch I", "domain arrangement"}
    noise = case["noise"] * np.sqrt(3)
    for fold in ("fold of domain I", "fold of domain II", "fold of domain III"):
        assert 0.6 * noise < m[fold] < 1.2 * noise, "a domain superposed on itself shows the noise alone; switch I is not part of domain I"
    # of the 206 resolved residues of domain I, the 17 of switch I moved twice as far
    expected = np.sqrt((189 * case["shift"] ** 2 + 17 * (2 * case["shift"]) ** 2) / 206 + noise ** 2)
    assert abs(m["domain arrangement"] - expected) < 0.1, "domain I after superposing domains II and III"
    assert 0.6 * case["shift"] < m["switch I"] < 1.2 * case["shift"], "switch I after superposing domain I"
    assert all(v[0] <= v[1] <= v[2] for v in rec["metrics"].values())
    assert json.loads((paths.eftu_plane_dir / "accuracy_iid.json").read_text()) == out
    with pytest.raises(ValueError):
        numbers.accuracy(paths, ["gnp"], nucleotide_rows="all")


def test_equivalent_orders_of_a_ligand():
    Chem = pytest.importorskip("rdkit.Chem")
    mol = Chem.MolFromSmiles("CP(=O)(O)O")  # a phosphonate written in one resonance form
    names = ["C1", "P", "O1", "O2", "O3"]
    for atom, name in zip(mol.GetAtoms(), names):
        atom.SetProp("name", name)
    orders = numbers.equivalent_orders(mol, names)
    assert len(orders) == 6 and list(orders[0]) == [0, 1, 2, 3, 4], "the three oxygens are equivalent whatever their bond orders"
    assert {tuple(o[:2]) for o in orders} == {(0, 1)} and {tuple(sorted(o[2:])) for o in orders} == {(2, 3, 4)}
    assert len(numbers.equivalent_orders(mol, ["C1", "P", "O1", "O2", "OX"])) == 1, "atoms that are not all named: the identity alone"


def test_pose_rmsd_takes_the_best_order_of_equivalent_atoms(tmp_path):
    rng = np.random.default_rng(0)
    site, lig = rng.normal(size=(6, 3)) * 5, rng.normal(size=(4, 3)) * 2 + 8
    ref = tmp_path / "ref.npz"
    np.savez(ref, site_idx=np.arange(6), site_ref=site, lig_idx=np.arange(6, 10), lig_ref=lig, perms=np.array([[0, 1, 2, 3], [1, 0, 2, 3]]))
    X = np.concatenate([site, lig])[None].repeat(2, 0)
    X[1, [6, 7]] = X[1, [7, 6]]  # the second structure names two equivalent atoms the other way round
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    X = X @ (q * np.sign(np.linalg.det(q))).T + 3.0
    assert np.allclose(numbers.pose_rmsd(X, ref), 0.0, atol=1e-9)
    soft = numbers.pose_rmsd(X, ref, softmin=0.1)
    assert (soft >= -1e-12).all() and (soft < 1e-3).all()
    shifted = X.copy()
    shifted[:, 6:] += np.array([0.0, 0.0, 2.0]) @ (q * np.sign(np.linalg.det(q))).T
    assert np.allclose(numbers.pose_rmsd(shifted, ref), 2.0, atol=1e-9)


def test_command_line_runs_a_stage(made_up, capsys):
    paths = made_up[0]
    from tps_cofolding_paper.eftu.driver import main

    main(["routes", "--analysis", str(paths.analysis), "--inputs", "ternary", "--planes", "trna"])
    assert "ternary-trna route:" in capsys.readouterr().out
    main(["chances", "--analysis", str(paths.analysis), "--inputs", "ternary"])
    assert (paths.eftu_plane_dir / "chances.json").is_file()
    with pytest.raises(SystemExit):
        main(["analyze", "--inputs", "unknown"])
