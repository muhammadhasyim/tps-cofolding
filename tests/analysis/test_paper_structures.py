"""The paper packages of the structure analyses: their tables, their folders, their drivers and command lines.

The drivers are run on the made-up target of ``structure_cases.py`` and on made-up tables. Where the fetched data
of chignolin are (``STRUCTURE_RUNS`` names the root of the run folders, with the dumped structures of the five
chignolin cells and the terminal ensembles of at least the independent and the OPES Explore cell;
``STRUCTURE_ANALYSIS`` a root of analysis products with the cell files and the landscape documents of chignolin),
the last tests rerun the public commands and compare their products with the digests of the stored products of
the paper; elsewhere they are skipped.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
from pathlib import Path

import numpy as np
import pytest

from tests.analysis import landscape_cases
from tests.analysis import structure_cases as cases
from tps_cofolding.analysis import plain_surface
from tps_cofolding_paper.landscapes import REGIONS, paper_targets
from tps_cofolding_paper.landscapes.targets import PaperCell, PaperTarget
from tps_cofolding_paper.settings import MissingPaperData, PaperPaths

gemmi = pytest.importorskip("gemmi")

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = Path(__file__).parent / "reference" / "structures"


def made_up_target(methods=tuple(cases.METHODS), name: str = cases.TARGET) -> PaperTarget:
    return PaperTarget(name=name, stored_name=name, cells=tuple(
        PaperCell(target=name, method=m, campaign="", stored_target=name, stored_method=m, archived_run=f"{cases.TARGET}/{m}",
                  analysed_round=cases.LAST_ROUND[m], n_samples=0) for m in methods))


# ------------------------------------------------------------------------------------------------- tables, folders
def test_every_target_of_the_landscapes_has_its_focus_and_core():
    from tps_cofolding_paper.structures import ATOMS, atoms_of

    stored = {t.stored_name for t in paper_targets(ROOT / "reproduce").values()}
    assert set(ATOMS) == stored
    assert atoms_of("chignolin") == ("all", "all") and atoms_of("rnp_8cjg_uv3") == ("ligand+near:6", "near:12")
    assert atoms_of("p38_apo") == ((25, 40), (110, 300)) and atoms_of("cryptic")[0] == "protein_ca"
    with pytest.raises(KeyError):
        atoms_of("unknown")


def test_folders_of_the_structure_products(tmp_path):
    p = PaperPaths(analysis=tmp_path, runs=tmp_path / "runs")
    assert p.structure("chignolin", "S1") == tmp_path / "landscape_states/structures/chignolin_S1.cif"
    assert p.structures_document("chignolin_mis") == tmp_path / "landscape_states/chignolin_mis_structures.json"
    assert p.chignolin_misfold_dir == tmp_path / "chignolin_misfold" and p.runs_n_poses_dir == tmp_path / "runs_n_poses"
    assert p.handedness_dir == tmp_path / "handedness"
    assert p.relative_to_analysis(p.structure("a", "S1")) == "landscape_states/structures/a_S1.cif"
    assert p.relative_to_analysis(Path("/elsewhere/x.cif")) == "/elsewhere/x.cif"
    assert p.tree_run("eftu_cells", "eftu_aurodox") == tmp_path / "runs/eftu_switch_af3/eftu_aurodox/iid"
    assert PaperPaths.from_env(chignolin_misfold="elsewhere").chignolin_misfold == "elsewhere"
    with pytest.raises(MissingPaperData):
        _ = PaperPaths().handedness_dir


@pytest.mark.parametrize("package, stages", [("structures", None), ("chignolin_misfold", "mark"), ("runs_n_poses", "spread"),
                                             ("handedness", "census")])
def test_command_lines(package, stages, capsys):
    import importlib

    main = importlib.import_module(f"tps_cofolding_paper.{package}.driver").main
    with pytest.raises(SystemExit) as stop:
        main(["--help"])
    assert stop.value.code == 0
    text = capsys.readouterr().out
    assert "--runs" in text and "--analysis" in text and "--reproduce" in text
    with pytest.raises(SystemExit) as stop:  # a stage that does not exist, or no target
        main(["no-such-stage"] if stages else [])
    assert stop.value.code == 2


# ------------------------------------------------------------------------------------------ structures of the marks
@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    root = tmp_path_factory.mktemp("paper_structures")
    cases.write_runs(root / "runs")
    paths = PaperPaths(runs=root / "runs", analysis=root / "analysis", data=root / "data")
    cases.write_document(paths.landscape_dir)
    cases.write_training_pockets(root / "data")
    return paths


def test_pick_writes_structures_and_their_document(tree, monkeypatch):
    from tps_cofolding_paper.structures import pick, tables

    monkeypatch.setitem(tables.ATOMS, cases.TARGET, (cases.FOCUS, cases.CORE))
    lines = []
    res, picked, cells = pick(made_up_target(), tree, log=lines.append)
    ref = json.loads((REFERENCE / "pick_synthetic.json").read_text())
    stored = json.loads(tree.structures_document(cases.TARGET).read_text())
    assert stored == json.loads(json.dumps(res, default=float)) and stored["r_pick_bins"] == 2.0 and stored["reading"] == "pooled"
    assert [m["key"] for m in stored["marks"]] == [m["key"] for m in ref["marks"]]
    for got, want in zip(stored["marks"], ref["marks"]):
        if "ident" not in want:
            assert got["n"] == 0 and "cif" not in got
            continue
        assert (got["method"], got["ident"]["row"], got["n"]) == (want["method"], want["ident"]["row"], want["n"])
        assert got["ident"]["cell"] == f"{cases.TARGET}/{got['method']}"  # the run as the table of cells names it
        assert got["cif"] == f"landscape_states/structures/{cases.TARGET}_{got['key']}.cif" and (tree.analysis / got["cif"]).is_file()
        assert tree.find_structure(got["cif"]) == tree.analysis / got["cif"]  # as the adiabatic mapping looks it up
        if gemmi.__version__ == ref["gemmi"]:
            assert hashlib.sha256((tree.analysis / got["cif"]).read_bytes()).hexdigest() == ref["sha256"][f"{cases.TARGET}_{got['key']}"]
    assert sum("draws within" in line for line in lines) == 5


def test_pick_leaves_out_a_cell_without_an_ensemble_or_without_the_plane(tree, monkeypatch, tmp_path):
    from tps_cofolding_paper.structures import ensemble_cells, pick, tables

    monkeypatch.setitem(tables.ATOMS, cases.TARGET, (cases.FOCUS, cases.CORE))
    runs = tmp_path / "runs"
    cases.write_runs(runs, methods=("composite_metad",))
    paths = tree.with_(runs=runs, analysis=tmp_path / "analysis")
    cases.write_document(paths.landscape_dir)
    lines = []
    res, _picked, cells = pick(made_up_target(), paths, log=lines.append)
    assert [c.method for c in cells] == ["composite_metad"] and sum("no terminal ensemble" in line for line in lines) == 2
    ref = json.loads((REFERENCE / "one_cell_synthetic.json").read_text())
    assert [(m.get("method"), m.get("ident", {}).get("row"), m.get("same_as")) for m in res["marks"]] == \
        [(m.get("method"), m.get("ident", {}).get("row"), m.get("same_as")) for m in ref["marks"]]
    assert next(m for m in res["marks"] if m["key"] == "S3")["same_as"] == "S1"
    doc = dict(cases.document(("composite_metad",)), cv_x="not_stored")
    lines.clear()
    assert ensemble_cells(made_up_target(), doc, paths, lines.append) == [] and "lacks not_stored" in lines[0]


# ----------------------------------------------------------------------------------------------------- chignolin
def test_chignolin_regions_and_grids():
    from tps_cofolding_paper.chignolin_misfold import tables as T

    assert [T.region(*p) for p in ((6.4, 2.8), (3.1, 6.6), (4.9, 6.7), (6.6, 5.4), (15.0, 18.0), (8.0, 8.0))] == \
        ["native", "Gly7-bonded", "state 2", "flat land", "open", "other"]
    assert T.region(3.1, 3.4) == "native"  # the Thr8 bond decides first
    x, y = np.array([3.4, 3.6, 3.4, 9.5, 9.5]), np.array([4.6, 4.6, 4.4, 9.5, 8.9])
    assert T.misfolded(x, y).tolist() == [True, False, False, False, False] and T.open_chain(x, y).tolist() == [False] * 3 + [True, False]
    assert len(T.SECTION_X_EDGES) == 41 and len(T.SECTION_RING_EDGES) == 89 and T.SECTION_X_EDGES[1] - T.SECTION_X_EDGES[0] == 0.125
    assert T.RING_NAMES[:3] == ("d_asp3n_gly7o", "ring_dist", "d_asp3n_thr8o") and len(T.RING_COLUMNS) == len(T.RING_NAMES)
    assert set(T.RINGS) == {2, 9} and all(len(v) == 6 for v in T.RINGS.values())
    cells = paper_targets(ROOT / "reproduce")[T.TARGET].cells
    assert [c.stored_method for c in cells if not c.independent] == list(T.BIASED) and set(T.MARK_READINGS) <= {c.stored_method for c in cells}


def test_region_chances_fall_back_on_the_cell_file(tmp_path):
    from tps_cofolding_paper.chignolin_misfold import region_chances

    p = PaperPaths(analysis=tmp_path)
    cv = np.full((1000, 4), 6.0, dtype=np.float32)
    cv[:3, 0], cv[:3, 1] = 3.0, 6.5  # misfolded
    cv[3:8, :2] = 9.5  # open
    p.cell_dir.mkdir(parents=True)
    np.savez(p.cell_file("chignolin", "iid"), cv=cv, names=np.array(["d_asp3n_gly7o", "d_asp3n_thr8o", "rg", "end_to_end"]))
    c = region_chances(p)
    assert (c["misfolded"]["n_in"], c["open"]["n_in"], c["open"]["n"]) == (3, 5, 1000) and c["open"]["chance"] == 0.005
    assert c["misfolded"]["source"] == "draws of the cell file"


def test_ring_cells_keep_the_rows_with_a_weight(tmp_path):
    from tps_cofolding_paper.chignolin_misfold import ring_cells
    from tps_cofolding_paper.chignolin_misfold import tables as T
    from tps_cofolding_paper.landscapes import read_cell_file

    p = PaperPaths(analysis=tmp_path)
    p.chignolin_misfold_dir.mkdir()
    rng = np.random.default_rng(1)
    n = 50
    table = {k: rng.uniform(3, 9, n).astype(np.float32) for k in T.RING_COLUMNS}
    lw = rng.normal(size=n)
    lw[:10] = np.nan
    np.savez(p.chignolin_misfold_dir / "samples_opes_metad.npz", lw=lw, step=np.arange(n), walker=np.zeros(n, dtype=np.int16),
             estimator="{}", **table)
    lines = []
    (f,) = ring_cells(p, log=lines.append)
    assert f == tmp_path / "chignolin_misfold/landscape/cells/chignolin_ring__opes_metad.npz" and sum("no table" in x for x in lines) == 4
    cell = read_cell_file(f, "opes_metad")
    assert cell.n == 40 and (cell.cv_x, cell.cv_y) == T.RING_PLANE
    assert np.allclose(cell.xy, np.column_stack([table["N3_O7"], table["ring_dist"]])[10:])


# ------------------------------------------------------------------------------------------------- Runs N' Poses
def test_final_states_of_the_runs_n_poses_complexes():
    from tps_cofolding_paper.runs_n_poses import FINAL_STATES, TARGETS, final_states

    targets = paper_targets(ROOT / "reproduce")
    assert all(targets[t].single_method for t in TARGETS) and set(FINAL_STATES) == {targets["rnp_8a3a"].stored_name}
    doc = {"states": [{"id": k, "xy": [0.1 * k, float(k)], "F": float(k)} for k in (1, 2, 3, 4, 5)]}
    out = final_states("rnp_8a3a_kyr", doc, lambda xy: 10.0 + xy[1], {})
    assert [(s["key"], s["state"], s["F"], s["levels"]) for s in out] == [("S1", "1", 0.0, ["S2", "S3"]), ("S4", "2", 14.0, [])]
    out = final_states("rnp_8cjg_uv3", doc, lambda xy: 0.0, {(1, 2): (-0.5, 0.25), (1, 3): (-0.5, -4.0)})
    assert [(s["state"], s["F"]) for s in out] == [("1", 0.5), ("2", 2.25), ("3", 0.0), ("4", 4.0), ("5", 5.0)]


def test_scores_and_spread_of_a_made_up_complex(tree, tmp_path):
    from tps_cofolding_paper.runs_n_poses import scores, spread

    target = made_up_target(("composite_metad",))
    lines = []
    table = scores(target, tree, log=lines.append)
    ref = dict(np.load(REFERENCE / "spreading_synthetic.npz"))
    stored = dict(np.load(tree.runs_n_poses_dir / f"{cases.TARGET}_scores.npz"))
    assert set(stored) == set(table) == ({k[7:] for k in ref if k.startswith("scores_")} - {"dmin", "rid"}) | {"w"}
    assert np.array_equal(stored["w"], np.load(tree.run_dir(target.cells[0].archived_run) / "tps_terminal_ensemble.npz")["weights"])
    for key in ("x_hard", "y", "q_hard", "n_hard", "step", "shape_ref", "q_soft_0.25", "x_soft_0.5"):
        assert np.allclose(stored[key], ref[f"scores_{key}"], rtol=1e-6, atol=1e-6, equal_nan=True), key
    assert "recomputed coverage equals the stored column" in lines[0]
    # the spread stage on a made-up landscape of a score with levels: a document, its surface and a table
    s = cases.score_samples()
    name = "rnp_8a3a_kyr"
    paths = PaperPaths(analysis=tmp_path)
    paths.landscape_dir.mkdir()
    w = s["w"] / np.nansum(s["w"])
    F0 = plain_surface(s["x"], s["y"], w, s["xe"], s["ye"])
    np.savez(paths.surface(name), xe=s["xe"], ye=s["ye"], F=F0)
    states = [{"id": k, "xy": xy, "F": f} for k, xy, f in ((1, [0.85, 0.3], 0.0), (2, [0.77, 0.3], 1.2), (3, [0.69, 0.35], 3.0), (4, [0.5, 2.0], 5.0))]
    edge = {"from": 1, "to": 2, "valid": True, "string_xy": [[0.85 - 0.01 * i, 0.3] for i in range(9)], "F": [0.0, 0.5, 1.5, 2.5, None, 2.6, 1.9, 1.4, 1.2]}
    paths.document(name).write_text(json.dumps({"cv_x": "score", "cv_y": "rmsd", "states": states, "edges": [edge]}))
    tbl = {"x_hard": s["x"], "y": s["y"], "w": s["w"], "step": s["step"]}
    out = spread(made_up_target(("composite_metad",), name), paths, table_=tbl, log=lambda m: None)
    assert len(out["minima"]) < len(out["stored_minima"]) and out["edges"] == []  # the levels merge; no string is kept
    assert [(st["key"], st["state"]) for st in out["states"]] == [("S1", "1"), ("S4", "2")] and out["states"][1]["F"] > 3
    written = json.loads((paths.runs_n_poses_dir / f"{name}_spread.json").read_text())
    assert written["minima"] == out["minima"] and np.array_equal(np.load(paths.runs_n_poses_dir / f"{name}_spread_surface.npz")["F"], out["surface"]["F"], equal_nan=True)
    # a complex that is not in the table of final states keeps its states and strings; the profile moves with the surface
    other = "rnp_8cjg_uv3"
    np.savez(paths.surface(other), xe=s["xe"], ye=s["ye"], F=F0)
    paths.document(other).write_text(json.dumps({"cv_x": "score", "cv_y": "rmsd", "states": states, "edges": [edge]}))
    out = spread(made_up_target(("composite_metad",), other), paths, table_=tbl, write=False, log=lambda m: None)
    (e,) = out["edges"]
    assert e["F"][4] is None and e["F_stored"] == edge["F"] and out["profile_change_max"] == e["change_max"] > 0.5
    assert [st["state"] for st in out["states"]] == ["1", "2", "3", "4"] and out["states"][3]["F"] == 5.0
    assert np.isclose(out["states"][1]["F"], max(1.2 + e["F"][-1] - 1.2, 0.0))


# ----------------------------------------------------------------------------------------------------- handedness
def test_tables_of_the_handedness_audits():
    from tps_cofolding_paper.handedness import AURODOX, CENSUS
    from tps_cofolding_paper.handedness.driver import bands_cv

    assert AURODOX["ligand"] == "MAU" and AURODOX["stride"] == 25 and AURODOX["method"] == "iid"
    assert set(CENSUS) == {"rnp_8cjg", "rnp_8c3u"} and {c["centre"] for c in CENSUS.values()} == {"C02", "C10"}
    bands = {t: [(r.name.split()[-1], r.low, r.high) for r in REGIONS if r.target == t and r.name.startswith("state ")] for t in CENSUS}
    assert bands["rnp_8cjg"] == [("1", -np.inf, 3.82), ("2", 3.82, np.inf)]
    assert bands["rnp_8c3u"] == [("2", -np.inf, 22.55), ("1", 22.55, 26.75), ("3", 26.75, np.inf)]
    assert bands_cv("rnp_8cjg") == bands_cv("rnp_8c3u") == "ligand_rmsd_xtal"


def test_census_driver_on_the_made_up_target(tree, monkeypatch):
    from tps_cofolding_paper import handedness
    from tps_cofolding_paper.handedness import driver
    from tps_cofolding_paper.landscapes import Region
    from tps_cofolding_paper.structures import pick, tables

    monkeypatch.setitem(tables.ATOMS, cases.TARGET, (cases.FOCUS, cases.CORE))
    target = made_up_target(("composite_metad",))
    paths = tree.with_(analysis=tree.analysis.parent / "one_cell")
    cases.write_document(paths.landscape_dir, ("composite_metad",))
    pick(target, paths, log=lambda m: None)
    monkeypatch.setitem(handedness.CENSUS, cases.TARGET, {"centre": cases.CENTRE, "reference": "S", "state_1": "R"})
    monkeypatch.setattr(driver, "paper_targets", lambda reproduce: {cases.TARGET: target})
    monkeypatch.setattr(driver, "REGIONS", tuple(Region(cases.TARGET, f"state {n}", "ligand_rmsd_xtal", low=lo, high=hi) for n, lo, hi in cases.BANDS))
    out = driver.census(paths, targets=[cases.TARGET], log=lambda m: None)
    want = json.loads((REFERENCE / "one_cell_synthetic.json").read_text())["census"]
    got = json.loads((paths.handedness_dir / "census.json").read_text())[cases.TARGET]
    assert got == json.loads(json.dumps(out[cases.TARGET])) and got["neighbours"] == want["neighbours"] and got["samples"] == want["samples"]
    for state, s in want["states"].items():
        assert got["states"][state]["n"] == s["n"] and np.isclose(got["states"][state]["chance_R"], s["chance_R"], rtol=1e-10)


def test_aurodox_driver_on_a_made_up_ligand(tmp_path):
    Chem = pytest.importorskip("rdkit.Chem")
    from tps_cofolding_paper.handedness import AURODOX, aurodox, ligand_of

    ref = json.loads((REFERENCE / "handedness_synthetic.json").read_text())
    mol = Chem.MolFromMolBlock(ref["molblock"])
    for at, name in zip(mol.GetAtoms(), ref["names"]):
        at.SetProp("name", name)
    Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)
    mols = tmp_path / "mols"
    mols.mkdir()
    (mols / "MAU.pkl").write_bytes(pickle.dumps(mol))
    # a dumped structure: two protein atoms, then the ligand with its atoms in another order than the component's
    names = ref["names"]
    order = list(reversed(range(len(names))))
    variants = list(ref["variants"].values())
    st = gemmi.Structure()
    model = gemmi.Model("1")
    for chain_name, res_name, atoms in (("A", "GLY", ["N", "CA"]), ("B", "MAU", [names[i] for i in order])):
        chain, res = gemmi.Chain(chain_name), gemmi.Residue()
        res.name, res.seqid = res_name, gemmi.SeqId(1, " ")
        for k, a in enumerate(atoms):
            at = gemmi.Atom()
            at.name, at.element, at.pos = a, gemmi.Element("C"), gemmi.Position(float(k), 0.0, 0.0)
            res.add_atom(at)
        chain.add_residue(res)
        model.add_chain(chain)
    st.add_model(model)
    st.setup_entities()
    paths = PaperPaths(runs=tmp_path / "runs", analysis=tmp_path / "analysis", data=tmp_path / "data", boltz_mols=mols)
    run = paths.tree_run("eftu_cells", AURODOX["target"], AURODOX["method"])
    (run / "checkpoints/step_000000000001/structures").mkdir(parents=True)
    st.make_mmcif_document().write_file(str(run / "checkpoints/step_000000000001/structures/r000_w000.cif"))
    coords = np.zeros((len(variants), 2 + len(names) + 3, 3), dtype=np.float32)
    for k, v in enumerate(variants):
        coords[k, 2:2 + len(names)] = np.array(v["xyz"])[order]
    np.savez(run / "tps_terminal_ensemble.npz", coords=coords, cv_names=np.array(["x"]), sample_cvs=np.zeros((len(variants), 1), dtype=np.float32),
             sample_times=np.arange(1.0, len(variants) + 1))
    xtal = paths.xtal_ref(*AURODOX["reference"])
    xtal.parent.mkdir(parents=True)
    np.savez(xtal, lig_ref=np.array(ref["variants"]["reference"]["xyz"])[order])
    at, got_names, _x = ligand_of(run / "checkpoints/step_000000000001/structures/r000_w000.cif", "MAU")
    assert at == list(range(2, 2 + len(names))) and got_names == [names[i] for i in order]
    res = aurodox(paths, stride=1, log=lambda m: None)
    assert res["centres"] == [c[1] for c in ref["centres"]] and res["bonds"] == [b[4] for b in ref["bonds"]]
    assert res["draws"] == {"frames": len(variants), "stored": len(variants), "step": 1} and res["crystal_matches_ccd_centres"] == "3/3"
    counts = np.bincount([len(v["centres"]) for v in variants], minlength=4).tolist()
    assert res["per_draw_centres"] == counts and res["median_centres"] == float(np.median([len(v["centres"]) for v in variants]))
    for j, c in enumerate(res["centres"]):
        assert np.isclose(res["centre_mirrored"][c], np.mean([c in v["centres"] for v in variants]))
    assert np.isclose(res["any_mirrored"], np.mean([bool(v["centres"] or v["bonds"]) for v in variants])) and res["states"] == {}
    assert json.loads((paths.handedness_dir / "aurodox.json").read_text())["per_draw_bonds"] == res["per_draw_bonds"]
    assert aurodox(paths, stride=2, write=False, log=lambda m: None)["draws"]["frames"] == (len(variants) + 1) // 2
    with pytest.raises(MissingPaperData):
        aurodox(paths.with_(boltz_mols=None), write=False)


# --------------------------------------------------------------- the public commands where the fetched data are
def fetched() -> PaperPaths:
    runs, analysis = os.environ.get("STRUCTURE_RUNS"), os.environ.get("STRUCTURE_ANALYSIS")
    if not runs or not analysis:
        pytest.skip("set STRUCTURE_RUNS and STRUCTURE_ANALYSIS to the fetched chignolin runs and their analysis products")
    return PaperPaths(runs=Path(runs), analysis=Path(analysis), reproduce=ROOT / "reproduce")


@pytest.mark.slow
def test_chignolin_products_of_the_public_commands_are_the_stored_ones(tmp_path):
    """Structures, the mark and the continued string from the fetched runs, against digests of the paper's products."""
    from tps_cofolding_paper.chignolin_misfold import dumped_features, misfold_mark, region_chances
    from tps_cofolding_paper.structures import pick

    source = fetched()
    R = json.loads((REFERENCE / "real_data_comparison.json").read_text())
    paths = source.with_(analysis=tmp_path, cells=str(source.cell_dir))
    paths.landscape_dir.mkdir()
    for f in source.landscape_dir.glob("chignolin*"):
        if f.is_file() and "_mis" not in f.name and "structures" not in f.name:
            (paths.landscape_dir / f.name).symlink_to(f)
    assert landscape_cases.canonical_digest(json.loads(paths.document("chignolin").read_text())) == R["chignolin_mark"]["digests"]["chignolin"]
    target = paper_targets(ROOT / "reproduce")["chignolin"]
    res, _picked, cells = pick(target, paths, log=lambda m: None)
    want = R["pick"]["chignolin"]["sha256"]
    have = {c.method for c in cells}
    for m in res["marks"]:
        if m.get("method") in have and (have == {"iid", "opes_explore"} or m["key"] in R["pick"]["chignolin"]["files_equal_stored"]):
            assert hashlib.sha256((tmp_path / m["cif"]).read_bytes()).hexdigest() == want[f"chignolin_{m['key']}"], m["key"]
    features = dumped_features(paths, log=lambda m: None)
    assert len(features) == 5403 and int((features.region == "Gly7-bonded").sum()) == 43
    out = misfold_mark(paths, features, log=lambda m: None)
    digests = R["chignolin_mark"]["digests"]
    assert landscape_cases.canonical_digest(json.loads(paths.document("chignolin_mis").read_text())) == digests["chignolin_mis"]
    assert hashlib.sha256(paths.structure("chignolin", "M").read_bytes()).hexdigest() == digests["chignolin_M"]
    mark = next(m for m in out["structures"]["marks"] if m["key"] == "M")
    assert mark["n"] == 43 and mark["cif"] == "landscape_states/structures/chignolin_M.cif" and len(out["structures"]["marks"]) == len(res["marks"]) + 1
    c = region_chances(paths)
    assert (c["misfolded"]["n_in"], c["open"]["n_in"], c["misfolded"]["n"]) == (2, 5, 1443000)  # 0.00014% and 0.00035%
