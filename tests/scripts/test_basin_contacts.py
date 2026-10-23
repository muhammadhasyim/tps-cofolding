"""basin_contacts on a tiny synthetic complex: Ser1-Asp2-Lys3 and a four-atom ligand (ethanolamine, ``LGX``).

Checks hydrogen-bond, contact, salt-bridge and coordination detection, the selection grammar and named features,
the weighted statistics, and one end-to-end pass over two synthetic basins written as dumps (npz + mmCIF).
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

gemmi = pytest.importorskip("gemmi")
pytest.importorskip("scipy")

from scripts.progress_report import basin_contacts as bc  # noqa: E402

# residue -> atoms (name, element, xyz); residues sit 10 A apart along x
RESIDUES = {
    (1, "SER"): [("N", "N", (0.0, 0.0, 0.0)), ("CA", "C", (1.5, 0.0, 0.0)), ("C", "C", (2.0, 1.4, 0.0)), ("O", "O", (1.4, 2.4, 0.0)),
                 ("CB", "C", (2.0, -1.0, 1.0)), ("OG", "O", (3.0, -1.5, 1.5))],
    (2, "ASP"): [("N", "N", (10.0, 0.0, 0.0)), ("CA", "C", (11.5, 0.0, 0.0)), ("C", "C", (12.0, 1.4, 0.0)), ("O", "O", (11.4, 2.4, 0.0)),
                 ("CB", "C", (12.0, -1.0, 1.0)), ("CG", "C", (13.0, -1.5, 1.8)), ("OD1", "O", (14.0, -1.0, 2.2)), ("OD2", "O", (13.0, -2.6, 2.3))],
    (3, "LYS"): [("N", "N", (20.0, 0.0, 0.0)), ("CA", "C", (21.5, 0.0, 0.0)), ("C", "C", (22.0, 1.4, 0.0)), ("O", "O", (21.4, 2.4, 0.0)),
                 ("CB", "C", (22.0, -1.0, 1.0)), ("CG", "C", (23.0, -1.5, 1.8)), ("CD", "C", (24.0, -1.0, 2.6)), ("CE", "C", (25.0, -1.8, 3.2)),
                 ("NZ", "N", (26.0, -1.4, 4.0))],
}
LIGAND = [("N1", "N", (0.0, 0.0, 0.0)), ("C1", "C", (1.47, 0.0, 0.0)), ("C2", "C", (2.0, 1.4, 0.0)), ("O1", "O", (3.4, 1.4, 0.0))]
FAR = np.array([0.0, 40.0, 0.0])


def _write_cif(path: Path, coords: np.ndarray | None = None, ion: bool = False) -> Path:
    st = gemmi.Structure()
    st.name = "syn"
    model = gemmi.Model("1")
    chains = [("A", [(num, name, atoms) for (num, name), atoms in RESIDUES.items()]), ("B", [(1, "LGX", LIGAND)])]
    if ion:
        chains.append(("C", [(1, "MG", [("MG", "Mg", (0.0, 0.0, 0.0))])]))
    k = 0
    for cname, residues in chains:
        ch = gemmi.Chain(cname)
        for num, name, atoms in residues:
            r = gemmi.Residue()
            r.name = name
            r.seqid = gemmi.SeqId(num, " ")
            r.het_flag = "A" if cname == "A" else "H"
            for an, el, xyz in atoms:
                a = gemmi.Atom()
                a.name = an
                a.element = gemmi.Element(el)
                p = coords[k] if coords is not None else xyz
                a.pos = gemmi.Position(*map(float, p))
                r.add_atom(a)
                k += 1
            ch.add_residue(r)
        model.add_chain(ch)
    st.add_model(model)
    st.setup_entities()
    st.make_mmcif_document().write_file(str(path))
    return path


def _base_coords(ion: bool = False) -> np.ndarray:
    xyz = [a[2] for atoms in RESIDUES.values() for a in atoms] + [a[2] for a in LIGAND]
    if ion:
        xyz.append((0.0, 0.0, 0.0))
    x = np.array(xyz, dtype=float)
    return x


def _mols_dir(tmp_path: Path) -> Path:
    from rdkit import Chem

    d = tmp_path / "mols"
    d.mkdir()
    mol = Chem.MolFromSmiles("NCCO")
    for a, nm in zip(mol.GetAtoms(), ("N1", "C1", "C2", "O1")):
        a.SetProp("name", nm)
    Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)
    (d / "LGX.pkl").write_bytes(pickle.dumps(mol))
    return d


@pytest.fixture()
def system(tmp_path):
    cif = _write_cif(tmp_path / "r000_w000.cif")
    topo = bc.read_topology(cif)
    return topo, _mols_dir(tmp_path)


def _idx(topo, resname, atom):
    for i in range(topo.n):
        if topo.resname[i] == resname and topo.name[i] == atom:
            return i
    raise KeyError((resname, atom))


def _place(x: np.ndarray, topo, resname: str, atom: str, target: np.ndarray) -> np.ndarray:
    """Translate the whole residue ``resname`` rigidly so that ``atom`` lands on ``target``."""
    x = x.copy()
    rows = np.array([i for i in range(topo.n) if topo.resname[i] == resname])
    x[rows] += target - x[_idx(topo, resname, atom)]
    return x


def frames(topo):
    """A: ligand amine 2.9 A from Ser OG, Lys NZ 3.0 A from Asp OD2. B: everything apart. C: amine 3.0 A from Asp OD1."""
    x0 = _base_coords()
    lig = np.array([i for i in range(topo.n) if topo.resname[i] == "LGX"])
    a = _place(x0, topo, "LGX", "N1", x0[_idx(topo, "SER", "OG")] + np.array([0.0, 0.0, 2.9]))
    a = _place(a, topo, "LYS", "NZ", x0[_idx(topo, "ASP", "OD2")] + np.array([0.0, -3.0, 0.0]))
    b = x0.copy()
    b[lig] += FAR
    c = _place(x0, topo, "LGX", "N1", x0[_idx(topo, "ASP", "OD1")] + np.array([3.0, 0.0, 0.0]))
    return np.stack([a, b, c])


def test_topology_kinds(system):
    topo, _ = system
    kinds = {r["resname"]: r["kind"] for r in topo.residues}
    assert kinds == {"SER": "protein", "ASP": "protein", "LYS": "protein", "LGX": "ligand"}
    assert topo.n == sum(len(v) for v in RESIDUES.values()) + len(LIGAND)


def test_ligand_chemistry_from_ccd_and_fallback(system, tmp_path):
    _topo, mols = system
    chem = bc.ligand_chemistry("LGX", ["N1", "C1", "C2", "O1"], ["N", "C", "C", "O"], mols)
    assert {"N1", "O1"} <= chem["donors"] and "O1" in chem["acceptors"]
    assert any(v == ["N1"] for v in chem["cations"].values()) and not chem["anions"]
    fb = bc.ligand_chemistry("LGX", ["N1", "C1", "C2", "O1"], ["N", "C", "C", "O"], tmp_path / "nothing")
    assert fb["source"] == "elements" and fb["donors"] == fb["acceptors"] == {"N1", "O1"} and not fb["cations"]


def test_hbond_contact_saltbridge_detection(system):
    topo, mols = system
    X = frames(topo)
    vals, info, skipped, _ex = bc.extract(topo, X, mols_dir=mols)
    assert vals["hbond LGX:N1 – Ser1:OG"].tolist() == [1.0, 0.0, 0.0]
    assert vals["contact LGX – Ser1"].tolist() == [1.0, 0.0, 0.0]
    assert vals["saltbridge LGX:N1 – Asp2"].tolist() == [0.0, 0.0, 1.0]
    assert vals["hbond LGX:N1 – Asp2:OD*"].tolist() == [0.0, 0.0, 1.0]  # OD1 and OD2 share one label
    assert vals["saltbridge Lys3 – Asp2"].tolist() == [1.0, 0.0, 0.0]
    assert vals["hbond Asp2:OD* – Lys3:NZ"].tolist() == [1.0, 0.0, 0.0]
    assert info["saltbridge Lys3 – Asp2"]["scope"] == "protein" and info["hbond LGX:N1 – Ser1:OG"]["scope"] == "ligand"
    # the ligand's closest approach to Ser1 is computed in every frame, not only where it is under 6 A
    d = vals["mindist LGX – Ser1"]
    assert d[0] == pytest.approx(2.9, abs=1e-6) and d[1] > 30.0
    assert not skipped


def test_heavy_atom_angle_rejects_a_bad_geometry(system):
    topo, mols = system
    x = frames(topo)[:1].copy()
    # put the ligand amine 3.0 A from Ser OG but on the CB side: CB-OG...N1 = 30 degrees
    og, cb = x[0, _idx(topo, "SER", "OG")], x[0, _idx(topo, "SER", "CB")]
    u = (cb - og) / np.linalg.norm(cb - og)
    v = np.cross(u, [0.0, 0.0, 1.0])
    v /= np.linalg.norm(v)
    x[0] = _place(x[0], topo, "LGX", "N1", og + 3.0 * (math.cos(math.radians(30)) * u + math.sin(math.radians(30)) * v))
    plain, _i, _s, _e = bc.extract(topo, x, mols_dir=mols)
    strict, _i, _s, _e = bc.extract(topo, x, mols_dir=mols, hbond_angle=90.0)
    assert plain.get("hbond LGX:N1 – Ser1:OG", [0])[0] == 1.0
    assert strict.get("hbond LGX:N1 – Ser1:OG", np.zeros(1))[0] == 0.0


def test_metal_coordination(tmp_path):
    cif = _write_cif(tmp_path / "ion.cif", ion=True)
    topo = bc.read_topology(cif)
    assert {r["resname"]: r["kind"] for r in topo.residues}["MG"] == "ion"
    x = _base_coords(ion=True)
    x[-1] = x[_idx(topo, "ASP", "OD1")] + np.array([0.0, 0.0, 2.1])
    lig = np.array([i for i in range(topo.n) if topo.resname[i] == "LGX"])
    x[lig] += FAR
    vals, *_ = bc.extract(topo, x[None], mols_dir=tmp_path / "none")
    assert vals["coord MG:MG – Asp2:OD*"].tolist() == [1.0]


def test_selection_grammar_and_named_features(system):
    topo, mols = system
    off = 100  # numbering = model + 100
    assert [topo.name[i] for i in bc.select_atoms("101:OG", topo, off)] == ["OG"]
    assert len(bc.select_atoms("101-103:CA", topo, off)) == 3
    assert sorted(topo.name[i] for i in bc.select_atoms("102:OD*", topo, off)) == ["OD1", "OD2"]
    assert len(bc.select_atoms("LIGAND:*", topo, off)) == 4 and len(bc.select_atoms("LGX:N*,O*", topo, off)) == 2
    assert len(bc.select_atoms("101:OG", topo, 0)) == 0  # wrong numbering -> empty
    X = frames(topo)
    spec = {
        "amine_ser": {"kind": "hbond", "sel": ["101:OG", "LGX:N1"]},
        "amine_ser_d": {"kind": "mindist", "sel": ["101:OG", "LGX:N1"]},
        "lig_torsion": {"kind": "dihedral", "sel": ["LGX:N1", "LGX:C1", "LGX:C2", "LGX:O1"]},
        "absent": {"kind": "distance", "sel": ["999:CA", "101:CA"]},
    }
    vals, info, skipped = bc.named_features(spec, topo, X, off)
    assert vals["amine_ser"].tolist() == [1.0, 0.0, 0.0]
    assert vals["amine_ser_d"][0] == pytest.approx(2.9, abs=1e-6)
    assert info["lig_torsion"]["type"] == "circular" and abs(abs(vals["lig_torsion"][0]) - 180.0) < 1e-6  # planar zig-zag: trans
    assert "absent" in skipped


def test_dihedral_and_angle():
    p = [np.array([[1.0, 0, 0]]), np.array([[0.0, 0, 0]]), np.array([[0.0, 1, 0]])]
    assert bc.dihedral(*p, np.array([[-1.0, 1, 0]]))[0] == pytest.approx(180.0)
    assert abs(bc.dihedral(*p, np.array([[0.0, 1, 1]]))[0]) == pytest.approx(90.0)
    assert bc.angle(*p)[0] == pytest.approx(90.0)
    assert bc.angle(p[0], p[1], np.array([[1.0, 1, 0]]))[0] == pytest.approx(45.0)


def test_weighted_statistics():
    rng = np.random.default_rng(0)
    V = np.array([[1.0, 1.0, 170.0], [0.0, 2.0, -170.0], [1.0, 3.0, 170.0], [1.0, np.nan, -170.0]])
    w = np.array([1.0, 2.0, 1.0, 0.0])
    s = bc.basin_stats(V, w, ["binary", "linear", "circular"], rng, n_boot=200)
    assert s[0]["mean"] == pytest.approx(2.0 / 4.0)
    assert s[0]["ess"] == pytest.approx(16.0 / 6.0)
    assert s[0]["n"] == 4 and s[0]["n_true"] == 3 and s[0]["se"] > 0
    assert s[1]["mean"] == pytest.approx((1 + 4 + 3) / 4.0) and s[1]["n"] == 3  # the NaN row is left out
    assert abs(bc._wrap(np.array(s[2]["mean"] - 180.0))) < 1e-6  # circular mean of 170 and -170 is 180, not 0
    # bootstrap SE of a weighted occupancy against the binomial value
    n, p = 2000, 0.3
    x = (rng.random(n) < p).astype(float)[:, None]
    s = bc.basin_stats(x, np.ones(n), ["binary"], rng, n_boot=400)[0]
    assert s["se"] == pytest.approx(math.sqrt(p * (1 - p) / n), rel=0.2)
    const = bc.basin_stats(np.ones((5, 1)), np.ones(5), ["binary"], rng)[0]
    assert const["se"] == 0.0 and const["mean"] == 1.0


def test_compare_thresholds():
    a, b = {"mean": 0.9, "se": 0.05}, {"mean": 0.1, "se": 0.05}
    c = bc.compare(a, b, "binary", "")
    assert c["delta"] == pytest.approx(0.8) and c["z"] == pytest.approx(0.8 / math.hypot(0.05, 0.05))
    assert bc.compare({"mean": 0.5, "se": 0.0}, {"mean": 0.45, "se": 0.0}, "binary", "") is None
    assert bc.compare({"mean": 175.0, "se": 1, "sd": 5}, {"mean": -175.0, "se": 1, "sd": 5}, "circular", "deg") is None  # 10 deg apart
    assert bc.compare({"mean": 3.0, "se": 0.1, "sd": 0.3}, {"mean": 6.0, "se": 0.1, "sd": 0.3}, "linear", "A")["delta"] == pytest.approx(-3.0)


def test_resolve_config_extends():
    cfg = {"templates": {"base": {"offset": 3, "features": {"a": {"kind": "distance"}, "b": {"kind": "mindist"}}}},
           "targets": {"t": {"extends": "base", "label": "T", "features": {"b": {"kind": "hbond"}, "c": {"kind": "angle"}}}}}
    r = bc.resolve_config(cfg, "t")
    assert r["offset"] == 3 and r["label"] == "T"
    assert {k: v["kind"] for k, v in r["features"].items()} == {"a": "distance", "b": "hbond", "c": "angle"}
    assert bc.resolve_config(cfg, "missing") is None


def test_end_to_end_two_basins(tmp_path, system):
    """Basin 1: the amine on Ser (frame A); basin 2: on Asp (frame C). The switch must top basin 2's list."""
    topo, mols = system
    A, _B, C = frames(topo)
    rng = np.random.default_rng(1)
    d = tmp_path / "cell" / "checkpoints" / "step_000000000250" / "structures"
    d.mkdir(parents=True)
    _write_cif(d / "r000_w000.cif", A)
    coords = np.stack([A + rng.normal(0, 0.02, A.shape) for _ in range(6)] + [C + rng.normal(0, 0.02, C.shape) for _ in range(4)]).astype(np.float32)
    np.savez(d / "all_walkers.npz", coords=coords, mc_step=np.full(10, 250), replica_idx=np.zeros(10, int), walker_idx=np.arange(10))
    rep2 = _write_cif(d / "r000_w006.cif", C)
    mem = lambda i, w: {"id": f"syn|iid|250|0|{i}", "method": "iid", "npz": str(d / "all_walkers.npz"), "row": i, "w": w,  # noqa: E731
                        "cif": str(d / f"r000_w{i:03d}.cif")}
    members = {1: [mem(i, 1.0 + i) for i in range(6)], 2: [mem(i, 1.0) for i in range(6, 10)]}
    entry = {"cv_x": "x", "cv_y": "y", "basins": [
        {"label": 1, "pop": 0.8, "fmin": 0.0, "centre": [0, 0], "rep": {"id": "syn|iid|250|0|0", "method": "iid", "cif": str(d / "r000_w000.cif")}},
        {"label": 2, "pop": 0.2, "fmin": 1.4, "centre": [1, 1], "rep": {"id": "syn|iid|250|0|6", "method": "iid", "cif": str(rep2)}}]}
    cfg = {"offset": 0, "label": "synthetic", "features": {"amine_asp": {"kind": "hbond", "sel": ["2:OD*", "LGX:N1"]}}}
    args = argparse.Namespace(members="all", max_per_basin=100, n_boot=100, switch_min=0.25, hbond_angle=None, mols_dir=mols)
    reps = [bc.rep_coords(b["rep"], "syn", topo) for b in entry["basins"]]
    assert all(r[0] is not None for r in reps)
    doc = bc.analyse_method("syn", "iid", entry, cfg, members, [0.75, 0.25], args, topo, reps, {"selection": "test"})
    b1, b2 = doc["basins"]
    assert b1["n_members"] == 6 and b2["n_members"] == 4
    assert b1["ess"] == pytest.approx(sum(1.0 + i for i in range(6)) ** 2 / sum((1.0 + i) ** 2 for i in range(6)), abs=0.1)
    f1 = b1["features"]["hbond LGX:N1 – Ser1:OG"]
    assert f1["mean"] == 1.0 and f1["rep_value"] == 1.0 and b2["features"]["hbond LGX:N1 – Ser1:OG"]["mean"] == 0.0
    top = {r["feature"]: r for r in b2["switching"]}
    assert top["hbond LGX:N1 – Ser1:OG"]["delta"] == -1.0 and top["saltbridge LGX:N1 – Asp2"]["delta"] == 1.0
    assert top["amine_asp"]["rep"] == 1.0 and top["amine_asp"]["rep_ref"] == 0.0
    assert b2["switching_ref"] == 1 and b1["switching_ref"] == 2
    json.dumps(doc)  # serialisable
    md = bc.summary_md("syn", [doc])
    assert "hbond LGX:N1 – Ser1:OG: 1.00 → 0.00" in md and "amine_asp" in md
