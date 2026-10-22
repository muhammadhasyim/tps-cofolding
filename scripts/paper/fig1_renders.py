#!/usr/bin/env python
"""Structure renders for Figure 1 in the case-study inset style (``inset_style``): ribbon cartoons (helices, strands
and loops from PyMOL's DSS on the full backbone) in sage with an ink outline over a pale halo, EF-Tu domain I (the
part that moves) in gold, and a grey ghost of the reference state where one is shown.

Structured frames are drawn from all atoms: the stored and the regenerated path terminals of the shooting move
(``shoot_full.npz``), the walker's three states (``chain.npz``), the crystal pair 1EXM / 1TUI and the model's
compact and open representatives (``paper_insets/structures``). A noisy frame of the generative path is not a chain
yet, so it is drawn as outlined Cα beads in the same colours, every such frame at one common size (its true size is
the noise level, hundreds of Å early on), so the cloud reads as condensing into the ribbon.

Each render is rotated into the principal axes of its reference before PyMOL sees it, so all frames of a panel are
seen from the same side. Writes ``outputs/analysis/fig1_realdata/renders/{name}.png`` (cropped, transparent).

    PYTHONPATH=src:. python scripts/paper/fig1_renders.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from scripts.progress_report import inset_style as st  # noqa: E402

DATA = REPO / "outputs/analysis/fig1_realdata/data"
OUT = REPO / "outputs/analysis/fig1_realdata/renders"
STRUCT = REPO / "outputs/analysis/paper_insets/structures"
CRYSTALS = {"1EXM": REPO / "data/external/pilot/1EXM.pdb",
            "1TUI": next((q for q in (REPO / "cache/rcsb/1TUI.cif", Path("/scratch/mh7373/tps-cofolding/cache/rcsb/1TUI.cif"))
                          if q.is_file()), REPO / "cache/rcsb/1TUI.cif")}
DOMAIN_I = (1, 210)  # model residue numbers of EF-Tu domain I (the G domain)
SIZE = (900, 760)
cmd = None
RESN: dict[int, str] = {}


def basis(ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = ref.mean(0)
    v = np.linalg.svd(ref - c, full_matrices=False)[2]
    if np.linalg.det(v) < 0:
        v[2] *= -1
    return c, v


def kabsch(mob: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pc, qc = mob.mean(0), ref.mean(0)
    u, _s, vt = np.linalg.svd((mob - pc).T @ (ref - qc))
    d = np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))])
    r = vt.T @ d @ u.T
    return r, qc - pc @ r.T


def model_atoms(xyz: np.ndarray, name: np.ndarray, resseq: np.ndarray) -> dict:
    return {"xyz": np.asarray(xyz, float), "name": np.asarray(name).astype(str), "resi": np.asarray(resseq, int),
            "resn": np.array([RESN.get(int(r), "ALA") for r in resseq])}


def read_structure(path: Path, offset: int = 0) -> dict:
    """Heavy protein atoms of the first chain; ``offset`` is added to the residue numbers (crystal → model)."""
    import gemmi

    s = gemmi.read_structure(str(path))
    ch = s[0][0]
    rows = []
    for r in ch:
        info = gemmi.find_tabulated_residue(r.name)
        if info is None or not info.is_amino_acid():
            continue
        for a in r:
            if a.element.name != "H":
                rows.append((a.pos.tolist(), a.name, r.seqid.num + offset, r.name))
    return {"xyz": np.array([x[0] for x in rows]), "name": np.array([x[1] for x in rows]),
            "resi": np.array([x[2] for x in rows]), "resn": np.array([x[3] for x in rows])}


def place(at: dict, rot: np.ndarray, shift: np.ndarray, centre: np.ndarray, frame: np.ndarray) -> dict:
    out = dict(at)
    out["xyz"] = ((at["xyz"] @ rot.T + shift) - centre) @ frame.T
    return out


def ca_of(at: dict) -> dict[int, np.ndarray]:
    return {int(r): x for x, n, r in zip(at["xyz"], at["name"], at["resi"]) if n == "CA"}


def write_pdb(path: Path, at: dict) -> None:
    lines = []
    for i, (p, n, r, rn) in enumerate(zip(at["xyz"], at["name"], at["resi"], at["resn"]), start=1):
        nm = n if len(n) == 4 else f" {n:<3s}"
        lines.append(f"ATOM  {i:5d} {nm} {rn:>3s} A{int(r):4d}    {p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}  1.00  0.00"
                     f"          {n[0]:>2s}")
    path.write_text("\n".join(lines) + "\nEND\n")


def render(name: str, items: list[dict]) -> None:
    """items: dicts with atoms (``model_atoms`` / ``read_structure`` layout, in the panel frame) and kind:
    'cartoon' (ribbon over a halo), 'ghost' (grey ribbon under the top layer) or 'beads' (Cα spheres)."""
    tmp = OUT / "layers"
    tmp.mkdir(parents=True, exist_ok=True)
    cmd.delete("all")
    objs = []
    for j, it in enumerate(items):
        pdb = tmp / f"{name}_{j}.pdb"
        write_pdb(pdb, it["atoms"])
        obj = f"o{j}"
        cmd.load(str(pdb), obj)
        if it["kind"] != "beads":
            cmd.dss(obj)
        objs.append((obj, it))
    gold = f"resi {DOMAIN_I[0]}-{DOMAIN_I[1]}"
    order = [("halo", [(o, it) for o, it in objs if it["kind"] == "cartoon"], "halo_ink", 0.85),
             ("ghost", [(o, it) for o, it in objs if it["kind"] == "ghost"], "ghost_ink", 0.8),
             ("top", [(o, it) for o, it in objs if it["kind"] in ("cartoon", "beads")], "outline_ink", 1.0)]
    cmd.reset()
    cmd.zoom("all", buffer=2.0, complete=1)
    view = cmd.get_view()
    layers = []
    for tag, sel, ink, alpha in order:
        if not sel:
            continue
        cmd.hide("everything")
        for o, it in sel:
            if tag == "halo":
                cmd.show("surface", o)
                cmd.color("halo", o)
            elif it["kind"] == "ghost":
                cmd.show("cartoon", o)
                cmd.color("ghost", o)
            elif it["kind"] == "cartoon":
                cmd.show("cartoon", o)
                cmd.color("sage", o)
                cmd.color("gold", f"{o} and {gold}")
            else:
                cmd.set("sphere_scale", 0.62, o)
                cmd.show("spheres", o)
                cmd.color("sage", o)
                cmd.color("gold", f"{o} and {gold}")
        cmd.set("ray_trace_color", ink)
        cmd.set_view(view)
        png = tmp / f"{name}_{tag}.png"
        cmd.png(str(png), width=SIZE[0], height=SIZE[1], ray=1)
        layers.append((png, alpha))
    full = tmp / f"{name}_full.png"
    st.stack(layers, full)
    from PIL import Image

    Image.open(full).crop(st.crop_box(full, pad=6)).save(OUT / f"{name}.png")


def _tui_offset(xa: dict) -> int:
    """Residue offset taking 1TUI's numbering onto the model's, by the best sequence match against 1EXM."""
    xb = read_structure(CRYSTALS["1TUI"])
    sa = {int(r): n for r, n, a in zip(xa["resi"], xa["resn"], xa["name"]) if a == "CA"}
    sb = {int(r): n for r, n, a in zip(xb["resi"], xb["resn"], xb["name"]) if a == "CA"}
    return max(range(-20, 21), key=lambda o: sum(sa.get(r + o) == n for r, n in sb.items()))


def main() -> None:
    global cmd
    import gemmi
    import pymol
    from pymol import cmd as _cmd

    pymol.finish_launching(["pymol", "-cq"])
    cmd = _cmd
    st.setup(cmd)
    OUT.mkdir(parents=True, exist_ok=True)
    ref_s = gemmi.read_structure(str(STRUCT / "eftu_compact.cif"))
    RESN.update({r.seqid.num: r.name for r in ref_s[0][0]})

    # A: the stored path and the two shooting moves, every frame superposed on the stored terminal by its Cα atoms
    Z = np.load(DATA / "shoot_full.npz")
    name_all, resseq_all = Z["atom_name"].astype(str), Z["atom_resseq"].astype(int)
    ca = np.flatnonzero(name_all == "CA")
    old = Z["old_ca_traj"].astype(float)
    term = Z["old_full_terminal"].astype(float)
    c0, R0 = basis(term[ca])
    cols = [0, int(Z["early_k"]), int(Z["middle_k"]), int(np.argmin(np.abs(Z["sigma"] - 6.0))), len(old) - 1]

    def beads(x: np.ndarray) -> dict:
        r, t = kabsch(x, term[ca])
        q = ((x @ r.T + t) - c0) @ R0.T
        q *= 60.0 / np.ptp(q, axis=0).max()  # a noisy frame at the common size
        return {"atoms": model_atoms(q, np.full(len(q), "CA"), resseq_all[ca]), "kind": "beads"}

    def ribbon(full: np.ndarray) -> dict:
        r, t = kabsch(full[ca], term[ca])
        return {"atoms": place(model_atoms(full, name_all, resseq_all), r, t, c0, R0), "kind": "cartoon"}

    for k in cols:
        render(f"A_path_{k}", [ribbon(term) if k == cols[-1] else beads(old[k])])
    for nm in ("early", "middle"):
        new = Z[f"{nm}_new_ca_traj"].astype(float)
        for k in cols:
            if k > int(Z[f"{nm}_k"]):
                render(f"A_{nm}_{k}", [ribbon(Z[f"{nm}_new_full_terminal"].astype(float)) if k == cols[-1]
                                       else beads(new[k])])
    # B: the walker's three states over a ghost of the first, superposed on domains II-III
    C = np.load(DATA / "chain.npz")
    fullB, nmB, rsB = C["full"].astype(float), C["atom_name"].astype(str), C["atom_resseq"].astype(int)
    caB = np.flatnonzero(nmB == "CA")
    restB = caB[rsB[caB] > DOMAIN_I[1]]
    cB, RB = basis(fullB[0][caB])
    first = place(model_atoms(fullB[0], nmB, rsB), np.eye(3), np.zeros(3), cB, RB)
    for i in range(len(fullB)):
        r, t = kabsch(fullB[i][restB], fullB[0][restB])
        items = [{"atoms": place(model_atoms(fullB[i], nmB, rsB), r, t, cB, RB), "kind": "cartoon"}]
        if i:
            items.insert(0, {"atoms": first, "kind": "ghost"})
        render(f"B_state_{i}", items)
    # F: crystal 1EXM → 1TUI and the model's compact → open representatives, all on domains II-III of 1EXM
    xa = read_structure(CRYSTALS["1EXM"], offset=-2)
    core_ref = ca_of(xa)
    core = [r for r in core_ref if r > DOMAIN_I[1]]
    cF, RF = basis(np.array(list(core_ref.values())))

    def on_core(at: dict) -> dict:
        c = ca_of(at)
        keep = [r for r in core if r in c]
        r_, t_ = kabsch(np.array([c[r] for r in keep]), np.array([core_ref[r] for r in keep]))
        return place(at, r_, t_, cF, RF)

    xb = read_structure(CRYSTALS["1TUI"], offset=_tui_offset(xa))
    render("F_crystal", [{"atoms": on_core(xa), "kind": "ghost"}, {"atoms": on_core(xb), "kind": "cartoon"}])
    render("F_model", [{"atoms": on_core(read_structure(STRUCT / "eftu_compact.cif")), "kind": "ghost"},
                       {"atoms": on_core(read_structure(STRUCT / "eftu_open.cif")), "kind": "cartoon"}])
    (OUT / "renders.json").write_text(json.dumps({"cols": cols, "crystals": {k: str(v) for k, v in CRYSTALS.items()},
                                                  "model": ["eftu_compact.cif", "eftu_open.cif"]}, indent=1))
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
