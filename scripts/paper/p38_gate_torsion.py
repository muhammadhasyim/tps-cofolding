"""The Tyr35 gate of ligand-free p38alpha on its own torsion (14 Nov 2026).

Figure 7 of the paper shows the gate on (lipid-pocket RMSD, ATP-site RMSD), where two basins are joined by a string
whose saddle lies 4.5 above them in -ln p. The structures along that string do not turn the ring: chi1 of Tyr35 is
60 deg up to the saddle and 305 deg after it (``landscape_saddles/p38_apo_mechanism.json``). This script reads chi1 of
Tyr35 (model residue 32) for every independent draw, from the coordinates of the cell's terminal ensemble (cold tier,
24.5 GB, restored to node-local disk), and writes the model's -ln p along chi1 and its relation to the ATP-site RMSD.

    HF_HOME=/scratch/mh7373/.huggingface /scratch/mh7373/tools/hf-storage/bin/python \
        scripts/paper/p38_gate_torsion.py fetch /state/partition1/mh7373-p38-gate-20261114
    PYTHONPATH=src:. nice pixi run python scripts/paper/p38_gate_torsion.py features /state/partition1/mh7373-p38-gate-20261114
    PYTHONPATH=src:. nice pixi run python scripts/paper/p38_gate_torsion.py report
    PYTHONPATH=src:. nice pixi run python scripts/paper/p38_gate_torsion.py figure [PAPER/figures]

Output: ``outputs/analysis/p38_gate_20261114/{samples_iid.npz, report.json}``.
"""
import glob
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
CELL = REPO / "outputs/ablation_5x11_af3/p38_apo/iid"
OUT = REPO / "outputs/analysis/p38_gate_20261114"
TYR, LYS = 32, 50  # model numbering of Tyr35 and Lys53
CHUNK = 4000
WELLS = {"g+ (closed)": (30.0, 120.0), "trans": (120.0, 240.0), "g- (open)": (240.0, 330.0)}


def receipt() -> dict:
    return json.load((CELL / "tps_terminal_ensemble.npz.hf-archive.json").open())


def fetch(root: Path) -> None:
    from huggingface_hub import hf_hub_download

    j = receipt()
    p = hf_hub_download(repo_id=j["repo_id"], filename=j["remote_path"], repo_type=j["repo_type"], revision=j["revision"], local_dir=root)
    print(p, Path(p).stat().st_size, "of", j["bytes"])


def template() -> list[tuple[int, str]]:
    """(residue number, atom name) in the atom order of the terminal coordinates (the order of a dumped mmCIF)."""
    import gemmi

    f = sorted(glob.glob(str(CELL / "checkpoints/step_*/structures/r000_w000.cif")))[0]
    return [(r.seqid.num, a.name) for r in gemmi.read_structure(f)[0][0] for a in r]


def dihedral(p0, p1, p2, p3):
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = b1 / np.linalg.norm(b1, axis=1, keepdims=True)
    v = b0 - (b0 * b1n).sum(1, keepdims=True) * b1n
    w = b2 - (b2 * b1n).sum(1, keepdims=True) * b1n
    return np.degrees(np.arctan2((np.cross(b1n, v) * w).sum(1), (v * w).sum(1)))


def _array_stream(zf: zipfile.ZipFile, member: str):
    """Open a .npy member of an npz as a stream; returns (file, shape, dtype)."""
    f = zf.open(member)
    major, _minor = np.lib.format.read_magic(f)
    shape, fortran, dtype = (np.lib.format.read_array_header_1_0 if major == 1 else np.lib.format.read_array_header_2_0)(f)
    assert not fortran
    return f, shape, dtype


def features(root: Path) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = root / receipt()["remote_path"]
    atoms = template()
    ix = {a: i for i, a in enumerate(atoms)}
    need = [(TYR, n) for n in ("N", "CA", "CB", "CG", "CD1", "OH")] + [(LYS, "CA")]
    cols = np.array([ix[a] for a in need])
    zf = zipfile.ZipFile(path)
    print("members", [(i.filename, i.file_size, i.compress_type) for i in zf.infolist()], flush=True)
    z = np.load(path, allow_pickle=True)
    names = [str(n) for n in z["cv_names"]]
    cv = np.asarray(z["sample_cvs"])
    f, shape, dtype = _array_stream(zf, "coords.npy")
    n, n_at = shape[0], shape[1]
    assert n_at >= len(atoms), (n_at, len(atoms))
    row = n_at * 3 * dtype.itemsize
    out = {k: np.empty(n, dtype=np.float32) for k in ("chi1", "chi2", "oh_lys", "ca_lys", "ca_cb")}
    for a in range(0, n, CHUNK):
        m = min(CHUNK, n - a)
        x = np.frombuffer(f.read(row * m), dtype=dtype).reshape(m, n_at, 3)[:, cols].astype(np.float64)
        N, CA, CB, CG, CD1, OH, K = (x[:, i] for i in range(7))
        s = slice(a, a + m)
        out["chi1"][s] = np.mod(dihedral(N, CA, CB, CG), 360.0)
        out["chi2"][s] = dihedral(CA, CB, CG, CD1)
        out["oh_lys"][s] = np.linalg.norm(OH - K, axis=1)
        out["ca_lys"][s] = np.linalg.norm(CA - K, axis=1)
        out["ca_cb"][s] = np.linalg.norm(CA - CB, axis=1)
        if a % (CHUNK * 20) == 0:
            print(f"  {a} / {n}", flush=True)
    # the atom order is right if the C-alpha to C-beta bond has its length in every draw
    print("CA-CB bond", float(np.median(out["ca_cb"])), float(out["ca_cb"].min()), float(out["ca_cb"].max()))
    assert abs(float(np.median(out["ca_cb"])) - 1.53) < 0.05
    extra = {k: np.asarray(z[k]) for k in ("sample_step", "sample_walker", "sample_replica") if k in z.files}
    np.savez_compressed(OUT / "samples_iid.npz", **out, cv=cv.astype(np.float32), cv_names=np.asarray(names), **extra)
    print("wrote", n, "draws; CVs", names)


def report() -> None:
    z = np.load(OUT / "samples_iid.npz")
    names = [str(n) for n in z["cv_names"]]
    chi = z["chi1"].astype(float)
    n = len(chi)
    atp = z["cv"][:, names.index("rmsd_to_atp_holo")].astype(float) * 10.0  # nm -> A
    res = {"n_draws": int(n)}
    res["wells"] = {k: float(np.mean((chi >= lo) & (chi < hi))) for k, (lo, hi) in WELLS.items()}
    res["outside_wells (eclipsed, 330..30)"] = float(np.mean((chi >= 330) | (chi < 30)))
    edges = np.arange(0.0, 360.0 + 1e-9, 5.0)
    h = np.histogram(chi, bins=edges)[0]
    with np.errstate(divide="ignore"):
        F = -np.log(h / h.max())
    res["chi1_bin_deg"] = 5.0
    res["chi1_counts"] = h.tolist()
    res["F_chi1"] = [None if not np.isfinite(v) else round(float(v), 3) for v in F]
    cen = 0.5 * (edges[:-1] + edges[1:])

    def well_min(lo, hi):
        k = np.flatnonzero((cen >= lo) & (cen < hi))
        j = k[np.argmax(h[k])]
        return float(cen[j]), float(F[j])

    def pass_between(lo, hi):  # the least populated bin on the arc from lo to hi (increasing angle, wrapping)
        k = np.flatnonzero((cen > lo) & (cen < hi)) if lo < hi else np.flatnonzero((cen > lo) | (cen < hi))
        j = k[np.argmin(h[k])]
        return {"at_deg": float(cen[j]), "count": int(h[j]), "F": None if h[j] == 0 else round(float(F[j]), 2),
                "F_bound_if_empty": round(float(np.log(h.max())), 2)}

    mins = {k: well_min(*v) for k, v in WELLS.items()}
    res["well_minima"] = {k: {"chi1": a, "F": round(b, 3)} for k, (a, b) in mins.items()}
    res["passes"] = {"closed -> trans (120 deg)": pass_between(mins["g+ (closed)"][0], mins["trans"][0]),
                     "trans -> open (240 deg)": pass_between(mins["trans"][0], mins["g- (open)"][0]),
                     "open -> closed (through 0 deg)": pass_between(mins["g- (open)"][0], mins["g+ (closed)"][0])}
    # how the plane's ATP-site RMSD relates to the rotamer
    res["atp_rmsd_by_well_A"] = {k: [round(float(q), 3) for q in np.percentile(atp[(chi >= lo) & (chi < hi)], [1, 25, 50, 75, 99])]
                                 for k, (lo, hi) in WELLS.items() if np.any((chi >= lo) & (chi < hi))}
    for lo, hi in ((1.72, 1.92),):
        sel = (atp >= lo) & (atp < hi)
        res[f"rotamers at ATP-site RMSD {lo}-{hi} A (the saddle of the plane)"] = {
            "n": int(sel.sum()), **{k: round(float(np.mean((chi[sel] >= a) & (chi[sel] < b))), 3) for k, (a, b) in WELLS.items()},
            "outside wells": round(float(np.mean((chi[sel] >= 330) | (chi[sel] < 30))), 4)}
    res["oh_lys_by_well_A"] = {k: [round(float(q), 2) for q in np.percentile(z["oh_lys"][(chi >= lo) & (chi < hi)], [25, 50, 75])]
                               for k, (lo, hi) in WELLS.items() if np.any((chi >= lo) & (chi < hi))}
    # AMARO energy of the scored independent draws (kJ/mol in the file), by rotamer and outside the wells
    E = REPO / "outputs/analysis/energetics_freeze_20261020/p38_apo/iid"
    if (E / "amaro.npz").is_file():
        row = np.load(E / "selection.npz", allow_pickle=True)["term_row"].astype(int)
        en = np.load(E / "amaro.npz", allow_pickle=True)["amaro_energy"].astype(float) / 4.184
        c = chi[row]
        ok = np.isfinite(en)
        ref = float(np.median(en[ok & (c >= 30) & (c < 120)]))
        groups = {**WELLS, "outside wells (330..30)": None, "between wells (110..130 or 230..250)": None}
        am = {}
        for k, v in groups.items():
            sel = ok & (((c >= v[0]) & (c < v[1])) if v else ((c >= 330) | (c < 30)) if k.startswith("outside") else
                        (((c >= 110) & (c < 130)) | ((c >= 230) & (c < 250))))
            if sel.sum():
                q = np.percentile(en[sel] - ref, [25, 50, 75])
                am[k] = {"n": int(sel.sum()), "median_kcal": round(float(q[1]), 1), "iqr_kcal": [round(float(q[0]), 1), round(float(q[2]), 1)]}
        res["amaro_by_rotamer (kcal/mol, zero at the closed median)"] = am
        res["amaro_atp_rmsd_of_scored"] = {"n": int(ok.sum())}
    (OUT / "report.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("chi1_counts", "F_chi1")}, indent=1))
    print("F(chi1), 5-degree bins:", " ".join("--" if v is None else f"{v:.1f}" for v in res["F_chi1"]))


def figure(out: Path | None) -> None:
    """(A) -ln p along chi1 of Tyr35 over the independent draws; (B) the plane's ATP-site RMSD by rotamer."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from scripts.paper import case_figure_draw as C

    C.style(plt)
    fs = C.FS
    z = np.load(OUT / "samples_iid.npz")
    names = [str(n) for n in z["cv_names"]]
    chi = z["chi1"].astype(float)
    atp = z["cv"][:, names.index("rmsd_to_atp_holo")].astype(float) * 10.0
    saddle = json.load((REPO / "outputs/analysis/landscape_saddles/p38_apo_mechanism.json").open())["steps"][0]["saddle"]["xy"][1]
    green, gold, grey, red = "#3d6b4f", "#c8901a", "0.45", "#c0392b"
    fig, (a, b) = plt.subplots(1, 2, figsize=(C.PAGE_W, 2.25))
    edges = np.arange(0.0, 360.0 + 1e-9, 5.0)
    h = np.histogram(chi, bins=edges)[0]
    top = float(np.log(h.max()))
    with np.errstate(divide="ignore"):
        F = np.where(h > 0, -np.log(np.maximum(h, 1) / h.max()), np.nan)
    for (lo, hi), col in ((WELLS["g+ (closed)"], green), (WELLS["trans"], grey), (WELLS["g- (open)"], gold)):
        a.axvspan(lo, hi, color=col, alpha=0.10, lw=0)
    a.plot(np.repeat(edges, 2)[1:-1], np.repeat(F, 2), color=C.INK, lw=0.9)
    empty = np.flatnonzero(h == 0)
    a.plot(0.5 * (edges[empty] + edges[empty + 1]), np.full(len(empty), top + 0.5), ls="none", marker="^", ms=2.4, color=red, mew=0)
    a.axhline(top, color="0.6", lw=0.5, ls=(0, (1.5, 1.5)))
    a.text(357, top + 1.05, "no draw in the bin", ha="right", va="bottom", fontsize=fs["legend"], color=red)
    for x, lab, col in ((100, "closed\n52.3%", green), (187.5, "third\n0.30%", grey), (265, "open\n47.4%", gold)):
        a.text(x, 1.6, lab, ha="center", va="bottom", fontsize=fs["legend"], color=col, linespacing=1.1)
    a.set_xlim(0, 360)
    a.set_ylim(-0.4, top + 2.6)
    a.set_xticks(range(0, 361, 60))
    a.set_xlabel(r"Tyr35 $\chi_1$ (°)", fontsize=fs["label"], labelpad=1.5)
    a.set_ylabel(r"$-\ln p$", fontsize=fs["label"], labelpad=1.5)
    a.set_title("(A) the gate on its own torsion", fontsize=fs["label"], pad=3, loc="left")
    be = np.arange(0.6, 3.0 + 1e-9, 0.04)
    groups = (("closed", (chi >= 30) & (chi < 120), green), ("open", (chi >= 240) & (chi < 330), gold),
              ("third rotamer", (chi >= 120) & (chi < 240), grey), ("between closed and open", (chi >= 330) | (chi < 30), red))
    for lab, sel, col in groups:
        hh = np.histogram(atp[sel], bins=be)[0].astype(float)
        b.plot(np.repeat(be, 2)[1:-1], np.repeat(np.where(hh > 0, hh, np.nan), 2), color=col, lw=0.9)
    b.axvline(saddle, color=C.INK, lw=0.6, ls=(0, (2.2, 1.3)))
    b.text(saddle + 0.04, 1.3e6, "saddle of the plane", ha="left", va="center", fontsize=fs["legend"])
    for x, y, lab, col, ha in ((1.10, 2.6e5, "closed", green, "center"), (2.33, 2.6e5, "open", gold, "center"),
                               (2.33, 9.0, "third rotamer", grey, "center"), (1.42, 60.0, "between closed\nand open", red, "center")):
        b.text(x, y, lab, ha=ha, va="center", fontsize=fs["legend"], color=col, linespacing=1.1)
    b.set_yscale("log")
    b.set_ylim(0.7, 4e6)
    b.set_xlim(0.6, 3.0)
    b.set_xlabel("ATP-site RMSD (Å)", fontsize=fs["label"], labelpad=1.5)
    b.set_ylabel("independent draws per 0.04 Å", fontsize=fs["label"], labelpad=1.5)
    b.set_title("(B) the plotted coordinate by rotamer", fontsize=fs["label"], pad=3, loc="left")
    for ax in (a, b):
        ax.tick_params(labelsize=fs["tick"])
    fig.subplots_adjust(left=0.07, right=0.985, top=0.90, bottom=0.17, wspace=0.26)
    fig.savefig(OUT / "fig_p38_gate_torsion.pdf")
    fig.savefig(OUT / "fig_p38_gate_torsion.png", dpi=220)
    if out:
        import shutil

        shutil.copy(OUT / "fig_p38_gate_torsion.pdf", out / "fig_p38_gate_torsion.pdf")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "fetch":
        fetch(Path(sys.argv[2]))
    elif cmd == "features":
        features(Path(sys.argv[2]))
    elif cmd == "figure":
        figure(Path(sys.argv[2]) if len(sys.argv) > 2 else None)
    else:
        report()
