#!/usr/bin/env python3
"""Step-by-step renders of the conformational states for the Beamer talk (PyMOL, headless).

    /scratch/mh7373/.pixi/envs/pymol-open-source/bin/python tools/render_states.py [eftu|kinase|mek1 ...]

Reads the aligned backbone coordinates of each basin's representative (structures3d.json, written by
scripts/progress_report/basin_structures.py export3d) and writes one PNG per reveal step to
figures/results/states/<target>_sNN.png. Every step of a target shares one camera, so the slide can stack
the images and show them one after another (\\Pimg<n>{...}); a step adds to the previous one.
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
REPO = Path("/scratch/mh7373/tps-cofolding")
S3D = REPO / ".claude/worktrees/score-tempering-v2/outputs/analysis/basin_structures/structures3d.json"
OUT = HERE / "figures/results/states"
WORK = Path("/tmp/claude-4253265/-scratch-mh7373-tps-cofolding/4348b9d5-163d-4aaa-821a-d67379bd51f1/scratchpad/states_work")
QUANT, NODATA = 100.0, -32768
W, H = 1400, 1050

# palette: Metropolis-like teal/orange on white
GREY, PALE = [0.62, 0.64, 0.68], [0.82, 0.84, 0.87]
C_I, C_II, C_III = [0.13, 0.46, 0.71], [0.20, 0.63, 0.45], [0.90, 0.45, 0.10]
LIG, LIG2, LIG3 = [0.13, 0.55, 0.60], [0.86, 0.25, 0.20], [0.55, 0.30, 0.70]


def decode(b: dict, n_res: int) -> np.ndarray:
    q = np.frombuffer(base64.b64decode(b["bb"]), dtype="<i2").reshape(n_res, 4, 3).astype(float)
    x = q / QUANT
    x[(q == NODATA).any(axis=2)] = np.nan
    return x


def kabsch(P: np.ndarray, Q: np.ndarray):
    """Rotation R and translation t that map the rows of P onto Q (least squares)."""
    pc, qc = P.mean(0), Q.mean(0)
    U, _S, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(U @ Vt))
    R = (U @ np.diag([1, 1, d]) @ Vt).T
    return R, qc - R @ pc


def write_pdb(path: Path, res, bb: np.ndarray, lig=None, pocket=None, chain="A") -> None:
    L, serial = [], 1
    names = ["N", "CA", "C", "O"]
    for i, (num, name, _ch) in enumerate(res):
        for a, an in enumerate(names):
            if not np.isfinite(bb[i, a]).all():
                continue
            x, y, z = bb[i, a]
            L.append(f"ATOM  {serial:5d} {an:^4s} {name:>3s} {chain}{i + 1:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {an[0]:>2s}")
            serial += 1
    for k, row in enumerate(pocket or []):
        i, an, el, x, y, z = row
        rn = res[i][1]
        L.append(f"ATOM  {serial:5d} {an:^4s} {rn:>3s} {chain}{i + 1:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {el:>2s}")
        serial += 1
    for k, (rn, an, el, x, y, z) in enumerate(lig or []):
        L.append(f"HETATM{serial:5d} {an:^4s} {rn:>3s} L{1:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {el:>2s}")
        serial += 1
    path.write_text("\n".join(L) + "\nEND\n")


def setup(cmd):
    cmd.reinitialize()
    cmd.bg_color("white")
    for k, v in dict(ray_opaque_background=1, antialias=2, ray_shadows=0, specular=0.15, cartoon_fancy_helices=1,
                     cartoon_smooth_loops=1, cartoon_loop_radius=0.28, cartoon_tube_radius=0.3, ray_trace_mode=0,
                     depth_cue=0, orthoscopic=1, cartoon_oval_length=1.2, cartoon_rect_length=1.6,
                     stick_radius=0.22, ray_trace_gain=0, cartoon_discrete_colors=1).items():
        cmd.set(k, v)


def color(cmd, sele, rgb, name):
    cmd.set_color(name, rgb)
    cmd.color(name, sele)


def shot(cmd, path: Path):
    cmd.png(str(path), width=W, height=H, dpi=150, ray=1)
    print("wrote", path.name, flush=True)


def load(cmd, name: str, pdb: Path):
    cmd.load(str(pdb), name)
    cmd.dss(name)
    cmd.hide("everything", name)
    cmd.show("cartoon", f"{name} and polymer")


# ----------------------------------------------------------------------------- EF-Tu
# Colours follow the paper's basin figure (fig_basins): basin 1 blue, basin 2 orange, on a pale grey ghost.
B1, B2, B3 = [0.12, 0.36, 0.60], [0.86, 0.50, 0.10], [0.15, 0.55, 0.40]
GHOST = [0.86, 0.87, 0.89]


def render_eftu(cmd, d):
    T = d["cryptic"]; res = T["res"]; n = len(res)
    bbs = [decode(b, n) for b in T["basins"]]
    # the page aligns every basin on the part that moves least overall; here the frame is domain III
    # (live residues 311-403), so the story reads: domain III stays, domain II and the G domain move away
    iii = np.arange(310, 403)
    ok = np.isfinite(bbs[0][iii, 1]).all(1) & np.isfinite(bbs[1][iii, 1]).all(1)
    R, t = kabsch(bbs[1][iii][ok][:, 1], bbs[0][iii][ok][:, 1])
    bbs[1] = bbs[1] @ R.T + t
    print("domain III CA rmsd after fit: %.2f A" % np.sqrt(((bbs[1][iii][ok][:, 1] - bbs[0][iii][ok][:, 1]) ** 2).sum(1).mean()))
    WORK.mkdir(parents=True, exist_ok=True)
    for k in range(2):
        write_pdb(WORK / f"eftu_b{k + 1}.pdb", res, bbs[k])
    # domains (live numbering): I 1-210, II 211-310, III 311-403  (1TUI 1-212 / 213-312 / 313-405, offset 2)
    dom = {"I": "resi 1-210", "II": "resi 211-310", "III": "resi 311-403"}

    def base():
        setup(cmd)
        for nm in ("b1", "b2"):
            load(cmd, nm, WORK / f"eftu_{nm}.pdb")

    base(); cmd.orient("b1 or b2"); cmd.zoom("b1 or b2", buffer=6); v = cmd.get_view()

    def frame(i, build):
        base(); cmd.set_view(v); build(); cmd.set_view(v)
        shot(cmd, OUT / f"eftu_s{i:02d}.png")

    def show_b2(which):
        cmd.hide("everything", "b2")
        for w in which:
            cmd.show("cartoon", f"b2 and {dom[w]}")
        color(cmd, "b2", B2, "basin2")

    # s0: basin 1 (the compact GTP-like form)
    frame(0, lambda: (cmd.disable("b2"), color(cmd, "b1", B1, "basin1")))
    # s1: basin 1 fades to a ghost; basin 2's domain III lands on it (no change)
    frame(1, lambda: (color(cmd, "b1", GHOST, "ghost"), show_b2(["III"])))
    # s2: + domain II (moves ~8 A)
    frame(2, lambda: (color(cmd, "b1", GHOST, "ghost"), show_b2(["III", "II"])))
    # s3: + the G domain (domain I): the opening
    frame(3, lambda: (color(cmd, "b1", GHOST, "ghost"), show_b2(["III", "II", "I"])))
    # s4: basin 2 alone: the open GDP form
    frame(4, lambda: (cmd.disable("b1"), show_b2(["III", "II", "I"])))


if __name__ == "__main__":
    import pymol
    from pymol import cmd
    pymol.finish_launching(["pymol", "-cq"])
    which = sys.argv[1:] or ["eftu"]
    OUT.mkdir(parents=True, exist_ok=True)
    d = json.loads(S3D.read_text())
    if "eftu" in which:
        render_eftu(cmd, d)
