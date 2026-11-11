"""Tagged landscape data set ``chignolin_mis`` for Figure 4A (10 Nov 2026): the pooled analysis of chignolin unchanged,
plus a reference mark "M" at the misfolded hairpin of the MD literature as the model generates it (Asp3N-Gly7O bonded),
with its medoid structure. M is not a state of the pooled surface (a minimum on the OPES MetaD surface only), so it has
no string; its mark uses the dotted glyph of non-stationary points.

    PYTHONPATH=src:. nice pixi run python scripts/paper/chignolin_states/make_misfold_mark.py
"""
import json, shutil
from pathlib import Path
import numpy as np, pandas as pd, gemmi

HERE = Path(__file__).resolve().parents[3] / "outputs/analysis/chignolin_state2_20261110"  # outputs
LS = Path("outputs/analysis/landscape_states")
TAG = "_mis"


def ca(f):
    return np.array([[a.pos.x, a.pos.y, a.pos.z] for r in gemmi.read_structure(f)[0][0] for a in r if a.name == "CA"])


def rmsd(A, B):
    A = A - A.mean(0); B = B - B.mean(0); U, S, Vt = np.linalg.svd(A.T @ B); d = np.sign(np.linalg.det(U @ Vt))
    return float(np.sqrt(((A @ (U @ np.diag([1, 1, d]) @ Vt) - B) ** 2).sum() / len(A)))


D = pd.read_csv(HERE / "features.csv")
g = D[D.region == "Gly7-bonded"].reset_index(drop=True)
X = [ca(f) for f in g.file]
R = np.array([[rmsd(a, b) for b in X] for a in X])
k = int(np.argmin(np.median(R, axis=1)))
rep = g.iloc[k]
dst = LS / "structures" / "chignolin_M.cif"
shutil.copyfile(rep.file, dst)
xy = [float(g.N3_O7.median()), float(g.N3_O8.median())]
# -ln p at the mark on the readings that reach it, each anchored at state 2 of the same reading (12.11 on the i.i.d. one)
doc = json.loads((LS / "chignolin.json").read_text())
s2 = next(s for s in doc["states"] if s["id"] == 2)
S = np.load(LS / "chignolin_surface.npz"); xe, ye = S["xe"], S["ye"]
i, j = int(np.digitize(xy[0], xe) - 1), int(np.digitize(xy[1], ye) - 1)
i2, j2 = int(np.digitize(s2["xy"][0], xe) - 1), int(np.digitize(s2["xy"][1], ye) - 1)
reads, own = {}, {}
for m in ("iid", "opes_explore", "composite_explore"):
    Rm = np.load(LS / f"chignolin_m_{m}_surface.npz")
    F = np.where(Rm["sup"].astype(bool), Rm["F"], np.nan)
    f_here = np.nanmedian(F[i - 1:i + 2, j - 1:j + 2]); f_s2 = np.nanmin(F[i2 - 2:i2 + 3, j2 - 2:j2 + 3])
    reads[m] = float(f_here - f_s2 + s2["F"])  # anchored at state 2 (the known offset of the biased surfaces removed)
    own[m] = float(F[i, j])                     # on the method's own zero, as the paper labels states
# the label follows the paper's convention for states: the i.i.d. value, the range over the methods' own surfaces,
# and the share of the independent draws (2 of 1,443,000 in the region Asp3N-Gly7O < 3.5 A, Asp3N-Thr8O > 4.5 A)
Fm = own["iid"]
POP = 2 / 1443000
print("misfold medoid:", rep.file, "| median RMSD to the others", round(float(np.median(R[k])), 2), "| xy", [round(v, 2) for v in xy])
print("-ln p at the mark: own zero", {a: round(b, 1) for a, b in own.items()}, "| anchored at state 2", {a: round(b, 1) for a, b in reads.items()})
for suf in (".json", "_surface.npz"):
    shutil.copyfile(LS / f"chignolin{suf}", LS / f"chignolin{TAG}{suf}")
route = json.loads((LS / "chignolin_route.json").read_text())
route["order"] = route["order"] + ["M"]; route["prev"]["M"] = "S1"; route["label_order"] = ["S1", "S2"]
(LS / f"chignolin{TAG}_route.json").write_text(json.dumps(route, indent=1))
st = json.loads((LS / "chignolin_structures.json").read_text())
for m in st["marks"]:
    m["cif"] = m["cif"].replace("/.claude/worktrees/score-tempering-v2", "")
for m in st["marks"]:  # five structures make the cells narrow: captions that stay on at most two lines
    if m["key"] == "S1":
        m["presentation"] = {"kind": "state", "glyph": "1", "value": "$0.0$,\u2009$100\\%$"}
    if m["key"] == "S2":
        m["presentation"] = {"kind": "state", "glyph": "2", "value": "$12.1$\u2009[12–32], $2.0\\times10^{-5}$"}
THIN = chr(0x2009)  # a thin space: the caption wraps at ", " only, so the range stays beside the value
VALUE = "$%.1f$%s[%.0f\u2013%.0f], $1.4\\times10^{-6}$" % (Fm, THIN, np.floor(min(own.values())), np.ceil(max(own.values())))
st["marks"].append({"key": "M", "kind": "reference", "xy": xy, "F": Fm, "cif": str(dst.resolve()), "method": rep.cell, "n": int(len(g)),
                    "F_by_method": own, "F_anchored_at_state_2": reads, "population_iid": POP,
                    "note": "misfolded hairpin of MD simulations; not a state of the pooled surface",
                    "presentation": {"kind": "inter", "glyph": "m", "value": VALUE}})
(LS / f"chignolin{TAG}_structures.json").write_text(json.dumps(st, indent=1))
(HERE / "misfold_mark.json").write_text(json.dumps({"rep": rep.file, "xy": xy, "F_by_method": own, "F_anchored_at_state_2": reads, "F": Fm, "n": int(len(g))}, indent=1))
