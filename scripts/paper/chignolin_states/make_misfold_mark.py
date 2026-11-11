"""Tagged landscape data set ``chignolin_mis`` for Figure 4A (10 Nov 2026): the pooled analysis of chignolin unchanged,
plus a reference mark "M" at the misfolded hairpin of the MD literature as the model generates it (Asp3N-Gly7O bonded),
with its medoid structure. M is not a state of the pooled surface (a minimum on the OPES MetaD surface only); its mark
uses the dotted glyph of non-stationary points.

The string of the route is continued past state 2 to M (user, 10 Nov 2026: "extend the string to have the misfolded
state-point as the end"), on the reading the string to state 2 uses (i.i.d.) and with the same relaxation
(``landscape_states_analysis.relax_string``, both ends held). M is not a minimum, so the relaxed curve is the line of
steepest descent from M, which ends in state 2; it is stored as an edge 2 -> "M" flagged ``extension`` and drawn dashed.

    PYTHONPATH=src:. nice pixi run python scripts/paper/chignolin_states/make_misfold_mark.py
"""
import json, shutil
from pathlib import Path
import numpy as np, pandas as pd, gemmi
from scripts.paper import landscape_states_analysis as A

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
reads, own, fields = {}, {}, {}
for m in ("iid", "opes_explore", "composite_explore"):
    Rm = np.load(LS / f"chignolin_m_{m}_surface.npz")
    F = np.where(Rm["sup"].astype(bool), Rm["F"], np.nan)
    fields[m] = A.Field(F, Rm["sup"].astype(bool))
    f_s2 = np.nanmin(F[i2 - 2:i2 + 3, j2 - 2:j2 + 3])
    # at the mark itself (the spline the strings are read from), on the method's own zero, as the paper labels states
    own[m] = fields[m].f(A.to_u(S, xy))
    reads[m] = float(own[m] - f_s2 + s2["F"])  # anchored at state 2 (the known offset of the biased surfaces removed)
# the label follows the paper's convention for states: the i.i.d. value, the range over the methods' own surfaces,
# and the share of the independent draws (2 of 1,443,000 in the region Asp3N-Gly7O < 3.5 A, Asp3N-Thr8O > 4.5 A)
Fm = own["iid"]
POP = 2 / 1443000
print("misfold medoid:", rep.file, "| median RMSD to the others", round(float(np.median(R[k])), 2), "| xy", [round(v, 2) for v in xy])
print("-ln p at the mark: own zero", {a: round(b, 1) for a, b in own.items()}, "| anchored at state 2", {a: round(b, 1) for a, b in reads.items()})
shutil.copyfile(LS / "chignolin_surface.npz", LS / f"chignolin{TAG}_surface.npz")
# the string continued from state 2 to the mark, on the reading of the string to state 2
e12 = next(e for e in doc["edges"] if (e["from"], e["to"]) == (1, 2))
read = e12["reading"]
fld = fields[read]
u2, uM = A.to_u(S, e12["string_xy"][-1]), A.to_u(S, xy)
phi, fv, it, conv = A.relax_string(fld, [0.5 * (u2 + uM)], (u2, uM))
arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(phi, axis=0).T))])
p, trace = uM.copy(), [uM.copy()]
for _ in range(200000):  # the check: steepest descent from the mark
    g = fld.grad(p); n = float(np.hypot(*g))
    if n < 1e-4:
        break
    p = p - 0.02 * g / max(n, 1.0); trace.append(p.copy())
trace = np.array(trace)
off = max(float(np.min(np.hypot(*(trace - q).T))) for q in phi)
print(f"string 2 -> M on {read}: {it} iterations, converged {conv}, {arc[-1]:.1f} bins, -ln p {fv[0]:.2f} -> {fv[-1]:.2f}, "
      f"rises throughout {bool((np.diff(fv) > -1e-3).all())}; descent from M ends {np.hypot(*(trace[-1] - u2)):.3f} bins from state 2, "
      f"string within {off:.2f} bins of it")
assert conv and (np.diff(fv) > -1e-3).all() and off < 0.5 and np.hypot(*(trace[-1] - u2)) < 0.5
doc["edges"].append({"from": 2, "to": "M", "valid": True, "reading": read, "readings": sorted(own), "extension": True,
                     "string_xy": [A.to_cv(S, q) for q in phi], "F": fv.tolist(), "s": (arc / arc[-1]).tolist(),
                     "string_converged": bool(conv), "string_iterations": int(it), "length_bins": float(arc[-1]),
                     "transition_states": [], "rejected_maxima": [], "intermediates": [], "plateaus": [],
                     "F_ends_by_method": {"from": e12["F_ends_by_method"]["to"], "to": own},
                     "note": "not a string between two states: the line of steepest descent from the mark M into state 2"})
(LS / f"chignolin{TAG}.json").write_text(json.dumps(doc, indent=1, default=float))
route = json.loads((LS / "chignolin_route.json").read_text())
route["order"] = route["order"] + ["M"]; route["prev"]["M"] = "S2"; route["label_order"] = ["S1", "S2"]
route["steps"].append({"from": 2, "to": "M", "edge": [2, "M"], "forward": True, "transition_states": [], "extension": True})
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
                    "leader_via_y": 7.45,  # above the glyph of state 2: the leader keeps off the dashed string and the marks
                    "presentation": {"kind": "inter", "glyph": "m", "value": VALUE}})
(LS / f"chignolin{TAG}_structures.json").write_text(json.dumps(st, indent=1))
(HERE / "misfold_mark.json").write_text(json.dumps({"rep": rep.file, "xy": xy, "F_by_method": own, "F_anchored_at_state_2": reads, "F": Fm, "n": int(len(g)),
                                                    "extension": {"reading": read, "length_bins": float(arc[-1]), "F": fv.tolist(), "xy": [A.to_cv(S, q) for q in phi]}}, indent=1))
