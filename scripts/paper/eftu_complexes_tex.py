#!/usr/bin/env python
"""Supplement tables and figure floats of the EF-Tu complexes analysis (``eftu_complexes``), written into the paper.

* ``figures/tab_eftu_complex_states.tex``: every state and shallow hollow of every plane of every input: position,
  -ln p (consensus value and method range), independent-draw population, how many methods reproduce it, domain-I
  RMSD and rotation from 1EXM, switch-I RMSD to 1EXM, AMARO energy relative to the plane's reference state, and the
  distance of its domain I to the nearest pre-cutoff training chain;
* ``figures/tab_eftu_complex_paths.tex``: every string: its ends, transition states (heights above both ends) or,
  where none passes the tests, the highest point of the string and why it is not marked, and the AMARO energy at the
  string's top relative to its start;
* ``figures/eftu_complexes_floats.tex``: one float per plane, the case-row figure of ``eftu_complexes figures``;
* ``reproduce/eftu_complexes_20261030.json``: the numbers above, with the snapshot manifest's hash.

    PYTHONPATH=src:. python -m scripts.paper.eftu_complexes_tex --paper <paper repo>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from scripts.paper import eftu_complexes as E

INS = E.OUT / "insight"
TEXNAME = {"apo": "protein alone", "gdp": r"GDP/Mg$^{2+}$", "gnp": r"GppNHp/Mg$^{2+}$",
           "ternary": r"GppNHp/Mg$^{2+}$/Phe-tRNA", "aurodox": r"GDP/Mg$^{2+}$/aurodox"}
PLANE_TEX = {"swing": r"domain swing ($d_{\mathrm{1TUI}}$, $d_{\mathrm{1EXM}}$)",
             "switch": r"switch I ($s_{\mathrm{1TUI}}$, $s_{\mathrm{1EXM}}$)",
             "couple": r"domain and switch ($d_{\mathrm{1EXM}}$, $s_{\mathrm{1EXM}}$)",
             "pocket": r"pocket ($p_{\mathrm{1EXM}}$, $p_{\mathrm{holo}}$)",
             "ligand": r"nucleotide pose ($s_{\mathrm{1EXM}}$, nucleotide RMSD)",
             "trna": r"domain and tRNA ($d_{\mathrm{1EXM}}$, $r_{\mathrm{tRNA}}$)",
             "acceptor": r"tRNA body and acceptor end ($r_{\mathrm{tRNA}}$, $r_{\mathrm{acc}}$)",
             "antibiotic": r"aurodox pose ($p_{\mathrm{holo}}$, aurodox RMSD)"}


def f(v, nd=1, dash="--"):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return dash
    out = f"{v:.{nd}f}"
    return out[1:] if out.startswith("-") and float(out) == 0 else out


METHOD_TEX = {"composite_explore": "Composite Explore", "composite_metad": "Composite MetaD",
              "opes_explore": "OPES Explore", "opes_metad": "OPES MetaD", "iid": "independent sampling"}


def why_tex(w: str) -> str:
    for k, v in METHOD_TEX.items():
        w = w.replace(k, v)
    return w.replace("_", r"\_").replace("%", r"\%")


def pop_tex(p):
    if p is None:
        return "--"  # no independent draw in the state's basin, or a promoted hollow (no basin of its own)
    if p <= 0:
        return "0"
    if p >= 0.01:
        return f"{p:.2f}"
    m, e = f"{p:.1e}".split("e")
    return rf"${m}\times10^{{{int(e)}}}$"


def load(cond: str, plane: str):
    t = f"{cond}-{plane}"
    doc = json.loads((E.OUT / f"{t}.json").read_text())
    ins = json.loads((INS / f"{cond}.json").read_text()).get("planes", {}).get(plane, {}) if (INS / f"{cond}.json").is_file() else {}
    return t, doc, ins


def amaro_at(cond: str, doc: dict, pts) -> list:
    """Median AMARO energy of the scored draws within R_E bins of each point (None with fewer than five)."""
    path = E.OUT / "amaro" / f"{cond}_amaro.npz"
    if not path.is_file():
        return [None] * len(pts)
    z = np.load(path)
    bx = (doc["x"][1] - doc["x"][0]) / doc["nb"]
    by = (doc["y"][1] - doc["y"][0]) / doc["nb"]
    X, Y, V = z[f"cv:{doc['cv_x']}"], z[f"cv:{doc['cv_y']}"], z["energy"]
    out = []
    for x, y in pts:
        v = V[(np.hypot((X - x) / bx, (Y - y) / by) <= E.R_E) & np.isfinite(V)]
        out.append(float(np.median(v)) if len(v) >= 5 else None)
    return out


def record() -> dict:
    out = {"snapshot": "20261030", "manifest_sha256": hashlib.sha256((E.OUT / "manifest.json").read_bytes()).hexdigest(),
           "inputs": {}}
    for c in E.CONDS:
        out["inputs"][c] = {}
        for plane, cx, cy in E.PLANES[c]:
            try:
                t, doc, ins = load(c, plane)
            except FileNotFoundError:
                continue
            marks = ins.get("marks", {})
            # the figures number states in path order (case_figure_draw.mark_info); the tables use the same numbers
            rp = E.OUT / f"{t}_route.json"
            order = [k for k in json.loads(rp.read_text())["order"] if k.startswith("S")] if rp.is_file() else []
            fig_no = {k: i + 1 for i, k in enumerate(order)}
            for st_ in doc["states"]:
                fig_no.setdefault(f"S{st_['id']}", None)
            ref = ins.get("reference_state")
            e_ref = marks.get(ref, {}).get("amaro", {}).get("median") if ref else None
            tot = sum(cc["n"] for cc in doc["cells"] if cc["method"] == "iid")
            states = []
            for s in doc["states"]:
                k = f"S{s['id']}"
                m = marks.get(k, {})
                e = m.get("amaro", {}).get("median")
                states.append({"key": k, "fig": fig_no.get(k), "xy": s["xy"], "F": s["F"], "F_range": s.get("F_range"),
                               "shallow": bool(s.get("promoted_hollow")), "methods": s.get("methods"),
                               "iid_count": s.get("iid_count"),
                               "population_iid": (s["iid_count"] / tot) if (s.get("iid_count") and tot) else None,
                               "population_pooled": s.get("population_pooled"),
                               "same_as": m.get("same_as"),
                               "domI_rmsd_1EXM": m.get("domI_rmsd_1EXM", {}).get("median"),
                               "domI_rotation_1EXM": m.get("domI_rotation_1EXM", {}).get("median"),
                               "domI_rmsd_1TUI": m.get("domI_rmsd_1TUI", {}).get("median"),
                               "sw1_rmsd_1EXM": m.get("cv", {}).get("sw1_1exm", {}).get("median"),
                               "amaro_rel": (e - e_ref) if (e is not None and e_ref is not None) else None,
                               "amaro_n": m.get("amaro", {}).get("n"),
                               "training": m.get("training", {}).get("median"),
                               "training_nearest": (m.get("training", {}).get("nearest") or [[None]])[0][0],
                               "members_from": m.get("members_from"), "n_members": m.get("n_members"),
                               "named": m.get("named"), "trna": m.get("trna"), "aurodox": m.get("aurodox"),
                               "nucleotide": m.get("nucleotide")})
            paths = []
            for ed in doc["edges"]:
                fv = np.array(ed["F"], dtype=float)
                kmax = int(np.nanargmax(fv))
                rec = {"from": ed["from"], "to": ed["to"], "fig_from": fig_no.get(f"S{ed['from']}"),
                       "fig_to": fig_no.get(f"S{ed['to']}"), "valid": ed.get("valid"), "readings": ed.get("readings"),
                       "to_shallow_hollow": bool(ed.get("to_shallow_hollow")),
                       "transition_states": [{"xy": ts["xy"], "F": ts["F"], "height_above": ts.get("height_above"),
                                              "methods": ts.get("methods"), "note": ts.get("note")}
                                             for ts in ed.get("transition_states", [])],
                       "top": {"F": float(fv[kmax]), "above_from": float(fv[kmax] - fv[0]),
                               "above_to": float(fv[kmax] - fv[-1]), "xy": ed["string_xy"][kmax]},
                       "amaro_start_top_end": amaro_at(c, doc, [ed["string_xy"][0], ed["string_xy"][kmax],
                                                                 ed["string_xy"][-1]]),
                       "rejected": [r.get("why") for r in ed.get("rejected_maxima", [])][:3]}
                paths.append(rec)
            out["inputs"][c][plane] = {"cv_x": cx, "cv_y": cy, "states": states, "paths": paths,
                                       "reference_state": ref, "amaro_reference": e_ref}
    return out


def tables(R: dict) -> tuple[str, str]:
    st = [r"\begin{table*}[p]\centering\scriptsize",
          r"\caption{States of the EF-Tu inputs on every analysed plane (30 October snapshot), numbered as in the "
          r"plane's figure (path order). $-\ln p$ is the "
          r"consensus value with the range across the methods that resolve the state; shallow hollows (merged into "
          r"a deeper state because the ridge between them is below the merge level) are marked h. Population: "
          r"fraction of independent draws in the state's basin (-- where none fall there or for a hollow). $d$: domain-I C$\alpha$ "
          r"RMSD to 1EXM after aligning domains II--III; $\theta$: domain-I rotation from 1EXM in that frame; $s$: "
          r"switch-I C$\alpha$ RMSD to 1EXM after aligning domain I; "
          r"$\Delta U$: median AMARO energy of generated structures near the state relative to the plane's main "
          r"state (kJ/mol; protein heavy atoms, partners masked); train: median domain-I RMSD to the nearest "
          r"pre-cutoff training chain. Medians over structures near each mark, not reweighted ensemble averages.}",
          r"\label{tab:eftu-complex-states}",
          r"\begin{tabular}{llcrrcrrrrr}\toprule",
          r"Input & Plane & State & $-\ln p$ & Population & Methods & $d$ (\AA) & $\theta$ ($^\circ$) & $s$ (\AA) & $\Delta U$ & train (\AA) \\\midrule"]
    pt = [r"\begin{table*}[p]\centering\scriptsize",
          r"\caption{Strings between the states of \Cref{tab:eftu-complex-states}. Transition states pass every test "
          r"of the case-study workflow (stationary point with one negative curvature along the path, agreement of "
          r"spline and finite-difference Hessians, prominence above the uncertainty, bootstrap persistence, "
          r"reproduction by at least two methods); their heights are above the two ends, and ``flat ridge'' marks those "
          r"whose curvature across the path is within the noise. Where no point passes, the "
          r"top of the string is given with the first reason it was not marked. Strings to shallow hollows (h) are "
          r"drawn on the merged surface. $\Delta U$: median AMARO energy of generated structures near the string's "
          r"top and end, relative to those near its start (kJ/mol).}",
          r"\label{tab:eftu-complex-paths}",
          r"\begin{tabular}{llcrrrrrp{5.2cm}}\toprule",
          r"Input & Plane & Path & $-\ln p$ top & above start & above end & $\Delta U$ top & $\Delta U$ end & Transition state / note \\\midrule"]
    for c, planes in R["inputs"].items():
        first_c = True
        first_pc = True  # the input's name on its first path row only
        for plane, P in planes.items():
            first_p = True
            for s in P["states"]:
                if s["same_as"]:
                    continue
                if s["fig"] is None:
                    continue  # not drawn (the same conformation as another state, or off every route)
                lab = str(s["fig"]) + ("h" if s["shallow"] else "")
                rng = s["F_range"]
                Ftxt = f(s["F"]) + (f" [{f(rng[0])}--{f(rng[1])}]" if rng and rng[1] - rng[0] > 1 else "")
                st.append(f"{TEXNAME[c] if first_c else ''} & {plane if first_p else ''} & {lab} & {Ftxt} & "
                          f"{pop_tex(s['population_iid'])} & {len(s['methods'] or [])} & {f(s['domI_rmsd_1EXM'])} & "
                          f"{f(s['domI_rotation_1EXM'], 0)} & {f(s['sw1_rmsd_1EXM'])} & {f(s['amaro_rel'], 0)} & {f(s['training'])} " + r"\\")
                first_c = first_p = False
            first_p = True
            for p in P["paths"]:
                if p["fig_from"] is None or p["fig_to"] is None:
                    continue
                lab = f"{p['fig_from']}--{p['fig_to']}" + ("h" if p["to_shallow_hollow"] else "")
                if p["transition_states"]:
                    ts = p["transition_states"][0]
                    h = ts.get("height_above") or {}
                    note = rf"$\ddagger$ at $-\ln p$ {f(ts['F'])} (+{f(h.get(str(p['from'])))} / +{f(h.get(str(p['to'])))})"
                    if ts.get("note"):
                        note += "; flat ridge"
                else:
                    why = next((w for w in p["rejected"] if w), None)
                    note = "no transition state" + (f": {why_tex(why.split(';')[0])}" if why else
                                                    (" (ridge below the prominence threshold)" if p["to_shallow_hollow"] else ""))
                a0, a1, a2 = p["amaro_start_top_end"]
                du_t = (a1 - a0) if (a0 is not None and a1 is not None) else None
                du_e = (a2 - a0) if (a0 is not None and a2 is not None) else None
                pt.append(f"{TEXNAME[c] if first_pc else ''} & {plane} & {lab} & {f(p['top']['F'])} & "
                          f"+{f(p['top']['above_from'])} & +{f(p['top']['above_to'])} & {f(du_t, 0)} & {f(du_e, 0)} & "
                          f"{note} " + r"\\")
                first_p = first_pc = False
            st.append(r"\addlinespace")
    st += [r"\bottomrule\end{tabular}\end{table*}"]
    pt += [r"\bottomrule\end{tabular}\end{table*}"]
    return "\n".join(st) + "\n", "\n".join(pt) + "\n"


def floats(paper: Path) -> str:
    out = ["% Generated by scripts/paper/eftu_complexes_tex.py (upstream repository); one float per analysed plane."]
    for c in E.CONDS:
        for plane, _x, _y in E.PLANES[c]:
            src = E.OUT / "figures" / f"fig_case_{c}-{plane}.pdf"
            if not src.is_file():
                continue
            name = f"fig_eftu_cx_{c}_{plane}.pdf"
            shutil.copyfile(src, paper / "figures" / name)
            rp = E.OUT / f"{c}-{plane}_route.json"
            steps = json.loads(rp.read_text())["steps"] if rp.is_file() else []
            back = (r" Where the states branch, the profile returns along a string to the branch point (dashed)."
                    if any(st.get("retrace") for st in steps) else "")
            out += [r"\begin{figure*}[p]", r"\centering", rf"\includegraphics[width=\textwidth]{{figures/{name}}}",
                    rf"\caption{{EF-Tu with {TEXNAME[c]}, {PLANE_TEX[plane]} plane. Landscape (pooled display "
                    r"surface; numbered circles are states, dotted circles shallow hollows, $\ddagger$ transition "
                    r"states), representative structures in path order (moving parts in gold over the preceding "
                    r"structure in grey) and $-\ln p$ along the path with the AMARO energy of nearby generated "
                    r"structures, relative to the first image (median and interquartile band). Conventions as in "
                    rf"\Cref{{app:eftu-pathways}}.{back}}}", rf"\label{{fig:eftu-cx-{c}-{plane}}}", r"\end{figure*}", ""]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper", type=Path, required=True)
    a = ap.parse_args()
    R = record()
    (a.paper / "reproduce" / "eftu_complexes_20261030.json").write_text(json.dumps(R, indent=1, default=float) + "\n")
    s, p = tables(R)
    (a.paper / "figures" / "tab_eftu_complex_states.tex").write_text(s)
    (a.paper / "figures" / "tab_eftu_complex_paths.tex").write_text(p)
    (a.paper / "figures" / "eftu_complexes_floats.tex").write_text(floats(a.paper))
    print("wrote tables, floats and record")


if __name__ == "__main__":
    main()
