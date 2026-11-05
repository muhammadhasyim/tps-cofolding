"""D2 checks: the numbers behind lone and conflicting analyst claims, from the per-sample pooled data and the crystal
references. Each check reports pooled −ln p (MBAR weights) and raw i.i.d. counts of a region, plus weighted medians of
named CVs inside it. Output: ``d2/verify.json``.

Usage::

    python -m scripts.analysis.eftu_pooled_mbar.d2_verify
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.analysis.eftu_pooled_mbar.cells import OUT, ROOT
from scripts.analysis.eftu_pooled_mbar.run_pairs import pooled_cell

REPORT = ("dom_1exm", "dom_1tui", "domI_rotation_1EXM", "sw1_1exm", "sw1_1tui", "switchII_ploop",
          "switchI_thr63_ploop_thr26", "mg_thr63", "lig_mau", "pocket_holo", "aurodox_contacts_domI",
          "aurodox_contacts_domIII", "trna_1ttt", "acceptor_1ttt", "domI_internal_1TUI")


def wmedian(x: np.ndarray, w: np.ndarray) -> float:
    ok = np.isfinite(x) & (w > 0)
    if not ok.any():
        return float("nan")
    o = np.argsort(x[ok])
    c = np.cumsum(w[ok][o])
    return float(x[ok][o][np.searchsorted(c, 0.5 * c[-1])])


def region(c: dict, mask: np.ndarray) -> dict:
    w = c["weights_norm"]
    iid = c["source_method"] == c["methods"].index("iid")
    p = float(w[mask].sum() / w.sum())
    out = {"p_pooled": p, "neg_ln_p_pooled": float(-np.log(p)) if p > 0 else None,
           "n_iid": int((mask & iid).sum()), "N_iid": int(iid.sum()), "n_all_methods": int(mask.sum())}
    if out["n_iid"]:
        out["neg_ln_p_iid"] = float(-np.log(out["n_iid"] / out["N_iid"]))
    out["by_method"] = {m: int((mask & (c["source_method"] == k)).sum()) for k, m in enumerate(c["methods"])}
    out["weighted_medians"] = {k: wmedian(c[k][mask], w[mask]) for k in REPORT if k in c and mask.any()}
    if out["n_iid"]:
        out["iid_medians"] = {k: float(np.nanmedian(c[k][mask & iid])) for k in REPORT if k in c}
    return out


def crystal_geometry() -> dict:
    """Domain-I RMSD/rotation (II-III superposed on 1EXM), switch II (Gly85-Lys25 Ca) and switch-I RMSD after fitting
    domain I, for 1HA3 and 1TUI against 1EXM, on model numbering (aurodox / gdp templates, chain A)."""
    from scripts.paper.eftu_complexes_insight import CORE, DOM_I, SW1, Frame, angle_of, kabsch, rmsd
    from scripts.progress_report.render_paper_insets import Terminal

    res = {}
    for cond, ref_npz, name in (("aurodox", "eftu_aurodox_gdp_1HA3", "1HA3"), ("gdp", "eftu_gdp_gdp_1TUI", "1TUI"),
                                ("gnp", "eftu_gnp_gnp_1EXM", "1EXM")):
        pin = json.loads((OUT / "cells" / f"{cond}__iid__K10.json").read_text())["pin"]
        F = Frame(Terminal(Path(pin["cell"])))
        z = np.load(ROOT / "cache/xtal_refs/eftu_switch" / f"{ref_npz}.npz")
        xmap = dict(zip(z["prot_idx"].tolist(), z["prot_ref"]))
        X = {r: xmap[i] for r, i in zip(F.res, F.ca_cols) if i in xmap}
        E = F.refs["1EXM"]
        common = [r for r in F.res if r in X and r in E]
        P, Q = np.array([X[r] for r in common]), np.array([E[r] for r in common])
        rr = np.array(common)
        core = (rr >= CORE[0]) & (rr <= CORE[1])
        dom = (rr >= DOM_I[0]) & (rr <= DOM_I[1])
        sw = (rr >= SW1[0]) & (rr <= SW1[1])
        R, t = kabsch(P[core], Q[core])
        Y = P @ R.T + t
        R2, t2 = kabsch(Y[dom & ~sw], Q[dom & ~sw])
        Yd = Y @ R2.T + t2
        res[name] = {"domI_rmsd_1EXM": rmsd(Y[dom], Q[dom]), "domI_rotation_1EXM": angle_of(R2),
                     "switchI_rmsd_1EXM_after_domI_fit_approx": rmsd(Yd[sw], Q[sw]),
                     "switchII_ploop_ca82_ca22": float(np.linalg.norm(X[82] - X[22])) if 82 in X and 22 in X else None,
                     "n_common_ca": len(common)}
    return res


def main() -> None:
    out: dict = {"crystal": crystal_geometry()}
    print(json.dumps(out["crystal"], indent=1), flush=True)
    for cond in ("apo", "gdp", "gnp", "ternary", "aurodox"):
        c = pooled_cell(cond)
        g = {}
        g["open_dom_1tui_lt5"] = region(c, c["dom_1tui"] < 5)
        g["dom_1exm_gt25"] = region(c, c["dom_1exm"] > 25)
        g["rot_15_23"] = region(c, (c["domI_rotation_1EXM"] >= 15) & (c["domI_rotation_1EXM"] <= 23))
        g["rot_gt30"] = region(c, c["domI_rotation_1EXM"] > 30)
        g["max_all"] = {k: float(np.nanmax(c[k])) for k in ("dom_1exm", "domI_rotation_1EXM")}
        g["gtp_like_sw1_lt2p5"] = region(c, c["sw1_1exm"] < 2.5)
        g["sw1_1exm_gt8"] = region(c, c["sw1_1exm"] > 8)
        g["sw1_1exm_gt12"] = region(c, c["sw1_1exm"] > 12)
        if cond in ("apo", "gdp", "aurodox"):
            # switch II closed (Gly85-Lys25 Ca < 9 A, 1EXM 8.3) with switch I not GTP-like
            g["swII_closed_swI_not_gtp"] = region(c, (c["switchII_ploop"] < 9.0) & (c["sw1_1exm"] > 4.0))
            g["swII_closed_swI_gtp"] = region(c, (c["switchII_ploop"] < 9.0) & (c["sw1_1exm"] < 2.5))
            g["swII_all_quantiles_pooled"] = {q: wmedian(c["switchII_ploop"], c["weights_norm"]) for q in (50,)}
        if cond == "gnp":
            g["rot_gt15_iid_sw1"] = region(c, c["domI_rotation_1EXM"] > 15)
        if cond == "ternary":
            g["compact_dom_lt1p5"] = region(c, c["dom_1exm"] < 1.5)
            g["turned_dom_1p8_3"] = region(c, (c["dom_1exm"] > 1.8) & (c["dom_1exm"] < 3.0))
            g["rot_gt8"] = region(c, c["domI_rotation_1EXM"] > 8)
        if cond == "aurodox":
            g["cleft_lig_mau_lt3"] = region(c, c["lig_mau"] < 3)
            g["domII_lig_mau_18_26"] = region(c, (c["lig_mau"] > 18) & (c["lig_mau"] < 26))
            g["cleft_and_gtp_switch"] = region(c, (c["lig_mau"] < 3) & (c["sw1_1exm"] < 2.5))
            g["cleft_and_swII_closed"] = region(c, (c["lig_mau"] < 3) & (c["switchII_ploop"] < 9.0))
        out[cond] = g
        print(cond, json.dumps({k: (v.get("p_pooled"), v.get("n_iid")) for k, v in g.items() if isinstance(v, dict)
                                and "p_pooled" in v}), flush=True)
    d = OUT / "d2"
    d.mkdir(exist_ok=True)
    (d / "verify.json").write_text(json.dumps(out, indent=1, default=float))
    print(d / "verify.json")


if __name__ == "__main__":
    main()
