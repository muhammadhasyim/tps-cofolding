"""DFG-in / DFG-out basin populations of the ligand-free p38 DFG OPES MetaD cell with the paper's estimator (SNIS on the
pre-deposit bias and epoch MBAR; the paper uses the MBAR entry "unfrozen"). Writes
outputs/analysis/experiment_check/p38_dfg_cell.json.

    PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m scripts.progress_report.experiment_p38_dfg_cell
"""
import json, sys, numpy as np
from pathlib import Path
from scripts.progress_report.experiment_ensembles import load_cell
cell = Path("outputs/activation_af3/p38_dfg/opes_metad")
out = {}
for unfrozen in (False, True):
    d = load_cell("p38_apo", "opes_metad", unfrozen, cell=cell)
    names = d["names"]; cv = d["cv"]; lw = d["lw"]
    w = np.exp(lw - lw.max()); w /= w.sum()
    io, ii = names.index("rmsd_to_dfg_out"), names.index("rmsd_to_dfg_in")
    x_out, x_in = cv[:, io], cv[:, ii]
    res = {"estimator": d["info"].get("estimator"), "n_kept": int(len(lw)), "kish_ess": float(1.0 / np.sum(w ** 2)),
           "names": names, "info": {k: v for k, v in d["info"].items() if k != "pre_info"}}
    for cut_out, cut_in in ((0.35, 0.35), (0.45, 0.45), (0.45, 0.35), (0.30, 0.30)):
        m_out = x_out < cut_out
        m_in = (x_in < cut_in) & ~m_out
        p_out, p_in = float(w[m_out].sum()), float(w[m_in].sum())
        res[f"cut_out{cut_out}_in{cut_in}"] = {"p_out": p_out, "p_in": p_in, "n_out_rows": int(m_out.sum()),
                                                "n_in_rows": int(m_in.sum()), "dlnp_out_vs_in": float(-np.log(p_out / p_in)) if p_out > 0 else None,
                                                "dlnp_out_vs_all": float(-np.log(p_out)) if p_out > 0 else None}
    # 1-D watershed: minimum of the reweighted marginal between the two wells
    H, e = np.histogram(x_out, bins=np.arange(0, 1.0, 0.02), weights=w)
    F = -np.log(np.where(H > 0, H, np.nan)); F -= np.nanmin(F)
    res["marginal_out"] = {"edges": e.tolist(), "F": F.tolist()}
    out["unfrozen" if unfrozen else "frozen"] = res
    print(json.dumps({k: v for k, v in res.items() if k != "marginal_out"}, indent=1), flush=True)
Path("outputs/analysis/experiment_check/p38_dfg_cell.json").write_text(json.dumps(out, indent=1) + "\n")
print("wrote outputs/analysis/experiment_check/p38_dfg_cell.json")
