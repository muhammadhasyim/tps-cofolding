"""Statistical error of the walkers against the first-passage prediction and the paper's error curve (10 Nov 2026).

For each paper round r (burn-in share F of the rounds dropped, as in the paper's estimator):
  eps_var(r)   linearised error of -ln p on the domain blocks from the walker-to-walker variance of the occupation
               numbers (raw, and with the common constant removed as in the paper's error metric)
  eps_fp(r)    (A2 / N)^(1/2) with A2 = <2 E[tau_b] + 1 - 1/pi_b> measured once on the last two thirds of the run
               (all rounds, and on the walk watched only inside the domain, the trace walk)
  eps_paper(r) the error of Figure 3B (frontier_absolute/<t>.json)

    PYTHONPATH=. nice pixi run python scripts/paper/error_walk/error_curves.py
"""
import json, sys, math
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import occupation_walk as ow

HERE = Path(__file__).resolve().parents[3] / "outputs/analysis/scaling_laws/error_walk_20261110"  # outputs
F = 0.4  # burn-in share of the paper's estimator (burnin_fraction of the campaigns)


def fp_trace(seq_list, nblk_ids):
    """Trace walk: per walker the sequence of domain blocks visited (rounds outside the domain dropped). Returns per
    block pi, E[tau] in domain rounds (periodic closure; never-visiting walkers count their own length)."""
    L = np.array([len(s) for s in seq_list], float)
    out = {}
    for b in nblk_ids:
        tot = 0.0; n = 0.0
        for s in seq_list:
            if len(s) == 0:
                continue
            idx = np.flatnonzero(s == b)
            n += idx.size
            if idx.size == 0:
                tot += len(s) * len(s); continue
            gaps = np.diff(np.r_[idx, idx[0] + len(s)])
            tot += float((gaps * (gaps - 1) / 2).sum())
        if n > 0:
            out[int(b)] = (n / L.sum(), tot / L.sum())
    return out, float(L.sum())


def curves(t, m, B=5):
    fx, fy, inside, bias = ow.load(t, m)
    R, W = fx.shape
    dom, support, Fs, cell = ow.domain_mask(t, m)
    nb = ow.NF // B
    cb = np.where(inside, (fx // B) * nb + (fy // B), -1)
    domc = dom.reshape(nb, B, nb, B).transpose(0, 2, 1, 3).reshape(nb * nb, B * B).mean(1) >= 0.5
    ids = np.flatnonzero(domc)
    doc = json.loads(Path(f"outputs/analysis/frontier_absolute/{t}.json").read_text())["cells"][m]
    # A2 from first passage on the last two thirds
    t0 = R // 3
    c = cb[t0:]; Rw = c.shape[0]
    v_fp, inv_pi = [], []
    for b in ids:
        vis = c == b
        pi = vis.mean()
        if pi <= 0:
            continue
        tau, _ = ow.first_passage_stationary(vis)
        v_fp.append(2 * tau + 1 - 1 / pi); inv_pi.append(1 / pi)
    A2 = float(np.mean(v_fp)); A2_mem0 = float(np.mean(inv_pi) - 1)
    in_dom = np.isin(c, ids)
    seqs = [c[in_dom[:, w], w] for w in range(W)]
    tr, Ltot = fp_trace(seqs, ids)
    piO = float(in_dom.mean())
    A2_tr = float(np.mean([2 * tau + 1 - 1 / p for p, tau in tr.values()]))
    A2_tr_mem0 = float(np.mean([1 / p - 1 for p, tau in tr.values()]))
    rows = []
    for r, x, e in zip(doc["rounds"], doc["x"], doc["error"]):
        if r > R or r < 20:
            continue
        lo = int(math.ceil(F * r)); T = r - lo
        cw = cb[lo:r]
        n = np.stack([(cw == b).sum(0) for b in ids]).astype(float)  # blocks x walkers
        ok = n.mean(1) > 0
        n = n[ok]
        xrel = n / n.mean(1, keepdims=True) - 1.0
        raw = float(xrel.var(1, ddof=1).mean() / W)
        cen = xrel - xrel.mean(0, keepdims=True)
        cenv = float(cen.var(1, ddof=1).mean() / W)
        N = W * T
        rows.append({"round": int(r), "x": x, "N": N, "eps_paper": e, "eps_var_raw": math.sqrt(raw), "eps_var_centred": math.sqrt(cenv),
                     "eps_fp": math.sqrt(A2 / N), "eps_fp_trace": math.sqrt(A2_tr / (N * piO)), "eps_memoryless": math.sqrt(A2_mem0 / N),
                     "blocks_seen": int(ok.sum())})
    return {"target": t, "method": m, "walkers": W, "rounds": R, "A2_fp": A2, "A2_memoryless": A2_mem0, "A2_trace": A2_tr,
            "A2_trace_memoryless": A2_tr_mem0, "pi_domain": piO, "A2_trace_per_sample": A2_tr / piO, "n_blocks": int(len(ids)), "curve": rows}


if __name__ == "__main__":
    cells = [("1a9u", "iid"), ("1a9u", "opes_metad"), ("1a9u", "opes_explore"), ("cryptic", "iid"), ("cryptic", "opes_metad"),
             ("cryptic", "opes_explore"), ("mek1", "iid"), ("mek1", "opes_metad")]
    out = {}
    for t, m in cells:
        r = curves(t, m)
        out[f"{t}:{m}"] = r
        print(f"== {t}:{m}  A2_fp {r['A2_fp']:.0f} (memoryless {r['A2_memoryless']:.0f})  trace A2 {r['A2_trace']:.0f} (memoryless {r['A2_trace_memoryless']:.0f})  "
              f"pi(domain) {r['pi_domain']:.3f}  trace A2 per sample {r['A2_trace_per_sample']:.0f}", flush=True)
        print("   round      x        N   paper  var_raw var_cen   fp    fp_trace memoryless")
        for q in r["curve"]:
            print(f"   {q['round']:5d} {q['x'] or float('nan'):6.0f} {q['N']:8d}  {q['eps_paper'] or float('nan'):6.3f} {q['eps_var_raw']:7.3f} {q['eps_var_centred']:7.3f} {q['eps_fp']:6.3f} {q['eps_fp_trace']:7.3f} {q['eps_memoryless']:7.3f}", flush=True)
    (HERE / "error_curves.json").write_text(json.dumps(out, indent=1))
