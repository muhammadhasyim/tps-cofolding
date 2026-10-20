#!/usr/bin/env python
"""Structural distance of each ConforNet target from PF0708, and ConforNet transfer against it.

Sequence identity to PF0708 saturates at 0.26-0.31 for every target off the MATE family, so it cannot
order them. The structural distance is

    d_TM = 1 - (TM_by_ref + TM_by_target) / 2,

the length-symmetric US-align TM-score of the transfer ladder (``tm_distance`` in
``tps_cofolding.evaluation.confornet_transfer_ladder``), between each target's vanilla OpenFold3p
prediction (no ConforNet: the baseline arm of the PF0708 transfer campaign, the ``iid`` side of
``transfer_vs_iid.json``) and PF0708's. ``TM_by_ref`` is normalised by PF0708's length,
``TM_by_target`` by the target's. The canonical pair is ``seed_0_sample_0`` of each; the spread over
the target's first seeds (sample 0 of each) against the same PF0708 model is recorded with it.

Writes ``outputs/analysis/confornet_dtm/``:

``dtm.json``             {target: {seq_identity, tm_by_ref, tm_by_target, d_tm, aligned_length, rmsd, ...}}
``transfer_vs_dtm.json`` Spearman rank correlation and ``hypothesis_decay`` of each transfer score in
                         ``confornet_accuracy/accuracy.json`` against d_TM and against d_seq = 1 - identity.

    PYTHONPATH=<checkout>/src:<checkout> python -m scripts.progress_report.confornet_dtm
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
for _p in (_REPO / "src", _REPO):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.progress_report.common import CODE_ROOT, DEFAULT_REPO_ROOT, OF3P_TARGETS  # noqa: E402
from scripts.progress_report.confornet_accuracy import IDENTITY  # noqa: E402  (Needleman-Wunsch, paper Table 1)
from tps_cofolding.evaluation.confornet_transfer_ladder import (  # noqa: E402
    LadderScore,
    RungScore,
    hypothesis_decay,
    tm_distance,
)

SOURCE = "PF0708"
#: Vanilla OpenFold3p predictions (baseline arm, no ConforNet) of the PF0708 transfer campaign, repo-relative.
VANILLA = ("outputs/campaigns/membrane/membrane_pf0708_transfer/{t}/iid/membrane/{t}/{t}/baseline/"
           "{t}_seed_{s}_sample_{k}_model.cif")
ACCURACY = "outputs/analysis/confornet_accuracy/accuracy.json"
TRANSFER_VS_IID = "outputs/campaigns/membrane/membrane_pf0708_transfer/{t}/eval/transfer_vs_iid.json"
OUT = "outputs/analysis/confornet_dtm"
USALIGN_REL = Path("third_party/confornets/packages/USalign")
FOLD = {"PF0708": "MATE", "OCC_13226": "MATE", "TSIB_1728": "MATE", "TM_1701": "MATE", "mdfA": "MFS",
        "ptsG": "PTS (EIIC)"}
TAU_NM = 0.25
MIN_ABS_RHO = 0.2  # hypothesis_decay's default

_TM = re.compile(r"TM-score=\s*([0-9.]+)\s*\(normalized by length of (?:Structure|Chain)_([12])")
_LEN = re.compile(r"Length of (?:Structure|Chain)_([12]):\s*(\d+)")
_ALN = re.compile(r"Aligned length=\s*(\d+),\s*RMSD=\s*([0-9.]+),\s*Seq_ID=n_identical/n_aligned=\s*([0-9.]+)")


def find_usalign(explicit: Path | None = None) -> Path:
    """The US-align binary: ``explicit``, else this checkout's, else the main checkout's vendored build."""
    cands = [explicit] if explicit else [CODE_ROOT / USALIGN_REL, DEFAULT_REPO_ROOT / USALIGN_REL]
    for c in cands:
        if c is not None and Path(c).is_file():
            return Path(c)
    raise FileNotFoundError(f"no US-align binary at {cands}; build it with "
                            "`g++ -static -O3 -ffast-math -o <dir>/USalign USalign.cpp` and pass --usalign")


def parse_usalign(text: str) -> dict[str, float]:
    """TM-scores (by each structure's length), lengths, aligned length, RMSD and Seq_ID of one US-align run.

    Structure_1 is the moving structure (the target) and Structure_2 the fixed one (PF0708).
    """
    tm = {int(k): float(v) for v, k in _TM.findall(text)}
    ln = {int(k): int(v) for k, v in _LEN.findall(text)}
    aln = _ALN.search(text)
    if set(tm) != {1, 2} or aln is None:
        raise ValueError(f"cannot parse US-align output:\n{text[-2000:]}")
    return {"tm_by_target": tm[1], "tm_by_ref": tm[2], "len_target": ln.get(1), "len_ref": ln.get(2),
            "aligned_length": int(aln.group(1)), "rmsd": float(aln.group(2)), "usalign_seq_id": float(aln.group(3))}


def run_usalign(binary: Path, target: Path, ref: Path) -> str:
    proc = subprocess.run([str(binary), str(target), str(ref)], capture_output=True, text=True, timeout=300, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"US-align failed ({proc.returncode}) on {target} vs {ref}: {proc.stderr[-1000:]}")
    return proc.stdout


def align(target: Path, ref: Path, runner: Callable[[Path, Path], str]) -> dict[str, float]:
    got = parse_usalign(runner(target, ref))
    got["tm_avg"] = 0.5 * (got["tm_by_ref"] + got["tm_by_target"])
    got["d_tm"] = tm_distance(got["tm_avg"])
    return got


def vanilla_model(repo_root: Path, t: str, seed: int = 0, sample: int = 0) -> Path:
    return Path(repo_root) / VANILLA.format(t=t, s=seed, k=sample)


def compute_dtm(
    repo_root: Path,
    runner: Callable[[Path, Path], str],
    targets: Sequence[str] = OF3P_TARGETS,
    n_seeds: int = 5,
) -> dict[str, dict[str, Any]]:
    """``{target: {...}}`` for the canonical pair (seed 0, sample 0) plus the spread over ``n_seeds`` seeds."""
    ref = vanilla_model(repo_root, SOURCE)
    if not ref.is_file():
        raise FileNotFoundError(f"vanilla PF0708 prediction missing: {ref}")
    out: dict[str, dict[str, Any]] = {}
    for t in targets:
        canon = vanilla_model(repo_root, t)
        if not canon.is_file():
            raise FileNotFoundError(f"vanilla prediction of {t} missing: {canon}")
        row = align(canon, ref, runner)
        seeds = [s for s in range(n_seeds) if vanilla_model(repo_root, t, s).is_file()]
        d = [row["d_tm"] if s == 0 else align(vanilla_model(repo_root, t, s), ref, runner)["d_tm"] for s in seeds]
        out[t] = {
            "seq_identity": IDENTITY.get(t),
            "d_seq": None if t not in IDENTITY else round(1.0 - IDENTITY[t], 3),
            "fold": FOLD.get(t),
            "tm_by_ref": row["tm_by_ref"],
            "tm_by_target": row["tm_by_target"],
            "tm_avg": round(row["tm_avg"], 5),
            "d_tm": round(row["d_tm"], 5),
            "d_tm_by_ref": round(1.0 - row["tm_by_ref"], 5),
            "aligned_length": row["aligned_length"],
            "rmsd": row["rmsd"],
            "usalign_seq_id": row["usalign_seq_id"],
            "len_target": row["len_target"],
            "len_ref": row["len_ref"],
            "model_target": str(canon),
            "model_ref": str(ref),
            "d_tm_seeds": {"seeds": seeds, "values": [round(x, 5) for x in d], "mean": round(float(np.mean(d)), 5),
                           "sd": round(float(np.std(d)), 5), "min": round(float(np.min(d)), 5),
                           "max": round(float(np.max(d)), 5)},
        }
    return out


# ------------------------------------------------------------------------------------- transfer scores
def _cell(T: Mapping[str, Any], method: str) -> Mapping[str, Any] | None:
    return (T.get("cells") or {}).get(method)


def transfer_scores(acc: Mapping[str, Any], repo_root: Path | None = None) -> dict[str, dict[str, float]]:
    """``{score: {target: value}}``, each oriented so that larger means better transfer.

    From ``accuracy.json`` (the first network, the outward-facing steer, 0 recycles):
    ``D_iid``/``f_OF_iid``: diversity index and outward-facing fraction (within tau) of the i.i.d. cell;
    ``D_mean``/``f_OF_mean``: the same averaged over every cell (reweighted);
    ``neg_basin_rmsd_OF``/``neg_basin_rmsd_IF``: minus the RMSD (Å) of the basin nearest each reference;
    ``pop_OF_hit``: population of the basin nearest the outward-facing reference if within tau, else 0.
    From the earlier campaign (both networks pooled, step 20, tau 2 Å; ``transfer_vs_iid.json``), when present:
    ``D_pair_step20_tau2A`` (the paper table of that campaign uses tau 2.5 Å, which needs the per-sample RMSDs).
    """
    T = acc["targets"]
    s: dict[str, dict[str, float]] = {k: {} for k in ("D_iid", "f_OF_iid", "D_mean", "f_OF_mean", "neg_basin_rmsd_OF",
                                                         "neg_basin_rmsd_IF", "pop_OF_hit")}
    tau = float(acc.get("tau_nm", TAU_NM))
    for t, row in T.items():
        iid = _cell(row, "iid")
        if iid is not None:
            s["D_iid"][t], s["f_OF_iid"][t] = float(iid["D"]), float(iid["f2"])
        cells = list((row.get("cells") or {}).values())
        if cells:
            s["D_mean"][t] = float(np.mean([c["D"] for c in cells]))
            s["f_OF_mean"][t] = float(np.mean([c["f2"] for c in cells]))
        b = row["best"]
        s["neg_basin_rmsd_OF"][t] = -10.0 * float(b["state2"]["basin_rmsd"])
        s["neg_basin_rmsd_IF"][t] = -10.0 * float(b["state1"]["basin_rmsd"])
        near = row["basins"][int(b["state2"]["basin"]) - 1]
        s["pop_OF_hit"][t] = float(near["pop"]) if float(b["state2"]["basin_rmsd"]) <= tau else 0.0
    if repo_root is not None:
        pair: dict[str, float] = {}
        for t in T:
            p = Path(repo_root) / TRANSFER_VS_IID.format(t=t)
            if not p.is_file():
                continue
            x = json.loads(p.read_text())["proteins"][t].get("xfer_step20")
            if x:
                f0, f1 = (float(v) for v in x["transfer"]["frac_le_2A"])
                pair[t] = 2 * min(f0, f1) / (f0 + f1) if f0 + f1 > 0 else 0.0
        if pair:
            s["D_pair_step20_tau2A"] = pair
    return s


def ladder_fit(score: Mapping[str, float], dist: Mapping[str, float], min_abs_rho: float = MIN_ABS_RHO) -> dict[str, Any]:
    """Spearman rank correlation of ``score`` with ``dist`` over the shared targets, as a ``LadderScore``
    (score in the ``diversity_index`` slot), and ``hypothesis_decay`` of it; plus a least-squares slope."""
    from scipy.stats import spearmanr

    ts = [t for t in dist if t in score and score[t] is not None and math.isfinite(score[t])]
    d = np.array([dist[t] for t in ts], dtype=float)
    y = np.array([score[t] for t in ts], dtype=float)
    if len(ts) < 3 or np.unique(d).size < 2 or np.unique(y).size < 2:
        rho, p = float("nan"), float("nan")
    else:
        rho, p = (float(v) for v in spearmanr(d, y))
    rungs = tuple(RungScore(target_id=t, tm_distance=float(dist[t]), frac_state_0=float("nan"), frac_state_1=float("nan"),
                            diversity_index=float(score[t]), both_states_coverage=float("nan")) for t in ts)
    ls = LadderScore(rungs=rungs, spearman_rho=rho, spearman_p=p)
    fit = len(ts) >= 3 and np.unique(d).size >= 2 and np.unique(y).size >= 2
    slope = float(np.polyfit(d, y, 1)[0]) if fit else float("nan")
    # Pearson r^2 of the straight line: rank tests cannot tell two distances with the same order apart
    r2 = float(np.corrcoef(d, y)[0, 1] ** 2) if fit else float("nan")
    return {"n": len(ts), "targets": ts, "distance": [round(float(v), 5) for v in d], "score": [round(float(v), 5) for v in y],
            "spearman_rho": rho, "spearman_p": p, "slope": slope, "linear_r2": r2,
            "n_tied_scores": int(len(y) - np.unique(y).size), "decay": hypothesis_decay(ls, min_abs_rho=min_abs_rho)}


def evaluate(dtm: Mapping[str, Mapping[str, Any]], acc: Mapping[str, Any], repo_root: Path | None = None) -> dict[str, Any]:
    """Each transfer score against d_TM and against d_seq = 1 - identity."""
    dists = {"d_tm": {t: float(r["d_tm"]) for t, r in dtm.items()},
             "d_tm_by_ref": {t: float(r["d_tm_by_ref"]) for t, r in dtm.items()},
             # the seed-averaged d_TM: the canonical pair's order of OCC_13226 and TSIB_1728 is within the seed spread
             "d_tm_seedmean": {t: float(r["d_tm_seeds"]["mean"]) for t, r in dtm.items() if "d_tm_seeds" in r},
             "d_seq": {t: 1.0 - float(acc["targets"][t]["identity"]) for t in acc["targets"] if t in dtm}}
    scores = transfer_scores(acc, repo_root)
    return {"min_abs_rho": MIN_ABS_RHO, "scores": scores,
            "fits": {name: {dn: ladder_fit(sc, dv) for dn, dv in dists.items()} for name, sc in scores.items()}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT, help="checkout whose outputs/ are read")
    ap.add_argument("--out-dir", type=Path, default=CODE_ROOT / OUT)
    ap.add_argument("--accuracy", type=Path, default=None, help=f"default <repo-root>/{ACCURACY}")
    ap.add_argument("--usalign", type=Path, default=None)
    ap.add_argument("--seeds", type=int, default=5, help="seeds (sample 0 of each) for the d_TM spread")
    ap.add_argument("--overwrite", action="store_true", help="replace existing outputs")
    a = ap.parse_args(argv)
    out_files = [a.out_dir / "dtm.json", a.out_dir / "transfer_vs_dtm.json"]
    if not a.overwrite and any(p.exists() for p in out_files):
        raise SystemExit(f"{a.out_dir} already holds outputs; pass --overwrite or another --out-dir")
    binary = find_usalign(a.usalign)
    dtm = compute_dtm(a.repo_root, lambda t, r: run_usalign(binary, t, r), n_seeds=a.seeds)
    acc = json.loads((a.accuracy or a.repo_root / ACCURACY).read_text())
    res = evaluate(dtm, acc, a.repo_root)
    res["accuracy_json"] = str(a.accuracy or a.repo_root / ACCURACY)
    res["usalign"] = str(binary)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    out_files[0].write_text(json.dumps(dtm, indent=1))
    out_files[1].write_text(json.dumps(res, indent=1))
    print(f"{'target':10s} {'id':>6s} {'TM/ref':>7s} {'TM/tgt':>7s} {'d_TM':>6s} {'d_TM sd':>7s} {'aln':>4s} {'RMSD':>5s}")
    for t, r in dtm.items():
        print(f"{t:10s} {r['seq_identity']:6.3f} {r['tm_by_ref']:7.4f} {r['tm_by_target']:7.4f} {r['d_tm']:6.3f} "
              f"{r['d_tm_seeds']['sd']:7.3f} {r['aligned_length']:4d} {r['rmsd']:5.2f}")
    for name, by in res["fits"].items():
        print(f"{name:18s} " + "  ".join(f"{dn}: rho {f['spearman_rho']:+.2f} p {f['spearman_p']:.3f} r2 {f['linear_r2']:.2f} decay {f['decay']}"
                                         for dn, f in by.items()))
    print("wrote", *out_files)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
