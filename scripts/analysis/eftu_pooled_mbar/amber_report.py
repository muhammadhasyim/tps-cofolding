"""Plan C5 gate and AMBER–AMARO comparison for the restrained AMBER (OBC2) string scoring.

Per condition, from ``amber_strings/frames/<cond>.json`` and every ``amber_strings/results/<cond>/shard_*.jsonl``
(last line per frame wins):

* coverage: AMARO frames scored ok / listed (gate ≥ 95 %), string images with ≥ K scored frames;
* outliers: frames of a string whose protein or assembly energy lies > 5 MAD from that string's median (listed in
  ``outlier_keys`` and ``assembly_outlier_keys``; the gallery leaves them out of the plotted profiles);
* condition-wide assembly check: frames whose assembly total is > 5 MAD from the condition-wide median (MAD scaled by 1.4826);
* C5 gate pass: crystal checks pass, AMARO gate ≥ 95 %, string outliers ≤ 1 % of tested frames per scope (left out of
  the profiles), and condition-wide assembly outlier fraction < 1 %;
* AMBER–AMARO: Pearson and Spearman r over the AMARO frames both scored (protein scope, since AMARO is protein-only),
  and along each string whose plane uses AMARO's dumped CVs, r between the per-image AMBER mean and the mean AMARO
  energy of AMARO frames within ``radius`` bins of the image;
* crystal checks: copied from ``w1d_amber/results.json`` (finite energy, heavy-atom RMSD < 0.5 Å after relaxation).

Output: ``amber_strings/report.json`` and ``amber_strings/report.md``.

Usage::

    python -m scripts.analysis.eftu_pooled_mbar.amber_report [--out <path>]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.analysis.eftu_pooled_mbar.cells import CONDS, OUT, ROOT

AMARO = ROOT / "outputs/analysis/eftu_expanded_20261101/amaro"
AS = OUT / "amber_strings"


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def extract_assembly_protocol(r: dict) -> str | None:
    if not isinstance(r, dict):
        return None
    if "assembly_protocol" in r and r["assembly_protocol"] is not None:
        return str(r["assembly_protocol"])
    ass = r.get("assembly_amber")
    if isinstance(ass, dict) and "assembly_protocol" in ass and ass["assembly_protocol"] is not None:
        return str(ass["assembly_protocol"])
    return None


class ScoredDict(dict):
    has_proto: bool = False


def scored(cond: str, as_dir: Path = AS) -> ScoredDict:
    recs: dict[tuple[str, int], dict] = {}
    has_proto = False
    scopes = ["protein_amber"] + ([] if cond == "apo" else ["assembly_amber"])

    def passed(r: dict) -> bool:
        return all(isinstance(r.get(s), dict) and r[s].get("status") == "ok" for s in scopes)

    for f in sorted((as_dir / "results" / cond).glob("shard_*.jsonl")):
        for line in f.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if extract_assembly_protocol(r) is not None:
                has_proto = True
            # files are read in name order, not time order: a rejected line must not replace a scored one
            if passed(r) or not passed(recs.get((r["method"], int(r["row"])), {})):
                recs[(r["method"], int(r["row"]))] = r
    ok = ScoredDict({k: r for k, r in recs.items() if passed(r)})
    ok.has_proto = has_proto
    return ok


def condition_outliers(e: dict[tuple[str, int], float]) -> set[tuple[str, int]]:
    """Frames > 5 MAD (scaled by 1.4826) from the condition-wide median. The per-string test only sees frames on strings;
    a relaxation that failed on an AMARO-only frame (apo iid row 272205: 2.7e7 kJ/mol) would otherwise reach the plots."""
    if not e:
        return set()
    v = np.array(list(e.values()))
    med, mad = np.median(v), 1.4826 * np.median(np.abs(v - np.median(v)))
    return {key for key, x in e.items() if abs(x - med) > 5 * mad} if mad > 0 else set()


def condition(cond: str, crystal_ok: bool | None = None, as_dir: Path = AS) -> dict:
    if crystal_ok is None:
        try:
            w1d = json.loads((OUT / "w1d_amber" / "results.json").read_text())["acceptance"]["crystal_or_near_crystal"]
            crystal_ok = bool(w1d.get("all_pass", False)) and all(bool(f.get("passed", False)) for f in w1d.get("frames", []))
        except Exception:
            crystal_ok = False

    spec = json.loads((as_dir / "frames" / f"{cond}.json").read_text())
    ok = scored(cond, as_dir=as_dir)
    listed = {(f["method"], int(f["row"])) for f in spec["frames"]}
    for key in [key for key in ok if key not in listed]:  # frames of an earlier list (moved strings, old protocol)
        del ok[key]
    k = spec["k_per_image"]
    e = {key: float(r["protein_amber"]["total"]) for key, r in ok.items()}
    amaro_keys = [(f["method"], int(f["row"])) for f in spec["frames"] if "amaro" in f["sources"]]
    images: dict[str, list[tuple[str, int]]] = defaultdict(list)  # "pair:path:j" -> frames
    for f in spec["frames"]:
        for s in f["sources"]:
            if s != "amaro":
                images[s].append((f["method"], int(f["row"])))
    strings: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    n_img_full = 0
    for tag, keys in images.items():
        pair, path, j = tag.rsplit(":", 2)
        vals = [e[x] for x in keys if x in e]
        n_img_full += len(vals) >= k
        strings[f"{pair}:{path}"][int(j)] = vals

    # outliers: > 5 MAD from the string median, over every scored frame of the string (protein). Each frame counts once
    # (frames near several images of a string would otherwise repeat and shrink the MAD towards zero), and the MAD is
    # scaled by 1.4826 (5 MAD = 5 sigma for normal scatter), as in the condition-wide check below.
    n_out, n_tot, worst, out_keys = 0, 0, [], set()
    for sid, imgs in strings.items():
        keys = sorted({x for tag, ks in images.items() if tag.rsplit(":", 1)[0] == sid for x in ks if x in e})
        v = np.array([e[x] for x in keys])
        if v.size < 8:
            continue
        med, mad = np.median(v), 1.4826 * np.median(np.abs(v - np.median(v)))
        if mad <= 0:
            continue
        dev = np.abs(v - med) / mad
        out_keys.update(k for k, d in zip(keys, dev) if d > 5)
        n_out += int((dev > 5).sum())
        n_tot += v.size
        worst.append((float(dev.max()), sid))

    protein_cond_out = condition_outliers(e)
    out_keys |= protein_cond_out

    # outliers: > 5 MAD from the string median (assembly, conditions other than apo)
    n_ass_out, n_ass_tot, ass_worst, ass_out_keys = 0, 0, [], set()
    if cond != "apo":
        e_ass = {key: float(r["assembly_amber"]["total"]) for key, r in ok.items()
                 if isinstance(r.get("assembly_amber"), dict) and "total" in r["assembly_amber"]}
        for sid, imgs in strings.items():
            keys = sorted({x for tag, ks in images.items() if tag.rsplit(":", 1)[0] == sid for x in ks if x in e_ass})
            v = np.array([e_ass[x] for x in keys])
            if v.size < 8:
                continue
            med, mad = np.median(v), 1.4826 * np.median(np.abs(v - np.median(v)))
            if mad <= 0:
                continue
            dev = np.abs(v - med) / mad
            ass_out_keys.update(k for k, d in zip(keys, dev) if d > 5)
            n_ass_out += int((dev > 5).sum())
            n_ass_tot += v.size
            ass_worst.append((float(dev.max()), sid))

    # condition-wide check: assembly total > 5 MAD from condition-wide median (MAD scaled by 1.4826)
    n_cond_out = 0
    frac_cond_out = 0.0
    if cond != "apo":
        totals = np.array([float(r["assembly_amber"]["total"]) for r in ok.values()
                           if isinstance(r.get("assembly_amber"), dict) and "total" in r["assembly_amber"]])
        if totals.size > 0:
            med_c = np.median(totals)
            mad_c = 1.4826 * np.median(np.abs(totals - med_c))
            if mad_c > 0:
                dev_c = np.abs(totals - med_c) / mad_c
                n_cond_out = int((dev_c > 5).sum())
            frac_cond_out = float(n_cond_out / totals.size)

    # AMBER vs AMARO on common frames, and along strings on AMARO's CV planes
    z = np.load(AMARO / f"{cond}_amaro.npz")
    am = {(str(m), int(r)): float(x) for m, r, x in zip(z["method"], z["new_trow"], z["energy"])}
    common = [x for x in amaro_keys if x in e and x in am and np.isfinite(am[x])]
    frame_r = None
    if len(common) >= 10:
        a, b = np.array([e[x] for x in common]), np.array([am[x] for x in common])
        kept = np.array([x not in out_keys for x in common])
        frame_r = {"n": len(common), "n_outliers_left_out": int((~kept).sum()), "pearson": float(np.corrcoef(a[kept], b[kept])[0, 1]),
                   "pearson_with_outliers": float(np.corrcoef(a, b)[0, 1]), "spearman": spearman(a, b)}
    along = {}
    for sid, imgs in strings.items():
        pair, _path = sid.split(":", 1)
        cx, cy = pair.split("__")
        if f"cv:{cx}" not in z.files or f"cv:{cy}" not in z.files:
            continue
        summ = json.loads((OUT / spec["root"] / cond / pair / "pair_summary.json").read_text())
        pp = next((b["primary_path"] for b in summ["pathways"]["basin_pairs"]
                   if isinstance(b.get("primary_path"), dict) and b["primary_path"].get("path_id") == _path), None)
        if pp is None:
            continue
        sc = np.load(OUT / spec["root"] / cond / pair / "surface_and_catalogs.npz")
        dx, dy = float(sc["xe"][1] - sc["xe"][0]), float(sc["ye"][1] - sc["ye"][0])
        ax, ay, ae = z[f"cv:{cx}"], z[f"cv:{cy}"], z["energy"]
        A, B = [], []
        for j, (px, py) in enumerate(pp["string_xy"]):
            near = np.flatnonzero((np.hypot((ax - px) / dx, (ay - py) / dy) <= 1.5) & np.isfinite(ae))
            if near.size >= 3 and len(imgs.get(j, [])) >= 3:
                A.append(np.mean(imgs[j]))
                B.append(np.mean(ae[near]))
        if len(A) >= 5:
            along[sid] = {"n_images": len(A), "pearson": float(np.corrcoef(A, B)[0, 1]), "spearman": spearman(np.array(A), np.array(B))}
    amaro_ok = sum(x in e for x in amaro_keys)
    amaro_gate_95pct = amaro_ok >= 0.95 * len(amaro_keys)
    listed = {(f["method"], int(f["row"])) for f in spec["frames"]}

    # C5 gate: crystal checks, AMARO coverage, and no systematic failure. Isolated string outliers are left out of the
    # plotted profiles (outlier_keys), so they may exist, but at most 1 % of tested frames per scope; and at most 1 %
    # of the condition's frames may sit > 5 MAD from the condition-wide assembly median (a broken protocol, not noise).
    c5_pass = bool(
        crystal_ok
        and amaro_gate_95pct
        and n_out <= 0.01 * max(n_tot, 1)
        and n_ass_out <= 0.01 * max(n_ass_tot, 1)
        and frac_cond_out < 0.01
        and len(protein_cond_out) < 0.01 * max(len(e), 1)
    )

    res = {
        "frames_listed": len(spec["frames"]),
        "frames_scored": len(listed & set(ok)),
        "frames_scored_off_list": len(set(ok) - listed),
        "amaro_listed": len(amaro_keys),
        "amaro_scored": amaro_ok,
        "amaro_coverage": amaro_ok / max(1, len(amaro_keys)),
        "amaro_gate_95pct": amaro_gate_95pct,
        "string_images": len(images),
        "string_images_with_k": n_img_full,
        "k": k,
        "outliers_gt5mad": n_out,
        "outlier_frames_tested": n_tot,
        "worst_outliers": sorted(worst)[-5:],
        "protein_frames_gt5mad_condition": len(protein_cond_out),
        "outlier_keys": sorted(out_keys),
        "assembly_outliers_gt5mad": n_ass_out,
        "assembly_outlier_frames_tested": n_ass_tot,
        "assembly_worst_outliers": sorted(ass_worst)[-5:],
        "assembly_outlier_keys": sorted(ass_out_keys),
        "assembly_frames_gt5mad_condition": n_cond_out,
        "assembly_fraction_gt5mad_condition": frac_cond_out,
        "c5_pass": c5_pass,
        "amber_vs_amaro_frames": frame_r,
        "amber_vs_amaro_along_strings": along,
    }

    if ok.has_proto:
        proto_counts = Counter()
        for r in ok.values():
            p = extract_assembly_protocol(r)
            proto_counts[p if p is not None else "untagged"] += 1
        res["assembly_protocols"] = dict(proto_counts)

    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else "")
    ap.add_argument("--out", type=Path, default=AS,
                    help="directory or file to write report.json and report.md (default: AS)")
    ap.add_argument("--as-dir", type=Path, default=AS,
                    help="amber_strings directory to read frames and results from (default: AS)")
    args = ap.parse_args(argv)
    out = args.out
    if out.suffix == ".json":
        json_out = out
        md_out = out.with_suffix(".md")
    elif out.suffix == ".md":
        md_out = out
        json_out = out.with_suffix(".json")
    else:
        json_out = out / "report.json"
        md_out = out / "report.md"

    json_out.parent.mkdir(parents=True, exist_ok=True)

    w1d = json.loads((OUT / "w1d_amber" / "results.json").read_text())["acceptance"]["crystal_or_near_crystal"]
    crystal_ok = bool(w1d.get("all_pass", False)) and all(bool(f.get("passed", False)) for f in w1d.get("frames", []))
    rep = {"crystal": w1d, "conditions": {c: condition(c, crystal_ok=crystal_ok, as_dir=args.as_dir) for c in CONDS}}
    rep["c5_pass"] = all(r["c5_pass"] for r in rep["conditions"].values())

    md = [
        "# Restrained AMBER (OBC2) along the strings: C5 gate",
        "",
        "Crystal checks (finite energy, heavy-atom RMSD < 0.5 Å after relaxation): "
        + ", ".join(f"{f['crystal_id']} {f['heavy_atom_rmsd_A']:.2f} Å {'pass' if f['passed'] else 'FAIL'}" for f in w1d["frames"]),
        "",
        "| condition | scored / listed | AMARO frames scored | ≥95 % | string images with ≥ K | protein >5 MAD | assembly >5 MAD | assembly cond-wide >5 MAD | C5 pass | AMBER–AMARO r (frames) | strings compared, median r |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c, r in rep["conditions"].items():
        fr = r["amber_vs_amaro_frames"]
        al = [x["pearson"] for x in r["amber_vs_amaro_along_strings"].values()]
        ass_str = "—" if c == "apo" else f"{r['assembly_outliers_gt5mad']} / {r['assembly_outlier_frames_tested']}"
        ass_cond_str = "—" if c == "apo" else (f"{r['assembly_frames_gt5mad_condition']} ({100 * r['assembly_fraction_gt5mad_condition']:.2f} %)" if r["frames_scored"] > 0 else "—")
        c5_str = "pass" if r["c5_pass"] else "FAIL"
        md.append(f"| {c} | {r['frames_scored']} / {r['frames_listed']} | {r['amaro_scored']} / {r['amaro_listed']} "
                  f"({100 * r['amaro_coverage']:.0f} %) | {'yes' if r['amaro_gate_95pct'] else 'no'} | "
                  f"{r['string_images_with_k']} / {r['string_images']} | {r['outliers_gt5mad']} / {r['outlier_frames_tested']} | "
                  f"{ass_str} | {ass_cond_str} | {c5_str} | "
                  + (f"{fr['pearson']:.2f} (Spearman {fr['spearman']:.2f}, n {fr['n']}, {fr['n_outliers_left_out']} outliers left out)" if fr else "—") + " | "
                  + (f"{len(al)}, {np.median(al):.2f}" if al else "—") + " |")

    proto_lines = []
    for c, r in rep["conditions"].items():
        if "assembly_protocols" in r:
            counts_str = ", ".join(f"{k}: {v}" for k, v in sorted(r["assembly_protocols"].items()))
            proto_lines.append(f"- **{c}**: {counts_str}")
    if proto_lines:
        md.extend(["", "### Assembly protocols", *proto_lines])

    json_out.write_text(json.dumps(rep, indent=1, default=float))
    md_out.write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
