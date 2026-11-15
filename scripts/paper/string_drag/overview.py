"""All dragged systems side by side: the energy a system pays along each model string, against the model's own -ln p.

    PYTHONPATH=src:. .pixi/envs/default/bin/python -m scripts.paper.string_drag.overview [system ...]
Reads the refined drags of every system and force field that has finished (report.load), writes
outputs/analysis/string_drag_20261113/overview.{png,pdf,json,md}. Systems without a finished drag are listed as missing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.paper.string_drag import report as R

OUT = R.OUT
COL = {"amber": "#1f4e79", "amaro": "#c0392b"}
NAME = {"amber": "ff14SB/GAFF, implicit solvent", "amaro": "AMARO (protein only)"}
TITLE = {
    "chignolin": "Chignolin", "mek1": "MAP2K1–FZC", "p38_apo": "p38α, ligand-free (Tyr35 gate)",
    "eftu_apo": "EF-Tu, nucleotide-free", "eftu_gnp_switch": "EF-Tu·GppNHp, switch I",
    "eftu_gdp_couple": "EF-Tu·GDP, domain I and switch I", "eftu_ternary": "EF-Tu ternary complex",
    "eftu_aurodox": "EF-Tu·GDP·aurodox, main path", "eftu_aurodox_b2": "EF-Tu·GDP·aurodox, branch 2",
    "eftu_aurodox_b3": "EF-Tu·GDP·aurodox, branch 3", "eftu_aurodox_b4": "EF-Tu·GDP·aurodox, branch 4",
    "eftu_aurodox_b5": "EF-Tu·GDP·aurodox, branch 5",
    "rnp_8a3a_kyr": "8A3A–KYR", "rnp_8c3u_t9c": "8C3U–T9C", "rnp_8cjg_uv3": "8CJG–UV3",
}


def collect(names: list[str]) -> dict:
    from scripts.paper.string_drag.systems import SYSTEMS

    out = {}
    for name in names:
        try:
            S = SYSTEMS[name]()
        except Exception as exc:  # a system whose inputs are not on disk
            out[name] = {"error": f"{type(exc).__name__}: {exc}"}
            continue
        entry = {"marks": {k: int(v) for k, v in S["marks"].items()}, "cv_names": S["cv_names"], "n_points": int(len(S["path"])),
                 "path": np.asarray(S["path"], dtype=float).round(6).tolist(),
                 "model_F": [float(v) for v in S["model_F"]] if S.get("model_F") is not None else None, "backends": {}}
        for be in S["backends"]:
            folder = OUT / name / be
            if not list(folder.glob("rep*.npz")):
                entry["backends"][be] = {"status": "not run"}
                continue
            try:
                d = R.load(folder, S["atoms"])
            except SystemExit as exc:
                entry["backends"][be] = {"status": f"no usable drag: {exc}"}
                continue
            if "ref_u" not in d:
                entry["backends"][be] = {"status": "not refined"}
                continue
            er = d["ref_u"] - R.zero(d)
            env = er.min(axis=0)
            best = er.argmin(axis=0)
            # Each start measured from its own first point. For a whole protein the starts differ by tens of kcal/mol
            # for reasons unrelated to the path, so the lowest of the drags is then just the lowest start.
            rel = d["ref_u"] - d["ref_u"][:, :1]
            med = np.median(rel, axis=0)
            # a drag over every second string point (--stride 2) has fewer points than the string: a mark keeps its place
            at = lambda i: int(round(i * (rel.shape[1] - 1) / max(len(S["path"]) - 1, 1)))
            entry["backends"][be] = {
                "status": "done", "n_usable": int(len(er)), "dropped": [list(x) for x in d["dropped"]],
                "lowest": np.round(env, 3).tolist(), "each": np.round(er, 3).tolist(),
                "within_each_start": np.round(rel, 3).tolist(), "median_within": np.round(med, 3).tolist(),
                "at_marks": {k: [round(float(v), 2) for v in (np.median(rel[:, at(i)]), rel[:, at(i)].min(), rel[:, at(i)].max())]
                             for k, i in S["marks"].items()},
                "at_marks_lowest_of_drags": {k: round(float(env[at(i)]), 2) for k, i in S["marks"].items()},
                "spread_of_starts_at_first_point": round(float(er[:, 0].max() - er[:, 0].min()), 2),
                "highest": {"index": int(med.argmax()), "kcal": round(float(med.max()), 2)},
                "largest_step": round(float(np.abs(np.diff(rel, axis=1)).max()), 2),
                "return_mismatch_before_refinement": [round(float(v), 2) for v in np.percentile(d["u_back"][:, 0] - R.zero(d), [0, 50, 100])],
                "rmsd_to_model": [round(float(v), 2) for v in np.percentile(d["ref_rmsd_model"][best, np.arange(len(best))], [0, 50, 100])],
            }
        out[name] = entry
    return out


def figure(data: dict, dest: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [n for n, e in data.items() if "error" not in e and any(b.get("status") == "done" for b in e["backends"].values())]
    if not names:
        return
    ncol = 2 if len(names) > 1 else 1
    nrow = int(np.ceil(len(names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(6.4 * ncol, 3.1 * nrow), squeeze=False)
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    for ax, name in zip(axes.ravel(), names):
        e = data[name]
        x = np.arange(e["n_points"])
        for be, b in e["backends"].items():
            if b.get("status") != "done":
                continue
            xb = np.linspace(0, e["n_points"] - 1, len(b["median_within"]))  # a strided drag spans the same string
            for row in b["within_each_start"]:
                ax.plot(xb, row, color=COL[be], lw=0.5, alpha=0.4)
            ax.plot(xb, b["median_within"], color=COL[be], lw=2.0, label=f"{NAME[be]} (median of {b['n_usable']} starts; thin: each)")
        ax.set_ylabel("energy of the dragged system\nfrom its first point (kcal/mol)")
        ax.set_xlabel("string point")
        vals = np.concatenate([np.ravel(b["within_each_start"]) for b in e["backends"].values() if b.get("status") == "done"])
        lo_e, hi_e = min(float(vals.min()), 0.0), max(float(vals.max()), 1.0)
        ax.set_ylim(lo_e - 0.08 * (hi_e - lo_e), lo_e + 1.75 * (hi_e - lo_e))  # head room for the legend
        if e["model_F"] is not None:
            t = ax.twinx()
            f = np.array(e["model_F"]) - e["model_F"][0]
            t.plot(x[: len(f)], f, color="#6b46c1", lw=1.4, ls="--", label="model, $-\\ln p$ on its surface")
            t.set_ylabel("model $-\\ln p$\n(relative to the first point)", color="#6b46c1")
            t.tick_params(axis="y", colors="#6b46c1")
            lo, top = min(f.min(), 0.0), max(f.max(), 1.0)
            t.set_ylim(lo - 0.06 * (top - lo), lo + 1.9 * (top - lo))
            h2, l2 = t.get_legend_handles_labels()
        else:
            h2, l2 = [], []
        h1, l1 = ax.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7.5, frameon=False, loc="upper left")
        for k, i in e["marks"].items():
            ax.axvline(i, color="0.8", lw=0.6, zorder=0)
            ax.text(i, ax.get_ylim()[1], k, ha="center", va="bottom", fontsize=8.5, color="0.25")
        ax.set_title(TITLE.get(name, name), fontsize=10, pad=12)
    fig.tight_layout()
    fig.savefig(dest.with_suffix(".png"), dpi=170, bbox_inches="tight")
    fig.savefig(dest.with_suffix(".pdf"), bbox_inches="tight")


def table(data: dict) -> str:
    rows = ["| system | force field | usable starts | energy at the marked states, each start from its own first point: median (min to max), kcal/mol "
            "| highest point of the median | largest step of any start | spread of the starts at the first point | RMSD to model structures (Å, min/median/max) |",
            "|---|---|---|---|---|---|---|---|"]
    for name, e in data.items():
        if "error" in e:
            rows.append(f"| {TITLE.get(name, name)} | | | not prepared: {e['error']} | | | | |")
            continue
        for be, b in e["backends"].items():
            if b.get("status") != "done":
                rows.append(f"| {TITLE.get(name, name)} | {NAME[be]} | | {b['status']} | | | | |")
                continue
            marks = ", ".join(f"{k}: {v[0]} ({v[1]} to {v[2]})" for k, v in b["at_marks"].items())
            rows.append(f"| {TITLE.get(name, name)} | {NAME[be]} | {b['n_usable']} (dropped {len(b['dropped'])}) | {marks} | "
                        f"{b['highest']['kcal']} at point {b['highest']['index']} | {b['largest_step']} | "
                        f"{b['spread_of_starts_at_first_point']} | {' / '.join(str(v) for v in b['rmsd_to_model'])} |")
    return "\n".join(rows) + "\n"


def main() -> None:
    from scripts.paper.string_drag.systems import SYSTEMS

    ap = argparse.ArgumentParser()
    ap.add_argument("systems", nargs="*", default=list(SYSTEMS))
    a = ap.parse_args()
    data = collect(a.systems)
    (OUT / "overview.json").write_text(json.dumps(data, indent=1))
    (OUT / "overview.md").write_text(table(data))
    figure(data, OUT / "overview")
    print(table(data))


if __name__ == "__main__":
    main()
