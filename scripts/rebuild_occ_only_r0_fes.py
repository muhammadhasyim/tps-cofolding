"""Post-hoc replica-0-only reweighted FES for pace100 occupancy-only runs.

Unlike MBAR (even on a single rung), this uses only terminal samples collected
while replica 0 held the trajectory, reweighted by explore bias alone.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.analyze_class_ladder_probe import newest_dump
from scripts.rebuild_occ_only_mbar_fes import CELLS, OUT, _support
from tps_cofolding.evaluation.tps.oneopes_fes import (
    compute_replica0_reweight_fes,
    filter_replica_samples,
    reweight_ess_summary,
)
from tps_cofolding.utils.atomic_json import atomic_write_json

ROOT = Path("/scratch/mh7373/tps-cofolding")
KBT = 2.4943398
BURNIN = 0.4


def _json_ready(payload: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in payload.items():
        if isinstance(value, np.ndarray):
            out[key] = value.tolist()
        elif isinstance(value, (np.floating, np.integer)):
            out[key] = value.item()
        else:
            out[key] = value
    return out


def rebuild_r0_fes(
    run: Path,
    *,
    cv_index: int,
    sigma: float,
    grid_min: float,
    grid_max: float,
    n_bins: int = 100,
    burnin_fraction: float = BURNIN,
    kbt: float = KBT,
) -> dict[str, Any]:
    dump_path = newest_dump(run)
    dump = json.loads(dump_path.read_text())
    rows = filter_replica_samples(dump.get("samples", []), replica_idx=0)
    if not rows:
        raise ValueError(f"{dump_path} has no replica-0 samples")
    fes = compute_replica0_reweight_fes(
        rows,
        cv_index=int(cv_index),
        kbt=float(kbt),
        sigma=float(sigma),
        grid_min=float(grid_min),
        grid_max=float(grid_max),
        n_bins=int(n_bins),
        burnin_fraction=float(burnin_fraction),
    )
    ess = reweight_ess_summary(rows, kbt0=float(kbt), normalize_per_replica=False)
    fes.update(ess)
    fes["source_dump"] = str(dump_path)
    fes["estimator"] = "replica0_reweight"
    fes["note"] = (
        "Replica-0 terminals only; reweighted by explore_bias_kbt "
        "(no MBAR, no hot-replica pooling)."
    )
    return fes


def _plot_r0_vs_mbar(
    name: str,
    spec: dict[str, Any],
    r0_summary: dict[str, Any],
    qlegal_index: dict[str, Any] | None,
) -> Path:
    fig, ax = plt.subplots(figsize=(6.5, 3.8), constrained_layout=True)
    grid = np.asarray(r0_summary["grid_cv"], dtype=np.float64)
    fes = np.asarray(r0_summary["fes_kbt"], dtype=np.float64)
    ess_n = float(r0_summary.get("ess_over_n_replica0") or 0.0)
    ax.plot(
        grid,
        fes,
        color="C2",
        lw=2.2,
        label=(
            f"r0 reweight  n={r0_summary.get('n_samples')}  "
            f"ESS/n={ess_n:.3f}"
        ),
    )
    if qlegal_index is not None:
        cell = (qlegal_index.get("cells") or {}).get(name) or {}
        for cand in cell.get("candidates") or []:
            if cand.get("max_replica") is None:
                style = {"color": "C3", "ls": "--", "lw": 1.2, "alpha": 0.7}
            elif cand is cell.get("recommended"):
                style = {"color": "C0", "ls": "-", "lw": 1.8, "alpha": 1.0}
            else:
                continue
            data = json.loads(Path(cand["json"]).read_text())
            ax.plot(
                data["grid_cv"],
                data["fes_kbt"],
                label=(
                    f"MBAR {cand['cut_label']}  "
                    f"ESS/n={float(cand.get('mbar_ess_over_n') or 0.0):.3f}"
                ),
                **style,
            )
    ax.set_xlabel(str(spec["xlabel"]))
    ax.set_ylabel(r"$F / k_{\mathrm{B}}T$")
    ax.set_title(f"{name}  replica-0 vs MBAR")
    ax.set_ylim(-0.5, 25.0)
    ax.legend(frameon=False, fontsize=7)
    ax.grid(alpha=0.3)
    png = OUT / f"{name}_r0_reweight_fes.png"
    fig.savefig(png, dpi=150)
    plt.close(fig)
    return png


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    qlegal_path = OUT / "occ_only_qlegal_index.json"
    qlegal_index: dict[str, Any] | None = None
    if qlegal_path.is_file():
        qlegal_index = json.loads(qlegal_path.read_text())

    index: dict[str, Any] = {
        "kbt": KBT,
        "burnin_fraction": BURNIN,
        "estimator": "replica0_reweight",
        "note": (
            "Free energy from replica-0 terminal samples only, reweighted by "
            "explore bias. Compare to MBAR surfaces in occ_only_qlegal_index.json."
        ),
        "cells": {},
    }
    for name, spec in CELLS.items():
        run = Path(spec["run"])
        if not (run / "checkpoints").is_dir():
            logging.warning("skip %s: missing checkpoints under %s", name, run)
            continue
        out_json = OUT / f"{name}_r0_reweight_fes.json"
        logging.info("rebuilding replica-0 FES for %s from %s", name, run)
        summary = rebuild_r0_fes(
            run,
            cv_index=int(spec["cv_index"]),
            sigma=float(spec["sigma"]),
            grid_min=float(spec["grid_min"]),
            grid_max=float(spec["grid_max"]),
        )
        atomic_write_json(out_json, _json_ready(summary))
        fes = np.asarray(summary["fes_kbt"], dtype=np.float64)
        png = _plot_r0_vs_mbar(name, spec, summary, qlegal_index)
        index["cells"][name] = {
            "run": str(run),
            "json": str(out_json),
            "png": str(png),
            "n_replica0": summary.get("n_replica0"),
            "n_samples": summary.get("n_samples"),
            "effective_sample_size": summary.get("effective_sample_size"),
            "ess_over_n_replica0": summary.get("ess_over_n_replica0"),
            "support": _support(fes),
            "source_dump": summary.get("source_dump"),
        }
        logging.info(
            "  n_r0=%s ESS=%.1f ESS/n=%.4f wells=%s",
            summary.get("n_replica0"),
            float(summary.get("effective_sample_size") or float("nan")),
            float(summary.get("ess_over_n_replica0") or float("nan")),
            index["cells"][name]["support"].get("n_minima"),
        )
    atomic_write_json(OUT / "occ_only_r0_index.json", index)
    print(json.dumps(index, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
