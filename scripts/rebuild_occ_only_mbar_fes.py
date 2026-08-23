"""Post-hoc MBAR FES for pace100 occupancy-only path_weight runs (local + Slurm)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.mbar_fes_from_checkpoints import rebuild_mbar_fes

ROOT = Path("/scratch/mh7373/tps-cofolding")
OUT = ROOT / "outputs/oneopes/deposit_weight_mbar_compare"
KBT = 2.4943398
BURNIN = 0.4
EPOCH_GROUP = 0

CELLS: dict[str, dict] = {
    "local_cryptic_occ_only": {
        "run": ROOT / "outputs/oneopes/cryptic_heun_dense_regrow_path_weight_pace100_occ_only_n200",
        "xlabel": "rmsd_to_apo",
        "grid_min": 0.0,
        "grid_max": 2.5,
        "sigma": 0.15,
        "cv_index": 0,
    },
    "local_mek1_occ_only": {
        "run": ROOT / "outputs/oneopes/mek1_heun_dense_regrow_path_weight_pace100_occ_only_n200",
        "xlabel": "ligand_pocket_dist",
        "grid_min": 0.0,
        "grid_max": 5.0,
        "sigma": 0.15,
        "cv_index": 0,
    },
    "slurm_cryptic_occ_only": {
        "run": ROOT / "outputs/class_ladder_path_weight_pace100_occ_only_n50k/cryptic/regrow_path_weight",
        "xlabel": "rmsd_to_apo",
        "grid_min": 0.0,
        "grid_max": 2.5,
        "sigma": 0.15,
        "cv_index": 0,
    },
    "slurm_mek1_occ_only": {
        "run": ROOT / "outputs/class_ladder_path_weight_pace100_occ_only_n50k/mek1/regrow_path_weight",
        "xlabel": "ligand_pocket_dist",
        "grid_min": 0.0,
        "grid_max": 5.0,
        "sigma": 0.15,
        "cv_index": 0,
    },
    "slurm_chignolin_occ_only": {
        "run": ROOT / "outputs/class_ladder_path_weight_pace100_occ_only_n50k/chignolin/regrow_path_weight",
        "xlabel": "d_asp3n_gly7o",
        "grid_min": 2.5,
        "grid_max": 9.0,
        "sigma": 0.12,
        "cv_index": 0,
    },
}


def _support(fes: np.ndarray) -> dict[str, float | int]:
    finite = np.isfinite(fes)
    if not finite.any():
        return {"frac_lt_10kbt": 0.0, "f_max": float("nan"), "n_minima": 0}
    return {
        "frac_lt_10kbt": float(np.mean(fes[finite] < 10.0)),
        "f_max": float(np.nanmax(fes[finite])),
        "n_minima": sum(
            1
            for i in range(1, len(fes) - 1)
            if fes[i] < 8.0 and fes[i] <= fes[i - 1] and fes[i] <= fes[i + 1]
        ),
    }


def _dump_coverage(run: Path) -> dict[str, object]:
    ck = sorted((run / "checkpoints").glob("step_*"), key=lambda p: p.name)
    for child in reversed(ck):
        dump_path = child / "all_replicas_cv_dump.json"
        if dump_path.is_file():
            dump = json.loads(dump_path.read_text())
            samples = dump.get("samples") or []
            names = dump.get("stored_cv_names") or dump.get("dump_cvs") or []
            cvs = np.asarray([s["cv"] for s in samples], dtype=np.float64)
            reps = np.asarray([int(s.get("replica_idx", -1)) for s in samples], dtype=int)
            out: dict[str, object] = {
                "source_dump": str(dump_path),
                "n_dump_samples": len(samples),
                "cv_names": list(names),
            }
            if cvs.size == 0:
                return out
            r0 = reps == 0
            for i, name in enumerate(names[: cvs.shape[1]]):
                col = cvs[:, i]
                out[str(name)] = {
                    "r0_min": float(np.min(col[r0])) if r0.any() else None,
                    "r0_max": float(np.max(col[r0])) if r0.any() else None,
                    "all_min": float(np.min(col)),
                    "all_max": float(np.max(col)),
                }
            return out
    return {}


def _plot_one(name: str, spec: dict, summary: dict, coverage: dict) -> Path:
    payload = json.loads(Path(summary["json"]).read_text())
    grid = np.asarray(payload["grid_cv"], dtype=np.float64)
    fes = np.asarray(payload["fes_kbt"], dtype=np.float64)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), constrained_layout=True)
    ax = axes[0]
    ax.plot(grid, fes, color="C0", lw=2.0)
    ax.set_xlabel(spec["xlabel"])
    ax.set_ylabel(r"$F / k_{\mathrm{B}}T$")
    ax.set_title(
        f"{name}  step={summary.get('source_mc_step')}  "
        f"ESS={payload.get('effective_sample_size', float('nan')):.1f}  "
        f"r0 ESS/n={payload.get('ess_over_n_replica0', float('nan')):.3f}"
    )
    ax.grid(alpha=0.3)
    ax.set_ylim(-0.5, min(25.0, float(np.nanmax(fes)) + 1.0))

    axh = axes[1]
    dump_path = coverage.get("source_dump")
    cov = coverage.get(spec["xlabel"])
    if dump_path:
        dump = json.loads(Path(str(dump_path)).read_text())
        names = dump.get("stored_cv_names") or dump.get("dump_cvs") or []
        idx = names.index(spec["xlabel"]) if spec["xlabel"] in names else 0
        samples = dump.get("samples") or []
        cvs = np.asarray([s["cv"][idx] for s in samples], dtype=np.float64)
        reps = np.asarray([int(s.get("replica_idx", -1)) for s in samples], dtype=int)
        bins = np.linspace(spec["grid_min"], spec["grid_max"], 40)
        axh.hist(cvs, bins=bins, density=True, alpha=0.45, color="C1", label="all rungs")
        if (reps == 0).any():
            axh.hist(cvs[reps == 0], bins=bins, density=True, alpha=0.7, color="C0", label="replica 0")
        axh.legend(frameon=False, fontsize=8)
    axh.set_xlabel(spec["xlabel"])
    axh.set_ylabel("sample density")
    if isinstance(cov, dict):
        axh.set_title(
            f"r0 [{cov.get('r0_min'):.2f}, {cov.get('r0_max'):.2f}]  "
            f"all [{cov.get('all_min'):.2f}, {cov.get('all_max'):.2f}]"
        )
    png = OUT / f"{name}_mbar_fes.png"
    fig.savefig(png, dpi=150)
    plt.close(fig)
    return png


def _plot_panels(index: dict) -> Path:
    pairs = [
        ("local_cryptic_occ_only", "slurm_cryptic_occ_only", "cryptic rmsd_to_apo"),
        ("local_mek1_occ_only", "slurm_mek1_occ_only", "MEK1 ligand_pocket_dist"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)
    for ax, (left, right, title) in zip(axes, pairs, strict=False):
        for key, color, label in ((left, "C0", "local wrap"), (right, "C1", "Slurm")):
            cell = index["cells"].get(key)
            if not cell:
                continue
            data = json.loads(Path(cell["json"]).read_text())
            ax.plot(data["grid_cv"], data["fes_kbt"], lw=1.8, color=color, label=label)
        ax.set_ylim(-0.5, 25.0)
        ax.set_xlabel(title.split()[-1])
        ax.set_ylabel(r"$F / k_{\mathrm{B}}T$")
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=0.3)
    png = OUT / "occ_only_local_vs_slurm_mbar_fes.png"
    fig.savefig(png, dpi=150)
    plt.close(fig)
    return png


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    index: dict[str, object] = {
        "kbt": KBT,
        "burnin_fraction": BURNIN,
        "epoch_group": EPOCH_GROUP,
        "note": "Ongoing occ_only path_weight runs; epoch_group=0 is approximate while bias still grows.",
        "cells": {},
    }
    for name, spec in CELLS.items():
        run = spec["run"]
        if not (run / "checkpoints").is_dir():
            logging.warning("skip %s: missing checkpoints under %s", name, run)
            continue
        out_json = OUT / f"{name}_all_replicas_mbar_fes.json"
        logging.info("rebuilding %s from %s", name, run)
        summary = rebuild_mbar_fes(
            run,
            out_path=out_json,
            cv_index=int(spec["cv_index"]),
            kbt=KBT,
            sigma=float(spec["sigma"]),
            grid_min=float(spec["grid_min"]),
            grid_max=float(spec["grid_max"]),
            n_bins=100,
            burnin_fraction=BURNIN,
            epoch_group=EPOCH_GROUP,
        )
        coverage = _dump_coverage(run)
        fes = np.asarray(summary["fes_kbt"], dtype=np.float64)
        cell = {
            "run": str(run),
            "json": str(out_json),
            "source_mc_step": summary.get("source_mc_step"),
            "effective_sample_size": summary.get("effective_sample_size"),
            "ess_over_n_replica0": summary.get("ess_over_n_replica0"),
            "mbar_ess_over_n": summary.get("mbar_ess_over_n"),
            "mbar_overlap_min": summary.get("mbar_overlap_min"),
            "support": _support(fes),
            "coverage": coverage,
        }
        cell["png"] = str(_plot_one(name, spec, cell, coverage))
        index["cells"][name] = cell
        logging.info(
            "%s step=%s ESS=%.2f r0_ESS/n=%.3f minima=%s",
            name,
            cell["source_mc_step"],
            float(cell["effective_sample_size"] or float("nan")),
            float(cell["ess_over_n_replica0"] or float("nan")),
            cell["support"]["n_minima"],
        )
    index["panel_png"] = str(_plot_panels(index))
    (OUT / "occ_only_index.json").write_text(json.dumps(index, indent=2) + "\n")
    print(json.dumps(index, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
