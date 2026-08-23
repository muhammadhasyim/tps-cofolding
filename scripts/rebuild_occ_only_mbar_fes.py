"""Post-hoc MBAR FES for pace100 occupancy-only path_weight runs.

Pools only replica windows with acceptable path penalty and MBAR overlap
(the same qlegal / r0–rN logic as ``plot_class_ab_mbar_vs_opes.py``).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.generate_stochastic_heun_dense_yamls import SYSTEM_SPECS
from scripts.mbar_fes_from_checkpoints import rebuild_mbar_fes
from tps_cofolding.evaluation.tps.tempering_ladder import (
    max_replica_for_path_penalty,
    path_penalty_kl_from_r0,
)

ROOT = Path("/scratch/mh7373/tps-cofolding")
OUT = ROOT / "outputs/oneopes/deposit_weight_mbar_compare"
KBT = 2.4943398
BURNIN = 0.4
EPOCH_GROUP = 0
PATH_PENALTY_KL = 2.0
MIN_OVERLAP = 0.05
# Explicit cold-window sizes to try after the path-penalty auto cut.
EXPLICIT_CUTS = (3, 1, 0)

CELLS: dict[str, dict] = {
    "local_cryptic_occ_only": {
        "system": "cryptic",
        "run": ROOT / "outputs/oneopes/cryptic_heun_dense_regrow_path_weight_pace100_occ_only_n200",
        "xlabel": "rmsd_to_apo",
        "grid_min": 0.0,
        "grid_max": 2.5,
        "sigma": 0.15,
        "cv_index": 0,
    },
    "local_mek1_occ_only": {
        "system": "mek1",
        "run": ROOT / "outputs/oneopes/mek1_heun_dense_regrow_path_weight_pace100_occ_only_n200",
        "xlabel": "ligand_pocket_dist",
        "grid_min": 0.0,
        "grid_max": 5.0,
        "sigma": 0.15,
        "cv_index": 0,
    },
    "slurm_cryptic_occ_only": {
        "system": "cryptic",
        "run": ROOT / "outputs/class_ladder_path_weight_pace100_occ_only_n50k/cryptic/regrow_path_weight",
        "xlabel": "rmsd_to_apo",
        "grid_min": 0.0,
        "grid_max": 2.5,
        "sigma": 0.15,
        "cv_index": 0,
    },
    "slurm_mek1_occ_only": {
        "system": "mek1",
        "run": ROOT / "outputs/class_ladder_path_weight_pace100_occ_only_n50k/mek1/regrow_path_weight",
        "xlabel": "ligand_pocket_dist",
        "grid_min": 0.0,
        "grid_max": 5.0,
        "sigma": 0.15,
        "cv_index": 0,
    },
    "slurm_chignolin_occ_only": {
        "system": "chignolin",
        "run": ROOT / "outputs/class_ladder_path_weight_pace100_occ_only_n50k/chignolin/regrow_path_weight",
        "xlabel": "d_asp3n_gly7o",
        "grid_min": 2.5,
        "grid_max": 9.0,
        "sigma": 0.12,
        "cv_index": 0,
    },
}


def _cut_label(max_replica: int | None, n_replicas: int) -> str:
    if max_replica is None:
        return f"all {n_replicas} rungs"
    return f"r0–r{int(max_replica)}"


def _candidate_cuts(gammas: list[float], quadratic: float) -> list[tuple[str, int | None]]:
    auto = max_replica_for_path_penalty(
        gammas,
        quadratic=float(quadratic),
        max_penalty_kl=PATH_PENALTY_KL,
    )
    seen: set[int | None] = set()
    cuts: list[tuple[str, int | None]] = []
    for tag, value in (
        ("auto", auto),
        *((f"r{int(k)}", int(k)) for k in EXPLICIT_CUTS),
        ("all", None),
    ):
        if value in seen:
            continue
        if value is not None and value >= len(gammas):
            continue
        if value is not None:
            penalty = path_penalty_kl_from_r0(
                gamma=float(gammas[int(value)]),
                quadratic=float(quadratic),
                gamma_r0=float(gammas[0]),
            )
            if penalty > PATH_PENALTY_KL + 1e-9:
                continue
        seen.add(value)
        cuts.append((tag, value))
    return cuts


def _pick_recommended(candidates: list[dict]) -> dict:
    """Prefer the widest cut that passes overlap QC; tie-break on ESS/n."""
    passing = [
        c
        for c in candidates
        if c.get("max_replica") is not None
        and float(c.get("mbar_overlap_min") or 0.0) >= MIN_OVERLAP
    ]
    if passing:
        return max(
            passing,
            key=lambda c: (
                int(c["max_replica"]),
                float(c.get("mbar_ess_over_n") or 0.0),
            ),
        )
    # Fall back to the tightest path-penalty cut even if overlap is weak.
    finite = [c for c in candidates if c.get("max_replica") is not None]
    if finite:
        return min(finite, key=lambda c: int(c["max_replica"]))
    return candidates[-1]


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


def _plot_cut_comparison(
    name: str,
    spec: dict,
    candidates: list[dict],
    chosen: dict,
) -> Path:
    fig, ax = plt.subplots(figsize=(6.5, 3.8), constrained_layout=True)
    for cand in candidates:
        if cand.get("max_replica") is None:
            style = {"color": "C3", "ls": "--", "lw": 1.2, "alpha": 0.7}
            label = cand["cut_label"]
        else:
            style = {
                "color": "C0" if cand is chosen else "C1",
                "ls": "-",
                "lw": 2.0 if cand is chosen else 1.3,
                "alpha": 1.0 if cand is chosen else 0.8,
            }
            label = (
                f"{cand['cut_label']}  ESS/n={cand.get('mbar_ess_over_n', float('nan')):.3f}  "
                f"ovlp={cand.get('mbar_overlap_min', float('nan')):.2f}"
            )
        data = json.loads(Path(cand["json"]).read_text())
        ax.plot(data["grid_cv"], data["fes_kbt"], label=label, **style)
    ax.set_xlabel(spec["xlabel"])
    ax.set_ylabel(r"$F / k_{\mathrm{B}}T$")
    ax.set_title(f"{name}  recommended={chosen['cut_label']}")
    ax.set_ylim(-0.5, 25.0)
    ax.legend(frameon=False, fontsize=7)
    ax.grid(alpha=0.3)
    png = OUT / f"{name}_mbar_fes_qlegal.png"
    fig.savefig(png, dpi=150)
    plt.close(fig)
    return png


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    index: dict[str, object] = {
        "kbt": KBT,
        "burnin_fraction": BURNIN,
        "epoch_group": EPOCH_GROUP,
        "path_penalty_kl": PATH_PENALTY_KL,
        "min_overlap": MIN_OVERLAP,
        "note": (
            "MBAR uses only cold-window replicas whose r0→r_k path penalty is "
            f"≤ {PATH_PENALTY_KL} nats and prefers the widest cut with "
            f"mbar_overlap_min ≥ {MIN_OVERLAP}."
        ),
        "cells": {},
    }
    for name, spec in CELLS.items():
        run = spec["run"]
        if not (run / "checkpoints").is_dir():
            logging.warning("skip %s: missing checkpoints under %s", name, run)
            continue
        sys_key = str(spec["system"])
        quadratic = float(SYSTEM_SPECS[sys_key].default_quadratic)
        ck = sorted((run / "checkpoints").glob("step_*"), key=lambda p: p.name)[-1]
        dump = json.loads((ck / "all_replicas_cv_dump.json").read_text())
        ladder = list(dump.get("replica_ladder") or [])
        gammas = [float(r.get("score_scale", r.get("gamma", 1.0))) for r in ladder]
        cuts = _candidate_cuts(gammas, quadratic)
        candidates: list[dict] = []
        for tag, max_rep in cuts:
            suffix = "all" if max_rep is None else f"r0r{int(max_rep)}"
            out_json = OUT / f"{name}_{suffix}_all_replicas_mbar_fes.json"
            logging.info("rebuilding %s cut=%s from %s", name, tag, run)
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
                max_replica=max_rep,
            )
            fes = np.asarray(summary["fes_kbt"], dtype=np.float64)
            cand = {
                "cut_tag": tag,
                "max_replica": max_rep,
                "cut_label": _cut_label(max_rep, len(ladder)),
                "path_penalty_kl": (
                    None
                    if max_rep is None
                    else path_penalty_kl_from_r0(
                        gamma=float(gammas[int(max_rep)]),
                        quadratic=quadratic,
                        gamma_r0=float(gammas[0]),
                    )
                ),
                "json": str(out_json),
                "source_mc_step": summary.get("source_mc_step"),
                "effective_sample_size": summary.get("effective_sample_size"),
                "ess_over_n_replica0": summary.get("ess_over_n_replica0"),
                "mbar_ess_over_n": summary.get("mbar_ess_over_n"),
                "mbar_overlap_min": summary.get("mbar_overlap_min"),
                "support": _support(fes),
            }
            candidates.append(cand)
            logging.info(
                "  %s %s overlap=%.3f ESS/n=%.4f ESS=%.1f",
                tag,
                cand["cut_label"],
                float(cand.get("mbar_overlap_min") or float("nan")),
                float(cand.get("mbar_ess_over_n") or float("nan")),
                float(cand.get("effective_sample_size") or float("nan")),
            )
        chosen = _pick_recommended(candidates)
        png = _plot_cut_comparison(name, spec, candidates, chosen)
        index["cells"][name] = {
            "run": str(run),
            "system": sys_key,
            "quadratic": quadratic,
            "recommended": chosen,
            "candidates": candidates,
            "png": str(png),
        }
    (OUT / "occ_only_qlegal_index.json").write_text(json.dumps(index, indent=2) + "\n")
    print(json.dumps(index, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
