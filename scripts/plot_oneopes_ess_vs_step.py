#!/usr/bin/env python3
"""Plot ESS / ESS/n / std(βV) vs checkpoint step for OneOPES runs.


One line per replica when ``per_replica_ess`` is present; otherwise pooled ESS.

Example::

    pixi run python scripts/plot_oneopes_ess_vs_step.py \\
        --run-dir outputs/oneopes/kinase_dfg_score_tempering_stage_a \\
        --out outputs/oneopes/kinase_dfg_score_tempering_stage_a/ess_vs_step.png
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt

from tps_cofolding.evaluation.tps.oneopes_cv_dump import (
    ess_diagnostics_from_log_weights,
)
from tps_cofolding.evaluation.tps.oneopes_fes import reweight_log_weights_for_samples


_STEP_RE = re.compile(r"step_(\d+)")


def _checkpoint_step(path: Path) -> int | None:
    match = _STEP_RE.search(path.name)
    return int(match.group(1)) if match else None


def _load_dump(cp: Path) -> dict | None:
    for name in ("all_replicas_cv_dump.json", "replica0_cv_dump.json"):
        p = cp / name
        if p.is_file():
            return json.loads(p.read_text())
    return None


def _series_from_run(run_dir: Path, *, tempering_mode: str | None, kbt0: float):
    steps: list[int] = []
    pooled_ess: list[float] = []
    pooled_ess_n: list[float] = []
    std_bv: list[float] = []
    per_rep: dict[str, list[tuple[int, float, float]]] = {}

    cps = sorted(
        [p for p in run_dir.glob("checkpoints/step_*") if p.is_dir()],
        key=lambda p: _checkpoint_step(p) or -1,
    )
    for cp in cps:
        step = _checkpoint_step(cp)
        dump = _load_dump(cp)
        if step is None or dump is None:
            continue
        samples = dump.get("samples")
        if samples:
            logw = reweight_log_weights_for_samples(
                samples,
                kbt0=float(kbt0),
                tempering_mode=tempering_mode or dump.get("tempering_mode"),
            )
            diag = ess_diagnostics_from_log_weights(logw)
            ess = float(diag["ess"])
            ess_n = float(diag["ess_over_n"])
            std = float(diag["std_bias_kbt"])
        else:
            ess = float(dump.get("effective_sample_size", float("nan")))
            n = float(dump.get("n_samples", dump.get("n_samples_pooled", 0)) or 0)
            ess_n = float(ess / n) if n > 0 else float("nan")
            std = float(dump.get("std_bias_kbt", float("nan")))
        steps.append(step)
        pooled_ess.append(ess)
        pooled_ess_n.append(ess_n)
        std_bv.append(std)

        pr = dump.get("per_replica_ess") or {}
        pr_n = dump.get("per_replica_ess_over_n") or {}
        for rid, val in pr.items():
            per_rep.setdefault(rid, []).append(
                (step, float(val), float(pr_n.get(rid, float("nan")))),
            )
    return steps, pooled_ess, pooled_ess_n, std_bv, per_rep


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tempering-mode", type=str, default="score_tempering")
    parser.add_argument("--kbt0", type=float, default=2.4943398)
    args = parser.parse_args()

    fig, axes = plt.subplots(3, 1, figsize=(8.5, 9.0), sharex=True)
    for run_dir in args.run_dir:
        steps, ess, ess_n, std_bv, per_rep = _series_from_run(
            run_dir,
            tempering_mode=args.tempering_mode,
            kbt0=float(args.kbt0),
        )
        label = run_dir.name
        if not steps:
            print(f"warning: no dumps in {run_dir}")
            continue
        axes[0].plot(steps, ess, marker="o", label=f"{label} pooled")
        axes[1].plot(steps, ess_n, marker="o", label=f"{label} pooled")
        axes[2].plot(steps, std_bv, marker="o", label=f"{label} pooled")
        for rid, series in sorted(per_rep.items(), key=lambda kv: int(kv[0])):
            xs = [s[0] for s in series]
            axes[0].plot(xs, [s[1] for s in series], alpha=0.35, label=f"{label} r{rid}")
            axes[1].plot(xs, [s[2] for s in series], alpha=0.35)

    axes[1].axhline(0.2, color="0.4", ls="--", lw=1.0, label="ESS/n=0.2")
    axes[1].axhline(0.7, color="0.6", ls=":", lw=1.0, label="ESS/n=0.7")
    axes[0].set_ylabel("ESS")
    axes[1].set_ylabel("ESS / n")
    axes[2].set_ylabel(r"std($\beta V$)")
    axes[2].set_xlabel("checkpoint step")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc="best")
    fig.suptitle("OneOPES ESS diagnostics vs checkpoint step")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
