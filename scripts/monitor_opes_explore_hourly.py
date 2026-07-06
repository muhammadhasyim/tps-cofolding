#!/usr/bin/env python3
"""Hourly progress report for aggressive OPES-explore TPS runs.

Reads live MC logs, KERNELS/STATE artifacts, computes a preliminary kernel FES,
and writes a markdown report append-only to logs/explore/hourly_reports.md.

Safe to run while jobs are still sampling (uses bck.last.STATE when present).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from tps_cofolding.evaluation.tps.opes_fes_estimate import (  # noqa: E402
    postprocess_opes_kernel_fes_from_dir,
)
from tps_cofolding.utils.runtime_env import configure_runtime_defaults  # noqa: E402

RUNS = (
    {
        "label": "chignolin",
        "output": REPO / "outputs/chignolin_hill_fes/explore_opesonly_60k",
        "target": "chignolin",
        "cv_x": "d_asp3n_gly7o",
        "cv_y": "d_asp3n_thr8o",
        "native_cv": (6.856, 3.127),
        "n_mc_target": 60000,
        "axis": (0.0, 30.0),
        "reference_fes": REPO / "outputs/torchmd_fes/chignolin/fes_d_asp3n_gly7o_d_asp3n_thr8o.npz",
    },
    {
        "label": "ubiquitin",
        "output": REPO / "outputs/tps_fes/ubiquitin/explore_opesonly_60k",
        "target": "ubiquitin",
        "cv_x": "rg",
        "cv_y": "rmsd",
        "native_cv": (1.1634, 0.0),
        "n_mc_target": 60000,
        "axis": None,
        "reference_fes": REPO / "outputs/ref_fes/ubiquitin/fes_rg_rmsd.npz",
    },
)


def _load_mc_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _kernel_span(kernels_path: Path) -> dict[str, float | int]:
    if not kernels_path.is_file():
        return {"n": 0}
    xs: list[float] = []
    ys: list[float] = []
    biasfactor = None
    action = None
    for line in kernels_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("#! SET action"):
            action = line.split()[-1] if line.split() else None
        elif line.startswith("#! SET biasfactor"):
            try:
                biasfactor = float(line.split()[-1])
            except ValueError:
                pass
        elif line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 3:
            try:
                xs.append(float(parts[1]))
                ys.append(float(parts[2]))
            except ValueError:
                pass
    if not xs:
        return {"n": 0, "action": action, "biasfactor": biasfactor}
    return {
        "n": len(xs),
        "cv1_min": min(xs),
        "cv1_max": max(xs),
        "cv1_span": max(xs) - min(xs),
        "cv2_min": min(ys),
        "cv2_max": max(ys),
        "cv2_span": max(ys) - min(ys),
        "action": action,
        "biasfactor": biasfactor,
    }


def _mc_summary(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {"steps": 0, "accepted": 0, "accept_rate": 0.0}
    acc = sum(1 for r in rows if r.get("accepted"))
    last = rows[-1]
    n_kernels_last = last.get("n_kernels")
    moves: dict[str, dict[str, int]] = {}
    for r in rows:
        move = str(r.get("move", "?"))
        moves.setdefault(move, {"n": 0, "acc": 0})
        moves[move]["n"] += 1
        if r.get("accepted"):
            moves[move]["acc"] += 1
    return {
        "steps": n,
        "accepted": acc,
        "accept_rate": acc / n,
        "last_step": last.get("step"),
        "last_move": last.get("move"),
        "last_accepted": last.get("accepted"),
        "n_kernels_last": n_kernels_last,
        "moves": moves,
    }


def _count_fes_minima(fes: np.ndarray, *, threshold_kbt: float = 1.5) -> int:
    """Rough count of distinct low-F basins (grid cells within threshold of local min)."""
    arr = np.asarray(fes, dtype=np.float64)
    finite = np.isfinite(arr)
    if not finite.any():
        return 0
    ref = float(np.nanmin(arr))
    return int(np.sum(finite & (arr <= ref + threshold_kbt)))


def _native_distance(native: tuple[float, float], span: dict) -> dict[str, float]:
    if span.get("n", 0) == 0:
        return {}
    cx = 0.5 * (float(span["cv1_min"]) + float(span["cv1_max"]))
    cy = 0.5 * (float(span["cv2_min"]) + float(span["cv2_max"]))
    return {
        "centroid_dcv1": abs(cx - native[0]),
        "centroid_dcv2": abs(cy - native[1]),
        "native_in_span": (
            float(span["cv1_min"]) <= native[0] <= float(span["cv1_max"])
            and float(span["cv2_min"]) <= native[1] <= float(span["cv2_max"])
        ),
    }


def _opes_success_verdict(
    span: dict,
    mc: dict,
    native: tuple[float, float],
    *,
    fes_result=None,
) -> tuple[str, list[str]]:
    bullets: list[str] = []
    ok = True

    action = str(span.get("action") or "")
    if "EXPLORE" in action.upper():
        bullets.append("OPES mode: `OPES_METAD_EXPLORE` confirmed in KERNELS header.")
    elif span.get("n", 0) > 0:
        bullets.append(f"WARNING: KERNELS action is `{action}` (expected EXPLORE).")
        ok = False
    else:
        bullets.append("No KERNELS deposited yet — OPES not yet active.")

    bf = span.get("biasfactor")
    if bf is not None and abs(float(bf) - 50.0) < 1.0:
        bullets.append(f"Aggressive biasfactor γ={bf:g} as configured.")

    rate = float(mc.get("accept_rate", 0.0))
    if rate >= 0.5:
        bullets.append(f"High MC acceptance ({rate:.1%}) — sampler moving freely (energy-backend none).")
    elif rate > 0:
        bullets.append(f"Low acceptance ({rate:.1%}) — may be stuck or still warming up.")
        if rate < 0.1:
            ok = False

    if span.get("n", 0) >= 10:
        d = _native_distance(native, span)
        if d.get("native_in_span"):
            bullets.append("Sampled CV region still overlaps native coordinates.")
        if float(span.get("cv1_span", 0)) > 0.5 or float(span.get("cv2_span", 0)) > 0.3:
            bullets.append(
                f"CV exploration widening: span cv1={span.get('cv1_span', 0):.3f}, "
                f"cv2={span.get('cv2_span', 0):.3f}."
            )
        elif span.get("n", 0) > 50:
            bullets.append("CV span still narrow — may need more steps or higher γ/barrier.")
            ok = False

    if fes_result is not None:
        finite = fes_result.fes_2d_kbt[np.isfinite(fes_result.fes_2d_kbt)]
        if finite.size:
            n_min = _count_fes_minima(fes_result.fes_2d_kbt)
            bullets.append(
                f"Preliminary FES: {fes_result.n_kernels} kernels, "
                f"F/kBT range [{float(finite.min()):.2f}, {float(finite.max()):.2f}], "
                f"~{n_min} grid cells within 1.5 kBT of minimum."
            )

    verdict = "OPES explore appears **working**" if ok else "OPES explore **needs attention**"
    return verdict, bullets


def _snapshot_state(out_dir: Path, snap_dir: Path) -> Path | None:
    """Copy a stable STATE snapshot for read-only FES (prefer bck.last.STATE)."""
    snap_dir.mkdir(parents=True, exist_ok=True)
    for src_name in ("bck.last.STATE", "STATE"):
        src = out_dir / src_name
        if src.is_file() and src.stat().st_size > 100:
            dest = snap_dir / "STATE.snapshot"
            shutil.copy2(src, dest)
            return dest
    return None


def _try_preliminary_fes(run: dict, report_dir: Path) -> object | None:
    out = Path(run["output"])
    snap_dir = report_dir / run["label"]
    snap = _snapshot_state(out, snap_dir)
    if snap is None:
        return None
    # postprocess reads STATE from output dir — symlink snapshot into temp dir layout
    work = snap_dir / "fes_work"
    work.mkdir(parents=True, exist_ok=True)
    state_link = work / "STATE"
    if state_link.exists() or state_link.is_symlink():
        state_link.unlink()
    shutil.copy2(snap, state_link)
    # copy KERNELS if present (metadata only; FES uses STATE)
    ksrc = out / "KERNELS"
    if ksrc.is_file():
        shutil.copy2(ksrc, work / "KERNELS")
    ens = out / "tps_terminal_ensemble.npz"
    if ens.is_file():
        shutil.copy2(ens, work / "tps_terminal_ensemble.npz")

    kwargs: dict = {
        "target_name": run["target"],
        "cv_x": run["cv_x"],
        "cv_y": run["cv_y"],
        "min_kernels": 1,
        "n_grid_points": 80,
        "native_cv": run["native_cv"],
        "reference_fes": run["reference_fes"],
        "write_plots": True,
    }
    if run["axis"] is not None:
        kwargs["axis_x_bounds"] = run["axis"]
        kwargs["axis_y_bounds"] = run["axis"]
    try:
        return postprocess_opes_kernel_fes_from_dir(work, **kwargs)
    except Exception as exc:
        return exc


def build_report(*, report_num: int) -> str:
    now = datetime.now(timezone.utc).astimezone()
    lines = [
        f"\n## Report #{report_num} — {now.strftime('%Y-%m-%d %H:%M %Z')}\n",
    ]

    for run in RUNS:
        out = Path(run["output"])
        mc_path = out / "tps_mc.jsonl"
        rows = _load_mc_rows(mc_path)
        mc = _mc_summary(rows)
        span = _kernel_span(out / "KERNELS")
        report_dir = REPO / "logs/explore/hourly_snapshots" / f"report_{report_num:04d}"
        fes = _try_preliminary_fes(run, report_dir)
        fes_ok = fes is not None and not isinstance(fes, Exception)
        verdict, bullets = _opes_success_verdict(
            span, mc, run["native_cv"], fes_result=fes if fes_ok else None
        )

        pct = 100.0 * mc["steps"] / run["n_mc_target"] if run["n_mc_target"] else 0.0
        lines.append(f"### {run['label']} (`{out.relative_to(REPO)}`)\n")
        lines.append(
            f"- **Progress:** {mc['steps']}/{run['n_mc_target']} MC steps ({pct:.1f}%), "
            f"acceptance {mc.get('accept_rate', 0):.1%} ({mc.get('accepted', 0)} accepted)"
        )
        if mc.get("last_step"):
            lines.append(
                f"- **Last tick:** step {mc['last_step']} move={mc.get('last_move')} "
                f"accepted={mc.get('last_accepted')} n_kernels={mc.get('n_kernels_last')}"
            )
        if span.get("n", 0):
            lines.append(
                f"- **KERNELS:** n={span['n']} "
                f"cv1=[{span.get('cv1_min', 0):.3f}, {span.get('cv1_max', 0):.3f}] "
                f"span={span.get('cv1_span', 0):.3f} | "
                f"cv2=[{span.get('cv2_min', 0):.3f}, {span.get('cv2_max', 0):.3f}] "
                f"span={span.get('cv2_span', 0):.3f}"
            )
            lines.append(f"- **Native CV:** {run['native_cv']}")
            dist = _native_distance(run["native_cv"], span)
            if dist:
                lines.append(
                    f"- **Centroid offset from native:** dcv1={dist.get('centroid_dcv1', 0):.3f}, "
                    f"dcv2={dist.get('centroid_dcv2', 0):.3f}"
                )
        if fes_ok:
            finite = fes.fes_2d_kbt[np.isfinite(fes.fes_2d_kbt)]
            lines.append(
                f"- **Preliminary FES:** min(F/kBT)={float(finite.min()):.2f}, "
                f"max={float(finite.max()):.2f}, zed={fes.zed}, γ={fes.biasfactor}"
            )
            plot = report_dir / run["label"] / "fes_work" / f"opes_fes_{run['cv_x']}_{run['cv_y']}_native.png"
            if not plot.is_file():
                plot = report_dir / run["label"] / "fes_work" / "opes_fes_compare.png"
            if plot.is_file():
                lines.append(f"- **FES plot:** `{plot.relative_to(REPO)}`")
        elif isinstance(fes, Exception):
            lines.append(f"- **Preliminary FES:** skipped ({fes})")
        lines.append(f"- **OPES assessment:** {verdict}")
        for b in bullets:
            lines.append(f"  - {b}")
        lines.append("")

    # process liveness
    lines.append("### Job liveness\n")
    for pat in (
        "eval_chignolin_hill_fes.py.*explore_opesonly_60k",
        "eval_gb99dms_tps_fes.py.*explore_opesonly_60k",
    ):
        import subprocess

        r = subprocess.run(["pgrep", "-af", pat], capture_output=True, text=True, check=False)
        if r.stdout.strip():
            lines.append(f"- Running: `{r.stdout.strip().split(chr(10))[0][:120]}...`")
        else:
            lines.append(f"- **NOT RUNNING:** `{pat}`")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    configure_runtime_defaults()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report-file",
        type=Path,
        default=REPO / "logs/explore/hourly_reports.md",
    )
    parser.add_argument("--report-num", type=int, default=None)
    parser.add_argument("--stdout", action="store_true", help="Also print report to stdout")
    args = parser.parse_args()

    report_file = args.report_file
    report_file.parent.mkdir(parents=True, exist_ok=True)
    if not report_file.is_file():
        report_file.write_text(
            "# OPES Explore Hourly Monitoring\n\n"
            "Auto-generated by `scripts/monitor_opes_explore_hourly.py`.\n",
            encoding="utf-8",
        )
    existing = report_file.read_text(encoding="utf-8")
    num = args.report_num
    if num is None:
        num = existing.count("\n## Report #") + 1

    body = build_report(report_num=num)
    with report_file.open("a", encoding="utf-8") as fh:
        fh.write(body)
    if args.stdout:
        print(body)


if __name__ == "__main__":
    main()
