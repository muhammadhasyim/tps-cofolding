#!/usr/bin/env python3
"""Rebuild MBAR FES (1D + pose-vs-z 2D) for funnel OneOPES runs.

Scans ``outputs/oneopes_funnel*`` for runs with ``all_replicas_cv_dump.json``,
solves MBAR path weights, and writes JSON + PNG under ``<run>/mbar_fes/``.

Example::

    pixi run python scripts/batch_mbar_funnel_fes.py
    pixi run python scripts/batch_mbar_funnel_fes.py --roots outputs/oneopes_funnel_local_g085
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import numpy as np
import yaml

from scripts.mbar_fes_from_checkpoints import (
    _newest_cv_dump,
    build_epoch_kwargs,
    rebuild_mbar_fes,
)
from scripts.mbar_fes_plot_helpers import (
    load_kernel_arrays,
    plot_1d_fes,
    plot_2d_fes_diagnostic,
    sample_xy_weights,
)
from tps_cofolding.evaluation.tps.bias_epochs import discover_bias_epochs
from tps_cofolding.evaluation.tps.oneopes_cv_dump import (
    compute_replica0_cv_dump,
    write_replica0_cv_dump_json,
)
from tps_cofolding.evaluation.tps.oneopes_fes import (
    ReplicaCVSample,
    _attach_epoch_frozen_bound,
    _mbar_pooled_weights,
    filter_replica_samples,
    write_pooled_reweight_fes,
)
from tps_cofolding.paths import repo_root

logger = logging.getLogger(__name__)

_STEP_RE = re.compile(r"step_0*(\d+)")


CV_PROFILES_1A9U: dict[str, dict[str, Any]] = {
    "funnel_proj": {
        "cv_index": 0,
        "grid_min": -0.5,
        "grid_max": 3.7,
        "n_bins": 100,
        "sigma": 0.05,
        "xlabel": "funnel_proj z (nm)",
    },
    "ligand_rmsd": {
        "cv_index": 3,
        "grid_min": 0.0,
        "grid_max": 1.5,
        "n_bins": 80,
        "sigma": 0.05,
        "xlabel": "ligand_rmsd (Å)",
    },
    "ligand_contacts": {
        "cv_index": 6,
        "grid_min": 0.0,
        "grid_max": 160.0,
        "n_bins": 80,
        "sigma": 10.0,
        "xlabel": "ligand_contacts",
    },
}

CV_PROFILES_MEK1: dict[str, dict[str, Any]] = {
    "funnel_proj": {
        "cv_index": 0,
        "grid_min": -0.5,
        "grid_max": 4.0,
        "n_bins": 100,
        "sigma": 0.05,
        "xlabel": "funnel_proj z (nm)",
    },
    "ligand_rmsd": {
        "cv_index": 3,
        "grid_min": 0.0,
        "grid_max": 2.0,
        "n_bins": 80,
        "sigma": 0.05,
        "xlabel": "ligand_rmsd (Å)",
    },
    "ligand_contacts": {
        "cv_index": 6,
        "grid_min": 0.0,
        "grid_max": 650.0,
        "n_bins": 80,
        "sigma": 40.0,
        "xlabel": "ligand_contacts",
    },
}

PANELS_1A9U: tuple[tuple[str, str, dict[str, Any]], ...] = (
    (
        "pose_vs_z",
        "funnel_proj",
        "ligand_rmsd",
        {
            "grid_min": (-0.5, 0.0),
            "grid_max": (3.7, 1.5),
            "n_bins": (80, 80),
            "sigma": (0.05, 0.05),
            "xlabel": "funnel_proj z (nm)",
            "ylabel": "ligand_rmsd (Å)",
        },
    ),
    (
        "theta_vs_z",
        "funnel_proj",
        "ligand_theta",
        {
            "grid_min": (-0.5, 0.0),
            "grid_max": (3.7, 3.1416),
            "n_bins": (80, 72),
            "sigma": (0.05, 0.08),
            "xlabel": "funnel_proj z (nm)",
            "ylabel": "ligand_theta (rad)",
        },
    ),
)

PANELS_MEK1: tuple[tuple[str, str, dict[str, Any]], ...] = (
    (
        "pose_vs_z",
        "funnel_proj",
        "ligand_rmsd",
        {
            "grid_min": (-0.5, 0.0),
            "grid_max": (4.0, 2.0),
            "n_bins": (80, 80),
            "sigma": (0.05, 0.05),
            "xlabel": "funnel_proj z (nm)",
            "ylabel": "ligand_rmsd (Å)",
        },
    ),
)

CV_PROFILES_CRYPTIC: dict[str, dict[str, Any]] = {
    "rmsd_to_apo": {
        "cv_index": 0,
        "grid_min": 0.0,
        "grid_max": 2.5,
        "n_bins": 100,
        "sigma": 0.15,
        "xlabel": "RMSD to apo (Å)",
    },
    "rmsd_to_holo": {
        "cv_index": 1,
        "grid_min": 0.0,
        "grid_max": 2.5,
        "n_bins": 100,
        "sigma": 0.15,
        "xlabel": "RMSD to holo (Å)",
    },
}

PANELS_CRYPTIC: tuple[tuple[str, str, str, dict[str, Any]], ...] = (
    (
        "cryptic_plane",
        "rmsd_to_apo",
        "rmsd_to_holo",
        {
            "grid_min": (0.0, 0.0),
            "grid_max": (2.5, 2.5),
            "n_bins": (80, 80),
            "sigma": (0.15, 0.15),
            "xlabel": "RMSD to apo (Å)",
            "ylabel": "RMSD to holo (Å)",
        },
    ),
)


def _discover_run_dirs(roots: list[Path]) -> list[Path]:
    out: list[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        for checkpoints in root.glob("**/checkpoints"):
            if (checkpoints / "LATEST").is_file() or any(checkpoints.glob("step_*")):
                run_dir = checkpoints.parent
                try:
                    _newest_cv_dump(run_dir)
                except FileNotFoundError:
                    continue
                if run_dir not in out:
                    out.append(run_dir)
    return sorted(out)


def _run_label(run_dir: Path) -> str:
    parts = run_dir.parts
    try:
        idx = parts.index("outputs")
        tail = parts[idx + 1 :]
    except ValueError:
        tail = parts[-4:]
    return "_".join(tail)


def _target_from_run(run_dir: Path) -> str:
    parts = [p.lower() for p in run_dir.parts]
    if "mek1" in parts:
        return "mek1"
    if "cryptic" in parts:
        return "cryptic"
    if "1a9u" in parts:
        return "1a9u"
    name = run_dir.name.lower()
    if name in {"1a9u", "mek1", "cryptic"}:
        return name
    return "1a9u"


def _kbt_and_burnin(run_dir: Path, target: str) -> tuple[float, float]:
    meta = run_dir / "cell_meta.json"
    yaml_path: Path | None = None
    if meta.is_file():
        raw = json.loads(meta.read_text())
        y = raw.get("campaign_yaml")
        if y:
            yaml_path = Path(y)
            if not yaml_path.is_absolute():
                yaml_path = repo_root() / yaml_path
    if yaml_path is None or not yaml_path.is_file():
        stem_by_target = {
            "mek1": "oneopes_mek1_fzc_stochastic_heun_funnel.yaml",
            "cryptic": "oneopes_cryptic_score_tempering_pt24.yaml",
            "1a9u": "oneopes_mdd_1a9u_stochastic_heun_funnel.yaml",
        }
        stem = stem_by_target.get(target, "oneopes_mdd_1a9u_stochastic_heun_funnel.yaml")
        yaml_path = repo_root() / "data" / "campaigns" / "studies" / stem
    campaign = yaml.safe_load(yaml_path.read_text()) or {}
    kbt = float((campaign.get("bias") or {}).get("kbt") or 2.4943398)
    burnin = float(((campaign.get("study") or {}).get("fes") or {}).get("burnin_fraction") or 0.4)
    return kbt, burnin


def _artifact_tag(max_replica: int | None) -> str:
    if max_replica is None:
        return "mbar_fes"
    return f"mbar_r0r{int(max_replica)}_fes"


def _clip_tag(clip_kbt: float | None) -> str:
    if clip_kbt is None:
        return ""
    val = float(clip_kbt)
    if val == int(val):
        return f"_clip{int(val)}"
    return f"_clip{val:g}"


def _mbar_log_weights(
    run_dir: Path,
    *,
    burnin_fraction: float,
    epoch_group: int,
    max_replica: int | None = None,
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any], list[ReplicaCVSample]]:
    mc_step, dump_path = _newest_cv_dump(run_dir)
    dump = json.loads(dump_path.read_text())
    rows = filter_replica_samples(dump.get("samples", []))
    ladder = dump.get("replica_ladder")
    if not ladder:
        raise ValueError(f"{dump_path} missing replica_ladder")

    if max_replica is not None:
        max_replica = int(max_replica)
        rows = [r for r in rows if int(r.replica_idx) <= max_replica]
        ladder = list(ladder[: max_replica + 1])
        if not rows:
            raise ValueError(f"no samples with replica_idx <= {max_replica}")

    epochs = discover_bias_epochs(run_dir)
    epoch_kwargs = build_epoch_kwargs(rows, epochs, epoch_group=epoch_group)

    log_w, diagnostics, fallback = _mbar_pooled_weights(
        rows,
        burnin_fraction=float(burnin_fraction),
        replica_ladder=ladder,
        sample_epochs=epoch_kwargs.get("sample_epochs"),
        bias_kbt_fn=epoch_kwargs.get("bias_kbt_fn"),
    )
    if log_w is None or fallback:
        raise ValueError(f"MBAR failed for {run_dir}: {fallback}")
    meta = {
        "source_mc_step": int(mc_step),
        "source_dump": str(dump_path),
        "tempering_mode": dump.get("tempering_mode"),
        "stored_cv_names": dump.get("stored_cv_names"),
        **diagnostics,
    }
    adiabaticity = epoch_kwargs.get("adiabaticity")
    if adiabaticity is not None:
        meta["adiabaticity"] = adiabaticity
    _attach_epoch_frozen_bound(meta, diagnostics, adiabaticity)
    if max_replica is not None:
        meta["restricted_replicas"] = list(range(max_replica + 1))
        meta["max_replica"] = int(max_replica)
    return log_w, meta, dump, rows


def process_run(
    run_dir: Path,
    *,
    epoch_group: int = 0,
    profiles_1d: dict[str, dict[str, Any]] | None = None,
    panels_2d: tuple[tuple[str, str, str, dict[str, Any]], ...] | None = None,
    max_replica: int | None = None,
    fes_clip_kbt: float | None = None,
    uq_overlay: bool = False,
) -> dict[str, Any]:
    target = _target_from_run(run_dir)
    kbt, burnin = _kbt_and_burnin(run_dir, target)
    if profiles_1d is None:
        if target == "mek1":
            profiles = CV_PROFILES_MEK1
        elif target == "cryptic":
            profiles = CV_PROFILES_CRYPTIC
        else:
            profiles = CV_PROFILES_1A9U
    else:
        profiles = profiles_1d
    if panels_2d is None:
        if target == "mek1":
            panels = PANELS_MEK1
        elif target == "cryptic":
            panels = PANELS_CRYPTIC
        else:
            panels = PANELS_1A9U
    else:
        panels = panels_2d
    label = _run_label(run_dir)
    out_dir = run_dir / "mbar_fes"
    out_dir.mkdir(parents=True, exist_ok=True)
    file_tag = _artifact_tag(max_replica)

    log_w, mbar_meta, dump, rows = _mbar_log_weights(
        run_dir,
        burnin_fraction=burnin,
        epoch_group=epoch_group,
        max_replica=max_replica,
    )
    stored = [str(c) for c in (dump.get("stored_cv_names") or [])]
    ladder = dump.get("replica_ladder")
    if max_replica is not None and ladder:
        ladder = list(ladder[: int(max_replica) + 1])

    dump_path = Path(str(mbar_meta.get("source_dump", "")))
    state_pt = dump_path.parent / "rank_000" / "state.pt"
    k_centers, k_sigmas, k_heights = load_kernel_arrays(state_pt)

    rep_tag = f"r0–r{max_replica}" if max_replica is not None else "all"
    summary: dict[str, Any] = {
        "run_dir": str(run_dir),
        "label": label,
        "target": target,
        "mbar": mbar_meta,
        "profiles_1d": {},
        "panels_2d": {},
    }
    if max_replica is not None:
        summary["max_replica"] = int(max_replica)
        summary["restricted_replicas"] = list(range(int(max_replica) + 1))

    for cv_name, prof in profiles.items():
        idx = int(prof["cv_index"])
        if stored and cv_name in stored:
            idx = stored.index(cv_name)
        json_path = out_dir / f"{label}_{cv_name}_{file_tag}.json"
        png_path = out_dir / f"{label}_{cv_name}_{file_tag}.png"
        if max_replica is not None:
            payload = write_pooled_reweight_fes(
                rows,
                out_path=json_path,
                cv_index=idx,
                kbt=kbt,
                sigma=float(prof["sigma"]),
                grid_min=float(prof["grid_min"]),
                grid_max=float(prof["grid_max"]),
                n_bins=int(prof["n_bins"]),
                burnin_fraction=burnin,
                tempering_mode=dump.get("tempering_mode"),
                estimator="mbar",
                replica_ladder=ladder,
            )
            if payload is None:
                raise ValueError(f"no 1D FES payload for {cv_name}")
        else:
            payload = rebuild_mbar_fes(
                run_dir,
                out_path=json_path,
                cv_index=idx,
                kbt=kbt,
                sigma=float(prof["sigma"]),
                grid_min=float(prof["grid_min"]),
                grid_max=float(prof["grid_max"]),
                n_bins=int(prof["n_bins"]),
                burnin_fraction=burnin,
                epoch_group=epoch_group,
            )
        title = f"{label} — {cv_name} ({rep_tag})"
        plot_1d_fes(png_path, payload, xlabel=str(prof["xlabel"]), title=title)
        entry: dict[str, Any] = {
            "json": str(json_path),
            "png": str(png_path),
            "mbar_ess_over_n": payload.get("mbar_ess_over_n"),
            "mbar_overlap_min": payload.get("mbar_overlap_min"),
        }
        if fes_clip_kbt is not None:
            clip_path = png_path.with_name(png_path.stem + _clip_tag(fes_clip_kbt) + ".png")
            plot_1d_fes(
                clip_path,
                payload,
                xlabel=str(prof["xlabel"]),
                title=title,
                clip_kbt=float(fes_clip_kbt),
            )
            entry["clip_png"] = str(clip_path)
        summary["profiles_1d"][cv_name] = entry
        logger.info(
            "%s 1D %s (%s): ESS/n=%.3f overlap=%.3f",
            label,
            cv_name,
            rep_tag,
            float(payload.get("mbar_ess_over_n", float("nan"))),
            float(payload.get("mbar_overlap_min", float("nan"))),
        )

    uq_paths: dict[str, str] = {}
    if uq_overlay:
        from scripts.plot_mbar_fes_uq_overlay import plot_uq_overlay

    for panel_label, cv_x, cv_y, cfg in panels:
        dump_cvs = [cv_x, cv_y]
        payload = compute_replica0_cv_dump(
            rows,
            dump_cvs=dump_cvs,
            stored_cv_names=stored,
            sigma=list(cfg["sigma"]),
            grid_min=list(cfg["grid_min"]),
            grid_max=list(cfg["grid_max"]),
            n_bins=list(cfg["n_bins"]),
            burnin_fraction=burnin,
            period=None,
            log_weights=log_w,
        )
        payload["estimator"] = "mbar"
        payload["mbar_ess_over_n"] = mbar_meta.get("mbar_ess_over_n")
        payload["mbar_overlap_min"] = mbar_meta.get("mbar_overlap_min")
        payload["source_mc_step"] = mbar_meta.get("source_mc_step")
        payload["burnin_fraction"] = burnin
        if max_replica is not None:
            payload["restricted_replicas"] = list(range(int(max_replica) + 1))
        json_path = out_dir / f"{label}_{panel_label}_{file_tag}.json"
        png_path = out_dir / f"{label}_{panel_label}_{file_tag}.png"
        write_replica0_cv_dump_json(json_path, payload)
        title = f"{label} — {panel_label} ({rep_tag})"
        sx, sy, sr, sw = sample_xy_weights(
            rows,
            stored,
            cv_x=cv_x,
            cv_y=cv_y,
            burnin_fraction=burnin,
            log_weights=log_w,
        )
        plot_2d_fes_diagnostic(
            png_path,
            payload,
            xlabel=str(cfg["xlabel"]),
            ylabel=str(cfg["ylabel"]),
            title=title,
            sample_x=sx,
            sample_y=sy,
            sample_w=sw,
            kernel_centers=k_centers,
            kernel_sigmas=k_sigmas,
            kernel_heights=k_heights,
            sample_rep=sr,
        )
        entry = {"json": str(json_path), "png": str(png_path)}
        if fes_clip_kbt is not None:
            clip_path = png_path.with_name(png_path.stem + _clip_tag(fes_clip_kbt) + ".png")
            plot_2d_fes_diagnostic(
                clip_path,
                payload,
                xlabel=str(cfg["xlabel"]),
                ylabel=str(cfg["ylabel"]),
                title=title,
                sample_x=sx,
                sample_y=sy,
                sample_w=sw,
                kernel_centers=k_centers,
                kernel_sigmas=k_sigmas,
                kernel_heights=k_heights,
                clip_kbt=float(fes_clip_kbt),
                sample_rep=sr,
            )
            entry["clip_png"] = str(clip_path)
        if uq_overlay:
            uq_path = plot_uq_overlay(
                json_path,
                clip_kbt=fes_clip_kbt,
                max_replica=max_replica,
                burnin_fraction=burnin,
            )
            entry["uq_png"] = str(uq_path)
            uq_paths[panel_label] = str(uq_path)
        summary["panels_2d"][panel_label] = entry
        logger.info("%s 2D %s (%s) written", label, panel_label, rep_tag)

    if uq_paths:
        summary["uq_overlay"] = uq_paths

    if max_replica is not None:
        summary_path = out_dir / f"{label}_mbar_restricted_summary.json"
        existing: dict[str, Any] = {}
        if summary_path.is_file():
            existing = json.loads(summary_path.read_text())
        estimators = dict(existing.get("estimators") or {})
        tag = f"r0r{int(max_replica)}"
        estimators[tag] = {
            "max_replica": int(max_replica),
            "n_samples": len(rows),
            "mbar_free_energies_kbt": mbar_meta.get("mbar_free_energies_kbt"),
            "mbar_ess_over_n": mbar_meta.get("mbar_ess_over_n"),
            "mbar_overlap_min": mbar_meta.get("mbar_overlap_min"),
            "mbar_n_states": mbar_meta.get("mbar_n_states"),
            "mbar_n_samples_per_state": mbar_meta.get("mbar_n_samples_per_state"),
            "mbar_converged": mbar_meta.get("mbar_converged"),
            "mbar_gradient_norm": mbar_meta.get("mbar_gradient_norm"),
            "profiles_1d": summary["profiles_1d"],
            "panels_2d": summary["panels_2d"],
        }
        restricted_summary = {
            "source_dump": mbar_meta.get("source_dump"),
            "source_mc_step": mbar_meta.get("source_mc_step"),
            "burnin_fraction": burnin,
            "fes_clip_kbt": fes_clip_kbt,
            "estimators": estimators,
        }
        summary_path.write_text(json.dumps(restricted_summary, indent=2) + "\n", encoding="utf-8")
    else:
        summary_path = out_dir / f"{label}_mbar_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--roots",
        nargs="+",
        default=["outputs/oneopes_funnel_local", "outputs/oneopes_funnel_local_g085", "outputs/oneopes_funnel_prod"],
        help="campaign roots to scan (default: all oneopes_funnel* trees)",
    )
    parser.add_argument(
        "--epoch-group",
        type=int,
        default=0,
        help="collapse bias epochs for MBAR (0 = static bias per rung)",
    )
    parser.add_argument("--run-dir", action="append", default=[], help="process one run dir explicitly")
    parser.add_argument(
        "--max-replica",
        type=int,
        default=None,
        help="restrict MBAR to replicas 0..N (writes _mbar_r0rN_fes artifacts)",
    )
    parser.add_argument(
        "--fes-clip-kbt",
        type=float,
        default=None,
        help="also write clipped PNGs with this F/kBT ceiling (e.g. 25)",
    )
    parser.add_argument(
        "--uq-overlay",
        action="store_true",
        help="write kernel/sample trust overlay PNGs for 2D panels",
    )
    parser.add_argument(
        "--r24-bundle",
        action="store_true",
        help="shortcut: --max-replica 2 --fes-clip-kbt 25 --uq-overlay",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    root = repo_root()

    max_replica = args.max_replica
    fes_clip_kbt = args.fes_clip_kbt
    uq_overlay = bool(args.uq_overlay)
    if args.r24_bundle:
        max_replica = 2 if max_replica is None else max_replica
        fes_clip_kbt = 25.0 if fes_clip_kbt is None else fes_clip_kbt
        uq_overlay = True

    if args.run_dir:
        run_dirs = [Path(p) if Path(p).is_absolute() else root / p for p in args.run_dir]
    else:
        roots = [Path(p) if Path(p).is_absolute() else root / p for p in args.roots]
        run_dirs = _discover_run_dirs(roots)

    if not run_dirs:
        logger.error("no funnel runs with CV dumps found under %s", args.roots)
        return 1

    summaries: list[dict[str, Any]] = []
    failed: list[str] = []
    for run_dir in run_dirs:
        try:
            summaries.append(
                process_run(
                    run_dir,
                    epoch_group=int(args.epoch_group),
                    max_replica=max_replica,
                    fes_clip_kbt=fes_clip_kbt,
                    uq_overlay=uq_overlay,
                ),
            )
        except Exception as exc:
            logger.error("%s: %s", run_dir, exc)
            failed.append(str(run_dir))

    out_root = root / "outputs" / "oneopes_funnel_mbar_index.json"
    out_root.write_text(
        json.dumps({"runs": summaries, "failed": failed}, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info("processed=%d failed=%d index=%s", len(summaries), len(failed), out_root)
    return 0 if not failed else 2


if __name__ == "__main__":
    raise SystemExit(main())
