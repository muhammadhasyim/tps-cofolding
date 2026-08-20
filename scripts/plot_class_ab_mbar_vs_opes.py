#!/usr/bin/env python3
"""2xN MBAR vs OPES FES_from_State panels for class-ladder / local A/B cells.

Each system uses its own bias CVs and campaign dump grid.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch

from tps_cofolding.evaluation.tps.oneopes_cv_dump import compute_replica0_cv_dump
from tps_cofolding.evaluation.tps.oneopes_fes import (
    _mbar_pooled_weights,
    filter_replica_samples,
    reweight_log_weights_for_samples,
)
from tps_cofolding.evaluation.tps.tempering_ladder import max_replica_for_path_penalty
from tps_cofolding.workflows.viz.opes_fes import evaluate_fes_kbt_grid

ROOT = Path("/scratch/mh7373/tps-cofolding")
LADDER = ROOT / "outputs/class_ladder_ab_20k"
BURNIN = 0.4
N_BINS = (80, 80)
FES_CLIP = 25.0
LABELS = {"local": "local Explore", "regrow": "guided regrow"}
# Path to class-ladder Q for auto MBAR cuts (½(Δγ)²Q ≲ 2 nats).
try:
    from scripts.generate_stochastic_heun_dense_yamls import SYSTEM_SPECS as _LADDER_Q
except ImportError:  # pragma: no cover - package import path
    _LADDER_Q = {}

SPEC_SYSTEM_KEY: dict[str, str] = {
    "chignolin": "chignolin",
    "cryptic_slurm": "cryptic",
    "cryptic_gpu_ab2": "cryptic",
    "mek1": "mek1",
    "kinase": "kinase",
    "1a9u": "1a9u",
}
DEFAULT_PATH_PENALTY_KL = 2.0


@dataclass(frozen=True)
class SystemSpec:
    name: str
    out_dir: Path
    cells: dict[str, Path]
    dump_cvs: tuple[str, str]
    xlabel: str
    ylabel: str
    grid0: tuple[float, float]
    grid1: tuple[float, float]
    sigma: tuple[float, float]
    title_plane: str


SPECS: tuple[SystemSpec, ...] = (
    SystemSpec(
        name="cryptic_gpu_ab2",
        out_dir=ROOT / "outputs/oneopes/cryptic_heun_dense_ab2_mbar",
        cells={
            "local": ROOT / "outputs/oneopes/cryptic_heun_dense_local_ab2_n200",
            "regrow": ROOT / "outputs/oneopes/cryptic_heun_dense_regrow_ab2_n200",
        },
        dump_cvs=("rmsd_to_apo", "rg"),
        xlabel=r"RMSD to apo (nm)",
        ylabel=r"$R_g$ (nm)",
        grid0=(0.0, 2.5),
        grid1=(2.05, 3.50),
        sigma=(0.15, 0.08),
        title_plane=r"apo–$R_g$",
    ),
    SystemSpec(
        name="chignolin",
        out_dir=ROOT / "outputs/oneopes/class_ab_mbar_vs_opes/chignolin",
        cells={
            "local": LADDER / "chignolin/local_explore",
            "regrow": LADDER / "chignolin/regrow",
        },
        dump_cvs=("d_asp3n_gly7o", "d_asp3n_thr8o"),
        xlabel=r"$d$(Asp3 N–Gly7 O) ($\mathrm{\AA}$)",
        ylabel=r"$d$(Asp3 N–Thr8 O) ($\mathrm{\AA}$)",
        grid0=(2.5, 9.0),
        grid1=(2.5, 9.0),
        sigma=(0.12, 0.12),
        title_plane="Asp3N–Gly7O / Asp3N–Thr8O",
    ),
    SystemSpec(
        name="1a9u",
        out_dir=ROOT / "outputs/oneopes/class_ab_mbar_vs_opes/1a9u",
        cells={
            "local": LADDER / "1a9u/local_explore",
            "regrow": LADDER / "1a9u/regrow",
        },
        dump_cvs=("ligand_rmsd", "ligand_contacts"),
        xlabel=r"ligand RMSD (nm)",
        ylabel="ligand contacts",
        grid0=(0.0, 2.5),
        grid1=(0.0, 160.0),
        sigma=(0.15, 5.0),
        title_plane="ligand RMSD / contacts",
    ),
    SystemSpec(
        name="mek1",
        out_dir=ROOT / "outputs/oneopes/class_ab_mbar_vs_opes/mek1",
        cells={
            "local": LADDER / "mek1/local_explore",
            "regrow": LADDER / "mek1/regrow",
        },
        dump_cvs=("ligand_pocket_dist", "ligand_contacts"),
        xlabel=r"ligand–pocket distance (nm)",
        ylabel="ligand contacts",
        grid0=(0.0, 5.0),
        grid1=(0.0, 650.0),
        sigma=(0.15, 18.0),
        title_plane="pocket distance / contacts",
    ),
    SystemSpec(
        name="kinase",
        out_dir=ROOT / "outputs/oneopes/class_ab_mbar_vs_opes/kinase",
        cells={
            "local": LADDER / "kinase/local_explore",
            "regrow": LADDER / "kinase/regrow",
        },
        dump_cvs=("rmsd_to_dfg_in", "rmsd_to_dfg_out"),
        xlabel=r"RMSD to DFG-in (nm)",
        ylabel=r"RMSD to DFG-out (nm)",
        grid0=(0.0, 4.0),
        grid1=(0.0, 4.0),
        sigma=(0.12, 0.12),
        title_plane="DFG-in / DFG-out",
    ),
    SystemSpec(
        name="cryptic_slurm",
        out_dir=ROOT / "outputs/oneopes/class_ab_mbar_vs_opes/cryptic_slurm",
        cells={
            "local": LADDER / "cryptic/local_explore",
            "regrow": LADDER / "cryptic/regrow",
        },
        dump_cvs=("rmsd_to_apo", "rg"),
        xlabel=r"RMSD to apo (nm)",
        ylabel=r"$R_g$ (nm)",
        grid0=(0.0, 2.5),
        grid1=(2.05, 3.50),
        sigma=(0.15, 0.08),
        title_plane=r"apo–$R_g$",
    ),
)


def _newest(run: Path, pattern: str) -> Path | None:
    hits = sorted(run.glob(pattern))
    return hits[-1] if hits else None


def _cut_tag(max_replica: int | None, n_replicas: int) -> str:
    if max_replica is None:
        return f"all{n_replicas}"
    return f"r0r{int(max_replica)}"


def _cut_label(max_replica: int | None, n_replicas: int) -> str:
    if max_replica is None:
        return f"all {n_replicas} rungs"
    return f"r0–r{int(max_replica)}"


def _parse_cuts(
    raw: str,
    n_replicas: int,
    *,
    gammas: list[float],
    quadratic: float,
) -> tuple[int | None, ...]:
    cuts: list[int | None] = []
    for token in raw.split(","):
        token = token.strip().lower()
        if token in {"all", "none"}:
            cuts.append(None)
            continue
        if token == "auto":
            cuts.append(
                max_replica_for_path_penalty(
                    gammas,
                    quadratic=float(quadratic),
                    max_penalty_kl=DEFAULT_PATH_PENALTY_KL,
                )
            )
            continue
        value = int(token)
        if value >= n_replicas:
            continue
        cuts.append(value)
    deduped: list[int | None] = []
    seen: set[int | None] = set()
    for cut in cuts:
        if cut in seen:
            continue
        seen.add(cut)
        deduped.append(cut)
    return tuple(deduped)


def load_bias_graph(run: Path) -> dict | None:
    path = _newest(run, "checkpoints/step_*/rank_000/state.pt")
    if path is None:
        return None
    payload = torch.load(path, map_location="cpu", weights_only=False)
    bg = payload["bias_graph"]
    nodes = bg["nodes"]
    slots = bg["replica_slots"]
    owner: dict[str, int] = {}
    for i, slot in enumerate(slots):
        owner.setdefault(slot["explore"], i)
    states: dict[int, dict] = {}
    for nid, rung in owner.items():
        rec = nodes[nid]
        if rec.get("node_type") != "TorchOPESBias":
            continue
        state = rec.get("state")
        if state:
            states[int(rung)] = state
    return {"source": str(path), "states_by_rung": states}


def opes_state_for_cell(graph: dict) -> tuple[dict, bool]:
    states: dict[int, dict] = graph["states_by_rung"]
    if len(states) == 1:
        return next(iter(states.values())), True
    if 0 not in states:
        raise RuntimeError("checkpoint has no r0 TorchOPESBias")
    return states[0], False


def mbar_payload(
    spec: SystemSpec, run: Path, max_replica: int | None
) -> tuple[dict, np.ndarray]:
    dump_path = _newest(run, "checkpoints/step_*/all_replicas_cv_dump.json")
    if dump_path is None:
        raise FileNotFoundError(f"no all_replicas_cv_dump.json under {run}")
    dump = json.loads(dump_path.read_text())
    rows = filter_replica_samples(dump["samples"])
    ladder = list(dump["replica_ladder"])
    stored = list(dump.get("stored_cv_names") or spec.dump_cvs)
    if max_replica is not None:
        rows = [r for r in rows if int(r.replica_idx) <= int(max_replica)]
        ladder = ladder[: int(max_replica) + 1]
    log_w, diag, fallback = _mbar_pooled_weights(
        rows,
        burnin_fraction=BURNIN,
        replica_ladder=ladder,
        sample_epochs=None,
        bias_kbt_fn=None,
    )
    if log_w is None:
        raise RuntimeError(fallback)
    payload = compute_replica0_cv_dump(
        rows,
        dump_cvs=list(spec.dump_cvs),
        stored_cv_names=stored,
        sigma=spec.sigma,
        grid_min=[spec.grid0[0], spec.grid1[0]],
        grid_max=[spec.grid0[1], spec.grid1[1]],
        n_bins=list(N_BINS),
        burnin_fraction=BURNIN,
        period=None,
        log_weights=log_w,
    )
    payload.update(diag)
    payload["estimator"] = "mbar"
    payload["max_replica"] = max_replica
    payload["source_dump"] = str(dump_path)
    n = len(rows)
    start = min(n, max(0, int(np.ceil(BURNIN * n))))
    xy = np.asarray([r.cv[:2] for r in rows[start:]], dtype=float)
    return payload, xy


def per_replica_payload(
    spec: SystemSpec, run: Path, max_replica: int | None
) -> tuple[dict, np.ndarray]:
    """Pooled per-replica reweight FES (vanilla sample estimator) on the dump grid."""
    dump_path = _newest(run, "checkpoints/step_*/all_replicas_cv_dump.json")
    if dump_path is None:
        raise FileNotFoundError(f"no all_replicas_cv_dump.json under {run}")
    dump = json.loads(dump_path.read_text())
    rows = filter_replica_samples(dump["samples"])
    ladder = list(dump["replica_ladder"])
    stored = list(dump.get("stored_cv_names") or spec.dump_cvs)
    if max_replica is not None:
        rows = [r for r in rows if int(r.replica_idx) <= int(max_replica)]
        ladder = ladder[: int(max_replica) + 1]
    kbt0 = float(ladder[0].get("kbt", 2.4943398)) if ladder else 2.4943398
    mode = str(dump.get("tempering_mode") or "score_tempering")
    log_w = reweight_log_weights_for_samples(
        rows,
        kbt0=kbt0,
        tempering_mode=mode,
        normalize_per_replica=True,
    )
    payload = compute_replica0_cv_dump(
        rows,
        dump_cvs=list(spec.dump_cvs),
        stored_cv_names=stored,
        sigma=spec.sigma,
        grid_min=[spec.grid0[0], spec.grid1[0]],
        grid_max=[spec.grid0[1], spec.grid1[1]],
        n_bins=list(N_BINS),
        burnin_fraction=BURNIN,
        period=None,
        log_weights=log_w,
    )
    payload["estimator"] = "per_replica"
    payload["max_replica"] = max_replica
    payload["source_dump"] = str(dump_path)
    n = len(rows)
    start = min(n, max(0, int(np.ceil(BURNIN * n))))
    xy = np.asarray([r.cv[:2] for r in rows[start:]], dtype=float)
    return payload, xy


def opes_fes_from_run(
    run: Path,
    axis0: np.ndarray,
    axis1: np.ndarray,
) -> dict | None:
    graph = load_bias_graph(run)
    if graph is None:
        return None
    state, shared = opes_state_for_cell(graph)
    fes = evaluate_fes_kbt_grid(state, axis0, axis1, device="cpu")
    return {
        "fes": np.asarray(fes, dtype=float),
        "state": state,
        "shared": shared,
        "n_kernels": len(state.get("kernels") or []),
        "biasfactor": state.get("biasfactor"),
    }


def _parse_compare_dirs(raw: str) -> dict[str, Path]:
    out: dict[str, Path] = {}
    if not raw.strip():
        return out
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        if "=" not in token:
            raise ValueError(
                f"compare-dirs entries must be label=path; got {token!r}",
            )
        label, path = token.split("=", 1)
        out[label.strip()] = Path(path.strip())
    return out


def draw_fes(ax, spec: SystemSpec, g0, g1, fes, *, samples=None, kernels=None, title: str):
    fes = np.clip(np.asarray(fes, dtype=float), 0.0, FES_CLIP)
    xx, yy = np.meshgrid(g0, g1)
    cf = ax.contourf(
        xx, yy, fes,
        levels=np.linspace(0.0, FES_CLIP, 17),
        cmap="cividis",
        extend="max",
        zorder=1,
    )
    ax.contour(
        xx, yy, fes,
        levels=np.arange(2.0, FES_CLIP + 1e-9, 2.0),
        colors="0.2",
        linewidths=0.35,
        alpha=0.35,
        zorder=2,
    )
    if samples is not None and samples.size:
        shown = samples
        if len(samples) > 240:
            rng = np.random.default_rng(0)
            shown = samples[rng.choice(len(samples), size=240, replace=False)]
        ax.scatter(
            shown[:, 0], shown[:, 1],
            s=9,
            facecolors="white",
            edgecolors="0.15",
            linewidths=0.3,
            alpha=0.75,
            zorder=3,
        )
    if kernels:
        c = np.asarray([k["center"][:2] for k in kernels], dtype=float)
        ax.scatter(
            c[:, 0], c[:, 1],
            s=36,
            marker="o",
            facecolors="none",
            edgecolors="#c51b7d",
            linewidths=1.1,
            zorder=4,
        )
    ax.set_xlim(*spec.grid0)
    ax.set_ylim(*spec.grid1)
    ax.set_title(title, fontsize=9.5)
    return cf


def _available_cells(spec: SystemSpec) -> list[str]:
    names = []
    for name, run in spec.cells.items():
        if _newest(run, "checkpoints/step_*/all_replicas_cv_dump.json") is None:
            continue
        if _newest(run, "checkpoints/step_*/rank_000/state.pt") is None:
            continue
        names.append(name)
    return names


def plot_spec(
    spec: SystemSpec,
    cuts_raw: str,
    *,
    extended_grid: bool = False,
    compare_dirs: dict[str, Path] | None = None,
) -> list[Path]:
    names = _available_cells(spec)
    if not names:
        print(f"SKIP {spec.name}: no dump+state pair", flush=True)
        return []
    spec.out_dir.mkdir(parents=True, exist_ok=True)
    graphs = {name: load_bias_graph(spec.cells[name]) for name in names}
    axis0 = np.linspace(spec.grid0[0], spec.grid0[1], N_BINS[0])
    axis1 = np.linspace(spec.grid1[0], spec.grid1[1], N_BINS[1])

    opes: dict[str, dict] = {}
    for name, graph in graphs.items():
        if graph is None:
            continue
        state, shared = opes_state_for_cell(graph)
        fes = evaluate_fes_kbt_grid(state, axis0, axis1, device="cpu")
        opes[name] = {
            "fes": np.asarray(fes, dtype=float),
            "state": state,
            "shared": shared,
            "n_kernels": len(state.get("kernels") or []),
            "biasfactor": state.get("biasfactor"),
        }
        print(
            f"OPES {spec.name}/{name}: K={opes[name]['n_kernels']} "
            f"shared={shared} γ={opes[name]['biasfactor']}",
            flush=True,
        )

    dump0 = _newest(spec.cells[names[0]], "checkpoints/step_*/all_replicas_cv_dump.json")
    dump_payload = json.loads(dump0.read_text())
    ladder = list(dump_payload["replica_ladder"])
    n_replicas = len(ladder)
    gammas = [float(r.get("score_scale", r.get("gamma", 1.0))) for r in ladder]
    key = SPEC_SYSTEM_KEY.get(spec.name)
    quadratic = (
        float(_LADDER_Q[key].default_quadratic)
        if key is not None and key in _LADDER_Q
        else 1.0e5
    )
    cuts = _parse_cuts(cuts_raw, n_replicas, gammas=gammas, quadratic=quadratic)
    if not cuts:
        print(f"SKIP {spec.name}: no valid cuts for n_replicas={n_replicas}", flush=True)
        return []

    written: list[Path] = []
    for max_replica in cuts:
        tag = _cut_tag(max_replica, n_replicas)
        print(f"=== {spec.name} {tag}", flush=True)
        mbar: dict[str, tuple[dict, np.ndarray]] = {}
        per_rep: dict[str, tuple[dict, np.ndarray]] = {}
        for name in names:
            try:
                payload, xy = mbar_payload(spec, spec.cells[name], max_replica)
            except Exception as exc:
                print(f"  {name} MBAR failed: {exc}", flush=True)
                continue
            mbar[name] = (payload, xy)
            print(
                f"  {name} MBAR n={payload['n_samples']} "
                f"ESS/n={payload.get('mbar_ess_over_n'):.3f} "
                f"overlap={payload.get('mbar_overlap_min'):.3f}",
                flush=True,
            )
            if extended_grid:
                try:
                    per_rep[name] = per_replica_payload(
                        spec, spec.cells[name], max_replica,
                    )
                except Exception as exc:
                    print(f"  {name} per_replica failed: {exc}", flush=True)
        cols = [n for n in names if n in mbar and n in opes]
        if extended_grid:
            cols = [n for n in cols if n in per_rep]
        if not cols:
            continue

        n_rows = 4 if extended_grid else 2
        fig, axes = plt.subplots(
            n_rows, len(cols), figsize=(5.3 * len(cols), 4.4 * n_rows),
            sharex=True, sharey=True, constrained_layout=True,
        )
        if len(cols) == 1:
            axes = np.asarray(axes).reshape(n_rows, 1)
        mappable = None
        compare = compare_dirs or {}
        vanilla_opes_dir = compare.get("vanilla")
        mbar_live_opes_dir = compare.get("mbar_live")
        for col, name in enumerate(cols):
            payload, xy = mbar[name]
            ess = float(payload.get("mbar_ess_over_n", float("nan")))
            mappable = draw_fes(
                axes[0, col], spec,
                np.asarray(payload["grid0"]), np.asarray(payload["grid1"]),
                payload["fes_kbt"], samples=xy,
                title=(
                    f"{LABELS.get(name, name)}  ·  MBAR sample "
                    f"{_cut_label(max_replica, n_replicas)}\n"
                    f"n={payload['n_samples']}  ESS/n={ess:.2f}"
                ),
            )
            if extended_grid:
                pr_payload, pr_xy = per_rep[name]
                draw_fes(
                    axes[1, col], spec,
                    np.asarray(pr_payload["grid0"]), np.asarray(pr_payload["grid1"]),
                    pr_payload["fes_kbt"], samples=pr_xy,
                    title=(
                        f"{LABELS.get(name, name)}  ·  per-replica sample "
                        f"{_cut_label(max_replica, n_replicas)}\n"
                        f"n={pr_payload['n_samples']}"
                    ),
                )
                vanilla_run = vanilla_opes_dir or spec.cells[name]
                mbar_live_run = mbar_live_opes_dir
                vanilla_opes = opes_fes_from_run(vanilla_run, axis0, axis1)
                if vanilla_opes is not None:
                    src = "shared" if vanilla_opes["shared"] else "r0"
                    draw_fes(
                        axes[2, col], spec, axis0, axis1, vanilla_opes["fes"],
                        kernels=vanilla_opes["state"].get("kernels") or [],
                        title=(
                            f"OPES FES_from_State ({src}, vanilla deposit)\n"
                            f"K={vanilla_opes['n_kernels']}  γ={vanilla_opes['biasfactor']}"
                        ),
                    )
                if mbar_live_run is not None:
                    live_opes = opes_fes_from_run(mbar_live_run, axis0, axis1)
                    if live_opes is not None:
                        src = "shared" if live_opes["shared"] else "r0"
                        draw_fes(
                            axes[3, col], spec, axis0, axis1, live_opes["fes"],
                            kernels=live_opes["state"].get("kernels") or [],
                            title=(
                                f"OPES FES_from_State ({src}, mbar_live deposit)\n"
                                f"K={live_opes['n_kernels']}  γ={live_opes['biasfactor']}"
                            ),
                        )
            else:
                src = "shared" if opes[name]["shared"] else "r0"
                draw_fes(
                    axes[1, col], spec, axis0, axis1, opes[name]["fes"],
                    kernels=opes[name]["state"].get("kernels") or [],
                    title=(
                        f"{LABELS.get(name, name)}  ·  OPES FES_from_State "
                        f"({src} kernels)\n"
                        f"K={opes[name]['n_kernels']}  γ={opes[name]['biasfactor']}"
                    ),
                )

        for ax in axes.ravel():
            ax.set_aspect("auto")
        bottom_row = n_rows - 1
        for ax in axes[bottom_row, :]:
            ax.set_xlabel(spec.xlabel)
        for ax in axes[:, 0]:
            ax.set_ylabel(spec.ylabel)
        cbar = fig.colorbar(mappable, ax=axes, fraction=0.03, pad=0.02, shrink=0.92)
        cbar.set_label(rf"$F$ ($k_{{\mathrm{{B}}}}T$), clipped at {int(FES_CLIP)}")
        fig.legend(
            handles=[
                Line2D(
                    [0], [0], linestyle="none", marker="o",
                    markerfacecolor="white", markeredgecolor="0.1",
                    markersize=6, label="MBAR-cut samples (top row only)",
                ),
                Line2D(
                    [0], [0], linestyle="none", marker="o",
                    markerfacecolor="none", markeredgecolor="#c51b7d",
                    markersize=7, label="OPES kernel centers (bottom row only)",
                ),
            ],
            loc="lower center", ncol=2, frameon=False, fontsize=8,
            bbox_to_anchor=(0.47, -0.01),
        )
        ckpt_bits = []
        for name in cols:
            src = Path(mbar[name][0]["source_dump"]).parent.name
            step = src.split("-")[0].replace("step_", "").lstrip("0") or "0"
            ckpt_bits.append(f"{name} ckpt {step}")
        fig.suptitle(
            f"{spec.name}  ·  {spec.title_plane}  ·  {_cut_label(max_replica, n_replicas)}\n"
            f"{' / '.join(ckpt_bits)}  ·  "
            f"{'4-way sample vs OPES grid' if extended_grid else 'MBAR KDE σ=' + str(spec.sigma) + '  ·  OPES row is FES_from_State'}",
            fontsize=11,
        )
        stem = f"{spec.dump_cvs[0]}_{spec.dump_cvs[1]}_mbar_vs_opes_{tag}"
        if extended_grid:
            stem = f"{spec.dump_cvs[0]}_{spec.dump_cvs[1]}_fourway_{tag}"
        png = spec.out_dir / f"{stem}.png"
        fig.savefig(png, dpi=165, bbox_inches="tight")
        if spec.name == "cryptic_gpu_ab2":
            alias = spec.out_dir / f"apo_rg_mbar_vs_opes_{tag}.png"
            fig.savefig(alias, dpi=165, bbox_inches="tight")
            written.append(alias)
        plt.close(fig)
        print(f"wrote {png}", flush=True)
        written.append(png)
        meta = {
            "system": spec.name,
            "cut": _cut_label(max_replica, n_replicas),
            "dump_cvs": list(spec.dump_cvs),
            "grid0": spec.grid0,
            "grid1": spec.grid1,
            "mbar_sigma": spec.sigma,
            "cells": {
                name: {
                    "n_samples": mbar[name][0]["n_samples"],
                    "mbar_ess_over_n": mbar[name][0].get("mbar_ess_over_n"),
                    "mbar_overlap_min": mbar[name][0].get("mbar_overlap_min"),
                    "opes_n_kernels": opes[name]["n_kernels"],
                    "opes_shared": opes[name]["shared"],
                    "source_dump": mbar[name][0]["source_dump"],
                }
                for name in cols
            },
        }
        (spec.out_dir / f"{stem}_meta.json").write_text(
            json.dumps(meta, indent=2, default=str) + "\n",
        )
        if spec.name == "cryptic_gpu_ab2":
            (spec.out_dir / f"apo_rg_mbar_vs_opes_{tag}_meta.json").write_text(
                json.dumps(meta, indent=2, default=str) + "\n",
            )
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--cuts",
        default="auto,1,all",
        help=(
            "Comma-separated replica cuts for pooled MBAR. Integers are max replica; "
            "'auto' keeps rungs with r0→r_k path penalty ≤2 nats; 'all' is the "
            "full ladder (diagnostic only — ESS/n will be starved on wide spans)."
        ),
    )
    parser.add_argument(
        "--extended-grid",
        action="store_true",
        help=(
            "4-row grid: MBAR sample, per-replica sample, vanilla OPES bank, "
            "optional mbar_live OPES bank (--compare-dirs)"
        ),
    )
    parser.add_argument(
        "--compare-dirs",
        default="",
        help="Optional vanilla=RUN_DIR,mbar_live=RUN_DIR for paired deposit-mode OPES rows",
    )
    args = parser.parse_args()
    compare_dirs = _parse_compare_dirs(args.compare_dirs)
    written: list[Path] = []
    for spec in SPECS:
        written.extend(
            plot_spec(
                spec,
                args.cuts,
                extended_grid=bool(args.extended_grid),
                compare_dirs=compare_dirs or None,
            ),
        )
    print("=== wrote ===", flush=True)
    for path in written:
        print(path, flush=True)


if __name__ == "__main__":
    main()
