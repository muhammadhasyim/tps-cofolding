#!/usr/bin/env python3
"""Score and plot the TM_0287v2 4Q4A/6QV1 RMSD plane (τ = 2 Å).

Reads official ``evaluate.py`` pickles and/or ``(n, 2)`` RMSD arrays. Writes
fractions, a 2D FES (F = -kT ln(n+ε)), and optional overlay of the 6QV1_B
transfer control cloud.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.membrane_targets import state_refs

TARGET_ID = "TM_0287v2"
STATE_REFS = ("4Q4A_B", "6QV1_B")
AXIS_LABELS = (
    "RMSD to 4Q4A (inward) (Å)",
    "RMSD to 6QV1 (outward) (Å)",
)
TAU_A = 2.0
FES_GRID_MAX = 11.0
TRANSFER_CONTROL_DEFAULT = Path(
    "data/benchmarks/confornets/membrane/tm0287v2_transfer_control.json"
)


@dataclass(frozen=True)
class RmsdPlaneFes:
    x_centres: np.ndarray
    y_centres: np.ndarray
    energy: np.ndarray
    counts: np.ndarray
    kbt: float
    grid_max: float


def _pdb_id(ref: str) -> str:
    return str(ref).split("_", 1)[0]


def axis_labels_for_target(test_case: str) -> tuple[str, str]:
    inward, outward = state_refs(test_case)
    return (
        f"RMSD to {_pdb_id(inward)} (inward) (Å)",
        f"RMSD to {_pdb_id(outward)} (outward) (Å)",
    )


def two_state_fractions(rmsd_by_state: np.ndarray, tau: float = TAU_A) -> tuple[float, float]:
    rmsd = np.asarray(rmsd_by_state, dtype=np.float64)
    if rmsd.ndim != 2 or rmsd.shape[1] != 2:
        raise ValueError(f"rmsd_by_state must be (n, 2), got {rmsd.shape}")
    n = rmsd.shape[0]
    if n == 0:
        return 0.0, 0.0
    return (
        float(np.mean(rmsd[:, 0] <= tau)),
        float(np.mean(rmsd[:, 1] <= tau)),
    )


def diversity_index(frac_state_0: float, frac_state_1: float) -> float:
    total = float(frac_state_0) + float(frac_state_1)
    if total <= 0.0:
        return 0.0
    return float(2.0 * min(frac_state_0, frac_state_1) / total)


def estimate_rmsd_plane_fes(
    rmsd_by_state: np.ndarray,
    *,
    grid_max: float = FES_GRID_MAX,
    n_bins: int = 50,
    kbt: float = 1.0,
    eps: float = 1e-6,
    max_energy: float | None = 10.0,
) -> RmsdPlaneFes:
    rmsd = np.asarray(rmsd_by_state, dtype=np.float64)
    if rmsd.ndim != 2 or rmsd.shape[1] != 2:
        raise ValueError(f"rmsd_by_state must be (n, 2), got {rmsd.shape}")
    finite = np.isfinite(rmsd).all(axis=1)
    xy = rmsd[finite]
    if xy.size == 0:
        raise ValueError("rmsd_by_state has no finite rows")
    counts, x_edges, y_edges = np.histogram2d(
        xy[:, 0],
        xy[:, 1],
        bins=int(n_bins),
        range=[[0.0, float(grid_max)], [0.0, float(grid_max)]],
    )
    counts_yx = counts.T
    energy = -np.log(counts_yx + float(eps))
    energy = energy - float(np.min(energy))
    energy = float(kbt) * energy
    if max_energy is not None:
        energy = np.minimum(energy, float(max_energy) + 1.0)
    return RmsdPlaneFes(
        x_centres=0.5 * (x_edges[:-1] + x_edges[1:]),
        y_centres=0.5 * (y_edges[:-1] + y_edges[1:]),
        energy=energy,
        counts=counts_yx,
        kbt=float(kbt),
        grid_max=float(grid_max),
    )


def load_rmsd_array(path: Path) -> np.ndarray:
    path = Path(path)
    if path.suffix == ".npy":
        rmsd = np.load(path)
    elif path.suffix == ".npz":
        payload = np.load(path)
        if "rmsd_by_state" in payload.files:
            rmsd = payload["rmsd_by_state"]
        elif {"rmsd_to_state1", "rmsd_to_state2"} <= set(payload.files):
            rmsd = np.column_stack(
                [payload["rmsd_to_state1"], payload["rmsd_to_state2"]]
            )
        else:
            raise ValueError(f"{path} has no rmsd_by_state or rmsd_to_state1/2")
    else:
        rmsd = np.loadtxt(path, dtype=np.float64)
    rmsd = np.asarray(rmsd, dtype=np.float64)
    if rmsd.ndim != 2 or rmsd.shape[1] != 2:
        raise ValueError(f"{path} must be (n, 2), got {rmsd.shape}")
    return rmsd


def _ref_column(references: list[str], wanted: str) -> int | None:
    wanted_l = wanted.lower()
    for i, name in enumerate(references):
        if str(name).lower() == wanted_l or wanted_l in str(name).lower():
            return i
    return None


def rmsd_from_eval_pickle(path: Path, test_case: str = TARGET_ID) -> np.ndarray:
    with path.open("rb") as fh:
        results = pickle.load(fh)
    cases = getattr(results, "test_cases", None)
    if not isinstance(cases, dict) or test_case not in cases:
        raise KeyError(f"{path} has no test case {test_case}")
    tc = cases[test_case]
    refs = [str(r) for r in tc.references]
    try:
        wanted = state_refs(test_case)
    except KeyError:
        wanted = STATE_REFS
    i0 = _ref_column(refs, wanted[0])
    i1 = _ref_column(refs, wanted[1])
    if i0 is None or i1 is None:
        if tc.rmsd.shape[1] == 2:
            i0, i1 = 0, 1
        else:
            raise KeyError(f"{path} refs {refs} missing {wanted}")
    return np.asarray(tc.rmsd[:, [i0, i1]], dtype=np.float64)


def require_both_boxes(summary: dict[str, Any]) -> None:
    """Refuse the 20-seed paper array until a smoke seed occupies both τ boxes."""
    if not bool(summary.get("both_boxes")):
        raise SystemExit(
            "smoke seed does not occupy both 2 Å boxes; do not submit paper yet"
        )


def score_cloud(rmsd: np.ndarray, *, label: str, tau: float = TAU_A) -> dict[str, Any]:
    f0, f1 = two_state_fractions(rmsd, tau)
    return {
        "label": label,
        "n": int(rmsd.shape[0]),
        "tau_a": float(tau),
        "mean_rmsd": [float(np.mean(rmsd[:, 0])), float(np.mean(rmsd[:, 1]))],
        "min_rmsd": [float(np.min(rmsd[:, 0])), float(np.min(rmsd[:, 1]))],
        "frac_state_0": f0,
        "frac_state_1": f1,
        "diversity_index": diversity_index(f0, f1),
        "both_boxes": bool(f0 > 0.0 and f1 > 0.0),
    }


def plot_fes(
    fes: RmsdPlaneFes,
    rmsd: np.ndarray,
    *,
    path: Path,
    title: str,
    tau: float = TAU_A,
    control: np.ndarray | None = None,
    max_energy: float = 10.0,
    axis_labels: tuple[str, str] | None = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    xx, yy = np.meshgrid(fes.x_centres, fes.y_centres)
    mesh = ax.contourf(xx, yy, fes.energy, levels=20, vmin=0.0, vmax=max_energy)
    fig.colorbar(mesh, ax=ax, label=r"$F/k_{\mathrm{B}}T$")
    ax.axvline(tau, color="k", ls="--", lw=0.8)
    ax.axhline(tau, color="k", ls="--", lw=0.8)
    ax.plot(rmsd[:, 0], rmsd[:, 1], "o", ms=2.5, color="0.15", alpha=0.55)
    if control is not None and control.size:
        ax.plot(
            control[:, 0],
            control[:, 1],
            "s",
            ms=3.0,
            color="C3",
            alpha=0.7,
            label="6QV1_B transfer control",
        )
        ax.legend(loc="upper right", fontsize=7)
    xlab, ylab = axis_labels if axis_labels is not None else AXIS_LABELS
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.set_xlim(0.0, fes.grid_max)
    ax.set_ylim(0.0, fes.grid_max)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval-pkl", type=Path, default=None)
    p.add_argument("--rmsd", type=Path, default=None, help="(n, 2) npy/npz/txt")
    p.add_argument("--target-id", type=str, default=TARGET_ID)
    p.add_argument("--label", type=str, default="diversity")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--tau", type=float, default=TAU_A)
    p.add_argument("--grid-max", type=float, default=FES_GRID_MAX)
    p.add_argument(
        "--control-json",
        type=Path,
        default=None,
        help="Transfer-control summary JSON (mean/min only) or ignored if --control-rmsd set",
    )
    p.add_argument("--control-rmsd", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.eval_pkl is None and args.rmsd is None:
        raise SystemExit("pass --eval-pkl and/or --rmsd")
    if args.eval_pkl is not None:
        rmsd = rmsd_from_eval_pickle(args.eval_pkl, test_case=str(args.target_id))
    else:
        rmsd = load_rmsd_array(args.rmsd)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "rmsd_by_state.npz", rmsd_by_state=rmsd)
    summary = score_cloud(rmsd, label=args.label, tau=float(args.tau))
    control = None
    if args.control_rmsd is not None:
        control = load_rmsd_array(args.control_rmsd)
        summary["transfer_control"] = score_cloud(
            control, label="6QV1_B_transfer", tau=float(args.tau)
        )
    elif args.control_json is not None and args.control_json.is_file():
        summary["transfer_control"] = json.loads(
            args.control_json.read_text(encoding="utf-8")
        )
    (out / "rmsd_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    fes = estimate_rmsd_plane_fes(rmsd, grid_max=float(args.grid_max))
    np.savez(
        out / "fes.npz",
        x_centres=fes.x_centres,
        y_centres=fes.y_centres,
        energy=fes.energy,
        counts=fes.counts,
    )
    plot_path = out / (
        "fes_4q4a_6qv1.png" if str(args.target_id) == TARGET_ID else "fes_by_state.png"
    )
    plot_fes(
        fes,
        rmsd,
        path=plot_path,
        title=f"{args.target_id} {args.label} (n={rmsd.shape[0]})",
        tau=float(args.tau),
        control=control,
        axis_labels=axis_labels_for_target(str(args.target_id)),
    )
    print(json.dumps(summary, indent=2))
    if not summary["both_boxes"]:
        print(
            "NOTE: both τ boxes are not occupied yet; keep official k=2 diversity "
            "and scale the seed budget before changing methods.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
