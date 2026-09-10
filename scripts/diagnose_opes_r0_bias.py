#!/usr/bin/env python3
"""Report per-group OPES kernel coverage and local V/kBT at r0.

Loads a OneOPES ``state.pt`` bias graph only (no Boltz restore). Use this to
compare group-0 flattening against hot-rung banks after a ``per_group`` run.

Usage::

    pixi run python scripts/diagnose_opes_r0_bias.py \\
        outputs/tube_mw_mek1_alpha_scan/a05_pace1_geom
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tps_cofolding.evaluation.tps.oneopes_checkpoint import (
    load_bias_graph_from_checkpoint_payload,
)
from tps_cofolding.physics.bias.checkpoint import (
    BiasGraphCheckpoint,
    group_of_replica_from_bias_graph,
)
from tps_cofolding.physics.bias.opes_postprocess.fes_state import _kernel_sum_cpu


def latest_state_pt(run_dir: Path) -> Path:
    """Newest ``rank_000/state.pt`` under ``run_dir/checkpoints``."""
    ckpt_root = run_dir / "checkpoints"
    latest = ckpt_root / "LATEST"
    if latest.is_file():
        name = latest.read_text(encoding="utf-8").strip()
        candidate = ckpt_root / name / "rank_000" / "state.pt"
        if candidate.is_file():
            return candidate
    matches = sorted(ckpt_root.glob("step_*/rank_000/state.pt"))
    if not matches:
        raise FileNotFoundError(f"no state.pt under {ckpt_root}")
    return matches[-1]


def bias_potential_kbt(state: dict[str, Any], points: np.ndarray) -> np.ndarray:
    """Evaluate Explore ``V/kBT`` on ``(P, ndim)`` from a serialized state dict."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(-1, 1)
    raw = _kernel_sum_cpu(state, pts)
    kde_norm = float(state.get("kde_norm", 1.0))
    zed = float(state.get("zed", 1.0))
    eps = float(state.get("epsilon", 0.0))
    prefactor = float(state.get("bias_prefactor", 1.0))
    if kde_norm <= 0.0:
        kde_norm = 1.0
    prob = raw / kde_norm
    return (prefactor * np.log(prob / zed + eps)).astype(np.float64)


def kernel_bank_report(
    state: dict[str, Any],
    *,
    r0_cv0: float,
    near_nm: float = 0.25,
) -> dict[str, Any]:
    """Kernel count and cv0 span for one serialized OPES bank."""
    kernels = list(state.get("kernels") or [])
    if not kernels:
        return {
            "n_kernels": 0,
            "cv0_min": None,
            "cv0_max": None,
            "n_near_r0": 0,
            "frac_near_r0": 0.0,
        }
    cv0 = np.asarray([float(k["center"][0]) for k in kernels], dtype=np.float64)
    near = np.abs(cv0 - float(r0_cv0)) <= float(near_nm)
    n_near = int(near.sum())
    n_ker = int(cv0.size)
    return {
        "n_kernels": n_ker,
        "cv0_min": float(cv0.min()),
        "cv0_max": float(cv0.max()),
        "n_near_r0": n_near,
        "frac_near_r0": float(n_near / n_ker),
    }


def _opes_leaf_states(graph: BiasGraphCheckpoint) -> dict[str, dict[str, Any]]:
    """Map leaf node id -> TorchOPESBias state_dict."""
    out: dict[str, dict[str, Any]] = {}
    for node_id, record in graph.nodes.items():
        if record.node_type != "TorchOPESBias" or record.state is None:
            continue
        out[node_id] = record.state
    return out


def summarize_bias_graph(
    graph: BiasGraphCheckpoint,
    *,
    r0_cv0: float,
    occupancy: dict[str, Any] | None = None,
    near_nm: float = 0.25,
    far_cv0: float | None = None,
) -> dict[str, Any]:
    """Per-bank kernel report plus group-0 local vs far bias height."""
    sharing = group_of_replica_from_bias_graph(graph)
    leaves = _opes_leaf_states(graph)
    slot_of_leaf: dict[str, list[int]] = {leaf: [] for leaf in leaves}
    for slot, slot_rec in enumerate(graph.replica_slots):
        node_id = slot_rec.get("explore")
        if node_id is None:
            continue
        current = str(node_id)
        seen: set[str] = set()
        while current not in seen:
            seen.add(current)
            record = graph.nodes.get(current)
            if record is None:
                break
            if record.node_type == "TorchOPESBias":
                slot_of_leaf.setdefault(current, []).append(slot)
                break
            if record.inner_id is None:
                break
            current = record.inner_id

    group0_leaf = None
    for slot, rec in enumerate(graph.replica_slots):
        if sharing.get(slot, -1) != 0:
            continue
        node_id = rec.get("explore")
        if node_id is None:
            continue
        current = str(node_id)
        seen = set()
        while current not in seen:
            seen.add(current)
            record = graph.nodes.get(current)
            if record is None:
                break
            if record.node_type == "TorchOPESBias":
                group0_leaf = current
                break
            if record.inner_id is None:
                break
            current = record.inner_id
        if group0_leaf is not None:
            break

    banks = []
    for leaf_id, state in leaves.items():
        report = kernel_bank_report(state, r0_cv0=r0_cv0, near_nm=near_nm)
        report["leaf_id"] = leaf_id
        report["n_slots"] = len(slot_of_leaf.get(leaf_id, []))
        report["is_group0"] = leaf_id == group0_leaf
        banks.append(report)

    group0_state = leaves.get(group0_leaf or "", {})
    far = float(r0_cv0 + 2.0) if far_cv0 is None else float(far_cv0)
    if group0_state.get("kernels"):
        ndim = int(group0_state.get("ndim") or len(group0_state["kernels"][0]["center"]))
        near_pt = np.zeros((1, ndim), dtype=np.float64)
        far_pt = np.zeros((1, ndim), dtype=np.float64)
        near_pt[0, 0] = float(r0_cv0)
        far_pt[0, 0] = far
        if ndim > 1:
            contacts = [
                float(k["center"][1]) for k in group0_state["kernels"]
            ]
            median_c = float(np.median(np.asarray(contacts)))
            near_pt[0, 1] = median_c
            far_pt[0, 1] = median_c
        v_near = float(bias_potential_kbt(group0_state, near_pt)[0])
        v_far = float(bias_potential_kbt(group0_state, far_pt)[0])
    else:
        v_near = None
        v_far = None

    group0_slots = [s for s, g in sharing.items() if g == 0]
    return {
        "n_banks": len(leaves),
        "n_slots": len(graph.replica_slots),
        "group0_n_slots": len(group0_slots),
        "occupancy": occupancy,
        "group0": {
            **kernel_bank_report(group0_state, r0_cv0=r0_cv0, near_nm=near_nm),
            "v_kbt_at_r0": v_near,
            "v_kbt_far": v_far,
            "far_cv0": far,
        },
        "banks": banks,
    }


def _r0_cv0_from_run(run_dir: Path, payload: dict[str, Any]) -> float:
    dump = run_dir / "replica0_cv_dump.json"
    if dump.is_file():
        data = json.loads(dump.read_text(encoding="utf-8"))
        samples = data.get("samples") or data.get("cv") or []
        vals = []
        for row in samples:
            if isinstance(row, dict) and "cv" in row:
                vals.append(float(row["cv"][0]))
            elif isinstance(row, (list, tuple)) and row:
                vals.append(float(row[0]))
        if vals:
            return float(np.median(np.asarray(vals, dtype=np.float64)))
    samples = payload.get("replica0_samples") or []
    cvs = [float(item["cv"][0]) for item in samples if item.get("cv")]
    if cvs:
        return float(np.median(np.asarray(cvs, dtype=np.float64)))
    return 1.0


def diagnose_run(run_dir: Path, *, near_nm: float = 0.25) -> dict[str, Any]:
    """Load the newest checkpoint and summarize group-0 vs other banks."""
    state_path = latest_state_pt(run_dir)
    payload = torch.load(state_path, map_location="cpu", weights_only=False)
    graph, completed_round, _rung = load_bias_graph_from_checkpoint_payload(payload)
    occ_path = run_dir / "occupancy.json"
    occupancy = json.loads(occ_path.read_text(encoding="utf-8")) if occ_path.is_file() else None
    r0_cv0 = _r0_cv0_from_run(run_dir, payload)
    summary = summarize_bias_graph(
        graph,
        r0_cv0=r0_cv0,
        occupancy=occupancy,
        near_nm=near_nm,
    )
    summary["run_dir"] = str(run_dir)
    summary["state_pt"] = str(state_path)
    summary["completed_round"] = int(completed_round)
    summary["r0_cv0"] = float(r0_cv0)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path, help="OneOPES run root")
    parser.add_argument("--near-nm", type=float, default=0.25)
    parser.add_argument("-o", "--output", type=Path, default=None)
    args = parser.parse_args(argv)
    summary = diagnose_run(args.run_dir, near_nm=float(args.near_nm))
    text = json.dumps(summary, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
