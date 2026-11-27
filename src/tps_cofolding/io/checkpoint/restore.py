"""Restored state, CV columns aligned with the current run."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Sequence
import torch

from tps_cofolding.io.checkpoint.bias_graph import restore_bias_graph_checkpoint, attach_bias_graph_to_replicas
from tps_cofolding.io.checkpoint.rng_state import RNGSnapshot
from tps_cofolding.io.checkpoint.payload import RunState, unpack_run_state_payload

__all__ = [
    "restore_run_state_from_checkpoint",
    "align_run_state_cv_columns",
]


def restore_run_state_from_checkpoint(
    payload: dict[str, Any],
    *,
    device: str = "cpu",
) -> tuple[RunState, RNGSnapshot | None]:
    """Unpack rank state and restore the bias graph."""
    if payload.get("plumed"):
        raise ValueError(
            "checkpoint holds PLUMED sessions (written with bias.engine: plumed); "
            "this release supports the torch engine only",
        )
    run_state, bias_graph = unpack_run_state_payload(payload)
    target = torch.device(device)
    for replica in run_state.replicas:
        replica.path = replica.path.to(target)
        if replica.cv_committed is not None and isinstance(replica.cv_committed, torch.Tensor):
            replica.cv_committed = replica.cv_committed.to(device=target)
    built = restore_bias_graph_checkpoint(bias_graph, device=device)
    attach_bias_graph_to_replicas(run_state.replicas, bias_graph, built)
    rng_raw = payload.get("rng")
    rng_snapshot = RNGSnapshot.from_dict(rng_raw) if isinstance(rng_raw, dict) else None
    return run_state, rng_snapshot


def _remap_cv(values: Any, src: Sequence[int], width: int) -> Any:
    """``values`` (old column order) reordered into the new layout, NaN where the new layout has a column the old lacked."""
    nan = float("nan")
    if isinstance(values, torch.Tensor):
        flat = values.reshape(-1)
        out = torch.full((len(src),), nan, dtype=flat.dtype if flat.dtype.is_floating_point else torch.float64, device=flat.device)
        for j, i in enumerate(src):
            if i >= 0:
                out[j] = flat[i]
        return out
    seq = list(values)
    out_list = [seq[i] if i >= 0 else nan for i in src]
    return tuple(out_list) if isinstance(values, tuple) else out_list


def align_run_state_cv_columns(
    state: RunState,
    *,
    old_names: Sequence[str],
    new_names: Sequence[str],
) -> tuple[RunState, dict[str, Any]]:
    """Bring the stored CV vectors of a restored state into the current column layout.

    A checkpoint stores every sample's CV vector at the width the run had when it was written (bias CVs, then dump
    extras, then aux CVs). ``dump_cv_names`` may change across a resume (it is observational), but samples written
    before the change keep the old width, and ``np.asarray`` over a mix of widths fails when the CV dump is built.
    The columns are matched by name: a column the old layout lacks is NaN for every earlier round (it was not
    computed then), a column the new layout dropped is removed. Rows whose width is neither the old nor the new
    one are left alone and counted. Returns the (possibly new) state and counts.
    """
    old = [str(n) for n in old_names]
    new = [str(n) for n in new_names]
    stats: dict[str, Any] = {"changed": False, "added": [n for n in new if n not in old], "dropped": [n for n in old if n not in new],
                             "samples": 0, "skipped": 0}
    if old == new:
        return state, stats
    src = [old.index(n) if n in old else -1 for n in new]

    def fix_samples(rows: Sequence[Any]) -> list[Any]:
        out = []
        for row in rows:
            n = len(row.cv)
            if n == len(old):
                out.append(replace(row, cv=_remap_cv(tuple(row.cv), src, len(new))))
                stats["samples"] += 1
            else:
                out.append(row)
                if n != len(new):
                    stats["skipped"] += 1
        return out

    replica0 = fix_samples(state.replica0_samples)
    every = fix_samples(state.all_replica_samples)
    replicas = []
    for rep in state.replicas:
        committed = rep.cv_committed
        if committed is not None and int(torch.as_tensor(committed).numel()) == len(old):
            rep = replace(rep, cv_committed=_remap_cv(committed, src, len(new)))
        replicas.append(rep)
    stats["changed"] = True
    return replace(state, replicas=replicas, replica0_samples=replica0, all_replica_samples=every), stats
