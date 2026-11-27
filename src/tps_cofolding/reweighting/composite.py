"""Reference weights of the composite methods."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any
import numpy as np
import torch

from tps_cofolding.tps.samples import path_stat_arrays
from tps_cofolding.enhanced.composite.multithermal import TorchOPESExpanded
from tps_cofolding.enhanced.opes.bias import TorchOPESBias
from tps_cofolding.enhanced.unwrap import evaluate_bias_kbt_batch
from tps_cofolding.enhanced.tempering.path_weight import joint_tempering_log_weight_from_sums_batch
from tps_cofolding.io.journal import DepositRecord, MultithermalObservationRecord

__all__ = [
    "composite_reference_log_weights",
]


def _kernel_kbt_batch(kernel: Any, cv: np.ndarray) -> np.ndarray:
    """``V_kernel / kBT`` at ``(N, n_cv)`` rows, chunked by kernel-bank size."""
    n = int(cv.shape[0])
    if isinstance(kernel, TorchOPESBias):
        leading = cv[:, : kernel.ndim] if cv.shape[1] > kernel.ndim else cv
        n_kernels = max(1, int(getattr(kernel, "n_kernels", 1)))
        chunk = max(256, 50_000_000 // n_kernels)
        out = np.empty(n, dtype=np.float64)
        for i in range(0, n, chunk):
            block = torch.as_tensor(leading[i : i + chunk], dtype=torch.float64, device=kernel.device)
            out[i : i + chunk] = kernel.evaluate_batch(block).detach().cpu().numpy()
        return out / float(kernel.kbt)
    return evaluate_bias_kbt_batch(kernel, cv)


def composite_reference_log_weights(
    deposit_records: Sequence[DepositRecord],
    multithermal_records: Sequence[MultithermalObservationRecord],
    *,
    kernels: Mapping[int, TorchOPESBias],
    multithermals: Mapping[int, TorchOPESExpanded | None],
) -> np.ndarray:
    """Reference-landscape SNIS log-weights for the paper-faithful composite.

    ``log w_k = a_r V_kernel(s_k)/kBT + V_mt(u_k)/kBT + log W_{r_k}`` with
    both halves replayed against checkpointed (final) local biases. Cold
    replicas have ``V_mt = 0``. Rows are aligned on deposit records; a
    missing multithermal sidecar row is treated as cold.

    Evaluated one replica at a time in batches: the journal holds every deposit
    the run ever made, so a per-record loop grew with the run and was the
    bulk of the multi-hour checkpoint stall on composite cells.
    """
    if not deposit_records:
        return np.empty(0, dtype=np.float64)
    mt_by_key: dict[tuple[int, int, int], MultithermalObservationRecord] = {
        (int(rec.mc_step), int(rec.replica_idx), int(rec.walker_idx)): rec
        for rec in multithermal_records
    }
    n = len(deposit_records)
    rid_of = np.asarray([int(dep.replica_idx) for dep in deposit_records], dtype=np.int64)
    cv = np.asarray([tuple(float(v) for v in dep.cv) for dep in deposit_records], dtype=np.float64)
    if cv.ndim == 1:
        cv = cv.reshape(n, -1)
    stats = path_stat_arrays(deposit_records)
    gamma = np.asarray([float(dep.score_scale) for dep in deposit_records], dtype=np.float64)
    c = np.asarray([float(dep.noise_scale) for dep in deposit_records], dtype=np.float64)
    bias_scale = np.asarray([float(dep.bias_scale) for dep in deposit_records], dtype=np.float64)

    # log W at each deposit's own (gamma, c); grouped so the closed form runs
    # once per distinct pair rather than once per record.
    log_w_own = np.zeros(n, dtype=np.float64)
    for g, cc in {(float(g), float(cc)) for g, cc in zip(gamma, c)}:
        m = (gamma == g) & (c == cc) & stats.valid
        if not np.any(m):
            continue
        log_w_own[m] = joint_tempering_log_weight_from_sums_batch(
            stats.eps_quadratic[m],
            stats.linear[m],
            stats.quadratic[m],
            stats.noise_dof[m],
            score_scale=g,
            noise_scale=cc,
        )

    path_w = np.where(stats.valid, log_w_own, 0.0)
    for i, dep in enumerate(deposit_records):
        if dep.log_path_weight is not None:
            path_w[i] = float(dep.log_path_weight)

    log_w = np.empty(n, dtype=np.float64)
    for rid in np.unique(rid_of):
        m = rid_of == rid
        kernel_kbt = _kernel_kbt_batch(kernels[int(rid)], cv[m])
        mt_bias = multithermals.get(int(rid))
        v_mt = np.zeros(int(np.count_nonzero(m)), dtype=np.float64)
        if mt_bias is not None and bool(getattr(mt_bias, "initialized", False)):
            u_surr = torch.as_tensor(-log_w_own[m])
            vals = mt_bias.evaluate_batch(u_surr).detach().cpu().numpy() / float(mt_bias.kbt)
            v_mt = np.where(stats.valid[m], vals, 0.0)
        elif mt_bias is None:
            idx = np.flatnonzero(m)
            for j, i in enumerate(idx):
                dep = deposit_records[i]
                rec = mt_by_key.get((int(dep.mc_step), int(rid), int(dep.walker_idx)))
                if rec is not None:
                    v_mt[j] = float(rec.v_mt_kbt)
        log_w[m] = bias_scale[m] * kernel_kbt + v_mt + path_w[m]
    return log_w
