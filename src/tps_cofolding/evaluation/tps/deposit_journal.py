"""Observational sidecar for accepted OPES deposits.

Every accepted deposit appends a raw per-walker row (CV, σ, path sums,
``log W``, optional ``V_mt``) so SNIS / MBAR / equal-rung can reconstruct
unbiased kernel heights. The live OPES bank in ``state.pt`` remains the
source for ``FES_from_State``. ``replace_journal_with_live_kernels`` is
an explicit snapshot helper, not the merge-on write path.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tps_cofolding.evaluation.tps.oneopes_fes import (
    ReplicaCVSample,
    compute_replica0_reweight_fes,
    mbar_analysis_log_weights,
    normalize_log_weights_per_replica,
    path_stat_arrays,
)
from tps_cofolding.physics.bias.introspection import as_composite_oneopes_bias
from tps_cofolding.physics.bias.opes_expanded_gpu import TorchOPESExpanded
from tps_cofolding.physics.bias.opes_expanded_score_pt import TorchOPESExpandedScorePT
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.bias.reweighting import evaluate_bias_kbt, evaluate_bias_kbt_batch
from tps_cofolding.physics.tilt import (
    PathStatSums,
    joint_tempering_log_weight_from_sums,
    joint_tempering_log_weight_from_sums_batch,
)
from tps_cofolding.utils.atomic_json import atomic_write_json

__all__ = [
    "HEIGHT_RULES",
    "DepositRecord",
    "ExpandedObservationRecord",
    "MultithermalObservationRecord",
    "append_deposit_records",
    "append_expanded_observation_records",
    "append_multithermal_observation_records",
    "composite_reference_log_weights",
    "empty_opes_like",
    "expanded_pt_reference_log_weights",
    "expanded_records_from_payload",
    "expanded_records_to_payload",
    "journal_height_scales",
    "journal_is_live_bank",
    "journal_kernel_fes_1d",
    "journal_kernel_fes_2d",
    "JOURNAL_BACKENDS",
    "resolve_journal_device",
    "journal_raw_deposits",
    "load_deposit_journal_jsonl",
    "load_expanded_journal_jsonl",
    "load_multithermal_journal_jsonl",
    "multithermal_records_from_payload",
    "multithermal_records_to_payload",
    "records_from_payload",
    "records_from_samples",
    "records_to_payload",
    "replace_journal_with_live_kernels",
    "replay_deposits",
    "save_deposit_journal_jsonl",
    "save_expanded_journal_jsonl",
    "save_multithermal_journal_jsonl",
    "write_composite_reweight_fes",
    "write_expanded_pt_reweight_fes",
]

HEIGHT_RULES = ("vanilla", "path_weight", "snis", "mbar", "equal_rung")
UNBIASED_HEIGHT_RULES = frozenset({"snis", "mbar", "equal_rung"})
JOURNAL_BACKENDS = ("auto", "numpy", "torch")
_LOG_CLIP = 2000.0


@dataclass(frozen=True)
class DepositRecord:
    """One journaled kernel: a raw walker deposit, or a live-bank snapshot row."""

    cv: tuple[float, ...]
    sigma: tuple[float, ...]
    mc_step: int
    replica_idx: int
    walker_idx: int
    path_eps_quadratic: float | None
    path_score_linear: float | None
    path_score_quadratic: float | None
    path_noise_dof: float | None
    explore_bias_kbt: float
    bias_scale: float
    score_scale: float
    noise_scale: float
    height_scale_live: float | None
    log_path_weight: float | None
    deposit_weight_branch: str | None = None
    kernel_bias_kbt: float | None = None
    multithermal_bias_kbt: float | None = None
    log_steer_rn: float | None = None
    opes_steer_lambda: float | None = None
    source: str = "raw"

    @property
    def stat_sums(self) -> PathStatSums | None:
        """Sufficient statistics for rescoring this deposit at any rung."""
        if self.path_score_linear is None or self.path_score_quadratic is None:
            return None
        return PathStatSums(
            eps_quadratic=float(self.path_eps_quadratic or 0.0),
            linear=float(self.path_score_linear),
            quadratic=float(self.path_score_quadratic),
            noise_dof=float(self.path_noise_dof or 0.0),
        )


def records_to_payload(records: Sequence[DepositRecord]) -> list[dict[str, Any]]:
    """JSON-safe list for ``state.pt`` or a sidecar."""
    return [asdict(rec) for rec in records]


def records_from_payload(payload: Sequence[Mapping[str, Any]]) -> list[DepositRecord]:
    """Restore records from :func:`records_to_payload` or a JSONL line."""
    names = {item.name for item in fields(DepositRecord)}
    out: list[DepositRecord] = []
    for raw in payload:
        data = {key: raw[key] for key in names if key in raw}
        data["cv"] = tuple(float(v) for v in data.get("cv", ()))
        data["sigma"] = tuple(float(v) for v in data.get("sigma", ()))
        data["mc_step"] = int(data.get("mc_step", 0))
        data["replica_idx"] = int(data.get("replica_idx", 0))
        data["walker_idx"] = int(data.get("walker_idx", 0))
        data["explore_bias_kbt"] = float(data.get("explore_bias_kbt", 0.0))
        data["bias_scale"] = float(data.get("bias_scale", 1.0))
        data["score_scale"] = float(data.get("score_scale", 1.0))
        data["noise_scale"] = float(data.get("noise_scale", 1.0))
        data["source"] = str(data.get("source", "raw") or "raw")
        for key in (
            "path_eps_quadratic",
            "path_score_linear",
            "path_score_quadratic",
            "path_noise_dof",
            "height_scale_live",
            "log_path_weight",
            "log_steer_rn",
            "opes_steer_lambda",
        ):
            val = data.get(key)
            data[key] = float(val) if val is not None else None
        out.append(DepositRecord(**data))
    return out


@dataclass(frozen=True)
class ExpandedObservationRecord:
    """One TPS-OPES-Expanded score-PT observation, before the DeltaF update.

    Parallel to but separate from :class:`DepositRecord`: OPES-Expanded has
    no kernel bank, so there is no ``sigma`` / height to record. ``v_kbt`` is
    ``v(S_k)/kBT`` evaluated *before* this observation's ``DeltaF`` update
    (see :meth:`~tps_cofolding.physics.bias.opes_expanded_score_pt.TorchOPESExpandedScorePT.evaluate_from_sums`),
    so a replay of the journal against the checkpointed (final) ``DeltaF``
    can recover the direct reference-FES reweighting
    ``log w_k = v(S_k)/kBT + log W_{r_k}(S_k)``.
    """

    cv: tuple[float, ...]
    mc_step: int
    replica_idx: int
    walker_idx: int
    path_eps_quadratic: float
    path_score_linear: float
    path_score_quadratic: float
    path_noise_dof: float
    score_scale: float
    noise_scale: float
    v_kbt: float

    @property
    def stat_sums(self) -> PathStatSums:
        return PathStatSums(
            eps_quadratic=self.path_eps_quadratic,
            linear=self.path_score_linear,
            quadratic=self.path_score_quadratic,
            noise_dof=self.path_noise_dof,
        )


def expanded_records_to_payload(records: Sequence[ExpandedObservationRecord]) -> list[dict[str, Any]]:
    """JSON-safe list for ``state.pt`` or a sidecar."""
    return [asdict(rec) for rec in records]


def expanded_records_from_payload(
    payload: Sequence[Mapping[str, Any]],
) -> list[ExpandedObservationRecord]:
    """Restore records from :func:`expanded_records_to_payload` or a JSONL line."""
    names = {item.name for item in fields(ExpandedObservationRecord)}
    out: list[ExpandedObservationRecord] = []
    for raw in payload:
        data = {key: raw[key] for key in names if key in raw}
        data["cv"] = tuple(float(v) for v in data.get("cv", ()))
        data["mc_step"] = int(data.get("mc_step", 0))
        data["replica_idx"] = int(data.get("replica_idx", 0))
        data["walker_idx"] = int(data.get("walker_idx", 0))
        for key in (
            "path_eps_quadratic",
            "path_score_linear",
            "path_score_quadratic",
            "path_noise_dof",
            "score_scale",
            "noise_scale",
            "v_kbt",
        ):
            data[key] = float(data.get(key, 0.0))
        out.append(ExpandedObservationRecord(**data))
    return out


@dataclass(frozen=True)
class MultithermalObservationRecord:
    """One local OPES-Expanded observation on the path-weight surrogate.

    ``u_surrogate`` is ``-log W_r`` at the depositing rung's ``(gamma, c)``.
    ``v_mt_kbt`` is ``V_mt(u)/kBT`` evaluated before this tick's DeltaF update.
    """

    cv: tuple[float, ...]
    mc_step: int
    replica_idx: int
    walker_idx: int
    path_eps_quadratic: float
    path_score_linear: float
    path_score_quadratic: float
    path_noise_dof: float
    score_scale: float
    noise_scale: float
    u_surrogate: float
    v_mt_kbt: float

    @property
    def stat_sums(self) -> PathStatSums:
        return PathStatSums(
            eps_quadratic=self.path_eps_quadratic,
            linear=self.path_score_linear,
            quadratic=self.path_score_quadratic,
            noise_dof=self.path_noise_dof,
        )


def multithermal_records_to_payload(
    records: Sequence[MultithermalObservationRecord],
) -> list[dict[str, Any]]:
    """JSON-safe list for ``state.pt`` or a sidecar."""
    return [asdict(rec) for rec in records]


def multithermal_records_from_payload(
    payload: Sequence[Mapping[str, Any]],
) -> list[MultithermalObservationRecord]:
    """Restore records from :func:`multithermal_records_to_payload`."""
    names = {item.name for item in fields(MultithermalObservationRecord)}
    out: list[MultithermalObservationRecord] = []
    for raw in payload:
        data = {key: raw[key] for key in names if key in raw}
        data["cv"] = tuple(float(v) for v in data.get("cv", ()))
        data["mc_step"] = int(data.get("mc_step", 0))
        data["replica_idx"] = int(data.get("replica_idx", 0))
        data["walker_idx"] = int(data.get("walker_idx", 0))
        for key in (
            "path_eps_quadratic",
            "path_score_linear",
            "path_score_quadratic",
            "path_noise_dof",
            "score_scale",
            "noise_scale",
            "u_surrogate",
            "v_mt_kbt",
        ):
            data[key] = float(data.get(key, 0.0))
        out.append(MultithermalObservationRecord(**data))
    return out


def save_multithermal_journal_jsonl(
    path: Path | str,
    records: Sequence[MultithermalObservationRecord],
) -> None:
    """Write one JSON object per multithermal observation."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row, sort_keys=True) for row in multithermal_records_to_payload(records)]
    dest.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def load_multithermal_journal_jsonl(path: Path | str) -> list[MultithermalObservationRecord]:
    """Load a JSONL journal written by :func:`save_multithermal_journal_jsonl`."""
    text = Path(path).read_text(encoding="utf-8")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    return multithermal_records_from_payload(rows)


def append_multithermal_observation_records(
    journal: list[MultithermalObservationRecord] | None,
    *,
    kept: Sequence[Any],
    slots: Sequence[int] | None,
    mc_step: int,
    leading_ndim: int | None,
    bias: Any,
    score_scale: float,
    noise_scale: float,
) -> None:
    """Append one :class:`MultithermalObservationRecord` per walker in ``kept``.

    ``bias`` is the (already unwrapped) :class:`TorchOPESExpanded`. ``journal is
    None`` or ``bias is None`` is a no-op.
    """
    if journal is None or bias is None:
        return
    for i, rep in enumerate(kept):
        sums = _replica_stat_sums(rep)
        if sums is None:
            continue
        slot = int(slots[i]) if slots is not None and i < len(slots) else i
        group = getattr(rep, "group_idx", None)
        replica_idx = int(group) if group is not None else slot
        u_surr = -float(
            joint_tempering_log_weight_from_sums(
                sums,
                score_scale=float(score_scale),
                noise_scale=float(noise_scale),
            ),
        )
        v_mt = 0.0
        if bool(getattr(bias, "initialized", False)):
            v_mt = float(bias.evaluate(u_surr)) / float(bias.kbt)
        journal.append(
            MultithermalObservationRecord(
                cv=_cv_tuple(getattr(rep, "cv_committed", None), ndim=leading_ndim or 0),
                mc_step=int(mc_step),
                replica_idx=replica_idx,
                walker_idx=int(getattr(rep, "walker_idx", 0) or 0),
                path_eps_quadratic=float(sums.eps_quadratic),
                path_score_linear=float(sums.linear),
                path_score_quadratic=float(sums.quadratic),
                path_noise_dof=float(sums.noise_dof),
                score_scale=float(score_scale),
                noise_scale=float(noise_scale),
                u_surrogate=u_surr,
                v_mt_kbt=v_mt,
            ),
        )


def save_expanded_journal_jsonl(
    path: Path | str,
    records: Sequence[ExpandedObservationRecord],
) -> None:
    """Write one JSON object per observation."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row, sort_keys=True) for row in expanded_records_to_payload(records)]
    dest.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def load_expanded_journal_jsonl(path: Path | str) -> list[ExpandedObservationRecord]:
    """Load a JSONL journal written by :func:`save_expanded_journal_jsonl`."""
    text = Path(path).read_text(encoding="utf-8")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    return expanded_records_from_payload(rows)


def append_expanded_observation_records(
    journal: list[ExpandedObservationRecord] | None,
    *,
    kept: Sequence[Any],
    slots: Sequence[int] | None,
    mc_step: int,
    leading_ndim: int | None,
    bias: Any,
) -> None:
    """Append one :class:`ExpandedObservationRecord` per walker in ``kept``.

    ``bias`` is the (already unwrapped) ``TorchOPESExpandedScorePT``; ``v_kbt``
    is evaluated from each walker's *own* path statistics before the caller's
    ``update_batch_from_path_sums`` call advances ``DeltaF``. ``journal is
    None`` is a no-op, matching :func:`append_deposit_records`.
    """
    if journal is None:
        return
    for i, rep in enumerate(kept):
        sums = _replica_stat_sums(rep)
        if sums is None:
            continue
        slot = int(slots[i]) if slots is not None and i < len(slots) else i
        group = getattr(rep, "group_idx", None)
        replica_idx = int(group) if group is not None else slot
        cfg = getattr(rep, "config", None)
        score_scale = float(getattr(cfg, "score_scale", 1.0) or 1.0)
        noise_scale = float(getattr(cfg, "noise_scale", 1.0) or 1.0)
        journal.append(
            ExpandedObservationRecord(
                cv=_cv_tuple(getattr(rep, "cv_committed", None), ndim=leading_ndim or 0),
                mc_step=int(mc_step),
                replica_idx=replica_idx,
                walker_idx=int(getattr(rep, "walker_idx", 0) or 0),
                path_eps_quadratic=float(sums.eps_quadratic),
                path_score_linear=float(sums.linear),
                path_score_quadratic=float(sums.quadratic),
                path_noise_dof=float(sums.noise_dof),
                score_scale=score_scale,
                noise_scale=noise_scale,
                v_kbt=float(bias.evaluate_from_sums(sums)) / float(bias.kbt),
            ),
        )


def save_deposit_journal_jsonl(path: Path | str, records: Sequence[DepositRecord]) -> None:
    """Write one JSON object per deposit."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row, sort_keys=True) for row in records_to_payload(records)]
    dest.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def load_deposit_journal_jsonl(path: Path | str) -> list[DepositRecord]:
    """Load a JSONL journal written by :func:`save_deposit_journal_jsonl`."""
    text = Path(path).read_text(encoding="utf-8")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    return records_from_payload(rows)


def records_from_samples(
    rows: Sequence[ReplicaCVSample],
    *,
    sigma: Sequence[float],
    bias_scale_by_replica: Mapping[int, float] | None = None,
    score_scale_by_replica: Mapping[int, float] | None = None,
    noise_scale_by_replica: Mapping[int, float] | None = None,
) -> list[DepositRecord]:
    """Approximate journal from the CV dump. Not a 1-to-1 deposit log."""
    sig = tuple(float(v) for v in sigma)
    scales_a = dict(bias_scale_by_replica or {})
    scales_g = dict(score_scale_by_replica or {})
    scales_c = dict(noise_scale_by_replica or {})
    records: list[DepositRecord] = []
    for row in rows:
        idx = int(row.replica_idx)
        log_w = row.log_path_weight
        if log_w is None and row.stat_sums is not None:
            log_w = float(
                joint_tempering_log_weight_from_sums(
                    row.stat_sums,
                    score_scale=float(scales_g.get(idx, row.replica_score_scale or 1.0)),
                    noise_scale=float(scales_c.get(idx, 1.0)),
                ),
            )
        records.append(
            DepositRecord(
                cv=tuple(float(v) for v in row.cv),
                sigma=sig,
                mc_step=int(row.mc_step),
                replica_idx=idx,
                walker_idx=int(row.walker_idx),
                path_eps_quadratic=row.path_eps_quadratic,
                path_score_linear=row.path_score_linear,
                path_score_quadratic=row.path_score_quadratic,
                path_noise_dof=row.path_noise_dof,
                explore_bias_kbt=float(row.explore_bias_kbt),
                bias_scale=float(scales_a.get(idx, 1.0)),
                score_scale=float(scales_g.get(idx, row.replica_score_scale or 1.0)),
                noise_scale=float(scales_c.get(idx, 1.0)),
                height_scale_live=None,
                log_path_weight=float(log_w) if log_w is not None else None,
                kernel_bias_kbt=row.kernel_bias_kbt,
                multithermal_bias_kbt=row.multithermal_bias_kbt,
            ),
        )
    return records


def journal_is_live_bank(records: Sequence[DepositRecord]) -> bool:
    """True when every row is a merged live-bank snapshot (no raw deposits)."""
    return bool(records) and all(str(rec.source) == "live_bank" for rec in records)


def journal_height_scales(
    records: Sequence[DepositRecord],
    rule: str,
    *,
    multithermal_records: Sequence[MultithermalObservationRecord] | None = None,
    kernels: Mapping[int, TorchOPESBias] | None = None,
    multithermals: Mapping[int, TorchOPESExpanded | None] | None = None,
) -> np.ndarray:
    """Recompute per-deposit heights under ``rule`` without touching the live bank.

    Live-bank snapshots store OPES heights in ``height_scale_live``. Those are
    the vanilla / path-weight values. Unbiased rules (SNIS / MBAR / equal-rung)
    need raw per-deposit path weights and raise on a live-bank journal.

    When ``rule='snis'`` and both ``kernels`` and a multithermal journal are
    given, heights use :func:`composite_reference_log_weights`
    (``a_r βV_kernel + βV_mt + log W``).
    """
    name = str(rule).strip().lower()
    if name not in HEIGHT_RULES:
        raise ValueError(f"unknown height rule {rule!r}; expected one of {HEIGHT_RULES}")
    n = len(records)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if journal_is_live_bank(records):
        if name in UNBIASED_HEIGHT_RULES:
            raise ValueError(
                f"height rule {name!r} cannot reconstruct SNIS/MBAR/equal-rung "
                "weights from a live_bank journal; persist a raw deposit journal"
            )
        return np.asarray(
            [float(rec.height_scale_live or 0.0) for rec in records],
            dtype=np.float64,
        )
    if name == "vanilla":
        return np.ones(n, dtype=np.float64)
    if name == "path_weight":
        return _path_weight_heights(records)
    if name == "snis":
        if kernels is not None and multithermal_records:
            rids = {int(rec.replica_idx) for rec in records}
            if rids <= {int(key) for key in kernels}:
                return _softmax(
                    composite_reference_log_weights(
                        records,
                        multithermal_records,
                        kernels=kernels,
                        multithermals=multithermals or {},
                    ),
                )
        return _softmax(_snis_logits(records))
    if name == "equal_rung":
        return _equal_rung_heights(records)
    return _mbar_heights(records)


def resolve_journal_device(device: str | torch.device | None = "auto") -> torch.device:
    """Map ``auto`` / ``cpu`` / ``cuda`` to a Torch device."""
    if device is None or str(device).strip().lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _journal_chunk_size(
    n_grid: int,
    n_centers: int,
    deposit_chunk: int | None,
) -> int:
    """Deposit-chunk that keeps the ``(P, N_chunk, 2)`` workspace bounded."""
    del n_centers
    if deposit_chunk is not None:
        chunk_size = int(deposit_chunk)
    else:
        chunk_size = max(256, min(8192, 32_768_000 // max(int(n_grid), 1)))
    if chunk_size <= 0:
        raise ValueError(f"deposit_chunk must be positive, got {deposit_chunk}")
    return chunk_size


def _journal_mixture_raw_numpy(
    grid: np.ndarray,
    centers: np.ndarray,
    inv_sigma: np.ndarray,
    heights: np.ndarray,
    periods: np.ndarray | None,
    deposit_chunk: int | None,
) -> np.ndarray:
    """Unnormalized mixture ``sum_i h_i exp(-0.5 ||(s-c_i)/σ_i||^2)`` on CPU."""
    chunk_size = _journal_chunk_size(int(grid.shape[0]), int(centers.shape[0]), deposit_chunk)
    raw = np.zeros(int(grid.shape[0]), dtype=np.float64)
    for start in range(0, int(centers.shape[0]), chunk_size):
        end = min(start + chunk_size, int(centers.shape[0]))
        delta = grid[:, None, :] - centers[start:end][None, :, :]
        if periods is not None:
            for dim, width in enumerate(periods):
                if width > 0.0:
                    delta[:, :, dim] -= width * np.round(delta[:, :, dim] / width)
        log_g = -0.5 * np.sum((delta * inv_sigma[None, start:end, :]) ** 2, axis=-1)
        raw += np.exp(log_g, dtype=np.float64) @ heights[start:end]
    return raw


def _journal_mixture_raw_torch(
    grid: np.ndarray,
    centers: np.ndarray,
    inv_sigma: np.ndarray,
    heights: np.ndarray,
    periods: np.ndarray | None,
    deposit_chunk: int | None,
    device: torch.device,
) -> np.ndarray:
    """Same unmerged mixture as NumPy, batched on ``device``."""
    chunk_size = _journal_chunk_size(int(grid.shape[0]), int(centers.shape[0]), deposit_chunk)
    grid_t = torch.as_tensor(grid, dtype=torch.float64, device=device)
    centers_t = torch.as_tensor(centers, dtype=torch.float64, device=device)
    inv_t = torch.as_tensor(inv_sigma, dtype=torch.float64, device=device)
    heights_t = torch.as_tensor(heights, dtype=torch.float64, device=device)
    period_t = (
        torch.as_tensor(periods, dtype=torch.float64, device=device)
        if periods is not None
        else None
    )
    raw = torch.zeros(int(grid_t.shape[0]), dtype=torch.float64, device=device)
    n_centers = int(centers_t.shape[0])
    for start in range(0, n_centers, chunk_size):
        end = min(start + chunk_size, n_centers)
        delta = grid_t[:, None, :] - centers_t[start:end][None, :, :]
        if period_t is not None:
            for dim, width in enumerate(period_t):
                if float(width) > 0.0:
                    delta[:, :, dim] = delta[:, :, dim] - width * torch.round(
                        delta[:, :, dim] / width,
                    )
        log_g = -0.5 * ((delta * inv_t[None, start:end, :]) ** 2).sum(dim=-1)
        raw = raw + torch.exp(log_g) @ heights_t[start:end]
    return raw.detach().cpu().numpy()


def journal_kernel_fes_2d(
    records: Sequence[DepositRecord],
    rule: str,
    axis_x: np.ndarray,
    axis_y: np.ndarray,
    *,
    kbt: float,
    period: Sequence[float] | None = None,
    biasfactor: float | None = None,
    heights: np.ndarray | None = None,
    deposit_chunk: int | None = None,
    backend: str = "auto",
    device: str | torch.device | None = "auto",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unmerged Gaussian-mixture STATE FES from journaled deposits.

    ``P_hat(s) ~ sum_i h_i G(s; c_i, sigma_i)`` with ``zed=1``,
    ``norm = sum h_i``, and ``eps=0``. Unbiased rules (SNIS / MBAR /
    equal-rung) use ``sf=1``. Vanilla and path-weight keep explore
    ``sf=gamma`` when ``biasfactor`` is given.

    Parameters
    ----------
    kbt
        Thermal energy; retained for the public signature. The returned
        surface is already in units of ``kBT``.
    period
        Optional per-CV periods. Periodic wrap is applied to ``s - c``.
    biasfactor
        Explore ``gamma`` for vanilla / path-weight diagnostic surfaces.
    backend
        ``auto`` (Torch, CUDA if available), ``torch``, or ``numpy``.
    device
        Torch device when ``backend`` is ``auto`` or ``torch``.

    Returns
    -------
    tuple
        ``(fes_2d_kbt, centers, heights)`` with ``fes_2d_kbt`` shaped
        ``(len(axis_y), len(axis_x))``.
    """
    del kbt
    backend_name = str(backend).strip().lower()
    if backend_name not in JOURNAL_BACKENDS:
        raise ValueError(
            f"unknown journal backend {backend!r}; expected one of {JOURNAL_BACKENDS}",
        )
    if not records:
        raise ValueError("journal_kernel_fes_2d requires at least one deposit")
    if heights is None:
        heights = journal_height_scales(records, rule)
    else:
        heights = np.asarray(heights, dtype=np.float64).ravel()
        if heights.size != len(records):
            raise ValueError(
                f"heights length {heights.size} != n_records {len(records)}",
            )
    centers = np.asarray([tuple(rec.cv[:2]) for rec in records], dtype=np.float64)
    sigmas = np.asarray(
        [tuple(rec.sigma[:2]) if rec.sigma else (1.0, 1.0) for rec in records],
        dtype=np.float64,
    )
    sigmas = np.clip(sigmas, 1.0e-300, None)
    axis_x = np.asarray(axis_x, dtype=np.float64)
    axis_y = np.asarray(axis_y, dtype=np.float64)
    xx, yy = np.meshgrid(axis_x, axis_y, indexing="xy")
    grid = np.stack([xx.ravel(), yy.ravel()], axis=1)
    periods = None
    if period is not None:
        periods = np.asarray(period, dtype=np.float64).reshape(-1)[:2]
    inv_sigma = 1.0 / sigmas
    if backend_name in {"auto", "torch"}:
        raw = _journal_mixture_raw_torch(
            grid,
            centers,
            inv_sigma,
            heights,
            periods,
            deposit_chunk,
            resolve_journal_device(device),
        )
    else:
        raw = _journal_mixture_raw_numpy(
            grid, centers, inv_sigma, heights, periods, deposit_chunk,
        )
    raw = np.maximum(raw, np.finfo(np.float64).tiny)
    name = str(rule).strip().lower()
    scale = 1.0
    if name not in UNBIASED_HEIGHT_RULES and biasfactor is not None:
        scale = float(biasfactor)
    fes = -scale * np.log(raw / float(np.max(raw)))
    return fes.reshape(axis_y.size, axis_x.size), centers, heights


def _journal_mixture_raw(
    grid: np.ndarray,
    centers: np.ndarray,
    inv_sigma: np.ndarray,
    heights: np.ndarray,
    periods: np.ndarray | None,
    deposit_chunk: int | None,
    backend: str,
    device: str | torch.device | None,
) -> np.ndarray:
    """Dispatch unmerged mixture to NumPy or Torch."""
    backend_name = str(backend).strip().lower()
    if backend_name not in JOURNAL_BACKENDS:
        raise ValueError(
            f"unknown journal backend {backend!r}; expected one of {JOURNAL_BACKENDS}",
        )
    if backend_name in {"auto", "torch"}:
        return _journal_mixture_raw_torch(
            grid,
            centers,
            inv_sigma,
            heights,
            periods,
            deposit_chunk,
            resolve_journal_device(device),
        )
    return _journal_mixture_raw_numpy(
        grid, centers, inv_sigma, heights, periods, deposit_chunk,
    )


def journal_kernel_fes_1d(
    records: Sequence[DepositRecord],
    heights: np.ndarray,
    axis: np.ndarray,
    *,
    period: float | None = None,
    deposit_chunk: int | None = None,
    backend: str = "auto",
    device: str | torch.device | None = "auto",
) -> np.ndarray:
    """Unmerged 1-D Gaussian-mixture FES along the first journaled CV.

    Same mixture as :func:`journal_kernel_fes_2d` with ``zed=1``, ``eps=0``,
    and ``sf=1`` (already-reweighted heights). Returns ``F/kBT`` mintozero.

    Parameters
    ----------
    records, heights
        Journal deposits and the height vector already used for the 2-D
        surface (typically SNIS / MBAR / vanilla scales).
    axis
        Evaluation grid along ``cv[0]``.
    period
        Optional wrap width for the first CV. ``None`` or ``<= 0`` is open.
    backend, device
        Same dispatch as :func:`journal_kernel_fes_2d`.
    """
    if not records:
        raise ValueError("journal_kernel_fes_1d requires at least one deposit")
    heights = np.asarray(heights, dtype=np.float64).ravel()
    if heights.size != len(records):
        raise ValueError(
            f"heights length {heights.size} != n_records {len(records)}",
        )
    centers = np.asarray([float(rec.cv[0]) for rec in records], dtype=np.float64).reshape(-1, 1)
    sigmas = np.asarray(
        [float(rec.sigma[0]) if rec.sigma else 1.0 for rec in records],
        dtype=np.float64,
    )
    sigmas = np.clip(sigmas, 1.0e-300, None).reshape(-1, 1)
    axis = np.asarray(axis, dtype=np.float64).reshape(-1)
    grid = axis.reshape(-1, 1)
    periods = None
    if period is not None and float(period) > 0.0:
        periods = np.asarray([float(period)], dtype=np.float64)
    raw = _journal_mixture_raw(
        grid,
        centers,
        1.0 / sigmas,
        heights,
        periods,
        deposit_chunk,
        backend,
        device,
    )
    raw = np.maximum(raw, np.finfo(np.float64).tiny)
    return -np.log(raw / float(np.max(raw)))


def empty_opes_like(
    src: TorchOPESBias,
    *,
    recursive_merge: bool | None = None,
) -> TorchOPESBias:
    """Clone OPES hyperparameters with an empty kernel bank."""
    merge = src.recursive_merge if recursive_merge is None else bool(recursive_merge)
    return TorchOPESBias(
        ndim=int(src.ndim),
        kbt=float(src.kbt),
        barrier=float(src.barrier),
        biasfactor=float(src.biasfactor),
        pace=1,
        explore=bool(src.explore),
        epsilon=float(src.epsilon),
        kernel_cutoff=float(src.kernel_cutoff),
        compression_threshold=float(src.compression_threshold),
        recursive_merge=merge,
        no_zed=bool(src.no_zed),
        fixed_sigma=_optional_tensor_list(src.fixed_sigma),
        fixed_sigma_no_shrink=bool(src.fixed_sigma_no_shrink),
        sigma_min=_optional_tensor_list(src.sigma_min),
        sigma_max=_optional_tensor_list(src.sigma_max),
        max_bias_height_kbt=src.max_bias_height_kbt,
        deposit_weight_mode="path_weight",
        num_walkers=1,
        device=src.device,
        dtype=src.dtype,
    )


def replay_deposits(
    records: Sequence[DepositRecord],
    template: TorchOPESBias,
    *,
    rule: str,
    recursive_merge: bool | None = None,
) -> TorchOPESBias:
    """Replay journaled centers into a fresh bank under ``rule``."""
    bias = empty_opes_like(template, recursive_merge=recursive_merge)
    # Replay is post-hoc: skip the live first-tick no-op so every record deposits.
    bias._is_first_step = False
    heights = journal_height_scales(records, rule)
    by_step: dict[int, list[int]] = {}
    for idx, rec in enumerate(records):
        by_step.setdefault(int(rec.mc_step), []).append(idx)
    for step, idxs in by_step.items():
        cvs = torch.as_tensor(
            [records[i].cv for i in idxs],
            dtype=bias.dtype,
            device=bias.device,
        )
        scales = torch.as_tensor(
            heights[idxs],
            dtype=bias.dtype,
            device=bias.device,
        )
        bias.update_batch(cvs, int(step), height_scales=scales)
    return bias


def _journal_kernel(inner: Any) -> Any:
    """Prefer a composite ``.kernel`` when the caller passed the wrapper."""
    kernel = getattr(inner, "kernel", None)
    if kernel is not None and hasattr(kernel, "n_kernels"):
        return kernel
    return inner


def journal_raw_deposits(inner: Any) -> bool:
    """Return True only when the live bank cannot merge kernels.

    ``recursive_merge_off`` still first-pass merges whenever
    ``compression_threshold > 0`` (``norm2 < threshold^2``). Raw per-walker
    rows then disagree with the bank the walkers feel. Compression at or
    below zero makes ``threshold2 <= 0``, so no merge is possible.
    """
    kernel = _journal_kernel(inner)
    if kernel is None:
        return True
    thresh = float(getattr(kernel, "compression_threshold", 1.0) or 0.0)
    return thresh <= 0.0


def replace_journal_with_live_kernels(
    journal: list[DepositRecord] | None,
    inner: Any,
    *,
    replica_indices: Sequence[int],
    mc_step: int,
    kept: Sequence[Any] | None = None,
    leading_ndim: int | None = None,
    deposit_weight_branch: str | None = None,
) -> None:
    """Replace this bank's journal rows with the live kernel snapshot.

    One shared bank journaled by several rungs (``len(replica_indices) > 1``)
    replaces the whole list. A per-group bank replaces only rows whose
    ``replica_idx`` matches that group.
    """
    if journal is None:
        return
    kernel = _journal_kernel(inner)
    if kernel is None:
        return
    ridx = sorted({int(i) for i in replica_indices})
    if len(ridx) > 1:
        journal.clear()
        tag = ridx[0]
    elif ridx:
        tag = ridx[0]
        journal[:] = [rec for rec in journal if int(rec.replica_idx) != tag]
    else:
        journal.clear()
        tag = 0
    n = int(getattr(kernel, "n_kernels", 0) or 0)
    if n <= 0:
        return
    ndim = int(leading_ndim) if leading_ndim is not None else int(getattr(kernel, "ndim", 0) or 0)
    centers = kernel.centers[:n].detach()
    sigmas = kernel.sigmas[:n].detach()
    heights = kernel.heights[:n].detach()
    if ndim > 0:
        centers = centers[:, :ndim]
        sigmas = sigmas[:, :ndim]
    bias_scale = 1.0
    score_scale = 1.0
    noise_scale = 1.0
    if kept:
        cfg = getattr(kept[0], "config", None)
        bias_scale = float(getattr(cfg, "bias_scale", 1.0) or 1.0)
        score_scale = float(getattr(cfg, "score_scale", 1.0) or 1.0)
        noise_scale = float(getattr(cfg, "noise_scale", 1.0) or 1.0)
    explore_vals = [0.0] * n
    try:
        cv_np = centers.detach().cpu().to(dtype=torch.float64).numpy()
        explore_vals = [float(v) for v in evaluate_bias_kbt_batch(kernel, cv_np)]
    except (TypeError, ValueError, RuntimeError):
        pass
    centers_cpu = centers.detach().cpu()
    sigmas_cpu = sigmas.detach().cpu()
    heights_cpu = heights.detach().cpu()
    for i in range(n):
        explore = float(explore_vals[i]) if i < len(explore_vals) else 0.0
        journal.append(
            DepositRecord(
                cv=tuple(float(v) for v in centers_cpu[i].reshape(-1).tolist()),
                sigma=tuple(float(v) for v in sigmas_cpu[i].reshape(-1).tolist()),
                mc_step=int(mc_step),
                replica_idx=tag,
                walker_idx=i,
                path_eps_quadratic=None,
                path_score_linear=None,
                path_score_quadratic=None,
                path_noise_dof=None,
                explore_bias_kbt=explore,
                bias_scale=bias_scale,
                score_scale=score_scale,
                noise_scale=noise_scale,
                height_scale_live=float(heights_cpu[i].reshape(-1)[0]),
                log_path_weight=None,
                deposit_weight_branch=deposit_weight_branch,
                kernel_bias_kbt=explore,
                source="live_bank",
            ),
        )


def append_deposit_records(
    journal: list[DepositRecord] | None,
    *,
    kept: Sequence[Any],
    slots: Sequence[int] | None = None,
    mc_step: int,
    height_scales: torch.Tensor | None,
    leading_ndim: int | None,
    inner: Any,
    deposit_weight_branch: str | None = None,
    log_steer_rn: Sequence[float | None] | None = None,
    opes_steer_lambda: float | None = None,
) -> None:
    """Append one raw record per kept walker. ``journal is None`` is a no-op."""
    if journal is None:
        return
    ndim = int(leading_ndim) if leading_ndim is not None else int(getattr(inner, "ndim", 0) or 0)
    sigma = _sigma_tuple(inner, ndim=ndim)
    # Batch the per-walker host syncs that used to run inside the loop below:
    # `height_scales[i].item()` (one CPU round-trip per row) and
    # `_explore_bias_kbt` (one scalar `bias.evaluate(cv).item()` GPU launch
    # per row). `kept` walkers in one call always share the same rung's
    # `explore_bias` object (see `ReplicaState.explore_bias`), which is
    # exactly `inner`, so one `evaluate_bias_kbt_batch(inner, cv_batch)` call
    # is equivalent to the old per-row `evaluate_bias_kbt(rep.explore_bias, cv)`
    # loop -- not an approximation.
    scales_list: list[float] | None = None
    if height_scales is not None:
        scales_list = height_scales.detach().to(dtype=torch.float64).cpu().reshape(-1).tolist()
    cv_tuples = [_cv_tuple(getattr(rep, "cv_committed", None), ndim=ndim) for rep in kept]
    explore_bias_kbt_values = _explore_bias_kbt_batch(kept, leading_ndim=leading_ndim, inner=inner)
    for i, rep in enumerate(kept):
        slot = int(slots[i]) if slots is not None and i < len(slots) else i
        group = getattr(rep, "group_idx", None)
        replica_idx = int(group) if group is not None else slot
        cfg = getattr(rep, "config", None)
        score_scale = float(getattr(cfg, "score_scale", 1.0) or 1.0)
        noise_scale = float(getattr(cfg, "noise_scale", 1.0) or 1.0)
        bias_scale = float(getattr(cfg, "bias_scale", 1.0) or 1.0)
        sums = _replica_stat_sums(rep)
        log_w = None
        if sums is not None:
            log_w = float(
                joint_tempering_log_weight_from_sums(
                    sums,
                    score_scale=score_scale,
                    noise_scale=noise_scale,
                ),
            )
        height = 1.0
        if scales_list is not None and i < len(scales_list):
            height = float(scales_list[i])
        composite = as_composite_oneopes_bias(getattr(rep, "explore_bias", None))
        if composite is None:
            composite = as_composite_oneopes_bias(inner)
        mt_kbt = (
            float(composite.evaluate_multithermal_kbt(sums))
            if composite is not None
            else None
        )
        journal.append(
            DepositRecord(
                cv=cv_tuples[i],
                sigma=sigma,
                mc_step=int(mc_step),
                replica_idx=replica_idx,
                walker_idx=int(getattr(rep, "walker_idx", 0) or 0),
                path_eps_quadratic=None if sums is None else float(sums.eps_quadratic),
                path_score_linear=None if sums is None else float(sums.linear),
                path_score_quadratic=None if sums is None else float(sums.quadratic),
                path_noise_dof=None if sums is None else float(sums.noise_dof),
                explore_bias_kbt=float(explore_bias_kbt_values[i]),
                bias_scale=bias_scale,
                score_scale=score_scale,
                noise_scale=noise_scale,
                height_scale_live=height,
                log_path_weight=log_w,
                deposit_weight_branch=deposit_weight_branch,
                kernel_bias_kbt=float(explore_bias_kbt_values[i]),
                multithermal_bias_kbt=mt_kbt,
                log_steer_rn=(
                    None
                    if log_steer_rn is None or i >= len(log_steer_rn)
                    else (
                        None
                        if log_steer_rn[i] is None
                        else float(log_steer_rn[i])
                    )
                ),
                opes_steer_lambda=(
                    None if opes_steer_lambda is None else float(opes_steer_lambda)
                ),
                source="raw",
            ),
        )


def _optional_tensor_list(value: torch.Tensor | None) -> list[float] | None:
    if value is None:
        return None
    return [float(v) for v in value.detach().cpu().reshape(-1).tolist()]


def _cv_tuple(cv: Any, *, ndim: int) -> tuple[float, ...]:
    if cv is None:
        return tuple(0.0 for _ in range(max(0, ndim)))
    if isinstance(cv, torch.Tensor):
        vals = [float(v) for v in cv.detach().cpu().reshape(-1).tolist()]
    else:
        vals = [float(v) for v in np.asarray(cv, dtype=np.float64).reshape(-1)]
    if ndim > 0:
        vals = vals[:ndim]
    return tuple(vals)


def _sigma_tuple(inner: Any, *, ndim: int) -> tuple[float, ...]:
    fn = getattr(inner, "_deposition_sigma", None)
    if callable(fn):
        sig = fn()
        if isinstance(sig, torch.Tensor):
            return tuple(float(v) for v in sig.detach().cpu().reshape(-1).tolist())
    return tuple(0.0 for _ in range(max(0, ndim)))


def _replica_stat_sums(rep: Any) -> PathStatSums | None:
    path = getattr(rep, "path", None)
    fn = getattr(path, "stat_sums", None)
    if not callable(fn):
        return None
    sums = fn()
    if sums is None:
        return None
    return sums


def _explore_bias_kbt(rep: Any, *, leading_ndim: int | None) -> float:
    explore = getattr(rep, "explore_bias", None)
    committed = getattr(rep, "cv_committed", None)
    if explore is None or committed is None:
        return 0.0
    cv = committed
    if isinstance(committed, torch.Tensor) and leading_ndim is not None:
        cv = committed.reshape(-1)[: int(leading_ndim)]
    try:
        return float(evaluate_bias_kbt(explore, cv, mc_step=0))
    except (TypeError, ValueError, RuntimeError):
        return 0.0


def _explore_bias_kbt_batch(
    kept: Sequence[Any],
    *,
    leading_ndim: int | None,
    inner: Any,
) -> list[float]:
    """Batched sibling of :func:`_explore_bias_kbt` for one deposit group.

    Every walker passed into a single :func:`append_deposit_records` call
    shares the same rung's unwrapped bias object (``inner``) -- see
    ``_journal_and_update_single`` and ``_deposit_one_bucket`` in
    :mod:`tps_cofolding.evaluation.tps.replica_exchange`, where ``inner`` is
    derived from exactly the walker(s) being journaled here. One
    :func:`evaluate_bias_kbt_batch` call is therefore equivalent to, not an
    approximation of, the old per-walker
    ``evaluate_bias_kbt(rep.explore_bias, cv)`` loop, which used to force a
    host sync (``.item()``) once per walker in the group.
    """
    n = len(kept)
    rows: list[np.ndarray | None] = [None] * n
    valid = [False] * n
    for i, rep in enumerate(kept):
        committed = getattr(rep, "cv_committed", None)
        if inner is None or committed is None:
            continue
        cv = committed
        if isinstance(committed, torch.Tensor) and leading_ndim is not None:
            cv = committed.reshape(-1)[: int(leading_ndim)]
        if isinstance(cv, torch.Tensor):
            arr = cv.detach().cpu().reshape(-1).to(dtype=torch.float64).numpy()
        else:
            arr = np.asarray(cv, dtype=np.float64).reshape(-1)
        rows[i] = arr
        valid[i] = True
    if not any(valid):
        return [0.0] * n
    widths = {row.shape[0] for row, ok in zip(rows, valid, strict=True) if ok}
    if len(widths) != 1:
        # Heterogeneous CV widths inside one deposit group: fall back to the
        # exact per-walker path rather than guess a padding scheme.
        return [_explore_bias_kbt(rep, leading_ndim=leading_ndim) for rep in kept]
    width = widths.pop()
    cv_arr = np.zeros((n, width), dtype=np.float64)
    for i, row in enumerate(rows):
        if valid[i]:
            cv_arr[i] = row
    try:
        values = evaluate_bias_kbt_batch(inner, cv_arr)
    except (TypeError, ValueError, RuntimeError):
        return [_explore_bias_kbt(rep, leading_ndim=leading_ndim) for rep in kept]
    return [float(values[i]) if valid[i] else 0.0 for i in range(n)]


def _path_log_weight(rec: DepositRecord) -> float:
    if rec.log_path_weight is not None:
        return float(rec.log_path_weight)
    sums = rec.stat_sums
    if sums is None:
        return float("-inf")
    return float(
        joint_tempering_log_weight_from_sums(
            sums,
            score_scale=float(rec.score_scale),
            noise_scale=float(rec.noise_scale),
        ),
    )


def _stable_exp(logits: np.ndarray) -> np.ndarray:
    finite = np.isfinite(logits)
    out = np.zeros_like(logits)
    if not finite.any():
        return out
    shifted = logits.astype(np.float64, copy=True)
    shifted[finite] = shifted[finite] - float(np.max(shifted[finite]))
    shifted = np.clip(shifted, -_LOG_CLIP, _LOG_CLIP)
    out[finite] = np.exp(shifted[finite])
    return out


def _softmax(logits: np.ndarray) -> np.ndarray:
    weights = _stable_exp(logits)
    total = float(weights.sum())
    if total <= 0.0:
        return np.zeros_like(weights)
    return weights / total


def _path_weight_heights(records: Sequence[DepositRecord]) -> np.ndarray:
    heights = np.zeros(len(records), dtype=np.float64)
    by_step: dict[int, list[int]] = {}
    for idx, rec in enumerate(records):
        by_step.setdefault(int(rec.mc_step), []).append(idx)
    for idxs in by_step.values():
        logits = np.asarray([_path_log_weight(records[i]) for i in idxs], dtype=np.float64)
        heights[idxs] = _stable_exp(logits)
    return heights


def _equal_rung_heights(records: Sequence[DepositRecord]) -> np.ndarray:
    """SNIS logits, then per-rung unit mass, then one global softmax."""
    ridx = np.asarray([int(rec.replica_idx) for rec in records], dtype=np.int64)
    return _softmax(normalize_log_weights_per_replica(_snis_logits(records), ridx))


def _snis_logits(records: Sequence[DepositRecord]) -> np.ndarray:
    """Path-Girsanov + scaled explore bias + V_mt. Steer RN is MH-only."""
    return np.asarray(
        [
            _path_log_weight(rec)
            + float(rec.bias_scale) * float(rec.explore_bias_kbt)
            + float(rec.multithermal_bias_kbt or 0.0)
            for rec in records
        ],
        dtype=np.float64,
    )


def _record_to_sample(rec: DepositRecord) -> ReplicaCVSample:
    return ReplicaCVSample(
        replica_idx=int(rec.replica_idx),
        mc_step=int(rec.mc_step),
        cv=tuple(float(v) for v in rec.cv),
        explore_bias_kbt=float(rec.explore_bias_kbt),
        log_path_weight=rec.log_path_weight,
        replica_score_scale=float(rec.score_scale),
        path_eps_quadratic=rec.path_eps_quadratic,
        path_score_linear=rec.path_score_linear,
        path_score_quadratic=rec.path_score_quadratic,
        path_noise_dof=rec.path_noise_dof,
        walker_idx=int(rec.walker_idx),
        multithermal_bias_kbt=rec.multithermal_bias_kbt,
        kernel_bias_kbt=rec.kernel_bias_kbt,
    )


def _ladder_from_records(records: Sequence[DepositRecord]) -> list[dict[str, Any]]:
    seen: dict[int, dict[str, Any]] = {}
    for rec in records:
        idx = int(rec.replica_idx)
        if idx in seen:
            continue
        seen[idx] = {
            "replica_idx": idx,
            "gamma": float(rec.score_scale),
            "c": float(rec.noise_scale),
            "bias_scale": float(rec.bias_scale),
        }
    return [seen[idx] for idx in sorted(seen)]


def expanded_pt_reference_log_weights(
    records: Sequence[ExpandedObservationRecord],
    bias: TorchOPESExpandedScorePT,
) -> np.ndarray:
    """Reference-FES (``gamma=1``) SNIS log-weights for OPES-Expanded score-PT.

    ``log w_k = v(S_k)/kBT + log W_{r_k}(S_k)`` -- the direct generalization
    of ``opes_global``'s ``explore_bias_kbt + log_path_weight`` SNIS estimator
    (see ``reweight_log_weights_for_samples`` in
    :mod:`tps_cofolding.evaluation.tps.oneopes_fes`) to an analytic expanded
    bias in place of a kernel bank.

    ``bias`` should carry its *final* (checkpointed) ``delta_f`` -- replaying
    every observation against one fixed, converged target is what makes the
    SNIS estimator statistically valid. Each record's own ``v_kbt`` is only
    the live diagnostic value at deposit time and is not used here.
    """
    if not records:
        return np.empty(0, dtype=np.float64)
    log_w = np.empty(len(records), dtype=np.float64)
    for i, rec in enumerate(records):
        sums = rec.stat_sums
        v_over_kbt = float(bias.evaluate_from_sums(sums)) / float(bias.kbt)
        log_w_r = float(
            joint_tempering_log_weight_from_sums(
                sums,
                score_scale=float(rec.score_scale),
                noise_scale=float(rec.noise_scale),
            ),
        )
        log_w[i] = v_over_kbt + log_w_r
    return log_w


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
    """Reference-FES SNIS log-weights for the paper-faithful composite.

    ``log w_k = a_r V_kernel(s_k)/kBT + V_mt(u_k)/kBT + log W_{r_k}`` with
    both halves replayed against checkpointed (final) local biases. Cold
    rungs have ``V_mt = 0``. Rows are aligned on deposit records; a
    missing multithermal sidecar row is treated as cold.

    Evaluated one rung at a time in batches: the journal holds every deposit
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


def write_composite_reweight_fes(
    deposit_records: Sequence[DepositRecord],
    multithermal_records: Sequence[MultithermalObservationRecord],
    *,
    kernels: Mapping[int, TorchOPESBias],
    multithermals: Mapping[int, TorchOPESExpanded | None],
    out_path: Path | str,
    cv_index: int,
    kbt: float,
    sigma: float | np.ndarray,
    grid_min: float,
    grid_max: float,
    n_bins: int = 100,
    burnin_fraction: float = 0.1,
    period: float | None = None,
) -> dict[str, Any] | None:
    """Write the composite reference-FES for local kernel + path-weight V_mt."""
    if not deposit_records:
        return None
    rows = [
        ReplicaCVSample(
            replica_idx=int(rec.replica_idx),
            mc_step=int(rec.mc_step),
            cv=tuple(float(v) for v in rec.cv),
            explore_bias_kbt=0.0,
            walker_idx=int(rec.walker_idx),
        )
        for rec in deposit_records
    ]
    log_w = composite_reference_log_weights(
        deposit_records,
        multithermal_records,
        kernels=kernels,
        multithermals=multithermals,
    )
    fes_summary = compute_replica0_reweight_fes(
        rows,
        cv_index=int(cv_index),
        kbt=float(kbt),
        sigma=sigma,
        grid_min=float(grid_min),
        grid_max=float(grid_max),
        n_bins=int(n_bins),
        burnin_fraction=float(burnin_fraction),
        period=float(period) if period is not None else None,
        log_weights=log_w,
        apply_burnin=True,
    )
    finite = np.isfinite(log_w)
    n_finite = int(np.count_nonzero(finite))
    fes_summary["estimator"] = "opes_composite_score_pt"
    fes_summary["opes_composite_score_pt_n_used"] = n_finite
    atomic_write_json(
        Path(out_path),
        {k: v.tolist() if hasattr(v, "tolist") else v for k, v in fes_summary.items()},
    )
    return fes_summary


def write_expanded_pt_reweight_fes(
    records: Sequence[ExpandedObservationRecord],
    *,
    bias: TorchOPESExpandedScorePT,
    out_path: Path | str,
    cv_index: int,
    kbt: float,
    sigma: float | np.ndarray,
    grid_min: float,
    grid_max: float,
    n_bins: int = 100,
    burnin_fraction: float = 0.1,
    period: float | None = None,
) -> dict[str, Any] | None:
    """Write the ``opes_expanded_pt`` reference-FES for OPES-Expanded score-PT.

    Direct generalization of :func:`~tps_cofolding.evaluation.tps.oneopes_fes.write_pooled_reweight_fes`
    with ``estimator="opes"``: ``log w_k = v(S_k)/kBT + log W_{r_k}(S_k)``
    (:func:`expanded_pt_reference_log_weights`) replaces the kernel-bank SNIS
    factor ``explore_bias_kbt + log_path_weight``, since OPES-Expanded has no
    kernel bank to reweight against. ``bias`` should carry its final
    (checkpointed) ``delta_f`` -- see :func:`expanded_pt_reference_log_weights`.
    """
    if not records:
        return None
    rows = [
        ReplicaCVSample(
            replica_idx=int(rec.replica_idx),
            mc_step=int(rec.mc_step),
            cv=tuple(float(v) for v in rec.cv),
            explore_bias_kbt=float(rec.v_kbt),
            walker_idx=int(rec.walker_idx),
        )
        for rec in records
    ]
    log_w = expanded_pt_reference_log_weights(records, bias)
    fes_summary = compute_replica0_reweight_fes(
        rows,
        cv_index=int(cv_index),
        kbt=float(kbt),
        sigma=sigma,
        grid_min=float(grid_min),
        grid_max=float(grid_max),
        n_bins=int(n_bins),
        burnin_fraction=float(burnin_fraction),
        period=float(period) if period is not None else None,
        log_weights=log_w,
        apply_burnin=True,
    )
    finite = np.isfinite(log_w)
    n_finite = int(np.count_nonzero(finite))
    fes_summary["estimator"] = "opes_expanded_pt"
    fes_summary["opes_expanded_pt_n_used"] = n_finite
    atomic_write_json(
        Path(out_path),
        {k: v.tolist() if hasattr(v, "tolist") else v for k, v in fes_summary.items()},
    )
    return fes_summary


def _mbar_heights(records: Sequence[DepositRecord]) -> np.ndarray:
    log_w, _diag, fallback = mbar_analysis_log_weights(
        [_record_to_sample(rec) for rec in records],
        replica_ladder=_ladder_from_records(records),
        burnin_fraction=0.0,
    )
    if log_w is None or fallback:
        return _softmax(_snis_logits(records))
    return _softmax(np.asarray(log_w, dtype=np.float64))
