"""Deposit-journal records and their files.

Every accepted deposit appends a raw per-walker row (CV, σ, path sums,
``log W``, optional ``V_mt``) so SNIS / MBAR / equal-replica can reconstruct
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

from tps_cofolding.enhanced.tempering.path_weight import PathStatSums

__all__ = [
    "DepositRecord",
    "ExpandedObservationRecord",
    "MultithermalObservationRecord",
    "expanded_records_from_payload",
    "expanded_records_to_payload",
    "journal_is_live_bank",
    "load_deposit_journal_jsonl",
    "load_multithermal_journal_jsonl",
    "multithermal_records_from_payload",
    "multithermal_records_to_payload",
    "records_from_payload",
    "records_to_payload",
    "save_deposit_journal_jsonl",
    "save_expanded_journal_jsonl",
    "save_multithermal_journal_jsonl",
]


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
    source: str = "raw"

    @property
    def stat_sums(self) -> PathStatSums | None:
        """Sufficient statistics for rescoring this deposit at any replica."""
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
    """Restore records from :func:`records_to_payload` or a JSONL line.

    Keyed by field name, so a row may carry columns this version does not
    know (journals written before a field was dropped, e.g. the audit
    columns of the removed OPES coordinate steering) and they are ignored.
    """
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
    (see :meth:`~tps_cofolding.enhanced.composite.expanded_ladder.TorchOPESExpandedScorePT.evaluate_from_sums`),
    so a replay of the journal against the checkpointed (final) ``DeltaF``
    can recover the direct reference-landscape reweighting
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

    ``u_surrogate`` is ``-log W_r`` at the depositing replica's ``(gamma, c)``.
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


def save_expanded_journal_jsonl(
    path: Path | str,
    records: Sequence[ExpandedObservationRecord],
) -> None:
    """Write one JSON object per observation."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row, sort_keys=True) for row in expanded_records_to_payload(records)]
    dest.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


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


def journal_is_live_bank(records: Sequence[DepositRecord]) -> bool:
    """True when every row is a merged live-bank snapshot (no raw deposits)."""
    return bool(records) and all(str(rec.source) == "live_bank" for rec in records)
