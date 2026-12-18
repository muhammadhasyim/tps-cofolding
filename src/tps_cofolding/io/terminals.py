"""Terminal ensembles of a run: ``tps_terminal_ensemble.npz`` and ``samples.parquet``."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from tps_cofolding.io.cv_columns import load_campaign_dict, stored_cv_names_from_campaign
from tps_cofolding.tps.samples import (
    PATH_STAT_FIELDS,
    Replica0Sample,
    filter_replica_samples,
    has_noise_tempering_metadata,
    has_score_tempering_metadata,
    samples_to_arrays,
)
from tps_cofolding.reweighting.snis import reweight_log_weights_for_samples
from tps_cofolding.reweighting.landscape import effective_sample_size_np
import time

logger = logging.getLogger(__name__)

__all__ = [
    "TERMINAL_ENSEMBLE_FILENAME",
    "SAMPLES_PARQUET_FILENAME",
    "load_latest_checkpoint_state",
    "samples_from_checkpoint_payload",
    "terminals_to_coords",
    "compute_terminal_importance_weights",
    "resolve_stored_cv_names",
    "write_samples_parquet",
    "export_terminals",
    "export_terminals_from_state",
]

TERMINAL_ENSEMBLE_FILENAME = "tps_terminal_ensemble.npz"
SAMPLES_PARQUET_FILENAME = "samples.parquet"


def load_latest_checkpoint_state(
    checkpoint_dir: Path,
    *,
    generation: str | None = None,
) -> tuple[dict[str, Any], str, Path]:
    """Load ``rank_000/state.pt`` from ``checkpoint_dir`` (or explicit generation)."""
    ck_root = Path(checkpoint_dir).expanduser().resolve()
    if generation is None:
        latest = ck_root / "LATEST"
        if not latest.is_file():
            raise FileNotFoundError(f"Missing checkpoint pointer: {latest}")
        generation = latest.read_text(encoding="utf-8").strip()
    state_path = ck_root / generation / "rank_000" / "state.pt"
    if not state_path.is_file():
        raise FileNotFoundError(state_path)
    payload = torch.load(state_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise TypeError(f"expected dict checkpoint payload at {state_path}")
    return payload, generation, state_path


def samples_from_checkpoint_payload(
    payload: Mapping[str, Any],
) -> list[Replica0Sample]:
    """Deserialize ``replica0_samples`` from a checkpoint dict."""
    return _replica0_samples(payload.get("replica0_samples") or [])


def _replica0_samples(raw: Sequence[Any]) -> list[Replica0Sample]:
    """Normalise raw rows (dicts or sample objects) to :class:`Replica0Sample`."""
    rows = filter_replica_samples(list(raw))
    return [
        Replica0Sample(
            mc_step=row.mc_step,
            cv=row.cv,
            explore_bias_kbt=row.explore_bias_kbt,
            log_path_weight=row.log_path_weight,
            replica_score_scale=row.replica_score_scale,
            tempering_mode=row.tempering_mode,
            frozen_bias_kbt=row.frozen_bias_kbt,
            clash_count=getattr(row, "clash_count", None),
            mean_plddt=getattr(row, "mean_plddt", None),
            ligand_iptm=getattr(row, "ligand_iptm", None),
            walker_idx=int(getattr(row, "walker_idx", 0) or 0),
            multithermal_bias_kbt=getattr(row, "multithermal_bias_kbt", None),
            kernel_bias_kbt=getattr(row, "kernel_bias_kbt", None),
            frozen_total_bias_kbt=getattr(row, "frozen_total_bias_kbt", None),
            **{name: getattr(row, name, None) for name in PATH_STAT_FIELDS},
        )
        for row in rows
    ]


def _apply_pre_deposit_journal(
    samples: list[Replica0Sample],
    *,
    journal_records: Sequence[Any] | None,
    state_path: Path,
) -> list[Replica0Sample]:
    """Replace post-deposit ``explore_bias_kbt`` with pre-deposit journal values when available."""
    if not samples:
        return samples
    need: dict[tuple[int, int], int] = {}
    for idx, sample in enumerate(samples):
        if sample.frozen_bias_kbt is None and sample.frozen_total_bias_kbt is None:
            need[(int(sample.mc_step), int(sample.walker_idx))] = idx
    if not need:
        return samples

    records: list[Any] = list(journal_records or ())
    if not records:
        sidecar = state_path.parent / "deposit_journal.jsonl"
        if sidecar.is_file():
            from tps_cofolding.io.journal import load_deposit_journal_jsonl

            records = load_deposit_journal_jsonl(sidecar)
    if not records:
        return samples

    out = list(samples)
    seen: set[tuple[int, int]] = set()
    for rec in records:
        if isinstance(rec, Mapping):
            rep_idx = int(rec.get("replica_idx", 0))
            step = int(rec["mc_step"])
            w_idx = int(rec.get("walker_idx", 0))
            rec_cv = tuple(float(v) for v in (rec.get("cv") or ()))
            pre_kbt = float(rec["explore_bias_kbt"])
            mt_kbt = rec.get("multithermal_bias_kbt")
        else:
            rep_idx = int(getattr(rec, "replica_idx", 0))
            step = int(getattr(rec, "mc_step"))
            w_idx = int(getattr(rec, "walker_idx", 0))
            rec_cv = tuple(float(v) for v in (getattr(rec, "cv", None) or ()))
            pre_kbt = float(getattr(rec, "explore_bias_kbt"))
            mt_kbt = getattr(rec, "multithermal_bias_kbt", None)
        if rep_idx != 0:
            continue
        key = (step, w_idx)
        row_i = need.get(key)
        if row_i is None or key in seen:
            continue
        seen.add(key)
        sample = out[row_i]
        if not rec_cv or not np.allclose(
            sample.cv[: len(rec_cv)], rec_cv, rtol=0.0, atol=1e-6,
        ):
            continue
        new_mt = sample.multithermal_bias_kbt
        if new_mt is not None and mt_kbt is not None:
            new_mt = float(mt_kbt)
        out[row_i] = replace(sample, explore_bias_kbt=pre_kbt, multithermal_bias_kbt=new_mt)
    return out


def _resolve_export_bias_metadata(
    *,
    campaign_yaml: Path | None,
    state: Any | None = None,
    payload: Mapping[str, Any] | None = None,
) -> tuple[str, str]:
    """Resolve ``(bias_method, bias_engine)`` from campaign YAML, live state, or checkpoint payload."""
    if campaign_yaml is not None and campaign_yaml.is_file():
        try:
            campaign = load_campaign_dict(campaign_yaml)
            bias_block = campaign.get("bias") or {}
            method = str(bias_block.get("method") or "opes_metad")
            engine = str(bias_block.get("engine") or "torch")
            return method, engine
        except Exception as exc:  # noqa: BLE001
            logger.debug("campaign bias metadata unavailable: %s", exc)
    if state is not None:
        replicas = getattr(state, "replicas", None) or ()
        if replicas:
            from tps_cofolding.enhanced.unwrap import (
                as_composite_kernel_expanded_bias,
                as_expanded_score_pt_bias,
                resolve_bias_method_engine,
            )

            explore = getattr(replicas[0], "explore_bias", None)
            if explore is None:
                return "none", "torch"
            if as_composite_kernel_expanded_bias(explore) is not None:
                return "opes_composite", "torch"
            if as_expanded_score_pt_bias(explore) is not None:
                return "opes_expanded_score_pt", "torch"
            method, engine, _ = resolve_bias_method_engine(explore)
            if method is not None:
                return str(method), str(engine or "torch")
    if payload is not None:
        bg = payload.get("bias_graph")
        nodes = bg.get("nodes") if isinstance(bg, Mapping) else None
        if isinstance(nodes, Mapping):
            if not nodes:
                return "none", "torch"
            types = {str(n.get("node_type")) for n in nodes.values() if isinstance(n, Mapping)}
            if "CompositeKernelExpandedBias" in types:
                return "opes_composite", "torch"
            if "TorchOPESExpandedScorePT" in types:
                return "opes_expanded_score_pt", "torch"
            for n in nodes.values():
                if isinstance(n, Mapping) and n.get("node_type") == "TorchOPESBias":
                    st = n.get("state") or {}
                    explore_flag = bool(st.get("explore", False)) if isinstance(st, Mapping) else False
                    return ("opes_explore" if explore_flag else "opes_metad"), "torch"
                if isinstance(n, Mapping) and n.get("node_type") == "HarmonicUmbrellaBias":
                    return "restraint", "torch"
    return "opes_metad", "torch"


def terminals_to_coords(
    terminals: Sequence[torch.Tensor],
    *,
    dtype: Any = np.float64,
) -> np.ndarray:
    """Stack replica-0 terminal tensors into ``(n, N, 3)`` coords.

    The ensemble file stores float32, so an export passes ``dtype=np.float32``
    and skips a float64 copy that, for a long run, is several GB on its own.
    """
    if not terminals:
        return np.empty((0, 0, 3), dtype=dtype)
    stacked = torch.stack([t.detach().cpu() for t in terminals], dim=0)
    arr = stacked.numpy().astype(dtype, copy=False)
    if arr.ndim == 4 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"expected terminal coords (n,N,3); got shape {arr.shape}")
    return arr


def compute_terminal_importance_weights(
    samples: Sequence[Replica0Sample | Mapping[str, Any]],
    *,
    kbt0: float,
    tempering_mode: str | None = None,
) -> tuple[np.ndarray, str]:
    """Return normalized importance weights and a ``reweight_method`` label."""
    rows = filter_replica_samples(list(samples))
    if not rows:
        return np.empty(0, dtype=np.float64), "uniform"
    log_w = reweight_log_weights_for_samples(
        rows,
        kbt0=float(kbt0),
        tempering_mode=tempering_mode,
    )
    log_w = np.asarray(log_w, dtype=np.float64)
    if log_w.size == 0:
        return np.empty(0, dtype=np.float64), "uniform"
    log_w = log_w - float(np.max(log_w))
    weights = np.exp(np.clip(log_w, -700.0, 700.0))
    total = float(weights.sum())
    if total <= 0.0:
        weights = np.ones_like(weights) / max(weights.size, 1)
        method = "uniform"
    else:
        weights = weights / total
        if tempering_mode == "score_tempering" or (
            tempering_mode is None and has_score_tempering_metadata(rows)
        ):
            method = "score_tempering"
        elif tempering_mode == "noise_tempering_edm" or (
            tempering_mode is None and has_noise_tempering_metadata(rows)
        ):
            method = "noise_tempering_edm"
        else:
            method = "opes_on_the_fly"
    return weights.astype(np.float64), method


def resolve_stored_cv_names(
    *,
    campaign_yaml: Path | None,
    checkpoint_dir: Path,
    sample_cv_len: int,
) -> tuple[str, ...] | None:
    """Resolve CV column names from campaign YAML or checkpoint CV dump JSON."""
    if campaign_yaml is not None and campaign_yaml.is_file():
        try:
            campaign = load_campaign_dict(campaign_yaml)
            names = stored_cv_names_from_campaign(campaign)
            if len(names) == sample_cv_len:
                return tuple(str(n) for n in names)
        except Exception as exc:  # noqa: BLE001 — best-effort metadata
            logger.debug("campaign cv names unavailable: %s", exc)

    for dump_path in (
        checkpoint_dir.parent / "replica0_cv_dump.json",
        checkpoint_dir / "replica0_cv_dump.json",
    ):
        if not dump_path.is_file():
            continue
        try:
            payload = json.loads(dump_path.read_text(encoding="utf-8"))
            raw = payload.get("stored_cv_names") or payload.get("cv_names")
            if isinstance(raw, list) and len(raw) == sample_cv_len:
                return tuple(str(n) for n in raw)
        except Exception as exc:  # noqa: BLE001
            logger.debug("cv dump names unavailable from %s: %s", dump_path, exc)
    return None


def write_samples_parquet(
    path: Path,
    samples: Sequence[Replica0Sample],
    cv_names: Sequence[str] | None,
) -> None:
    """Write a thin sample table for cheap joins (falls back to CSV without pyarrow)."""
    rows: list[dict[str, Any]] = []
    for sample in samples:
        row: dict[str, Any] = {
            "mc_step": int(sample.mc_step),
            "explore_bias_kbt": float(sample.explore_bias_kbt),
        }
        if sample.walker_idx:
            row["walker_idx"] = int(sample.walker_idx)
        if sample.log_path_weight is not None:
            row["log_path_weight"] = float(sample.log_path_weight)
        if sample.replica_score_scale is not None:
            row["replica_score_scale"] = float(sample.replica_score_scale)
        if sample.tempering_mode is not None:
            row["tempering_mode"] = str(sample.tempering_mode)
        if sample.clash_count is not None:
            row["clash_count"] = float(sample.clash_count)
        if sample.mean_plddt is not None:
            row["mean_plddt"] = float(sample.mean_plddt)
        if sample.ligand_iptm is not None:
            row["ligand_iptm"] = float(sample.ligand_iptm)
        for idx, value in enumerate(sample.cv):
            name = (
                str(cv_names[idx])
                if cv_names is not None and idx < len(cv_names)
                else f"cv_{idx}"
            )
            row[name] = float(value)
        rows.append(row)
    df = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Written beside the target and renamed over it: frozen analysis copies are
    # hard links to these tables, and an in-place rewrite changed them too.
    mirror_csv = os.environ.get("TPS_WRITE_SAMPLES_CSV", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    try:
        _replace_atomically(path, lambda tmp: df.to_parquet(tmp, index=False))
        if mirror_csv and path.suffix.lower() == ".parquet":
            csv_path = path.with_suffix(".csv")
            _replace_atomically(csv_path, lambda tmp: df.to_csv(tmp, index=False))
    except ImportError:
        csv_path = path.with_suffix(".csv")
        _replace_atomically(csv_path, lambda tmp: df.to_csv(tmp, index=False))
        logger.warning("pyarrow unavailable; wrote %s instead of parquet", csv_path)


def _replace_atomically(path: Path, write: Any) -> None:
    """``write(tmp)`` to a temporary file of this writer's own beside ``path``, then rename it over ``path``."""
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.", suffix=".tmp")
    os.close(fd)
    tmp = Path(tmp_name)
    umask = os.umask(0)
    os.umask(umask)
    os.chmod(tmp, 0o666 & ~umask)
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def export_terminals(
    checkpoint_dir: Path,
    *,
    output_dir: Path | None = None,
    campaign_yaml: Path | None = None,
    kbt0: float | None = None,
    tempering_mode: str | None = None,
    partial: bool = False,
    compress: bool = True,
    generation: str | None = None,
) -> dict[str, Any]:
    """Export checkpoint replica-0 data to suite-compatible artifacts.

    Loads ``rank_000/state.pt`` of the latest (or given) generation. Inside the
    run, where that state is already in memory, use
    :func:`export_terminals_from_state` instead of re-reading it.
    """
    ck_root = Path(checkpoint_dir).expanduser().resolve()
    payload, gen_id, state_path = load_latest_checkpoint_state(
        ck_root,
        generation=generation,
    )
    from tps_cofolding.io.journal import records_from_payload

    journal_records = records_from_payload(payload.get("deposit_journal") or [])
    bias_method, bias_engine = _resolve_export_bias_metadata(
        campaign_yaml=campaign_yaml,
        payload=payload,
    )
    return _export_terminals(
        samples=_apply_pre_deposit_journal(
            samples_from_checkpoint_payload(payload),
            journal_records=journal_records,
            state_path=state_path,
        ),
        terminals=payload.get("replica0_terminals") or [],
        ck_root=ck_root,
        gen_id=gen_id,
        state_path=state_path,
        output_dir=output_dir,
        campaign_yaml=campaign_yaml,
        kbt0=kbt0,
        tempering_mode=tempering_mode,
        partial=partial,
        compress=compress,
        bias_method=bias_method,
        bias_engine=bias_engine,
    )


export_oneopes_terminals = export_terminals  # old name, kept for the tests


def export_terminals_from_state(
    state: Any,
    *,
    checkpoint_dir: Path,
    generation: str,
    output_dir: Path | None = None,
    campaign_yaml: Path | None = None,
    kbt0: float | None = None,
    tempering_mode: str | None = None,
    partial: bool = True,
    compress: bool = False,
) -> dict[str, Any]:
    """:func:`export_terminals` from the live run state.

    The checkpoint hook calls this right after ``state.pt`` was written; the
    terminals and samples it would read back are the ones in ``state``, so
    reloading a multi-GB file is skipped. ``generation`` names the directory
    just published under ``checkpoint_dir``.
    """
    ck_root = Path(checkpoint_dir).expanduser().resolve()
    state_path = ck_root / str(generation) / "rank_000" / "state.pt"
    bias_method, bias_engine = _resolve_export_bias_metadata(
        campaign_yaml=campaign_yaml,
        state=state,
    )
    return _export_terminals(
        samples=_apply_pre_deposit_journal(
            _replica0_samples(list(getattr(state, "replica0_samples", ()) or ())),
            journal_records=getattr(state, "deposit_journal", None),
            state_path=state_path,
        ),
        terminals=list(getattr(state, "replica0_terminals", ()) or ()),
        ck_root=ck_root,
        gen_id=str(generation),
        state_path=state_path,
        output_dir=output_dir,
        campaign_yaml=campaign_yaml,
        kbt0=kbt0,
        tempering_mode=tempering_mode,
        partial=partial,
        compress=compress,
        bias_method=bias_method,
        bias_engine=bias_engine,
    )


export_oneopes_terminals_from_state = export_terminals_from_state  # old name, kept for the tests


def _export_terminals(
    *,
    samples: list[Replica0Sample],
    terminals: Sequence[torch.Tensor],
    ck_root: Path,
    gen_id: str,
    state_path: Path,
    output_dir: Path | None,
    campaign_yaml: Path | None,
    kbt0: float | None,
    tempering_mode: str | None,
    partial: bool,
    compress: bool,
    bias_method: str = "opes_metad",
    bias_engine: str = "torch",
) -> dict[str, Any]:
    terminals_raw = [
        t if isinstance(t, torch.Tensor) else torch.as_tensor(t) for t in terminals
    ]
    if len(terminals_raw) != len(samples):
        raise ValueError(
            "replica0_terminals length "
            f"{len(terminals_raw)} != replica0_samples length {len(samples)}",
        )

    out = (output_dir or ck_root.parent).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    if not samples:
        summary = {
            "generation": gen_id,
            "state_path": str(state_path),
            "n_samples": 0,
            "ensemble_npz": None,
            "samples_parquet": None,
        }
        status_path = out / "terminal_export_status.json"
        status_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary

    n_samples = len(samples)
    times, sample_cvs, _ = samples_to_arrays(samples)
    resolved_kbt0 = float(kbt0) if kbt0 is not None else 2.4943398
    weights, reweight_method = compute_terminal_importance_weights(
        samples,
        kbt0=resolved_kbt0,
        tempering_mode=tempering_mode,
    )
    cv_names = resolve_stored_cv_names(
        campaign_yaml=campaign_yaml,
        checkpoint_dir=ck_root,
        sample_cv_len=int(sample_cvs.shape[1]),
    )
    n_eff = float(effective_sample_size_np(weights))

    ensemble_path = out / TERMINAL_ENSEMBLE_FILENAME
    if not compress and len(terminals_raw) >= 1024:
        _save_terminal_ensemble_npz_streamed(
            ensemble_path,
            terminals=terminals_raw,
            weights=weights,
            sample_cvs=sample_cvs,
            cv_names=cv_names,
            reweight_method=reweight_method,
            sample_times=times,
            partial=partial,
            bias_method=bias_method,
            bias_engine=bias_engine,
            n_eff=n_eff,
        )
    else:
        coords = terminals_to_coords(terminals_raw, dtype=np.float32)
        _save_terminal_ensemble_npz(
            ensemble_path,
            coords=coords,
            weights=weights,
            sample_cvs=sample_cvs,
            cv_names=cv_names,
            reweight_method=reweight_method,
            sample_times=times,
            partial=partial,
            bias_method=bias_method,
            bias_engine=bias_engine,
            n_eff=n_eff,
            compress=compress,
        )
        del coords
    del terminals_raw

    parquet_path = out / SAMPLES_PARQUET_FILENAME
    write_samples_parquet(parquet_path, samples, cv_names)

    summary = {
        "generation": gen_id,
        "state_path": str(state_path),
        "n_samples": int(n_samples),
        "n_eff": n_eff,
        "reweight_method": reweight_method,
        "cv_names": list(cv_names) if cv_names is not None else None,
        "ensemble_npz": str(ensemble_path),
        "samples_parquet": str(parquet_path),
        "partial": bool(partial),
    }
    status_path = out / "terminal_export_status.json"
    status_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _save_terminal_ensemble_npz(
    path: Path,
    *,
    coords: np.ndarray,
    weights: np.ndarray,
    sample_cvs: np.ndarray,
    cv_names: tuple[str, ...] | None,
    reweight_method: str,
    sample_times: np.ndarray,
    partial: bool,
    bias_method: str | None = None,
    bias_engine: str | None = None,
    n_eff: float | None = None,
    compress: bool = True,
) -> None:
    payload: dict[str, Any] = {
        # Exporters already build float32 coordinates. Keep that stable input
        # buffer instead of duplicating several GiB during a mature checkpoint.
        "coords": coords.astype(np.float32, copy=False),
        "weights": weights.astype(np.float32),
        "sample_cvs": sample_cvs.astype(np.float32),
        "sample_times": sample_times.astype(np.float64),
        "reweight_method": np.array(reweight_method),
        "n_accepted": np.int64(coords.shape[0]),
        "partial": np.int8(1 if partial else 0),
    }
    if n_eff is not None:
        payload["n_eff"] = np.float64(n_eff)
    if cv_names is not None:
        payload["cv_names"] = np.array(list(cv_names))
    if bias_method is not None:
        payload["bias_method"] = np.array(bias_method)
    if bias_engine is not None:
        payload["bias_engine"] = np.array(bias_engine)
    # Write to a temp path then atomically rename so concurrent readers never
    # observe a half-written (BadZipFile) archive. The temp file is this
    # writer's own: two exporters of one cell that shared "<path>.tmp.npz"
    # interleaved their bytes in one file. It ends in ".npz" so ``np.savez``
    # does not append the suffix. A job killed mid-write leaves its temp file
    # behind; those older than a day are removed here (a live writer's is not).
    for stale in path.parent.glob(f"{path.name}.*.tmp.npz"):
        try:
            if time.time() - stale.stat().st_mtime > 86400:
                stale.unlink()
        except OSError:
            pass
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.", suffix=".tmp.npz")
    os.close(fd)
    tmp_path = Path(tmp_name)
    umask = os.umask(0)
    os.umask(umask)
    os.chmod(tmp_path, 0o666 & ~umask)  # mkstemp makes 0600; the archive keeps the mode of a plain file
    save_fn = np.savez_compressed if compress else np.savez
    try:
        save_fn(tmp_path, **payload)
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _save_terminal_ensemble_npz_streamed(
    path: Path,
    *,
    terminals: Sequence[torch.Tensor],
    weights: np.ndarray,
    sample_cvs: np.ndarray,
    cv_names: tuple[str, ...] | None,
    reweight_method: str,
    sample_times: np.ndarray,
    partial: bool,
    bias_method: str | None = None,
    bias_engine: str | None = None,
    n_eff: float | None = None,
    chunk_frames: int = 1024,
) -> None:
    """Stream uncompressed ``coords.npy`` in bounded chunks (~60 MB RAM vs 40+ GB ``np.stack``)."""
    import zipfile
    import numpy.lib.format as npfmt

    n_total = len(terminals)
    first = terminals[0].detach().cpu()
    if first.ndim == 3 and int(first.shape[0]) == 1:
        first = first.squeeze(0)
    if first.ndim != 2 or int(first.shape[1]) != 3:
        coords = terminals_to_coords(terminals, dtype=np.float32)
        _save_terminal_ensemble_npz(
            path,
            coords=coords,
            weights=weights,
            sample_cvs=sample_cvs,
            cv_names=cv_names,
            reweight_method=reweight_method,
            sample_times=sample_times,
            partial=partial,
            bias_method=bias_method,
            bias_engine=bias_engine,
            n_eff=n_eff,
            compress=False,
        )
        return
    n_atoms = int(first.shape[0])
    meta_arrays: dict[str, np.ndarray] = {
        "weights": np.ascontiguousarray(weights, dtype=np.float32),
        "sample_cvs": np.ascontiguousarray(sample_cvs, dtype=np.float32),
        "sample_times": np.ascontiguousarray(sample_times, dtype=np.float64),
        "reweight_method": np.array(reweight_method),
        "n_accepted": np.int64(n_total),
        "partial": np.int8(1 if partial else 0),
    }
    if n_eff is not None:
        meta_arrays["n_eff"] = np.float64(n_eff)
    if cv_names is not None:
        meta_arrays["cv_names"] = np.array(list(cv_names))
    if bias_method is not None:
        meta_arrays["bias_method"] = np.array(bias_method)
    if bias_engine is not None:
        meta_arrays["bias_engine"] = np.array(bias_engine)

    for stale in path.parent.glob(f"{path.name}.*.tmp.npz"):
        try:
            if time.time() - stale.stat().st_mtime > 86400:
                stale.unlink()
        except OSError:
            pass
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.", suffix=".tmp.npz")
    os.close(fd)
    tmp_path = Path(tmp_name)
    umask = os.umask(0)
    os.umask(umask)
    os.chmod(tmp_path, 0o666 & ~umask)
    step = max(1, int(chunk_frames))
    try:
        with zipfile.ZipFile(tmp_path, mode="w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
            with zf.open("coords.npy", mode="w", force_zip64=True) as cf:
                header = {
                    "descr": npfmt.dtype_to_descr(np.dtype(np.float32)),
                    "fortran_order": False,
                    "shape": (n_total, n_atoms, 3),
                }
                npfmt.write_array_header_2_0(cf, header)
                buf = np.empty((min(step, n_total), n_atoms, 3), dtype=np.float32)
                for c0 in range(0, n_total, step):
                    c1 = min(c0 + step, n_total)
                    m = c1 - c0
                    view = buf[:m]
                    for j, idx in enumerate(range(c0, c1)):
                        t = terminals[idx].detach().cpu()
                        if t.ndim == 3 and int(t.shape[0]) == 1:
                            t = t.squeeze(0)
                        view[j] = t.numpy()
                    cf.write(memoryview(view))
            for key, arr in meta_arrays.items():
                with zf.open(f"{key}.npy", mode="w", force_zip64=True) as mf:
                    np.save(mf, arr, allow_pickle=False)
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)
