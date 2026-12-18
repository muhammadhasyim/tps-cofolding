"""Locate and read the files of one run.

A run (a "cell": one method on one target) writes into its output folder, at every checkpoint, a new generation
``checkpoints/step_<round>-<id>/`` that holds

* ``all_replicas_cv_dump.json``: one row per stored sample with its round, walker, replica, the values of the
  stored collective variables (CVs) and the bias terms recorded with it;
* ``rank_000/state.pt``: the restart state, with ``rank_000/deposit_journal.jsonl`` (one row per walker per round:
  the CV it deposited at and the bias it had been drawn under) and, for a composite run,
  ``rank_000/multithermal_journal.jsonl`` next to it;
* ``frozen_opes_bias.json`` once the bias has stopped moving.

``checkpoints/LATEST`` names the newest generation, and the dump of the last round is also written at the top of
the folder. The functions here find the newest of each of these and return their content as arrays; none of them
needs to know which target or method the run belongs to. What kind of run it is (independent generation, one OPES
bias, or a composite ladder of replicas) is read from its campaign file.

Names on disk and names here. The files call the round ``mc_step``, the replica ``replica_idx`` and the walker
``walker_idx``; the arrays returned here are ``round``, ``replica`` and ``walker``.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from tps_cofolding.io.journal import (
    DepositRecord,
    MultithermalObservationRecord,
    load_deposit_journal_jsonl,
    load_multithermal_journal_jsonl,
    multithermal_records_from_payload,
    records_from_payload,
)
from tps_cofolding.tps.samples import ReplicaCVSample, filter_replica_samples

__all__ = [
    "CVDump",
    "KINDS",
    "PlaneSpec",
    "SampleArrays",
    "bias_scale_by_replica",
    "cell_kind",
    "checkpoint_generations",
    "deposit_journal_path",
    "frozen_before_burnin",
    "newest_cv_dump",
    "newest_state",
    "plane_columns",
    "plane_spec",
    "read_campaign",
    "read_cv_dump",
    "read_deposit_journal",
    "read_multithermal_journal",
    "read_sample_table",
    "rows_as_arrays",
]

#: The three kinds of run the analysis distinguishes (:func:`cell_kind`).
KINDS = ("independent", "opes", "composite")

#: Burn-in fraction used when a campaign does not set ``study.fes.burnin_fraction``.
DEFAULT_BURNIN_FRACTION = 0.4

ALL_REPLICAS_DUMP = "all_replicas_cv_dump.json"
REPLICA0_DUMP = "replica0_cv_dump.json"

_GENERATION_RE = re.compile(r"step_0*(\d+)")


# ------------------------------------------------------------------------------------------- the campaign
def read_campaign(path: Path | str) -> dict[str, Any]:
    """The campaign file (YAML) of a run as a mapping."""
    import yaml

    with Path(path).open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"campaign file is not a mapping: {path}")
    return data


def _campaign(campaign: Mapping[str, Any] | Path | str) -> Mapping[str, Any]:
    return campaign if isinstance(campaign, Mapping) else read_campaign(campaign)


@dataclass(frozen=True)
class PlaneSpec:
    """What a campaign says about the plane its landscape is drawn on (``study.fes``).

    Attributes
    ----------
    cv_names :
        The CVs of the plane, in order (``cv_names``; ``dump_cvs`` when that is absent). The first two span the
        plane.
    dump_cvs :
        The CVs the run stores with every sample (``dump_cvs``), in column order.
    burnin_fraction :
        Fraction of every replica's samples dropped as burn-in (``burnin_fraction``; 0.4 when absent).
    grid_min, grid_max, n_bins, sigma :
        The run's own grid and kernel width per stored CV (``dump_grid_min``, ``dump_grid_max``, ``dump_n_bins``,
        ``dump_sigma``); ``None`` when the campaign does not give them.
    """

    cv_names: tuple[str, ...]
    dump_cvs: tuple[str, ...]
    burnin_fraction: float
    grid_min: tuple[float, ...] | None = None
    grid_max: tuple[float, ...] | None = None
    n_bins: tuple[int, ...] | None = None
    sigma: tuple[float, ...] | None = None


def plane_spec(campaign: Mapping[str, Any] | Path | str) -> PlaneSpec:
    """The CV-plane specification of a campaign (a mapping, or the path of its YAML file)."""
    fes = (_campaign(campaign).get("study") or {}).get("fes") or {}
    dump_cvs = tuple(str(n) for n in (fes.get("dump_cvs") or ()))
    cv_names = tuple(str(n) for n in (fes.get("cv_names") or fes.get("dump_cvs") or ()))

    def floats(key: str) -> tuple[float, ...] | None:
        raw = fes.get(key)
        return None if raw is None else tuple(float(v) for v in raw)

    n_bins = fes.get("dump_n_bins")
    return PlaneSpec(
        cv_names=cv_names,
        dump_cvs=dump_cvs,
        burnin_fraction=float(fes.get("burnin_fraction", DEFAULT_BURNIN_FRACTION)),
        grid_min=floats("dump_grid_min"),
        grid_max=floats("dump_grid_max"),
        n_bins=None if n_bins is None else tuple(int(v) for v in n_bins),
        sigma=floats("dump_sigma"),
    )


def cell_kind(campaign: Mapping[str, Any] | Path | str) -> str:
    """``independent``, ``opes`` or ``composite``, from the campaign's bias.

    ``bias.method`` decides: ``opes_composite`` is a composite run (a ladder of replicas, one OPES bias per
    replica and a multithermal bias on the tempered ones), any other OPES method is a run under one OPES bias,
    and no bias is independent generation. A run without a bias whose walkers keep their sampler inputs between
    rounds (``study.reshuffle_prob`` below one) is an unbiased chain; it is none of the three kinds, and asking
    for its kind raises.
    """
    data = _campaign(campaign)
    method = str((data.get("bias") or {}).get("method") or "none").strip().lower()
    if method == "opes_composite":
        return "composite"
    if method in ("none", ""):
        reshuffle = float((data.get("study") or {}).get("reshuffle_prob", 0.0) or 0.0)
        if reshuffle < 1.0:
            raise ValueError(
                f"the campaign has no bias and reshuffle_prob = {reshuffle:g} < 1: an unbiased chain, which is "
                f"none of {KINDS}",
            )
        return "independent"
    if method.startswith("opes"):
        return "opes"
    raise ValueError(f"cannot tell the kind of a run with bias.method = {method!r}")


# --------------------------------------------------------------------------------------- files of the run
def checkpoint_generations(run_dir: Path | str) -> list[tuple[int, Path]]:
    """``(round, folder)`` of every checkpoint generation of a run, oldest first.

    Two generations of the same round (a run restarted from the round before) are ordered by name, except that
    the one ``checkpoints/LATEST`` points to comes last.
    """
    root = Path(run_dir) / "checkpoints"
    if not root.is_dir():
        return []
    latest = root / "LATEST"
    current = latest.read_text(encoding="utf-8").strip() if latest.is_file() else ""
    found = []
    for child in root.iterdir():
        match = _GENERATION_RE.search(child.name)
        if match and child.is_dir():
            found.append((int(match.group(1)), child.name == current, child.name, child))
    return [(step, path) for step, _, _, path in sorted(found, key=lambda item: item[:3])]


def newest_cv_dump(run_dir: Path | str) -> Path | None:
    """The newest CV dump of a run, or ``None`` when it has none.

    In order: the all-replica dump of the checkpoint generation of the highest round; failing that the dump of
    the untempered replica alone in the generation of the highest round that has one; failing that the dump
    written at the top of the run folder after its last round.
    """
    run_dir = Path(run_dir)
    generations = checkpoint_generations(run_dir)
    for name in (ALL_REPLICAS_DUMP, REPLICA0_DUMP):
        for _, folder in reversed(generations):
            if (folder / name).is_file():
                return folder / name
    for name in (ALL_REPLICAS_DUMP, REPLICA0_DUMP):
        if (run_dir / name).is_file():
            return run_dir / name
    return None


def newest_state(run_dir: Path | str) -> Path:
    """The newest restart state ``rank_000/state.pt`` of a run.

    The generation ``checkpoints/LATEST`` names when it holds one, otherwise the last generation (by name) that
    does. Raises ``FileNotFoundError`` when no generation holds a state.
    """
    root = Path(run_dir) / "checkpoints"
    latest = root / "LATEST"
    if latest.is_file():
        candidate = root / latest.read_text(encoding="utf-8").strip() / "rank_000" / "state.pt"
        if candidate.is_file():
            return candidate
    matches = sorted(root.glob("step_*/rank_000/state.pt"))
    if not matches:
        raise FileNotFoundError(f"no state.pt under {root}")
    return matches[-1]


def read_sample_table(path: Path | str, columns: Sequence[str]) -> dict[str, np.ndarray]:
    """Columns of the sample table a run writes beside its outputs (``samples.csv`` or ``samples.parquet``).

    The table holds one row per walker of the untempered replica and round, the walkers in the same order every
    round: the round under ``mc_step``, the bias and path weight recorded with the sample, and every stored CV
    under its name. Returns the columns asked for as arrays, in the order of the file.
    """
    import pandas as pd

    target = Path(path)
    cols = list(columns)
    if target.is_file():
        if target.suffix.lower() == ".parquet":
            table = pd.read_parquet(target, columns=cols)
        else:
            table = pd.read_csv(target, usecols=cols)
        return {name: table[name].to_numpy() for name in columns}
    alt_pq = target.with_suffix(".parquet")
    if alt_pq.is_file():
        table = pd.read_parquet(alt_pq, columns=cols)
        return {name: table[name].to_numpy() for name in columns}
    alt_csv = target.with_suffix(".csv")
    if alt_csv.is_file():
        table = pd.read_csv(alt_csv, usecols=cols)
        return {name: table[name].to_numpy() for name in columns}
    table = pd.read_csv(target, usecols=cols)
    return {name: table[name].to_numpy() for name in columns}


def frozen_before_burnin(run_dir: Path | str, burnin_fraction: float) -> bool:
    """Whether the bias of a run stopped moving before the burn-in cut of its last round.

    Read from ``occupancy.json`` of the run folder, which records whether the bias is frozen, the last round whose
    deposit changed it (``update_until``) and the last completed round: true when the bias is frozen and
    ``update_until <= burnin_fraction * completed_round``. Every sample kept at the last round was then drawn
    under the frozen bias, and self-normalised importance sampling with that bias is exact. False when the file
    is missing or names no freeze.
    """
    occupancy = Path(run_dir) / "occupancy.json"
    if not occupancy.is_file():
        return False
    o = json.loads(occupancy.read_text(encoding="utf-8"))
    if not o.get("frozen") or o.get("update_until") is None:
        return False
    return int(o["update_until"]) <= burnin_fraction * int(o.get("completed_round") or 0)


def deposit_journal_path(dump_path: Path | str) -> Path:
    """Where the deposit journal of the generation that holds ``dump_path`` is (it may not exist)."""
    return Path(dump_path).parent / "rank_000" / "deposit_journal.jsonl"


def read_deposit_journal(
    state_path: Path | str,
    payload: Mapping[str, Any] | None = None,
) -> list[DepositRecord]:
    """The deposit journal of a generation: the file next to ``state.pt``, else the list inside the state.

    Older runs kept the journal inside the restart state. ``payload`` is that state, already loaded, and is only
    looked at when there is no journal file; without either the journal is empty.
    """
    sidecar = Path(state_path).parent / "deposit_journal.jsonl"
    if sidecar.is_file():
        return load_deposit_journal_jsonl(sidecar)
    return records_from_payload((payload or {}).get("deposit_journal") or [])


def read_multithermal_journal(
    state_path: Path | str,
    payload: Mapping[str, Any] | None = None,
) -> list[MultithermalObservationRecord]:
    """The multithermal journal of a composite run's generation (as :func:`read_deposit_journal`)."""
    sidecar = Path(state_path).parent / "multithermal_journal.jsonl"
    if sidecar.is_file():
        return load_multithermal_journal_jsonl(sidecar)
    return multithermal_records_from_payload((payload or {}).get("multithermal_journal") or [])


# ------------------------------------------------------------------------------------------ the CV dump
def _nan_if_none(values: Sequence[float | None]) -> np.ndarray:
    return np.array([np.nan if v is None else float(v) for v in values], dtype=np.float64)


@dataclass(frozen=True)
class SampleArrays:
    """The rows of a CV dump as arrays, one entry per stored sample.

    ``round``, ``walker`` and ``replica`` identify a sample; ``cv[:, j]`` is the CV ``cv_names[j]``. The bias
    terms are in units of ``kT`` and are ``nan`` where the run did not record them:

    ``explore_bias``       the OPES bias ``beta V(s)`` at the sample, recorded after its round's deposit;
    ``frozen_bias``        the same once the bias has stopped moving (absent before);
    ``multithermal_bias``  the multithermal bias of a composite run's tempered replicas;
    ``frozen_total_bias``  frozen OPES bias plus multithermal bias;
    ``kernel_bias``        the kernel part of a composite bias;
    ``log_path_weight``    ``ln`` of the path weight that takes a tempered replica's path back to the untempered
                           model.

    The dump written by the study stores the OPES bias, the frozen bias and the path weight of each sample. It
    does not store the multithermal, frozen-total and kernel terms, so these three are ``nan`` unless a dump from
    another writer carries them; the deposit journal holds the multithermal and kernel terms of every deposit.
    """

    round: np.ndarray
    walker: np.ndarray
    replica: np.ndarray
    cv: np.ndarray
    cv_names: tuple[str, ...]
    explore_bias: np.ndarray
    frozen_bias: np.ndarray
    multithermal_bias: np.ndarray
    frozen_total_bias: np.ndarray
    kernel_bias: np.ndarray
    log_path_weight: np.ndarray

    def column(self, name: str) -> np.ndarray:
        """The values of the CV called ``name``."""
        return self.cv[:, self.cv_names.index(name)]


def rows_as_arrays(rows: Sequence[ReplicaCVSample], cv_names: Sequence[str]) -> SampleArrays:
    """Sample rows as :class:`SampleArrays`."""
    n = len(rows)
    cv = np.array([r.cv for r in rows], dtype=np.float64).reshape(n, -1)
    return SampleArrays(
        round=np.fromiter((int(r.mc_step) for r in rows), dtype=np.int64, count=n),
        walker=np.fromiter((int(r.walker_idx) for r in rows), dtype=np.int64, count=n),
        replica=np.fromiter((int(r.replica_idx) for r in rows), dtype=np.int64, count=n),
        cv=cv,
        cv_names=tuple(str(c) for c in cv_names),
        explore_bias=_nan_if_none([r.explore_bias_kbt for r in rows]),
        frozen_bias=_nan_if_none([r.frozen_bias_kbt for r in rows]),
        multithermal_bias=_nan_if_none([r.multithermal_bias_kbt for r in rows]),
        frozen_total_bias=_nan_if_none([r.frozen_total_bias_kbt for r in rows]),
        kernel_bias=_nan_if_none([r.kernel_bias_kbt for r in rows]),
        log_path_weight=_nan_if_none([r.log_path_weight for r in rows]),
    )


def bias_scale_by_replica(replica_ladder: Sequence[Mapping[str, Any]] | None) -> dict[int, float]:
    """``replica -> a``: the factor by which each replica scales the OPES bias (1 when not stored)."""
    return {
        int(entry["replica_idx"]): float(entry.get("bias_scale", 1.0))
        for entry in (replica_ladder or [])
        if "replica_idx" in entry
    }


@dataclass(frozen=True)
class CVDump:
    """One CV dump.

    Attributes
    ----------
    path :
        The file.
    rows :
        One record per stored sample, in file order.
    cv_names :
        Names of the stored CV columns as the dump gives them (``stored_cv_names``, else ``dump_cvs``); empty for
        a dump that does not name its columns.
    tempering_mode :
        How the replicas differ (``mw``: walkers of one model; ``score``: a ladder in the score scale).
    bias_sharing :
        ``global`` (one OPES bias for all replicas) or ``per_group`` (one per replica).
    replica_ladder :
        The settings of every replica (score scale, bias scale, walkers).
    meta :
        Every other top-level entry of the file.
    """

    path: Path
    rows: list[ReplicaCVSample]
    cv_names: tuple[str, ...]
    tempering_mode: str | None
    bias_sharing: str
    replica_ladder: list[dict[str, Any]]
    meta: dict[str, Any] = field(repr=False, default_factory=dict)

    @property
    def bias_scale(self) -> dict[int, float]:
        """``replica -> a`` of :func:`bias_scale_by_replica`."""
        return bias_scale_by_replica(self.replica_ladder)

    def arrays(self) -> SampleArrays:
        """The rows as arrays (:class:`SampleArrays`)."""
        return rows_as_arrays(self.rows, self.cv_names)


def _fallback_replica0_samples_from_state(dump_path: Path) -> list[dict[str, Any]]:
    """Recover ``replica0_samples`` from ``state.pt`` for 1-walker ``replica0_cv_dump.json`` runs."""
    import torch

    candidates = [dump_path.parent / "rank_000" / "state.pt"]
    try:
        candidates.append(newest_state(dump_path.parent))
    except FileNotFoundError:
        pass
    for state_pt in candidates:
        if not state_pt.is_file():
            continue
        payload = torch.load(state_pt, map_location="cpu", weights_only=True)
        raw = payload.get("all_replica_samples") or payload.get("replica0_samples") or []
        out: list[dict[str, Any]] = []
        for entry in raw:
            if isinstance(entry, dict):
                row = dict(entry)
                row.setdefault("replica_idx", 0)
                out.append(row)
        if out:
            return out
    return []


def read_cv_dump(path: Path | str) -> CVDump:
    """Read a CV dump (``all_replicas_cv_dump.json`` or ``replica0_cv_dump.json``)."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    raw_samples = data.pop("samples", None)
    if not raw_samples and path.name == REPLICA0_DUMP:
        raw_samples = _fallback_replica0_samples_from_state(path)
    rows = filter_replica_samples(raw_samples or [])
    mode = data.get("tempering_mode")
    return CVDump(
        path=path,
        rows=rows,
        cv_names=tuple(str(n) for n in (data.get("stored_cv_names") or data.get("dump_cvs") or ())),
        tempering_mode=None if mode is None else str(mode),
        bias_sharing=str(data.get("bias_sharing", "")).lower(),
        replica_ladder=[dict(entry) for entry in (data.get("replica_ladder") or [])],
        meta=data,
    )


def plane_columns(stored: Sequence[str], spec: PlaneSpec) -> tuple[int, int, str, str]:
    """Columns and names of the two CVs that span the plane, among the stored ones.

    The campaign's plane (``spec.cv_names``) when the dump stores both of its CVs. A dump that names its columns
    but lacks one of them (written before the campaign's CVs changed) keeps its own first two columns, so that it
    is never read in another dump's column order. A dump without column names is read as the campaign's first two
    stored CVs.
    """
    stored = [str(n) for n in stored]
    if len(stored) >= 2:
        wanted = spec.cv_names
        if len(wanted) >= 2 and wanted[0] in stored and wanted[1] in stored:
            return stored.index(wanted[0]), stored.index(wanted[1]), wanted[0], wanted[1]
        return 0, 1, stored[0], stored[1]
    if len(spec.dump_cvs) < 2:
        raise ValueError("neither the dump nor the campaign names two stored CVs")
    return 0, 1, spec.dump_cvs[0], spec.dump_cvs[1]
