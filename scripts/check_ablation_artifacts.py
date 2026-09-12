#!/usr/bin/env python3
"""Scripted artifact check for the 5-method × 11-target ablation smoke run.

The smoke test asks one question: did a cell write everything downstream
analysis needs? Eyeballing the output tree does not answer that reliably, so
this script asserts it. Six artifacts are checked per cell, each against the
schema of the module that writes it:

================================  ===================================================================
Artifact                          Writer
================================  ===================================================================
``deposit_journal.jsonl``         ``evaluation.tps.deposit_journal.save_deposit_journal_jsonl``,
                                  published by ``OneOPESCheckpointManager.save_generation`` into
                                  ``checkpoints/step_<round>-<genid>/rank_<NNN>/``
``all_replicas_cv_dump.json``     ``evaluation.tps.oneopes_cv_dump.write_all_replicas_cv_dump_json``
``*_reweight_fes_mbar.json``      ``evaluation.tps.oneopes_fes.write_pooled_reweight_fes`` with
                                  ``estimator="mbar"``; name from ``pooled_fes_out_path``
``structures/all_walkers.npz``    ``evaluation.tps.structure_dump.write_all_walker_snapshot``,
plus ``r<NNN>_w<NNN>.cif``        under ``checkpoints/step_<mc_step:012d>/structures/``
``occupancy.json``                ``evaluation.tps.fes_box_occupancy.write_occupancy_json``
``oneopes_summary.json``          ``evaluation.tps.studies.oneopes.run_oneopes_study``; read for the
                                  ``fes_failure`` / ``replica0_fes`` pair, since the end-of-run FES
                                  write is deliberately non-fatal
================================  ===================================================================

Statuses
--------
``pass``
    The artifact is present and carries what the check demands.
``missing``
    The artifact is not on disk at all. Distinct from ``malformed`` because the
    causes differ: a missing file usually means the writer never ran (cadence,
    crash, or a guard upstream), while a malformed one means it ran and
    produced something unusable.
``malformed``
    Present but wrong. The reason names the file, the offending row / sample /
    array, and the field.
``not_applicable``
    The arm does not produce this artifact by construction. Only the deposit
    journal on an unbiased (``bias.method: none``) arm qualifies; see
    :func:`_check_deposit_journal`.

Both ``missing`` and ``malformed`` fail the cell. Exit status is non-zero when
any cell fails.

Index conventions in failure messages: ``line N`` is a 1-based line of the file
on disk; ``row N`` / ``sample N`` / ``entry N`` are 0-based positions in the
parsed sequence, and say so explicitly.

Examples
--------
Check the two smoke cells across all five methods::

    pixi run python scripts/check_ablation_artifacts.py \\
        --root outputs/ablation_5x11_smoke \\
        --target mek1 --target PF0708 \\
        --json outputs/ablation_5x11_smoke/artifact_report.json

Check one explicit directory::

    pixi run python scripts/check_ablation_artifacts.py \\
        --cell-dir outputs/ablation_5x11/PF0708/opes_metad
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import yaml

from ablation_matrix import METHODS, OUTPUT_ROOT, TARGETS, decode_pair
from tps_cofolding.evaluation.tps.oneopes_fes import PATH_STAT_FIELDS, pooled_fes_out_path
from tps_cofolding.physics.bias.factory import NO_BIAS_METHOD

__all__ = [
    "ALL_CHECK_NAMES",
    "CHECK_CV_DUMP",
    "CHECK_JOURNAL",
    "CHECK_MBAR_FES",
    "CHECK_OCCUPANCY",
    "CHECK_STRUCTURES",
    "CheckOptions",
    "CheckResult",
    "CellReport",
    "STATUS_MALFORMED",
    "STATUS_MISSING",
    "STATUS_NOT_APPLICABLE",
    "STATUS_PASS",
    "check_cell",
    "main",
]

STATUS_PASS = "pass"
STATUS_MISSING = "missing"
STATUS_MALFORMED = "malformed"
STATUS_NOT_APPLICABLE = "not_applicable"

#: Statuses that fail a cell.
FAILING_STATUSES = frozenset({STATUS_MISSING, STATUS_MALFORMED})

CHECK_JOURNAL = "deposit_journal"
CHECK_CV_DUMP = "all_replicas_cv_dump"
CHECK_MBAR_FES = "mbar_fes"
CHECK_STRUCTURES = "structures"
CHECK_OCCUPANCY = "occupancy"
CHECK_RUN_SUMMARY = "run_summary"

ALL_CHECK_NAMES: tuple[str, ...] = (
    CHECK_JOURNAL,
    CHECK_CV_DUMP,
    CHECK_MBAR_FES,
    CHECK_STRUCTURES,
    CHECK_OCCUPANCY,
    CHECK_RUN_SUMMARY,
)

JOURNAL_FILENAME = "deposit_journal.jsonl"
CV_DUMP_FILENAME = "all_replicas_cv_dump.json"
OCCUPANCY_FILENAME = "occupancy.json"
SUMMARY_FILENAME = "oneopes_summary.json"
SNAPSHOT_NPZ_FILENAME = "all_walkers.npz"
STRUCTURES_DIRNAME = "structures"
MBAR_FES_GLOB = "*reweight_fes_mbar.json"
CELL_META_FILENAME = "cell_meta.json"

#: ``save_generation`` names generations ``step_<completed_round:012d>-<hex>``.
_GENERATION_RE = re.compile(r"^step_(\d{12})-([0-9a-f]+)$")
#: ``snapshot_structures_dir`` names structure snapshots ``step_<mc_step:012d>``.
_SNAPSHOT_RE = re.compile(r"^step_(\d{12})$")

#: Keys ``write_all_walker_snapshot`` puts in ``all_walkers.npz``. ``coords``
#: is ``(n_walkers, N, 3)``; the rest are 1-D, one row per walker.
SNAPSHOT_COORDS_KEY = "coords"
SNAPSHOT_METADATA_KEYS: tuple[str, ...] = (
    "replica_idx",
    "walker_idx",
    "mc_step",
    "score_scale",
    "log_path_weight",
)

#: Keys ``resolved_replica_ladder`` stamps per rung that a multi-state
#: estimator consumes (see ``mbar_states._ladder_by_replica``).
LADDER_REQUIRED_KEYS: tuple[str, ...] = ("replica_idx", "gamma", "c", "bias_scale")

#: Keys ``compute_replica0_reweight_fes`` always returns, plus the estimator
#: stamp ``write_pooled_reweight_fes`` adds.
FES_REQUIRED_KEYS: tuple[str, ...] = ("grid_cv", "fes_kbt", "n_samples", "estimator")

#: Keys ``occupancy_payload`` always returns.
OCCUPANCY_REQUIRED_KEYS: tuple[str, ...] = (
    "completed_round",
    "n_bins",
    "grid_min",
    "grid_max",
    "r0_occupancy",
    "all_rung_occupancy",
    "n_r0",
    "n_all",
    "r0_threshold",
    "frozen",
    "update_until",
)

MMCIF_PARSE_SUBCHECK = "mmcif_parse"


@dataclass(frozen=True)
class CheckOptions:
    """Tunable thresholds and applicability overrides.

    Parameters
    ----------
    min_journal_rows
        Smallest accepted deposit-journal row count. Defaults to ``1``: the
        checkpoint writer only emits ``deposit_journal.jsonl`` when the journal
        is non-empty, so a zero-row file can only come from a broken write.
        Raise it when a smoke run's round count and ``bias.pace`` imply more.
    min_samples
        Smallest accepted ``all_replicas_cv_dump.json`` sample count. Defaults
        to ``1`` for the same reason: ``compute_all_replicas_cv_dump`` raises on
        an empty sample list, so zero samples cannot be a legitimate write.
    min_snapshots
        Smallest accepted number of ``checkpoints/step_*/structures``
        directories. Defaults to ``1``, the count that proves the dump path ran
        at least once. The expected count is
        ``n_rounds // study.structure_dump.interval_rounds``, which this script
        does not assume because a cell may still be running.
    bias_method
        Override the ``bias.method`` this cell was run with. Normally read from
        the campaign YAML named by ``cell_meta.json``; pass it explicitly when
        that metadata is unavailable.
    require_gemmi
        Treat an unimportable ``gemmi`` as a failure instead of skipping the
        mmCIF parse sub-check. The npz checks never depend on ``gemmi``.
    """

    min_journal_rows: int = 1
    min_samples: int = 1
    min_snapshots: int = 1
    bias_method: str | None = None
    require_gemmi: bool = False


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one artifact check.

    Parameters
    ----------
    name
        One of :data:`ALL_CHECK_NAMES`.
    status
        :data:`STATUS_PASS`, :data:`STATUS_MISSING`, :data:`STATUS_MALFORMED`,
        or :data:`STATUS_NOT_APPLICABLE`.
    reason
        Human-readable explanation. Always set, including on a pass, so the
        report says what was actually inspected.
    paths
        Files or directories this check read, or probed and did not find.
    detail
        Extra machine-readable facts (counts, diagnostics) for the JSON report.
    skipped_subchecks
        Named sub-checks that could not run for an environmental reason.
    """

    name: str
    status: str
    reason: str
    paths: tuple[str, ...] = ()
    detail: dict[str, Any] = field(default_factory=dict)
    skipped_subchecks: tuple[str, ...] = ()

    @property
    def failed(self) -> bool:
        """True when this check fails the cell."""
        return self.status in FAILING_STATUSES

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe record."""
        return {
            "name": self.name,
            "status": self.status,
            "reason": self.reason,
            "paths": list(self.paths),
            "detail": dict(self.detail),
            "skipped_subchecks": list(self.skipped_subchecks),
        }


@dataclass(frozen=True)
class CellReport:
    """All five check outcomes for one cell output directory."""

    cell_dir: Path
    target: str | None
    method: str | None
    bias_method: str | None
    cell_dir_exists: bool
    checks: tuple[CheckResult, ...]

    @property
    def ok(self) -> bool:
        """True when no check failed."""
        return not any(item.failed for item in self.checks)

    @property
    def label(self) -> str:
        """``target:method`` when both are known, else the directory name."""
        if self.target and self.method:
            return f"{self.target}:{self.method}"
        return self.cell_dir.name

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe record."""
        return {
            "cell_dir": str(self.cell_dir),
            "label": self.label,
            "target": self.target,
            "method": self.method,
            "bias_method": self.bias_method,
            "cell_dir_exists": self.cell_dir_exists,
            "ok": self.ok,
            "checks": [item.to_dict() for item in self.checks],
        }


def _import_gemmi() -> Any | None:
    """Return the ``gemmi`` module, or ``None`` when it is not installed.

    Indirected through a function so tests can simulate an environment without
    ``gemmi`` and confirm that only the mmCIF parse sub-check is skipped.
    """
    try:
        import gemmi  # noqa: PLC0415
    except ImportError:
        return None
    return gemmi


def _read_json(path: Path) -> tuple[Any | None, str | None]:
    """Load JSON from ``path``; return ``(payload, error_message)``."""
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except json.JSONDecodeError as exc:
        return None, f"{path} is not valid JSON: {exc}"
    except OSError as exc:
        return None, f"{path} could not be read: {exc}"


def _generation_dirs(checkpoints: Path) -> list[Path]:
    """Checkpoint generation directories, oldest first by completed round."""
    if not checkpoints.is_dir():
        return []
    found: list[tuple[int, str, Path]] = []
    for child in sorted(checkpoints.iterdir()):
        if not child.is_dir():
            continue
        match = _GENERATION_RE.match(child.name)
        if match is None:
            continue
        found.append((int(match.group(1)), child.name, child))
    found.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in found]


def _latest_generation(checkpoints: Path) -> Path | None:
    """Newest generation directory, preferring the one ``LATEST`` names."""
    latest_file = checkpoints / "LATEST"
    if latest_file.is_file():
        try:
            named = latest_file.read_text(encoding="utf-8").strip()
        except OSError:
            named = ""
        if named and _GENERATION_RE.match(named):
            candidate = checkpoints / named
            if candidate.is_dir():
                return candidate
    generations = _generation_dirs(checkpoints)
    return generations[-1] if generations else None


def _snapshot_structure_dirs(checkpoints: Path) -> list[Path]:
    """``step_<mc_step>/structures`` directories, oldest first."""
    if not checkpoints.is_dir():
        return []
    found: list[tuple[int, Path]] = []
    for child in sorted(checkpoints.iterdir()):
        if not child.is_dir():
            continue
        match = _SNAPSHOT_RE.match(child.name)
        if match is None:
            continue
        structures = child / STRUCTURES_DIRNAME
        if structures.is_dir():
            found.append((int(match.group(1)), structures))
    found.sort(key=lambda item: item[0])
    return [item[1] for item in found]


def _first_existing(candidates: Iterable[Path]) -> Path | None:
    for path in candidates:
        if path.is_file():
            return path
    return None


def _resolve_target_method(
    cell_dir: Path,
    meta: dict[str, Any] | None,
) -> tuple[str | None, str | None]:
    """Identify the cell from ``cell_meta.json``, else from the path layout."""
    if meta is not None:
        target = meta.get("target")
        method = meta.get("method")
        if isinstance(target, str) and isinstance(method, str):
            try:
                cell = decode_pair(target, method)
            except KeyError:
                return target, method
            return cell.target, cell.method
    method_part = cell_dir.name
    target_part = cell_dir.parent.name
    if target_part in TARGETS and method_part in METHODS:
        return target_part, method_part
    return None, None


def _resolve_bias_method(
    cell_dir: Path,
    meta: dict[str, Any] | None,
    options: CheckOptions,
) -> str | None:
    """Resolve ``bias.method`` for this cell, or ``None`` when unknown.

    Order: the explicit :attr:`CheckOptions.bias_method` override, then the
    ``bias.method`` key of the campaign YAML that ``cell_meta.json`` recorded
    as ``campaign_yaml``. ``None`` means "not established", which keeps every
    check active rather than assuming an arm is unbiased.
    """
    if options.bias_method is not None:
        return str(options.bias_method).strip().lower()
    if meta is None:
        return None
    raw = meta.get("campaign_yaml")
    if not isinstance(raw, str) or not raw:
        return None
    candidates = [Path(raw)]
    if not Path(raw).is_absolute():
        candidates.append(cell_dir / raw)
        candidates.append(Path.cwd() / raw)
    yaml_path = next((path for path in candidates if path.is_file()), None)
    if yaml_path is None:
        return None
    try:
        campaign = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return None
    bias = campaign.get("bias") or {}
    method = bias.get("method")
    return None if method is None else str(method).strip().lower()


def _check_deposit_journal(
    cell_dir: Path,
    generation: Path | None,
    *,
    bias_method: str | None,
    options: CheckOptions,
) -> CheckResult:
    """Assert raw deposit rows with non-null ``log_path_weight``.

    ``journal_is_live_bank`` is not a stored field: it is
    :func:`tps_cofolding.evaluation.tps.deposit_journal.journal_is_live_bank`,
    a predicate over the rows that is true when *every* row has
    ``source == "live_bank"``. The plan's "``journal_is_live_bank`` False" is
    therefore a property of the row set, and it is checked as one here.

    The unbiased arm has ``bias.method: none``, so ``create_bias`` hands every
    replica ``explore_bias=None`` and every deposit site in
    ``replica_exchange`` is guarded by ``bias is not None``. No deposit is ever
    journaled, ``save_generation``'s ``if journal:`` guard never fires, and
    there is no kernel bank for a journal to reconstruct. The check is reported
    ``not_applicable`` on that arm rather than silently skipped -- and the
    absence is still asserted, so a journal that *does* appear without a bias
    is a failure.
    """
    unbiased = bias_method == NO_BIAS_METHOD
    if generation is None:
        if unbiased:
            return CheckResult(
                name=CHECK_JOURNAL,
                status=STATUS_NOT_APPLICABLE,
                reason=(
                    f"bias.method='{NO_BIAS_METHOD}': the unbiased arm journals no "
                    "deposits, so no deposit_journal.jsonl is expected"
                ),
            )
        return CheckResult(
            name=CHECK_JOURNAL,
            status=STATUS_MISSING,
            reason=(
                f"{cell_dir}: no checkpoint generation directory under checkpoints/, "
                f"so no rank_<NNN>/{JOURNAL_FILENAME} can exist"
            ),
            paths=(str(cell_dir / "checkpoints"),),
        )

    journals = sorted(generation.glob(f"rank_*/{JOURNAL_FILENAME}"))
    if unbiased:
        if journals:
            return CheckResult(
                name=CHECK_JOURNAL,
                status=STATUS_MALFORMED,
                reason=(
                    f"bias.method='{NO_BIAS_METHOD}' but {journals[0]} exists; an "
                    "unbiased arm has no explore bias to deposit into, so a "
                    "deposit journal here means the arm was not actually unbiased"
                ),
                paths=tuple(str(path) for path in journals),
            )
        return CheckResult(
            name=CHECK_JOURNAL,
            status=STATUS_NOT_APPLICABLE,
            reason=(
                f"bias.method='{NO_BIAS_METHOD}': the unbiased arm journals no "
                f"deposits, and no {JOURNAL_FILENAME} is present under {generation}"
            ),
            paths=(str(generation),),
        )

    if not journals:
        return CheckResult(
            name=CHECK_JOURNAL,
            status=STATUS_MISSING,
            reason=(
                f"{generation}: no rank_*/{JOURNAL_FILENAME}; the checkpoint writer "
                "only emits it for a non-empty deposit journal"
            ),
            paths=(str(generation),),
        )

    total_rows = 0
    for journal in journals:
        rows, error = _load_jsonl(journal)
        if error is not None:
            return CheckResult(
                name=CHECK_JOURNAL,
                status=STATUS_MALFORMED,
                reason=error,
                paths=(str(journal),),
            )
        problem = _journal_row_problem(journal, rows, options=options)
        if problem is not None:
            return CheckResult(
                name=CHECK_JOURNAL,
                status=STATUS_MALFORMED,
                reason=problem,
                paths=(str(journal),),
                detail={"n_rows": len(rows)},
            )
        total_rows += len(rows)

    return CheckResult(
        name=CHECK_JOURNAL,
        status=STATUS_PASS,
        reason=(
            f"{total_rows} rows across {len(journals)} rank journal(s), every row "
            "source='raw' with non-null log_path_weight (journal_is_live_bank False)"
        ),
        paths=tuple(str(path) for path in journals),
        detail={"n_rows": total_rows, "n_rank_journals": len(journals)},
    )


def _load_jsonl(path: Path) -> tuple[list[dict[str, Any]], str | None]:
    """Parse a JSONL file into row dicts; return ``(rows, error_message)``."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        return [], f"{path} could not be read: {exc}"
    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError as exc:
            return [], f"{path}: line {lineno} is not valid JSON: {exc}"
        if not isinstance(parsed, dict):
            return [], f"{path}: line {lineno} is a {type(parsed).__name__}, expected an object"
        rows.append(parsed)
    return rows, None


def _journal_row_problem(
    path: Path,
    rows: Sequence[dict[str, Any]],
    *,
    options: CheckOptions,
) -> str | None:
    """First deposit-journal fault in ``rows``, or ``None``."""
    if len(rows) < int(options.min_journal_rows):
        return (
            f"{path}: {len(rows)} rows, below min_journal_rows="
            f"{int(options.min_journal_rows)}"
        )
    sources = [str(row.get("source", "raw") or "raw") for row in rows]
    if all(source == "live_bank" for source in sources):
        return (
            f"{path}: every one of {len(rows)} rows has source='live_bank', so "
            "journal_is_live_bank is True; SNIS / MBAR / equal-rung heights cannot "
            "be reconstructed from a live-bank snapshot"
        )
    for index, source in enumerate(sources):
        if source != "raw":
            return (
                f"{path}: row {index} (0-based) has source={source!r}, expected 'raw'"
            )
    for index, row in enumerate(rows):
        if "log_path_weight" not in row:
            return (
                f"{path}: row {index} (0-based) has no log_path_weight field"
            )
        if row["log_path_weight"] is None:
            return (
                f"{path}: row {index} (0-based) has log_path_weight=null; the "
                "path-Girsanov factor is needed to unbias this deposit"
            )
    return None


def _check_cv_dump(
    cell_dir: Path,
    generation: Path | None,
    *,
    options: CheckOptions,
) -> CheckResult:
    """Assert every sample carries the four path stats, plus a replica ladder.

    ``replica_ladder`` sits at the payload top level, not inside a sample (see
    ``compute_all_replicas_cv_dump``); the four :data:`PATH_STAT_FIELDS` are
    per-sample keys. Both are required: MBAR rescores each sample's ``(E, L, Q,
    D)`` sums at every rung's ``(gamma, c, bias_scale)``, and neither half is
    recoverable once the run's ``TPSPath`` objects are gone.
    """
    probed = [cell_dir / CV_DUMP_FILENAME]
    if generation is not None:
        probed.append(generation / CV_DUMP_FILENAME)
    dump_path = _first_existing(probed)
    if dump_path is None:
        return CheckResult(
            name=CHECK_CV_DUMP,
            status=STATUS_MISSING,
            reason=(
                f"{CV_DUMP_FILENAME} not found; probed "
                + ", ".join(str(path) for path in probed)
            ),
            paths=tuple(str(path) for path in probed),
        )

    payload, error = _read_json(dump_path)
    if error is not None:
        return CheckResult(
            name=CHECK_CV_DUMP,
            status=STATUS_MALFORMED,
            reason=error,
            paths=(str(dump_path),),
        )
    if not isinstance(payload, dict):
        return CheckResult(
            name=CHECK_CV_DUMP,
            status=STATUS_MALFORMED,
            reason=f"{dump_path}: top level is a {type(payload).__name__}, expected an object",
            paths=(str(dump_path),),
        )

    problem = _cv_dump_problem(dump_path, payload, options=options)
    if problem is not None:
        return CheckResult(
            name=CHECK_CV_DUMP,
            status=STATUS_MALFORMED,
            reason=problem,
            paths=(str(dump_path),),
        )

    samples = payload["samples"]
    ladder = payload["replica_ladder"]
    return CheckResult(
        name=CHECK_CV_DUMP,
        status=STATUS_PASS,
        reason=(
            f"{dump_path}: {len(samples)} samples all carrying "
            f"{list(PATH_STAT_FIELDS)}, replica_ladder covers "
            f"{len(ladder)} rung(s)"
        ),
        paths=(str(dump_path),),
        detail={
            "n_samples": len(samples),
            "n_ladder_rungs": len(ladder),
            "tempering_mode": payload.get("tempering_mode"),
        },
    )


def _cv_dump_problem(
    path: Path,
    payload: dict[str, Any],
    *,
    options: CheckOptions,
) -> str | None:
    """First CV-dump fault in ``payload``, or ``None``."""
    samples = payload.get("samples")
    if samples is None:
        return f"{path}: no 'samples' key"
    if not isinstance(samples, list):
        return f"{path}: 'samples' is a {type(samples).__name__}, expected a list"
    if len(samples) < int(options.min_samples):
        return (
            f"{path}: {len(samples)} samples, below min_samples={int(options.min_samples)}"
        )
    for index, sample in enumerate(samples):
        if not isinstance(sample, dict):
            return (
                f"{path}: sample {index} (0-based) is a {type(sample).__name__}, "
                "expected an object"
            )
        for name in PATH_STAT_FIELDS:
            if name not in sample:
                return (
                    f"{path}: sample {index} (0-based) is missing PATH_STAT_FIELDS "
                    f"field {name!r}"
                )
            if sample[name] is None:
                return (
                    f"{path}: sample {index} (0-based) has null PATH_STAT_FIELDS "
                    f"field {name!r}; MBAR cannot rescore a sample without its "
                    "path-summed statistics"
                )

    ladder = payload.get("replica_ladder")
    if ladder is None:
        return (
            f"{path}: replica_ladder is null or absent; the resolved (gamma, c, "
            "bias_scale) per rung cannot be re-derived from the campaign YAML"
        )
    if not isinstance(ladder, list):
        return f"{path}: replica_ladder is a {type(ladder).__name__}, expected a list"
    if not ladder:
        return f"{path}: replica_ladder is empty"
    for index, entry in enumerate(ladder):
        if not isinstance(entry, dict):
            return (
                f"{path}: replica_ladder entry {index} (0-based) is a "
                f"{type(entry).__name__}, expected an object"
            )
        for name in LADDER_REQUIRED_KEYS:
            if entry.get(name) is None:
                return (
                    f"{path}: replica_ladder entry {index} (0-based) is missing {name!r}"
                )

    rungs = {int(entry["replica_idx"]) for entry in ladder}
    sampled = sorted({int(sample.get("replica_idx", 0)) for sample in samples})
    uncovered = [idx for idx in sampled if idx not in rungs]
    if uncovered:
        return (
            f"{path}: replica_ladder has no entry for sampled replica_idx "
            f"{uncovered}; ladder covers {sorted(rungs)}"
        )
    return None


def _check_mbar_fes(cell_dir: Path, generation: Path | None) -> CheckResult:
    """Assert an MBAR reweight-FES exists with no estimator fallback.

    The filename is not fixed: ``pooled_fes_out_path`` derives it from the
    run's tempering mode, so the score-tempered composite arms write
    ``all_replicas_score_reweight_fes_mbar.json`` while the single-group
    ``mode: mw`` arms write ``all_replicas_mw_reweight_fes_mbar.json``. This
    globs for any of them and then cross-checks the name against the payload's
    own ``tempering_mode`` through that same function, so a mismatch between
    what was written and where is caught rather than assumed away.
    """
    probed = [cell_dir]
    if generation is not None:
        probed.append(generation)
    found: list[Path] = []
    for directory in probed:
        matches = sorted(directory.glob(MBAR_FES_GLOB))
        if matches:
            found = matches
            break
    if not found:
        return CheckResult(
            name=CHECK_MBAR_FES,
            status=STATUS_MISSING,
            reason=(
                f"no {MBAR_FES_GLOB} (an MBAR reweight_fes_mbar.json) found; probed "
                + ", ".join(str(path) for path in probed)
            ),
            paths=tuple(str(path) for path in probed),
        )

    detail: dict[str, Any] = {}
    for fes_path in found:
        payload, error = _read_json(fes_path)
        if error is not None:
            return CheckResult(
                name=CHECK_MBAR_FES,
                status=STATUS_MALFORMED,
                reason=error,
                paths=(str(fes_path),),
            )
        if not isinstance(payload, dict):
            return CheckResult(
                name=CHECK_MBAR_FES,
                status=STATUS_MALFORMED,
                reason=(
                    f"{fes_path}: top level is a {type(payload).__name__}, "
                    "expected an object"
                ),
                paths=(str(fes_path),),
            )
        problem = _mbar_fes_problem(fes_path, payload)
        if problem is not None:
            return CheckResult(
                name=CHECK_MBAR_FES,
                status=STATUS_MALFORMED,
                reason=problem,
                paths=(str(fes_path),),
            )
        detail[fes_path.name] = {
            "n_samples": payload.get("n_samples"),
            "mbar_n_states": payload.get("mbar_n_states"),
            "mbar_converged": payload.get("mbar_converged"),
            "mbar_overlap_min": payload.get("mbar_overlap_min"),
            "mbar_ess_over_n": payload.get("mbar_ess_over_n"),
        }

    return CheckResult(
        name=CHECK_MBAR_FES,
        status=STATUS_PASS,
        reason=(
            f"{len(found)} MBAR FES file(s) written with estimator='mbar' and no "
            "estimator_fallback_reason: " + ", ".join(path.name for path in found)
        ),
        paths=tuple(str(path) for path in found),
        detail=detail,
    )


def _mbar_fes_problem(path: Path, payload: dict[str, Any]) -> str | None:
    """First MBAR-FES fault in ``payload``, or ``None``."""
    fallback = payload.get("estimator_fallback_reason")
    if fallback is not None:
        return (
            f"{path}: estimator_fallback_reason={str(fallback)!r}; the MBAR solve "
            "was not honoured and the surface is the per-replica estimator"
        )
    estimator = payload.get("estimator")
    if estimator != "mbar":
        return (
            f"{path}: estimator={estimator!r}, expected 'mbar'; this file is named "
            "for the MBAR estimator but was not written by it"
        )
    expected = pooled_fes_out_path(payload.get("tempering_mode"), "mbar")
    if path.name != expected:
        return (
            f"{path.name}: filename disagrees with the payload's "
            f"tempering_mode={payload.get('tempering_mode')!r}, which "
            f"pooled_fes_out_path maps to {expected}"
        )
    for name in FES_REQUIRED_KEYS:
        if payload.get(name) is None:
            return f"{path}: missing {name!r}, which write_pooled_reweight_fes always writes"
    grid = payload["grid_cv"]
    surface = payload["fes_kbt"]
    if not isinstance(grid, list) or not isinstance(surface, list):
        return (
            f"{path}: grid_cv/fes_kbt are "
            f"{type(grid).__name__}/{type(surface).__name__}, expected lists"
        )
    if len(grid) != len(surface):
        return (
            f"{path}: fes_kbt has {len(surface)} points but grid_cv has {len(grid)}"
        )
    if not grid:
        return f"{path}: grid_cv is empty, so no surface was written"
    return None


def _check_structures(
    cell_dir: Path,
    *,
    options: CheckOptions,
) -> CheckResult:
    """Assert the newest all-walker snapshot has a consistent npz plus mmCIFs.

    ``write_all_walker_snapshot`` puts one ``all_walkers.npz`` and one
    ``r<replica_idx:03d>_w<walker_idx:03d>.cif`` per walker into
    ``checkpoints/step_<mc_step:012d>/structures``. The npz metadata arrays must
    all be as long as ``coords`` has rows, since each row is one walker's
    terminal and the metadata is what identifies it.

    Only the newest snapshot is inspected: it is the one downstream analysis
    reads, and parsing every walker of every snapshot would dominate the
    check's runtime for no extra information about the writer.
    """
    checkpoints = cell_dir / "checkpoints"
    snapshots = _snapshot_structure_dirs(checkpoints)
    if len(snapshots) < int(options.min_snapshots):
        return CheckResult(
            name=CHECK_STRUCTURES,
            status=STATUS_MISSING,
            reason=(
                f"{checkpoints}: found {len(snapshots)} "
                f"step_*/{STRUCTURES_DIRNAME} snapshot directories, below "
                f"min_snapshots={int(options.min_snapshots)}"
            ),
            paths=(str(checkpoints),),
        )

    latest = snapshots[-1]
    npz_path = latest / SNAPSHOT_NPZ_FILENAME
    if not npz_path.is_file():
        return CheckResult(
            name=CHECK_STRUCTURES,
            status=STATUS_MISSING,
            reason=f"{latest}: no {SNAPSHOT_NPZ_FILENAME}",
            paths=(str(latest),),
        )

    try:
        with np.load(npz_path) as archive:
            keys = set(archive.files)
            missing = [
                name
                for name in (SNAPSHOT_COORDS_KEY, *SNAPSHOT_METADATA_KEYS)
                if name not in keys
            ]
            if missing:
                return CheckResult(
                    name=CHECK_STRUCTURES,
                    status=STATUS_MALFORMED,
                    reason=f"{npz_path}: missing array(s) {missing}; has {sorted(keys)}",
                    paths=(str(npz_path),),
                )
            coords = np.asarray(archive[SNAPSHOT_COORDS_KEY])
            metadata = {
                name: np.asarray(archive[name]) for name in SNAPSHOT_METADATA_KEYS
            }
    except (OSError, ValueError) as exc:
        return CheckResult(
            name=CHECK_STRUCTURES,
            status=STATUS_MALFORMED,
            reason=f"{npz_path} could not be loaded as an npz archive: {exc}",
            paths=(str(npz_path),),
        )

    if coords.ndim != 3 or coords.shape[2] != 3:
        return CheckResult(
            name=CHECK_STRUCTURES,
            status=STATUS_MALFORMED,
            reason=(
                f"{npz_path}: coords has shape {coords.shape}, expected "
                "(n_walkers, n_atoms, 3)"
            ),
            paths=(str(npz_path),),
        )
    n_rows = int(coords.shape[0])
    for name, arr in metadata.items():
        if arr.ndim != 1:
            return CheckResult(
                name=CHECK_STRUCTURES,
                status=STATUS_MALFORMED,
                reason=f"{npz_path}: {name} has shape {arr.shape}, expected 1-D",
                paths=(str(npz_path),),
            )
        if int(arr.shape[0]) != n_rows:
            return CheckResult(
                name=CHECK_STRUCTURES,
                status=STATUS_MALFORMED,
                reason=(
                    f"{npz_path}: {name} has length {int(arr.shape[0])} but coords "
                    f"has {n_rows} rows"
                ),
                paths=(str(npz_path),),
            )

    expected_cifs = [
        f"r{int(rep):03d}_w{int(walker):03d}.cif"
        for rep, walker in zip(metadata["replica_idx"], metadata["walker_idx"], strict=True)
    ]
    duplicates = sorted({name for name in expected_cifs if expected_cifs.count(name) > 1})
    if duplicates:
        return CheckResult(
            name=CHECK_STRUCTURES,
            status=STATUS_MALFORMED,
            reason=(
                f"{npz_path}: (replica_idx, walker_idx) repeats for {duplicates}, so "
                f"{n_rows} walkers cannot each have their own mmCIF"
            ),
            paths=(str(npz_path),),
        )
    absent = [name for name in expected_cifs if not (latest / name).is_file()]
    if absent:
        shown = absent[:5]
        suffix = "" if len(absent) == len(shown) else f" (+{len(absent) - len(shown)} more)"
        return CheckResult(
            name=CHECK_STRUCTURES,
            status=STATUS_MALFORMED,
            reason=(
                f"{latest}: {len(absent)} of {n_rows} per-walker mmCIF files absent: "
                f"{shown}{suffix}"
            ),
            paths=(str(latest),),
        )

    gemmi = _import_gemmi()
    if gemmi is None:
        if options.require_gemmi:
            return CheckResult(
                name=CHECK_STRUCTURES,
                status=STATUS_MALFORMED,
                reason=(
                    "gemmi is not importable and --require-gemmi was set, so the "
                    f"{len(expected_cifs)} mmCIF files under {latest} could not be parsed"
                ),
                paths=(str(latest),),
            )
        return CheckResult(
            name=CHECK_STRUCTURES,
            status=STATUS_PASS,
            reason=(
                f"{latest}: npz metadata consistent with {n_rows} coordinate rows and "
                f"all {len(expected_cifs)} mmCIF files present; parse sub-check skipped "
                "because gemmi is not importable"
            ),
            paths=(str(latest),),
            detail={"n_walkers": n_rows, "n_snapshots": len(snapshots)},
            skipped_subchecks=(MMCIF_PARSE_SUBCHECK,),
        )

    for name in expected_cifs:
        cif_path = latest / name
        try:
            structure = gemmi.read_structure(str(cif_path))
        except (RuntimeError, ValueError) as exc:
            return CheckResult(
                name=CHECK_STRUCTURES,
                status=STATUS_MALFORMED,
                reason=f"{cif_path}: gemmi could not parse the mmCIF: {exc}",
                paths=(str(cif_path),),
            )
        n_atoms = sum(
            len(residue) for model in structure for chain in model for residue in chain
        )
        if n_atoms == 0:
            return CheckResult(
                name=CHECK_STRUCTURES,
                status=STATUS_MALFORMED,
                reason=f"{cif_path}: gemmi parsed the mmCIF but it has no atoms",
                paths=(str(cif_path),),
            )

    return CheckResult(
        name=CHECK_STRUCTURES,
        status=STATUS_PASS,
        reason=(
            f"{latest}: npz metadata consistent with {n_rows} coordinate rows, and all "
            f"{len(expected_cifs)} per-walker mmCIF files parse with atoms"
        ),
        paths=(str(latest),),
        detail={"n_walkers": n_rows, "n_snapshots": len(snapshots)},
    )


def _check_occupancy(cell_dir: Path, generation: Path | None) -> CheckResult:
    """Assert ``occupancy.json`` is present and carries the writer's payload.

    ``sync_occupancy_freeze`` writes this from the sampled CV column alone, so
    it is written on the unbiased arm too; only the ``frozen`` / ``update_until``
    fields depend on there being an OPES bias to latch, and those are recorded
    rather than asserted.
    """
    probed = [cell_dir / OCCUPANCY_FILENAME]
    if generation is not None:
        probed.append(generation / OCCUPANCY_FILENAME)
    occ_path = _first_existing(probed)
    if occ_path is None:
        return CheckResult(
            name=CHECK_OCCUPANCY,
            status=STATUS_MISSING,
            reason=(
                f"{OCCUPANCY_FILENAME} not found; probed "
                + ", ".join(str(path) for path in probed)
            ),
            paths=tuple(str(path) for path in probed),
        )
    payload, error = _read_json(occ_path)
    if error is not None:
        return CheckResult(
            name=CHECK_OCCUPANCY,
            status=STATUS_MALFORMED,
            reason=error,
            paths=(str(occ_path),),
        )
    if not isinstance(payload, dict):
        return CheckResult(
            name=CHECK_OCCUPANCY,
            status=STATUS_MALFORMED,
            reason=f"{occ_path}: top level is a {type(payload).__name__}, expected an object",
            paths=(str(occ_path),),
        )
    missing = [name for name in OCCUPANCY_REQUIRED_KEYS if name not in payload]
    if missing:
        return CheckResult(
            name=CHECK_OCCUPANCY,
            status=STATUS_MALFORMED,
            reason=f"{occ_path}: missing key(s) {missing}",
            paths=(str(occ_path),),
        )
    return CheckResult(
        name=CHECK_OCCUPANCY,
        status=STATUS_PASS,
        reason=(
            f"{occ_path}: r0_occupancy={payload['r0_occupancy']} "
            f"all_rung_occupancy={payload['all_rung_occupancy']} "
            f"frozen={payload['frozen']}"
        ),
        paths=(str(occ_path),),
        detail={
            "r0_occupancy": payload["r0_occupancy"],
            "all_rung_occupancy": payload["all_rung_occupancy"],
            "frozen": payload["frozen"],
            "completed_round": payload["completed_round"],
        },
    )


def _check_run_summary(cell_dir: Path) -> CheckResult:
    """Assert the run reported an end-of-run FES rather than a swallowed failure.

    ``run_oneopes_study`` writes its end-of-run pooled FES inside a broad
    ``except`` that keeps the run alive, since the sampling is checkpointed by
    then and every estimator can be rebuilt from the CV dump. That makes the
    summary the only place a failure is recorded: ``fes_failure`` carries the
    reason, and ``replica0_fes`` appears only when the write succeeded. A run
    reporting neither wrote no FES and said nothing about why, which every other
    check here would miss because they all look at files that were produced.
    """
    summary_path = cell_dir / SUMMARY_FILENAME
    if not summary_path.is_file():
        return CheckResult(
            name=CHECK_RUN_SUMMARY,
            status=STATUS_MISSING,
            reason=f"{summary_path} not found, so the run never reached its summary write",
            paths=(str(summary_path),),
        )
    payload, error = _read_json(summary_path)
    if error is not None:
        return CheckResult(
            name=CHECK_RUN_SUMMARY,
            status=STATUS_MALFORMED,
            reason=error,
            paths=(str(summary_path),),
        )
    if not isinstance(payload, dict):
        return CheckResult(
            name=CHECK_RUN_SUMMARY,
            status=STATUS_MALFORMED,
            reason=(
                f"{summary_path}: top level is a {type(payload).__name__}, "
                "expected an object"
            ),
            paths=(str(summary_path),),
        )
    failure = payload.get("fes_failure")
    if failure is not None:
        return CheckResult(
            name=CHECK_RUN_SUMMARY,
            status=STATUS_MALFORMED,
            reason=(
                f"{summary_path}: the run recorded fes_failure={failure!r}, so it "
                "finished without its end-of-run pooled FES"
            ),
            paths=(str(summary_path),),
        )
    fes = payload.get("replica0_fes")
    if not isinstance(fes, dict):
        return CheckResult(
            name=CHECK_RUN_SUMMARY,
            status=STATUS_MALFORMED,
            reason=(
                f"{summary_path}: no replica0_fes block and no fes_failure, so the "
                "end-of-run FES writer produced nothing and recorded no reason"
            ),
            paths=(str(summary_path),),
        )
    return CheckResult(
        name=CHECK_RUN_SUMMARY,
        status=STATUS_PASS,
        reason=(
            f"{summary_path}: completed_round={payload.get('completed_round')} with an "
            f"end-of-run FES over {fes.get('n_samples')} samples "
            f"(ess={fes.get('effective_sample_size')}) and no fes_failure"
        ),
        paths=(str(summary_path),),
        detail={
            "completed_round": payload.get("completed_round"),
            "n_rounds": payload.get("n_rounds"),
            "n_samples": fes.get("n_samples"),
            "effective_sample_size": fes.get("effective_sample_size"),
        },
    )


def check_cell(
    cell_dir: Path | str,
    *,
    options: CheckOptions | None = None,
    target: str | None = None,
    method: str | None = None,
) -> CellReport:
    """Run every artifact check in :data:`ALL_CHECK_NAMES` against one cell.

    Parameters
    ----------
    cell_dir
        Cell output directory, canonically ``outputs/ablation_5x11/<target>/<method>``.
    options
        Thresholds and applicability overrides. Defaults to :class:`CheckOptions`.
    target, method
        Cell identity. Inferred from ``cell_meta.json``, then from the directory
        layout, when not given.

    Returns
    -------
    CellReport
        One :class:`CheckResult` per name in :data:`ALL_CHECK_NAMES`, in that order.
    """
    opts = options or CheckOptions()
    path = Path(cell_dir)
    if not path.is_dir():
        reason = f"cell output directory does not exist: {path}"
        return CellReport(
            cell_dir=path,
            target=target,
            method=method,
            bias_method=opts.bias_method,
            cell_dir_exists=False,
            checks=tuple(
                CheckResult(
                    name=name,
                    status=STATUS_MISSING,
                    reason=reason,
                    paths=(str(path),),
                )
                for name in ALL_CHECK_NAMES
            ),
        )

    meta: dict[str, Any] | None = None
    meta_path = path / CELL_META_FILENAME
    if meta_path.is_file():
        loaded, _error = _read_json(meta_path)
        if isinstance(loaded, dict):
            meta = loaded
    inferred_target, inferred_method = _resolve_target_method(path, meta)
    bias_method = _resolve_bias_method(path, meta, opts)
    generation = _latest_generation(path / "checkpoints")

    checks = (
        _check_deposit_journal(path, generation, bias_method=bias_method, options=opts),
        _check_cv_dump(path, generation, options=opts),
        _check_mbar_fes(path, generation),
        _check_structures(path, options=opts),
        _check_occupancy(path, generation),
        _check_run_summary(path),
    )
    return CellReport(
        cell_dir=path,
        target=target or inferred_target,
        method=method or inferred_method,
        bias_method=bias_method,
        cell_dir_exists=True,
        checks=checks,
    )


def _selected_cells(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> list[tuple[Path, str | None, str | None]]:
    """Resolve ``(cell_dir, target, method)`` triples from the CLI selection."""
    selected: list[tuple[Path, str | None, str | None]] = []
    for raw in args.cell_dir or ():
        selected.append((Path(raw), None, None))
    if args.root is not None:
        targets = list(args.target) if args.target else list(TARGETS)
        methods = list(args.method) if args.method else list(METHODS)
        root = Path(args.root)
        for target in targets:
            for method in methods:
                try:
                    cell = decode_pair(target, method)
                except KeyError as exc:
                    parser.error(str(exc))
                selected.append((root / cell.target / cell.method, cell.target, cell.method))
    elif args.target or args.method:
        parser.error("--target/--method select cells under --root; pass --root too")
    if not selected:
        parser.error("select cells with --cell-dir and/or --root")
    return selected


def _format_cell(report: CellReport) -> str:
    """Human-readable block for one cell."""
    verdict = "PASS" if report.ok else "FAIL"
    lines = [f"[{verdict}] {report.label}  {report.cell_dir}"]
    if report.bias_method is not None:
        lines[0] += f"  (bias.method={report.bias_method})"
    for item in report.checks:
        lines.append(f"    {item.status.upper():<15} {item.name}: {item.reason}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Check every selected cell; return ``0`` only when all of them pass."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--cell-dir",
        action="append",
        default=[],
        help="Explicit cell output directory; repeatable",
    )
    parser.add_argument(
        "--root",
        default=None,
        help=(
            "Campaign output root holding <target>/<method> cells "
            f"(canonically {OUTPUT_ROOT})"
        ),
    )
    parser.add_argument(
        "--target",
        action="append",
        default=[],
        help="Restrict --root enumeration to these ablation targets; repeatable",
    )
    parser.add_argument(
        "--method",
        action="append",
        default=[],
        help="Restrict --root enumeration to these ablation methods; repeatable",
    )
    parser.add_argument("--json", default=None, help="Write the machine-readable report here")
    parser.add_argument(
        "--min-journal-rows",
        type=int,
        default=CheckOptions.min_journal_rows,
        help="Smallest accepted deposit-journal row count (default: %(default)s)",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=CheckOptions.min_samples,
        help="Smallest accepted all-replica CV dump sample count (default: %(default)s)",
    )
    parser.add_argument(
        "--min-snapshots",
        type=int,
        default=CheckOptions.min_snapshots,
        help="Smallest accepted structure-snapshot count (default: %(default)s)",
    )
    parser.add_argument(
        "--bias-method",
        default=None,
        help=(
            "Override the cell's bias.method (normally read from the campaign YAML "
            f"named by {CELL_META_FILENAME}); '{NO_BIAS_METHOD}' marks the unbiased arm"
        ),
    )
    parser.add_argument(
        "--require-gemmi",
        action="store_true",
        help="Fail instead of skipping the mmCIF parse sub-check when gemmi is absent",
    )
    args = parser.parse_args(argv)

    options = CheckOptions(
        min_journal_rows=int(args.min_journal_rows),
        min_samples=int(args.min_samples),
        min_snapshots=int(args.min_snapshots),
        bias_method=args.bias_method,
        require_gemmi=bool(args.require_gemmi),
    )
    reports = [
        check_cell(cell_dir, options=options, target=target, method=method)
        for cell_dir, target, method in _selected_cells(args, parser)
    ]
    for report in reports:
        print(_format_cell(report))

    n_failed = sum(1 for report in reports if not report.ok)
    exit_code = 1 if n_failed else 0
    print(
        f"\n{len(reports)} cell(s) checked, {n_failed} failed "
        f"({len(reports) - n_failed} passed)",
    )
    if args.json is not None:
        payload = {
            "n_cells": len(reports),
            "n_cells_failed": n_failed,
            "exit_code": exit_code,
            "options": {
                "min_journal_rows": options.min_journal_rows,
                "min_samples": options.min_samples,
                "min_snapshots": options.min_snapshots,
                "bias_method": options.bias_method,
                "require_gemmi": options.require_gemmi,
            },
            "cells": [report.to_dict() for report in reports],
        }
        out_path = Path(args.json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"report: {out_path}")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
