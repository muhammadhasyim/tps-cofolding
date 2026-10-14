"""Unit tests for the 5-method ablation artifact checker.

Every tree here is synthetic and built in ``tmp_path``: the checker must be
testable without a GPU run. One helper builds a *correct* cell, and each test
then breaks exactly one thing and asserts the checker names that fault.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from check_ablation_artifacts import (
    STRUCTURES_DIRNAME,
    STATUS_MALFORMED,
    STATUS_MISSING,
    STATUS_NOT_APPLICABLE,
    STATUS_PASS,
    CheckOptions,
    check_cell,
    main,
)

CHECK_JOURNAL = "deposit_journal"
CHECK_CV_DUMP = "all_replicas_cv_dump"
CHECK_MBAR_FES = "mbar_fes"
CHECK_STRUCTURES = "structures"
CHECK_OCCUPANCY = "occupancy"
CHECK_RUN_SUMMARY = "run_summary"

ALL_CHECKS = (
    CHECK_JOURNAL,
    CHECK_CV_DUMP,
    CHECK_MBAR_FES,
    CHECK_STRUCTURES,
    CHECK_OCCUPANCY,
    CHECK_RUN_SUMMARY,
)

PATH_STAT_KEYS = (
    "path_eps_quadratic",
    "path_score_linear",
    "path_score_quadratic",
    "path_noise_dof",
)

GENERATION_NAME = "step_000000000020-0123456789ab"
SNAPSHOT_STEP = 20

#: One-residue mmCIF carrying the same ``_atom_site`` tag set the production
#: writer emits through ``modelcif`` (see ``boltz.data.write.mmcif.to_mmcif``),
#: so ``gemmi.read_structure`` builds a model from it exactly as it does from a
#: real per-walker dump.
GOOD_MMCIF = """data_model
_entry.id model
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_seq_id
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.label_asym_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.label_entity_id
_atom_site.auth_asym_id
_atom_site.auth_comp_id
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . ALA 1 1 ? A 1.000 2.000 3.000 1.000 1 A ALA 0.000 1
ATOM 2 C CA . ALA 1 1 ? A 2.000 3.000 4.000 1.000 1 A ALA 0.000 1
"""

TRUNCATED_MMCIF = "data_model\nloop_\n_atom_site.id\n_atom_site.Cartn_x\n1 'unterminated\n"


def _gemmi_available() -> bool:
    try:
        import gemmi  # noqa: F401, PLC0415
    except ImportError:
        return False
    return True


def _journal_row(
    *,
    mc_step: int,
    replica_idx: int,
    walker_idx: int,
    source: str = "raw",
    log_path_weight: float | None = -1.25,
) -> dict[str, Any]:
    """One ``DepositRecord`` row as ``save_deposit_journal_jsonl`` writes it."""
    return {
        "cv": [0.5, 1.5],
        "sigma": [0.12, 0.12],
        "mc_step": int(mc_step),
        "replica_idx": int(replica_idx),
        "walker_idx": int(walker_idx),
        "path_eps_quadratic": 1.0,
        "path_score_linear": 2.0,
        "path_score_quadratic": 3.0,
        "path_noise_dof": 4.0,
        "explore_bias_kbt": 0.75,
        "bias_scale": 1.0,
        "score_scale": 1.0,
        "noise_scale": 1.0,
        "height_scale_live": 1.0,
        "log_path_weight": log_path_weight,
        "deposit_weight_branch": "path_weight",
        "kernel_bias_kbt": 0.75,
        "multithermal_bias_kbt": None,
        # Audit columns of the removed OPES coordinate steering: journals on
        # disk still carry them, and the reader must keep ignoring them.
        "log_steer_rn": None,
        "opes_steer_lambda": None,
        "source": source,
    }


def _cv_dump_sample(
    *,
    mc_step: int,
    replica_idx: int,
    walker_idx: int,
) -> dict[str, Any]:
    """One ``samples`` entry as ``compute_all_replicas_cv_dump`` writes it."""
    row = {
        "replica_idx": int(replica_idx),
        "walker_idx": int(walker_idx),
        "mc_step": int(mc_step),
        "cv": [0.5, 1.5],
        "explore_bias_kbt": 0.75,
        "log_path_weight": -1.25,
        "replica_score_scale": 1.0,
        "tempering_mode": "score",
        "frozen_bias_kbt": None,
    }
    row.update(dict.fromkeys(PATH_STAT_KEYS, 1.0))
    return row


def _cv_dump_payload(
    *,
    n_samples: int = 4,
    n_replicas: int = 2,
    tempering_mode: str = "score",
) -> dict[str, Any]:
    samples = [
        _cv_dump_sample(
            mc_step=1 + i,
            replica_idx=i % n_replicas,
            walker_idx=i // n_replicas,
        )
        for i in range(n_samples)
    ]
    return {
        "scope": "all_replicas",
        "n_replicas": n_replicas,
        "replica_indices": list(range(n_replicas)),
        "n_samples_pooled": n_samples,
        "tempering_mode": tempering_mode,
        "samples": samples,
        "replica_ladder": [
            {
                "replica_idx": idx,
                "gamma": 1.0 - 0.01 * idx,
                "c": 1.0,
                "bias_scale": 1.0,
                "kbt": 2.4943398,
                "n_walkers": 1,
            }
            for idx in range(n_replicas)
        ],
    }


def _mbar_fes_payload(*, tempering_mode: str = "score") -> dict[str, Any]:
    return {
        "estimator": "mbar",
        "tempering_mode": tempering_mode,
        "normalize_per_replica": True,
        "n_samples": 4,
        "n_total": 4,
        "burnin_fraction": 0.1,
        "cv_index": 0,
        "grid_cv": [0.0, 0.5, 1.0],
        "fes_kbt": [0.0, 1.0, 2.0],
        "fes_kj_mol": [0.0, 2.5, 5.0],
        "effective_sample_size": 3.5,
        "mbar_n_states": 2,
        "mbar_converged": True,
    }


def _occupancy_payload() -> dict[str, Any]:
    return {
        "completed_round": 20,
        "n_bins": 80,
        "grid_min": 0.0,
        "grid_max": 10.0,
        "r0_occupancy": 0.4,
        "all_rung_occupancy": 0.3,
        "n_r0": 40,
        "n_all": 80,
        "r0_threshold": 0.75,
        "frozen": False,
        "update_until": None,
    }


def _summary_payload() -> dict[str, Any]:
    """What ``run_oneopes_study`` writes to ``oneopes_summary.json`` on success.

    Only the keys the run-summary check reads are populated; the real file
    carries the seeds, fingerprint and compute cost as well.
    """
    return {
        "n_replicas": 8,
        "n_rounds": 20,
        "completed_round": 20,
        "replica0_fes": {
            "n_samples": 320,
            "effective_sample_size": 214.7,
            "cv_index": 0,
        },
    }


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _write_snapshot(
    structures_dir: Path,
    *,
    n_walkers: int = 2,
    npz_keys: tuple[str, ...] | None = None,
    metadata_length: int | None = None,
    n_cif: int | None = None,
    cif_text: str = GOOD_MMCIF,
) -> None:
    """Write one ``structures/`` snapshot, optionally broken in one way."""
    structures_dir.mkdir(parents=True, exist_ok=True)
    n_meta = n_walkers if metadata_length is None else int(metadata_length)
    arrays: dict[str, np.ndarray] = {
        "coords": np.zeros((n_walkers, 3, 3), dtype=np.float32),
        "replica_idx": np.zeros(n_meta, dtype=np.int32),
        "walker_idx": np.arange(n_meta, dtype=np.int32),
        "mc_step": np.full(n_meta, SNAPSHOT_STEP, dtype=np.int32),
        "score_scale": np.ones(n_meta, dtype=np.float64),
        "log_path_weight": np.full(n_meta, -1.25, dtype=np.float64),
    }
    if npz_keys is not None:
        arrays = {key: arrays[key] for key in npz_keys}
    np.savez_compressed(structures_dir / "all_walkers.npz", **arrays)
    written = n_walkers if n_cif is None else int(n_cif)
    for walker in range(written):
        (structures_dir / f"r000_w{walker:03d}.cif").write_text(cif_text, encoding="utf-8")


def build_cell(
    tmp_path: Path,
    *,
    target: str = "PF0708",
    method: str = "opes_metad",
    bias_method: str = "opes_metad",
    tempering_mode: str = "score",
    journal_rows: list[dict[str, Any]] | None = None,
    write_journal: bool = True,
    cv_dump: dict[str, Any] | None = None,
    write_cv_dump: bool = True,
    mbar_fes: dict[str, Any] | None = None,
    mbar_fes_name: str | None = None,
    write_mbar_fes: bool = True,
    write_structures: bool = True,
    write_occupancy: bool = True,
    occupancy_text: str | None = None,
    summary: dict[str, Any] | None = None,
    write_summary: bool = True,
    write_cell_meta: bool = True,
    snapshot_kwargs: dict[str, Any] | None = None,
) -> Path:
    """Build one synthetic cell output tree and return its directory."""
    cell_dir = tmp_path / "outputs" / target / method
    checkpoints = cell_dir / "checkpoints"
    generation = checkpoints / GENERATION_NAME
    generation.mkdir(parents=True, exist_ok=True)
    (checkpoints / "LATEST").write_text(GENERATION_NAME + "\n", encoding="utf-8")
    _write_json(
        generation / "manifest.json",
        {"completed_round": SNAPSHOT_STEP, "generation_name": GENERATION_NAME},
    )

    campaign_path = tmp_path / "campaign.yaml"
    campaign_path.write_text(
        yaml.safe_dump(
            {
                "name": f"oneopes_{target}_{method}",
                "bias": {"engine": "torch", "method": bias_method, "kbt": 2.4943398},
                "replicas": {"mode": "mw"},
            },
        ),
        encoding="utf-8",
    )
    if write_cell_meta:
        _write_json(
            cell_dir / "cell_meta.json",
            {
                "target": target,
                "method": method,
                "label": f"{target}:{method}",
                "campaign_yaml": str(campaign_path),
                "n_rounds": 20,
                "status": "done",
            },
        )

    if write_journal:
        rows = journal_rows
        if rows is None:
            rows = [
                _journal_row(mc_step=step, replica_idx=step % 2, walker_idx=0)
                for step in (1, 2, 3, 4)
            ]
        rank_dir = generation / "rank_000"
        rank_dir.mkdir(parents=True, exist_ok=True)
        (rank_dir / "deposit_journal.jsonl").write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
            encoding="utf-8",
        )

    if write_cv_dump:
        payload = cv_dump if cv_dump is not None else _cv_dump_payload(
            tempering_mode=tempering_mode,
        )
        _write_json(generation / "all_replicas_cv_dump.json", payload)

    if write_mbar_fes:
        payload = mbar_fes if mbar_fes is not None else _mbar_fes_payload(
            tempering_mode=tempering_mode,
        )
        name = mbar_fes_name
        if name is None:
            stem = (
                "replica0_reweight_fes"
                if tempering_mode is None
                else f"all_replicas_{tempering_mode}_reweight_fes"
            )
            name = f"{stem}_mbar.json"
        _write_json(generation / name, payload)

    if write_structures:
        _write_snapshot(
            checkpoints / f"step_{SNAPSHOT_STEP:012d}" / "structures",
            **(snapshot_kwargs or {}),
        )

    if write_occupancy:
        if occupancy_text is None:
            _write_json(cell_dir / "occupancy.json", _occupancy_payload())
        else:
            (cell_dir / "occupancy.json").write_text(occupancy_text, encoding="utf-8")

    if write_summary:
        _write_json(
            cell_dir / "oneopes_summary.json",
            summary if summary is not None else _summary_payload(),
        )

    return cell_dir


def _check(report: Any, name: str) -> Any:
    """Return the single :class:`CheckResult` named ``name``."""
    matches = [item for item in report.checks if item.name == name]
    assert len(matches) == 1, f"expected exactly one {name!r} check, got {matches}"
    return matches[0]


def test_correct_tree_passes_every_check(tmp_path: Path) -> None:
    cell_dir = build_cell(tmp_path)
    report = check_cell(cell_dir, options=CheckOptions())
    assert [item.name for item in report.checks] == list(ALL_CHECKS)
    for name in ALL_CHECKS:
        result = _check(report, name)
        assert result.status == STATUS_PASS, f"{name}: {result.reason}"
    assert report.ok
    assert report.target == "PF0708"
    assert report.method == "opes_metad"
    assert report.bias_method == "opes_metad"


def test_missing_cell_directory_reports_every_check_missing(tmp_path: Path) -> None:
    report = check_cell(tmp_path / "outputs" / "PF0708" / "iid", options=CheckOptions())
    assert not report.cell_dir_exists
    for name in ALL_CHECKS:
        result = _check(report, name)
        assert result.status == STATUS_MISSING
        assert "cell output directory does not exist" in result.reason


def test_missing_journal_is_missing_not_malformed(tmp_path: Path) -> None:
    cell_dir = build_cell(tmp_path, write_journal=False)
    report = check_cell(cell_dir, options=CheckOptions())
    result = _check(report, CHECK_JOURNAL)
    assert result.status == STATUS_MISSING
    assert "deposit_journal.jsonl" in result.reason
    assert not report.ok


def test_no_checkpoint_generation_reports_journal_missing(tmp_path: Path) -> None:
    cell_dir = build_cell(tmp_path)
    shutil.rmtree(cell_dir / "checkpoints" / GENERATION_NAME)
    (cell_dir / "checkpoints" / "LATEST").unlink()
    report = check_cell(cell_dir, options=CheckOptions())
    result = _check(report, CHECK_JOURNAL)
    assert result.status == STATUS_MISSING
    assert "no checkpoint generation" in result.reason


def test_journal_live_bank_rows_fail(tmp_path: Path) -> None:
    rows = [
        _journal_row(
            mc_step=step,
            replica_idx=0,
            walker_idx=0,
            source="live_bank",
            log_path_weight=None,
        )
        for step in (1, 2)
    ]
    cell_dir = build_cell(tmp_path, journal_rows=rows)
    report = check_cell(cell_dir, options=CheckOptions())
    result = _check(report, CHECK_JOURNAL)
    assert result.status == STATUS_MALFORMED
    assert "journal_is_live_bank" in result.reason


def test_journal_single_non_raw_source_fails_and_names_row(tmp_path: Path) -> None:
    rows = [
        _journal_row(mc_step=1, replica_idx=0, walker_idx=0),
        _journal_row(mc_step=2, replica_idx=0, walker_idx=0, source="live_bank"),
    ]
    cell_dir = build_cell(tmp_path, journal_rows=rows)
    report = check_cell(cell_dir, options=CheckOptions())
    result = _check(report, CHECK_JOURNAL)
    assert result.status == STATUS_MALFORMED
    assert "source" in result.reason
    assert "row 1" in result.reason
    assert "live_bank" in result.reason


def test_journal_null_log_path_weight_fails_and_names_row(tmp_path: Path) -> None:
    rows = [
        _journal_row(mc_step=1, replica_idx=0, walker_idx=0),
        _journal_row(mc_step=2, replica_idx=0, walker_idx=0),
        _journal_row(mc_step=3, replica_idx=0, walker_idx=0, log_path_weight=None),
    ]
    cell_dir = build_cell(tmp_path, journal_rows=rows)
    report = check_cell(cell_dir, options=CheckOptions())
    result = _check(report, CHECK_JOURNAL)
    assert result.status == STATUS_MALFORMED
    assert "log_path_weight" in result.reason
    assert "row 2" in result.reason


def test_journal_empty_file_is_malformed(tmp_path: Path) -> None:
    cell_dir = build_cell(tmp_path, journal_rows=[])
    report = check_cell(cell_dir, options=CheckOptions())
    result = _check(report, CHECK_JOURNAL)
    assert result.status == STATUS_MALFORMED
    assert "0 rows" in result.reason


def test_journal_row_count_below_threshold_is_malformed(tmp_path: Path) -> None:
    rows = [_journal_row(mc_step=1, replica_idx=0, walker_idx=0)]
    cell_dir = build_cell(tmp_path, journal_rows=rows)
    report = check_cell(cell_dir, options=CheckOptions(min_journal_rows=4))
    result = _check(report, CHECK_JOURNAL)
    assert result.status == STATUS_MALFORMED
    assert "min_journal_rows=4" in result.reason


def test_journal_unparsable_line_is_malformed(tmp_path: Path) -> None:
    cell_dir = build_cell(tmp_path)
    journal = cell_dir / "checkpoints" / GENERATION_NAME / "rank_000" / "deposit_journal.jsonl"
    journal.write_text('{"source": "raw"}\nnot json\n', encoding="utf-8")
    report = check_cell(cell_dir, options=CheckOptions())
    result = _check(report, CHECK_JOURNAL)
    assert result.status == STATUS_MALFORMED
    assert "line 2" in result.reason


def test_missing_cv_dump_is_missing(tmp_path: Path) -> None:
    cell_dir = build_cell(tmp_path, write_cv_dump=False)
    report = check_cell(cell_dir, options=CheckOptions())
    result = _check(report, CHECK_CV_DUMP)
    assert result.status == STATUS_MISSING
    assert "all_replicas_cv_dump.json" in result.reason


@pytest.mark.parametrize("field", PATH_STAT_KEYS)
def test_cv_dump_absent_path_stat_field_names_sample_and_field(
    tmp_path: Path,
    field: str,
) -> None:
    payload = _cv_dump_payload()
    del payload["samples"][2][field]
    cell_dir = build_cell(tmp_path, cv_dump=payload)
    report = check_cell(cell_dir, options=CheckOptions())
    result = _check(report, CHECK_CV_DUMP)
    assert result.status == STATUS_MALFORMED
    assert field in result.reason
    assert "sample 2" in result.reason


def test_cv_dump_null_path_stat_field_names_sample_and_field(tmp_path: Path) -> None:
    payload = _cv_dump_payload()
    payload["samples"][1]["path_score_quadratic"] = None
    cell_dir = build_cell(tmp_path, cv_dump=payload)
    report = check_cell(cell_dir, options=CheckOptions())
    result = _check(report, CHECK_CV_DUMP)
    assert result.status == STATUS_MALFORMED
    assert "path_score_quadratic" in result.reason
    assert "sample 1" in result.reason
    assert "null" in result.reason


def test_cv_dump_without_replica_ladder_fails(tmp_path: Path) -> None:
    payload = _cv_dump_payload()
    payload["replica_ladder"] = None
    cell_dir = build_cell(tmp_path, cv_dump=payload)
    report = check_cell(cell_dir, options=CheckOptions())
    result = _check(report, CHECK_CV_DUMP)
    assert result.status == STATUS_MALFORMED
    assert "replica_ladder" in result.reason


def test_cv_dump_ladder_missing_gamma_fails(tmp_path: Path) -> None:
    payload = _cv_dump_payload()
    del payload["replica_ladder"][1]["gamma"]
    cell_dir = build_cell(tmp_path, cv_dump=payload)
    report = check_cell(cell_dir, options=CheckOptions())
    result = _check(report, CHECK_CV_DUMP)
    assert result.status == STATUS_MALFORMED
    assert "gamma" in result.reason
    assert "replica_ladder entry 1" in result.reason


def test_cv_dump_ladder_missing_a_sampled_replica_fails(tmp_path: Path) -> None:
    payload = _cv_dump_payload()
    payload["replica_ladder"] = payload["replica_ladder"][:1]
    cell_dir = build_cell(tmp_path, cv_dump=payload)
    report = check_cell(cell_dir, options=CheckOptions())
    result = _check(report, CHECK_CV_DUMP)
    assert result.status == STATUS_MALFORMED
    assert "replica_idx" in result.reason
    assert "1" in result.reason


def test_cv_dump_empty_samples_fails(tmp_path: Path) -> None:
    payload = _cv_dump_payload()
    payload["samples"] = []
    cell_dir = build_cell(tmp_path, cv_dump=payload)
    report = check_cell(cell_dir, options=CheckOptions())
    result = _check(report, CHECK_CV_DUMP)
    assert result.status == STATUS_MALFORMED
    assert "min_samples=1" in result.reason


def test_cv_dump_unparsable_json_is_malformed(tmp_path: Path) -> None:
    cell_dir = build_cell(tmp_path)
    dump = cell_dir / "checkpoints" / GENERATION_NAME / "all_replicas_cv_dump.json"
    dump.write_text("{not json", encoding="utf-8")
    report = check_cell(cell_dir, options=CheckOptions())
    result = _check(report, CHECK_CV_DUMP)
    assert result.status == STATUS_MALFORMED
    assert "not valid JSON" in result.reason


def test_missing_mbar_fes_is_missing(tmp_path: Path) -> None:
    cell_dir = build_cell(tmp_path, write_mbar_fes=False)
    report = check_cell(cell_dir, options=CheckOptions())
    result = _check(report, CHECK_MBAR_FES)
    assert result.status == STATUS_MISSING
    assert "reweight_fes_mbar.json" in result.reason


def test_mbar_fes_with_fallback_reason_fails(tmp_path: Path) -> None:
    payload = _mbar_fes_payload()
    payload["estimator"] = "per_replica"
    payload["estimator_fallback_reason"] = "no resolved replica ladder available for MBAR states"
    cell_dir = build_cell(tmp_path, mbar_fes=payload)
    report = check_cell(cell_dir, options=CheckOptions())
    result = _check(report, CHECK_MBAR_FES)
    assert result.status == STATUS_MALFORMED
    assert "estimator_fallback_reason" in result.reason
    assert "no resolved replica ladder" in result.reason


def test_mbar_fes_with_wrong_estimator_stamp_fails(tmp_path: Path) -> None:
    payload = _mbar_fes_payload()
    payload["estimator"] = "opes"
    cell_dir = build_cell(tmp_path, mbar_fes=payload)
    report = check_cell(cell_dir, options=CheckOptions())
    result = _check(report, CHECK_MBAR_FES)
    assert result.status == STATUS_MALFORMED
    assert "estimator" in result.reason
    assert "opes" in result.reason


def test_mbar_fes_filename_inconsistent_with_tempering_mode_fails(tmp_path: Path) -> None:
    cell_dir = build_cell(
        tmp_path,
        mbar_fes=_mbar_fes_payload(tempering_mode="score"),
        mbar_fes_name="all_replicas_mw_reweight_fes_mbar.json",
    )
    report = check_cell(cell_dir, options=CheckOptions())
    result = _check(report, CHECK_MBAR_FES)
    assert result.status == STATUS_MALFORMED
    assert "all_replicas_mw_reweight_fes_mbar.json" in result.reason
    assert "all_replicas_score_reweight_fes_mbar.json" in result.reason


def test_mbar_fes_without_surface_fails(tmp_path: Path) -> None:
    payload = _mbar_fes_payload()
    del payload["fes_kbt"]
    cell_dir = build_cell(tmp_path, mbar_fes=payload)
    report = check_cell(cell_dir, options=CheckOptions())
    result = _check(report, CHECK_MBAR_FES)
    assert result.status == STATUS_MALFORMED
    assert "fes_kbt" in result.reason


def test_unbiased_arm_mbar_fes_uses_mw_filename(tmp_path: Path) -> None:
    cell_dir = build_cell(
        tmp_path,
        method="iid",
        bias_method="none",
        tempering_mode="mw",
    )
    report = check_cell(cell_dir, options=CheckOptions())
    assert _check(report, CHECK_MBAR_FES).status == STATUS_PASS


def test_missing_structures_snapshot_is_missing(tmp_path: Path) -> None:
    cell_dir = build_cell(tmp_path, write_structures=False)
    report = check_cell(cell_dir, options=CheckOptions())
    result = _check(report, CHECK_STRUCTURES)
    assert result.status == STATUS_MISSING
    assert "structures" in result.reason


def test_structures_snapshot_without_npz_is_missing(tmp_path: Path) -> None:
    cell_dir = build_cell(tmp_path)
    npz = cell_dir / "checkpoints" / f"step_{SNAPSHOT_STEP:012d}" / "structures" / "all_walkers.npz"
    npz.unlink()
    report = check_cell(cell_dir, options=CheckOptions())
    result = _check(report, CHECK_STRUCTURES)
    assert result.status == STATUS_MISSING
    assert "all_walkers.npz" in result.reason


def test_structures_npz_missing_key_is_malformed(tmp_path: Path) -> None:
    cell_dir = build_cell(
        tmp_path,
        snapshot_kwargs={
            "npz_keys": ("coords", "replica_idx", "walker_idx", "mc_step", "score_scale"),
        },
    )
    report = check_cell(cell_dir, options=CheckOptions())
    result = _check(report, CHECK_STRUCTURES)
    assert result.status == STATUS_MALFORMED
    assert "log_path_weight" in result.reason


def test_structures_npz_metadata_length_mismatch_names_array(tmp_path: Path) -> None:
    cell_dir = build_cell(
        tmp_path,
        snapshot_kwargs={"n_walkers": 4, "metadata_length": 3, "n_cif": 4},
    )
    report = check_cell(cell_dir, options=CheckOptions())
    result = _check(report, CHECK_STRUCTURES)
    assert result.status == STATUS_MALFORMED
    assert "replica_idx" in result.reason
    assert "3" in result.reason
    assert "4" in result.reason


def test_structures_missing_mmcif_is_malformed(tmp_path: Path) -> None:
    cell_dir = build_cell(
        tmp_path,
        snapshot_kwargs={"n_walkers": 3, "n_cif": 2},
    )
    report = check_cell(cell_dir, options=CheckOptions())
    result = _check(report, CHECK_STRUCTURES)
    assert result.status == STATUS_MALFORMED
    assert "r000_w002.cif" in result.reason


@pytest.mark.skipif(not _gemmi_available(), reason="gemmi not installed")
def test_structures_unparsable_mmcif_is_malformed(tmp_path: Path) -> None:
    cell_dir = build_cell(tmp_path, snapshot_kwargs={"cif_text": TRUNCATED_MMCIF})
    report = check_cell(cell_dir, options=CheckOptions())
    result = _check(report, CHECK_STRUCTURES)
    assert result.status == STATUS_MALFORMED
    assert "r000_w000.cif" in result.reason
    assert "gemmi" in result.reason


@pytest.mark.skipif(not _gemmi_available(), reason="gemmi not installed")
def test_structures_atomless_mmcif_is_malformed(tmp_path: Path) -> None:
    header_only = "\n".join(GOOD_MMCIF.splitlines()[:-2]) + "\n"
    cell_dir = build_cell(tmp_path, snapshot_kwargs={"cif_text": header_only})
    report = check_cell(cell_dir, options=CheckOptions())
    result = _check(report, CHECK_STRUCTURES)
    assert result.status == STATUS_MALFORMED
    assert "no atoms" in result.reason


def test_npz_checks_still_run_when_gemmi_is_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import check_ablation_artifacts as checker

    monkeypatch.setattr(checker, "_import_gemmi", lambda: None)
    cell_dir = build_cell(
        tmp_path,
        snapshot_kwargs={
            "n_walkers": 4,
            "metadata_length": 3,
            "n_cif": 4,
            "cif_text": TRUNCATED_MMCIF,
        },
    )
    report = check_cell(cell_dir, options=CheckOptions())
    result = _check(report, CHECK_STRUCTURES)
    assert result.status == STATUS_MALFORMED
    assert "replica_idx" in result.reason


def test_absent_gemmi_skips_only_the_cif_parse_subcheck(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import check_ablation_artifacts as checker

    monkeypatch.setattr(checker, "_import_gemmi", lambda: None)
    cell_dir = build_cell(tmp_path, snapshot_kwargs={"cif_text": TRUNCATED_MMCIF})
    report = check_cell(cell_dir, options=CheckOptions())
    result = _check(report, CHECK_STRUCTURES)
    assert result.status == STATUS_PASS
    assert result.skipped_subchecks == ("mmcif_parse",)


def test_require_gemmi_turns_an_absent_gemmi_into_a_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import check_ablation_artifacts as checker

    monkeypatch.setattr(checker, "_import_gemmi", lambda: None)
    cell_dir = build_cell(tmp_path)
    report = check_cell(cell_dir, options=CheckOptions(require_gemmi=True))
    result = _check(report, CHECK_STRUCTURES)
    assert result.status == STATUS_MALFORMED
    assert "gemmi" in result.reason


def test_structures_check_accepts_the_real_writer_output(tmp_path: Path) -> None:
    """Cross-check the synthetic fixtures against ``write_all_walker_snapshot``.

    Everything else in this file hand-rolls the artifact, which is what makes
    the checker testable without a run -- but it also means the fixtures could
    drift from the writer. This one calls the production writer on a tiny
    topology so the npz keys, the ``r<NNN>_w<NNN>.cif`` naming and the mmCIF
    flavour all come from the real code path.
    """
    pytest.importorskip("gemmi")
    from tps_cofolding.evaluation.tps.structure_dump import write_all_walker_snapshot
    from tps_cofolding.io.all_atom_topology import AllAtomTopology

    topology = AllAtomTopology(
        atom_keys=(("A", 1, "N"), ("A", 1, "CA"), ("A", 1, "C")),
        atomic_numbers=np.array([7, 6, 6], dtype=np.int64),
        heavy_atom_mask=np.ones(3, dtype=bool),
        parent_heavy_index=np.arange(3, dtype=np.int64),
        heavy_to_all_index=np.arange(3, dtype=np.int64),
        residue_names={("A", 1): "ALA"},
    )
    n_walkers = 3
    cell_dir = build_cell(tmp_path, write_structures=False)
    structures = cell_dir / "checkpoints" / f"step_{SNAPSHOT_STEP:012d}" / STRUCTURES_DIRNAME
    write_all_walker_snapshot(
        structures,
        coords=np.arange(n_walkers * 3 * 3, dtype=np.float64).reshape(n_walkers, 3, 3),
        replica_idx=np.zeros(n_walkers, dtype=np.int32),
        walker_idx=np.arange(n_walkers, dtype=np.int32),
        mc_step=np.full(n_walkers, SNAPSHOT_STEP, dtype=np.int32),
        score_scale=np.ones(n_walkers, dtype=np.float64),
        log_path_weight=np.full(n_walkers, -1.25, dtype=np.float64),
        formats=("npz", "mmcif"),
        topology=topology,
        n_struct=3,
    )

    report = check_cell(cell_dir, options=CheckOptions(require_gemmi=True))
    result = _check(report, CHECK_STRUCTURES)
    assert result.status == STATUS_PASS, result.reason
    assert result.detail["n_walkers"] == n_walkers


def test_writer_refuses_a_repeated_replica_walker_pair(tmp_path: Path) -> None:
    """The checker already flags this; the writer must not create it.

    The pair names the mmCIF file, so a repeat overwrites one walker's structure
    with another's while the npz still reports both rows.
    """
    from tps_cofolding.evaluation.tps.structure_dump import write_all_walker_snapshot

    n_walkers = 3
    with pytest.raises(ValueError, match=r"repeat"):
        write_all_walker_snapshot(
            tmp_path / "structures",
            coords=np.zeros((n_walkers, 3, 3), dtype=np.float64),
            replica_idx=np.zeros(n_walkers, dtype=np.int32),
            walker_idx=np.array([0, 1, 1], dtype=np.int32),
            mc_step=np.full(n_walkers, SNAPSHOT_STEP, dtype=np.int32),
            score_scale=np.ones(n_walkers, dtype=np.float64),
            log_path_weight=np.zeros(n_walkers, dtype=np.float64),
            formats=("npz",),
        )


def test_missing_occupancy_is_missing(tmp_path: Path) -> None:
    cell_dir = build_cell(tmp_path, write_occupancy=False)
    report = check_cell(cell_dir, options=CheckOptions())
    result = _check(report, CHECK_OCCUPANCY)
    assert result.status == STATUS_MISSING
    assert "occupancy.json" in result.reason


def test_occupancy_unparsable_json_is_malformed(tmp_path: Path) -> None:
    cell_dir = build_cell(tmp_path, occupancy_text="{broken")
    report = check_cell(cell_dir, options=CheckOptions())
    result = _check(report, CHECK_OCCUPANCY)
    assert result.status == STATUS_MALFORMED
    assert "not valid JSON" in result.reason


def test_occupancy_without_required_key_is_malformed(tmp_path: Path) -> None:
    payload = _occupancy_payload()
    del payload["r0_occupancy"]
    cell_dir = build_cell(tmp_path, occupancy_text=json.dumps(payload))
    report = check_cell(cell_dir, options=CheckOptions())
    result = _check(report, CHECK_OCCUPANCY)
    assert result.status == STATUS_MALFORMED
    assert "r0_occupancy" in result.reason


def test_occupancy_found_in_checkpoint_when_run_root_copy_is_absent(tmp_path: Path) -> None:
    cell_dir = build_cell(tmp_path, write_occupancy=False)
    _write_json(
        cell_dir / "checkpoints" / GENERATION_NAME / "occupancy.json",
        _occupancy_payload(),
    )
    report = check_cell(cell_dir, options=CheckOptions())
    assert _check(report, CHECK_OCCUPANCY).status == STATUS_PASS


def test_cv_dump_found_at_run_root_when_checkpoint_copy_is_absent(tmp_path: Path) -> None:
    cell_dir = build_cell(tmp_path, write_cv_dump=False)
    _write_json(cell_dir / "all_replicas_cv_dump.json", _cv_dump_payload())
    report = check_cell(cell_dir, options=CheckOptions())
    assert _check(report, CHECK_CV_DUMP).status == STATUS_PASS


def test_missing_run_summary_is_missing(tmp_path: Path) -> None:
    cell_dir = build_cell(tmp_path, write_summary=False)
    result = _check(check_cell(cell_dir, options=CheckOptions()), CHECK_RUN_SUMMARY)
    assert result.status == STATUS_MISSING
    assert "oneopes_summary.json" in result.reason


def test_recorded_fes_failure_fails_the_cell(tmp_path: Path) -> None:
    """A run that swallowed its own FES write must not read as a clean cell.

    Every other check looks at files the run did produce, so a cell whose FES
    writer raised looks fine everywhere except here.
    """
    summary = _summary_payload()
    summary.pop("replica0_fes")
    summary["fes_failure"] = "NameError: name 'state' is not defined"
    cell_dir = build_cell(tmp_path, summary=summary)
    report = check_cell(cell_dir, options=CheckOptions())
    result = _check(report, CHECK_RUN_SUMMARY)
    assert result.status == STATUS_MALFORMED
    assert "NameError" in result.reason
    assert not report.ok


def test_summary_reporting_neither_an_fes_nor_a_failure_is_malformed(
    tmp_path: Path,
) -> None:
    """Silence is the failure mode this check exists to catch."""
    summary = _summary_payload()
    summary.pop("replica0_fes")
    cell_dir = build_cell(tmp_path, summary=summary)
    result = _check(check_cell(cell_dir, options=CheckOptions()), CHECK_RUN_SUMMARY)
    assert result.status == STATUS_MALFORMED
    assert "replica0_fes" in result.reason


def test_run_summary_unparsable_json_is_malformed(tmp_path: Path) -> None:
    cell_dir = build_cell(tmp_path)
    (cell_dir / "oneopes_summary.json").write_text("{ not json", encoding="utf-8")
    result = _check(check_cell(cell_dir, options=CheckOptions()), CHECK_RUN_SUMMARY)
    assert result.status == STATUS_MALFORMED


def test_unbiased_arm_marks_journal_not_applicable(tmp_path: Path) -> None:
    cell_dir = build_cell(
        tmp_path,
        method="iid",
        bias_method="none",
        tempering_mode="mw",
        write_journal=False,
    )
    report = check_cell(cell_dir, options=CheckOptions())
    result = _check(report, CHECK_JOURNAL)
    assert result.status == STATUS_NOT_APPLICABLE
    assert "bias.method='none'" in result.reason
    assert report.ok
    for name in (CHECK_CV_DUMP, CHECK_MBAR_FES, CHECK_STRUCTURES, CHECK_OCCUPANCY):
        assert _check(report, name).status == STATUS_PASS, name


def test_unbiased_arm_with_an_unexpected_journal_fails(tmp_path: Path) -> None:
    cell_dir = build_cell(
        tmp_path,
        method="iid",
        bias_method="none",
        tempering_mode="mw",
        write_journal=True,
    )
    report = check_cell(cell_dir, options=CheckOptions())
    result = _check(report, CHECK_JOURNAL)
    assert result.status == STATUS_MALFORMED
    assert "bias.method='none'" in result.reason
    assert not report.ok


def test_unknown_bias_method_keeps_the_journal_check_active(tmp_path: Path) -> None:
    cell_dir = build_cell(tmp_path, write_cell_meta=False, write_journal=False)
    report = check_cell(cell_dir, options=CheckOptions())
    assert report.bias_method is None
    result = _check(report, CHECK_JOURNAL)
    assert result.status == STATUS_MISSING


def test_bias_method_option_overrides_cell_metadata(tmp_path: Path) -> None:
    cell_dir = build_cell(tmp_path, write_cell_meta=False, write_journal=False)
    report = check_cell(cell_dir, options=CheckOptions(bias_method="none"))
    assert report.bias_method == "none"
    assert _check(report, CHECK_JOURNAL).status == STATUS_NOT_APPLICABLE


def test_cli_returns_zero_for_a_correct_tree(tmp_path: Path, capsys: Any) -> None:
    cell_dir = build_cell(tmp_path)
    assert main(["--cell-dir", str(cell_dir)]) == 0
    out = capsys.readouterr().out
    assert "PASS" in out
    assert CHECK_JOURNAL in out


def test_cli_returns_nonzero_and_prints_the_reason_on_failure(
    tmp_path: Path,
    capsys: Any,
) -> None:
    cell_dir = build_cell(tmp_path, write_occupancy=False)
    assert main(["--cell-dir", str(cell_dir)]) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out
    assert "occupancy.json" in out


def test_cli_json_report_records_every_cell_and_check(tmp_path: Path) -> None:
    good = build_cell(tmp_path / "a")
    bad = build_cell(tmp_path / "b", method="opes_explore", write_cv_dump=False)
    out_json = tmp_path / "report.json"
    code = main(
        [
            "--cell-dir",
            str(good),
            "--cell-dir",
            str(bad),
            "--json",
            str(out_json),
        ],
    )
    assert code == 1
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["n_cells"] == 2
    assert payload["n_cells_failed"] == 1
    assert payload["exit_code"] == 1
    by_method = {cell["method"]: cell for cell in payload["cells"]}
    assert by_method["opes_metad"]["ok"] is True
    assert by_method["opes_explore"]["ok"] is False
    statuses = {
        item["name"]: item["status"] for item in by_method["opes_explore"]["checks"]
    }
    assert statuses[CHECK_CV_DUMP] == STATUS_MISSING
    assert set(statuses) == set(ALL_CHECKS)


def test_cli_enumerates_cells_from_the_ablation_matrix(tmp_path: Path) -> None:
    build_cell(tmp_path, target="PF0708", method="opes_metad")
    out_json = tmp_path / "report.json"
    code = main(
        [
            "--root",
            str(tmp_path / "outputs"),
            "--target",
            "PF0708",
            "--method",
            "opes_metad",
            "--method",
            "opes_explore",
            "--json",
            str(out_json),
        ],
    )
    assert code == 1
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    by_method = {cell["method"]: cell for cell in payload["cells"]}
    assert set(by_method) == {"opes_metad", "opes_explore"}
    assert by_method["opes_metad"]["ok"] is True
    assert by_method["opes_explore"]["cell_dir_exists"] is False


def test_cli_rejects_an_unknown_target(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["--root", str(tmp_path), "--target", "not_a_target"])


def test_cli_requires_a_cell_selection(tmp_path: Path) -> None:
    del tmp_path
    with pytest.raises(SystemExit):
        main([])
