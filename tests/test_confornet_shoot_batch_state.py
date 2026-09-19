"""Tests for autonomous ConforNet SHOOT_BATCH resume/state helpers."""

from __future__ import annotations

from pathlib import Path

from confornet_shoot_batch_state import (
    campaign_key,
    certified_shoot_batch_for_target,
    completed_targets,
    filter_batches,
    known_oom_batches,
    promote_target_certification,
    update_target_state,
)


def test_completed_targets_reads_passing_summary_rows(tmp_path: Path) -> None:
    csv_path = tmp_path / "summary.csv"
    csv_path.write_text(
        "target,shoot_batch,peak_alloc_gib,gpu_busy_fraction,wall_ms_per_round,util_gate_pass,notes\n"
        "PF0708,32,20.1,0.95,120000,true,ok\n"
        "OCC_13226,,,,,false,oom ladder\n",
        encoding="utf-8",
    )
    assert completed_targets(csv_path) == {campaign_key("PF0708", "composite_metad")}


def test_completed_targets_per_method(tmp_path: Path) -> None:
    csv_path = tmp_path / "summary.csv"
    csv_path.write_text(
        "target,method,shoot_batch,peak_alloc_gib,gpu_busy_fraction,wall_ms_per_round,util_gate_pass,notes\n"
        "PF0708,iid,64,20.1,0.95,120000,true,ok\n"
        "PF0708,opes_metad,,,,,false,pending\n",
        encoding="utf-8",
    )
    assert completed_targets(csv_path) == {campaign_key("PF0708", "iid")}


def test_known_oom_batches_from_logs(tmp_path: Path) -> None:
    (tmp_path / "PF0708_batch_148.log").write_text(
        "torch.OutOfMemoryError: CUDA out of memory\n", encoding="utf-8"
    )
    (tmp_path / "PF0708_batch_32.log").write_text("round ok\n", encoding="utf-8")
    assert known_oom_batches(tmp_path, "PF0708") == {148}


def test_known_oom_batches_method_scoped(tmp_path: Path) -> None:
    (tmp_path / "PF0708_iid_batch_128.log").write_text("CUDA out of memory\n", encoding="utf-8")
    (tmp_path / "PF0708_opes_metad_batch_128.log").write_text("ok\n", encoding="utf-8")
    assert known_oom_batches(tmp_path, "PF0708", "iid") == {128}


def test_filter_batches_descending_without_oom_and_skip() -> None:
    batches = filter_batches(
        [148, 128, 96, 74, 64, 32],
        skip_batches={148},
        oom_batches={128, 96},
    )
    assert batches == [74, 64, 32]


def test_update_target_state_merges() -> None:
    state = update_target_state({}, "PF0708", phase="gate", shoot_batch=32, result="pass")
    assert state["targets"]["PF0708"]["shoot_batch"] == 32


def test_certified_shoot_batch_from_target_sweep_json(tmp_path: Path) -> None:
    report_root = tmp_path / "profile"
    target_dir = report_root / "PF0708"
    target_dir.mkdir(parents=True)
    (target_dir / "shoot_batch_sweep.json").write_text(
        '[{"shoot_batch": 32, "gpu_busy_fraction": 1.0}]\n',
        encoding="utf-8",
    )
    csv_path = tmp_path / "summary.csv"
    csv_path.write_text("target,shoot_batch,util_gate_pass\n", encoding="utf-8")
    assert (
        certified_shoot_batch_for_target(
            "PF0708",
            report_root=report_root,
            summary_csv=csv_path,
        )
        == 32
    )


def test_certified_shoot_batch_from_any_passing_summary_row(tmp_path: Path) -> None:
    report_root = tmp_path / "profile"
    csv_path = tmp_path / "summary.csv"
    csv_path.write_text(
        "target,method,shoot_batch,util_gate_pass,notes\n"
        "PF0708,iid,32,true,gate ok\n",
        encoding="utf-8",
    )
    assert (
        certified_shoot_batch_for_target(
            "PF0708",
            report_root=report_root,
            summary_csv=csv_path,
        )
        == 32
    )


def test_certified_shoot_batch_none_when_only_failures(tmp_path: Path) -> None:
    report_root = tmp_path / "profile"
    csv_path = tmp_path / "summary.csv"
    csv_path.write_text(
        "target,method,shoot_batch,util_gate_pass,notes\n"
        "PF0708,iid,32,false,gate fail\n",
        encoding="utf-8",
    )
    assert (
        certified_shoot_batch_for_target(
            "PF0708",
            report_root=report_root,
            summary_csv=csv_path,
        )
        is None
    )


def test_promote_target_certification_writes_target_level_sweep(tmp_path: Path) -> None:
    report_root = tmp_path / "profile"
    method_dir = report_root / "PF0708" / "iid"
    method_dir.mkdir(parents=True)
    promote_target_certification(
        report_root,
        "PF0708",
        32,
        {"shoot_batch": 32, "gpu_busy_fraction": 1.0},
    )
    payload = (report_root / "PF0708" / "shoot_batch_sweep.json").read_text(
        encoding="utf-8"
    )
    assert '"shoot_batch": 32' in payload
