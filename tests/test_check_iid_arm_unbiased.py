"""Tests for the IID-arm unbiasedness driver.

The statistics live in ``tps_cofolding.evaluation.tps.iid_validation`` and are
tested in ``test_iid_validation.py``. What is exercised here is the plumbing
that turns two real runs into that comparison: locating a checkpoint, reading
per-sample CVs out of it, refusing a tempered arm, and aligning the arm's CV
columns against the reference sampler's by name rather than by position.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from check_iid_arm_unbiased import (
    NamedSamples,
    align_on_common_names,
    main,
    read_arm_samples,
    read_reference_samples,
    read_stored_cv_names,
    resolve_checkpoint_step_dir,
    verdict_payload,
)
from tps_cofolding.evaluation.tps.iid_validation import compare_marginals

STORED = ("ligand_rmsd", "ligand_pocket_dist", "ligand_contacts")


def _normal(n: int, *, cols: int, seed: int, shift: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(loc=shift, scale=1.0, size=(n, cols))


def _write_run(
    root,
    *,
    cvs: np.ndarray,
    stored: tuple[str, ...] = STORED,
    score_scale: float | None = 1.0,
    step: int = 20,
    pointer: bool = True,
    sample_key: str = "all_replica_samples",
):
    """Lay out a minimal OneOPES run directory the reader can consume."""
    step_dir = root / "checkpoints" / f"step_{step:012d}-deadbeef"
    (step_dir / "rank_000").mkdir(parents=True)
    (step_dir / "replica0_cv_dump.json").write_text(
        json.dumps({"stored_cv_names": list(stored), "dump_cvs": list(stored)}),
        encoding="utf-8",
    )
    rows = []
    for index, row in enumerate(np.asarray(cvs, dtype=np.float64)):
        sample = {"mc_step": index, "cv": [float(v) for v in row], "explore_bias_kbt": 0.0}
        if score_scale is not None:
            sample["replica_score_scale"] = float(score_scale)
        rows.append(sample)
    torch.save({sample_key: rows}, step_dir / "rank_000" / "state.pt")
    if pointer:
        (root / "checkpoints" / "LATEST").write_text(step_dir.name, encoding="utf-8")
    return step_dir


def _write_reference(root, *, cvs: np.ndarray, names: tuple[str, ...]):
    root.mkdir(parents=True, exist_ok=True)
    np.save(root / "cv_samples.npy", np.asarray(cvs, dtype=np.float64))
    (root / "iid_cv_summary.json").write_text(
        json.dumps({"cv_names": list(names)}), encoding="utf-8"
    )
    return root


def test_the_latest_pointer_selects_the_checkpoint(tmp_path):
    step_dir = _write_run(tmp_path, cvs=_normal(40, cols=3, seed=0), step=250)
    assert resolve_checkpoint_step_dir(tmp_path) == step_dir


def test_the_newest_step_is_used_when_no_pointer_exists(tmp_path):
    _write_run(tmp_path, cvs=_normal(40, cols=3, seed=0), step=10, pointer=False)
    newest = _write_run(tmp_path, cvs=_normal(40, cols=3, seed=1), step=2000, pointer=False)
    assert resolve_checkpoint_step_dir(tmp_path) == newest


def test_a_run_with_no_checkpoints_is_an_error_not_an_empty_result(tmp_path):
    (tmp_path / "checkpoints").mkdir()
    with pytest.raises(FileNotFoundError, match="no checkpoint"):
        resolve_checkpoint_step_dir(tmp_path)


def test_stored_cv_names_come_from_the_dump_sidecar(tmp_path):
    step_dir = _write_run(tmp_path, cvs=_normal(40, cols=3, seed=0))
    assert read_stored_cv_names(step_dir) == STORED


def test_arm_samples_round_trip_through_the_checkpoint(tmp_path):
    cvs = _normal(40, cols=3, seed=3)
    _write_run(tmp_path, cvs=cvs)
    arm = read_arm_samples(tmp_path)
    assert arm.names == STORED
    np.testing.assert_allclose(arm.values, cvs)


def test_replica0_samples_are_read_when_the_pooled_list_is_absent(tmp_path):
    cvs = _normal(40, cols=3, seed=4)
    _write_run(tmp_path, cvs=cvs, sample_key="replica0_samples")
    np.testing.assert_allclose(read_arm_samples(tmp_path).values, cvs)


def test_a_tempered_arm_is_refused_rather_than_compared(tmp_path):
    _write_run(tmp_path, cvs=_normal(40, cols=3, seed=5), score_scale=0.7)
    with pytest.raises(ValueError, match="score_scale"):
        read_arm_samples(tmp_path)


def test_a_tempered_arm_can_be_read_when_the_check_is_waived(tmp_path):
    _write_run(tmp_path, cvs=_normal(40, cols=3, seed=5), score_scale=0.7)
    assert read_arm_samples(tmp_path, require_untempered=False).values.shape == (40, 3)


def test_a_missing_score_scale_reads_as_the_untempered_default(tmp_path):
    """``_sample_fields`` omits the key when it is None, which means gamma = 1."""
    _write_run(tmp_path, cvs=_normal(40, cols=3, seed=6), score_scale=None)
    assert read_arm_samples(tmp_path).values.shape == (40, 3)


def test_a_cv_width_that_disagrees_with_the_stored_names_is_an_error(tmp_path):
    _write_run(tmp_path, cvs=_normal(40, cols=2, seed=7))
    with pytest.raises(ValueError, match="CV column"):
        read_arm_samples(tmp_path)


def test_the_reference_directory_supplies_its_own_cv_names(tmp_path):
    cvs = _normal(50, cols=2, seed=8)
    _write_reference(tmp_path / "ref", cvs=cvs, names=STORED[:2])
    reference = read_reference_samples(tmp_path / "ref")
    assert reference.names == STORED[:2]
    np.testing.assert_allclose(reference.values, cvs)


def test_a_bare_npy_reference_requires_explicit_names(tmp_path):
    np.save(tmp_path / "rmsd_by_state.npy", _normal(50, cols=2, seed=9))
    with pytest.raises(ValueError, match="--reference-names"):
        read_reference_samples(tmp_path / "rmsd_by_state.npy")
    named = read_reference_samples(
        tmp_path / "rmsd_by_state.npy",
        reference_names=("rmsd_to_state1", "rmsd_to_state2"),
    )
    assert named.names == ("rmsd_to_state1", "rmsd_to_state2")


def test_alignment_matches_columns_by_name_not_position(tmp_path):
    """The arm stores CVs in dump order; the reference need not agree."""
    arm = NamedSamples(names=STORED, values=np.arange(12, dtype=np.float64).reshape(4, 3))
    reference = NamedSamples(
        names=("ligand_contacts", "ligand_rmsd"),
        values=np.array([[2.0, 0.0], [5.0, 3.0]]),
    )
    names, arm_cols, ref_cols = align_on_common_names(arm, reference)
    assert names == ("ligand_contacts", "ligand_rmsd")
    np.testing.assert_allclose(arm_cols[:2], reference.values)
    np.testing.assert_allclose(ref_cols, reference.values)


def test_a_reference_cv_the_arm_never_stored_is_an_error(tmp_path):
    arm = NamedSamples(names=STORED[:1], values=np.zeros((4, 1)))
    reference = NamedSamples(names=("unheard_of",), values=np.zeros((4, 1)))
    with pytest.raises(ValueError, match="unheard_of"):
        align_on_common_names(arm, reference)


def test_the_payload_records_the_uncovered_marginals(tmp_path):
    """A pass on two of six CVs is not a pass on six; the gap must be visible."""
    verdict = compare_marginals(
        _normal(60, cols=2, seed=10),
        _normal(60, cols=2, seed=11),
        cv_names=STORED[:2],
    )
    payload = verdict_payload(
        verdict,
        compared_cv_names=STORED[:2],
        uncovered_cv_names=(STORED[2],),
        arm_dir="arm",
        reference="ref",
    )
    assert payload["uncovered_cv_names"] == [STORED[2]]
    assert payload["agrees"] is True
    assert len(payload["comparisons"]) == 2
    assert payload["worst_detectable_shift"] > 0.0


def test_an_agreeing_arm_exits_zero(tmp_path, capsys):
    _write_run(tmp_path / "arm", cvs=_normal(400, cols=3, seed=12))
    _write_reference(tmp_path / "ref", cvs=_normal(400, cols=3, seed=13), names=STORED)
    code = main(
        [
            "--arm",
            str(tmp_path / "arm"),
            "--reference",
            str(tmp_path / "ref"),
            "--report",
            str(tmp_path / "iid_validation.json"),
        ]
    )
    assert code == 0
    payload = json.loads((tmp_path / "iid_validation.json").read_text(encoding="utf-8"))
    assert payload["agrees"] is True
    assert "ligand_rmsd" in capsys.readouterr().out


def test_a_shifted_arm_exits_nonzero(tmp_path):
    """A half-sigma bias on one CV is what a subtly still-biased arm looks like."""
    _write_run(tmp_path / "arm", cvs=_normal(400, cols=3, seed=14, shift=0.5))
    _write_reference(tmp_path / "ref", cvs=_normal(400, cols=3, seed=15), names=STORED)
    code = main(
        [
            "--arm",
            str(tmp_path / "arm"),
            "--reference",
            str(tmp_path / "ref"),
            "--report",
            str(tmp_path / "iid_validation.json"),
        ]
    )
    assert code == 1
    payload = json.loads((tmp_path / "iid_validation.json").read_text(encoding="utf-8"))
    assert payload["agrees"] is False
    assert set(payload["failing_cv_names"]) == set(STORED)
