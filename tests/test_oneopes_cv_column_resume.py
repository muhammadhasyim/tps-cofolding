"""Resume with a changed ``dump_cv_names``: stored CV columns are matched by name, NaN where a column was not computed."""

from __future__ import annotations

import math

import numpy as np
import torch

from tests.test_oneopes_checkpoint_manager import _make_run_state
from tps_cofolding.evaluation.tps.oneopes_checkpoint import (
    align_run_state_cv_columns,
    pack_run_state_payload,
    unpack_run_state_payload,
)
from tps_cofolding.evaluation.tps.oneopes_cv_dump import stored_replica0_cv_names
from tps_cofolding.evaluation.tps.oneopes_fes import Replica0Sample, ReplicaCVSample, samples_to_arrays

BIAS = ("rmsd_to_apo", "rg")
OLD = stored_replica0_cv_names(BIAS, (), ("rmsd_to_apo", "rg", "rmsd_to_holo"))
NEW = stored_replica0_cv_names(BIAS, (), ("rmsd_to_apo", "rg", "rmsd_to_holo", "rmsd_to_gtp_form", "rmsd_to_gdp_form"))


def _state_with_cvs(cv, committed):
    state = _make_run_state()
    state.replica0_samples = [Replica0Sample(mc_step=k, cv=tuple(cv), explore_bias_kbt=0.1) for k in (1, 2)]
    state.all_replica_samples = [
        ReplicaCVSample(replica_idx=r, mc_step=k, cv=tuple(cv), explore_bias_kbt=0.1) for k in (1, 2) for r in (0, 1)
    ]
    for rep in state.replicas:
        rep.cv_committed = committed
    return state


def test_layouts():
    assert OLD == ["rmsd_to_apo", "rg", "rmsd_to_holo"]
    assert NEW == ["rmsd_to_apo", "rg", "rmsd_to_holo", "rmsd_to_gtp_form", "rmsd_to_gdp_form"]


def test_added_dump_cvs_are_nan_before_the_resume():
    state = _state_with_cvs((0.2, 2.14, 0.6), [0.2, 2.14, 0.6])
    out, stats = align_run_state_cv_columns(state, old_names=OLD, new_names=NEW)
    assert stats["changed"] and stats["added"] == ["rmsd_to_gtp_form", "rmsd_to_gdp_form"] and stats["dropped"] == []
    assert stats["samples"] == len(state.replica0_samples) + len(state.all_replica_samples)
    for row in [*out.replica0_samples, *out.all_replica_samples]:
        assert row.cv[:3] == (0.2, 2.14, 0.6) and len(row.cv) == 5 and all(math.isnan(v) for v in row.cv[3:])
    for rep in out.replicas:
        assert rep.cv_committed[:3] == [0.2, 2.14, 0.6] and len(rep.cv_committed) == 5
    # the input is untouched and the result stacks with rows written after the resume
    assert all(len(r.cv) == 3 for r in state.replica0_samples)
    new_row = Replica0Sample(mc_step=3, cv=(0.3, 2.15, 0.7, 3.5, 0.4), explore_bias_kbt=0.0)
    _, cv, _ = samples_to_arrays([*out.replica0_samples, new_row])
    assert cv.shape == (3, 5) and np.isfinite(cv[-1]).all() and np.isnan(cv[:2, 3:]).all()


def test_aux_columns_stay_after_the_dump_columns():
    old = stored_replica0_cv_names(BIAS, ("aux_a", "aux_b"), ("rmsd_to_apo", "rg", "rmsd_to_holo"))
    new = stored_replica0_cv_names(BIAS, ("aux_a", "aux_b"), ("rmsd_to_apo", "rg", "rmsd_to_holo", "rmsd_to_gtp_form"))
    assert old == ["rmsd_to_apo", "rg", "rmsd_to_holo", "aux_a", "aux_b"]
    assert new == ["rmsd_to_apo", "rg", "rmsd_to_holo", "rmsd_to_gtp_form", "aux_a", "aux_b"]
    out, _ = align_run_state_cv_columns(_state_with_cvs((1.0, 2.0, 3.0, 4.0, 5.0), (1.0, 2.0, 3.0, 4.0, 5.0)), old_names=old, new_names=new)
    row = out.replica0_samples[0].cv
    assert row[:3] == (1.0, 2.0, 3.0) and math.isnan(row[3]) and row[4:] == (4.0, 5.0)


def test_dropped_column_is_removed_and_equal_layouts_are_a_no_op():
    state = _state_with_cvs((1.0, 2.0, 3.0, 4.0, 5.0), torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float64))
    out, stats = align_run_state_cv_columns(state, old_names=NEW, new_names=OLD)
    assert stats["dropped"] == ["rmsd_to_gtp_form", "rmsd_to_gdp_form"]
    assert out.replica0_samples[0].cv == (1.0, 2.0, 3.0)
    assert torch.equal(out.replicas[0].cv_committed, torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64))
    same, st = align_run_state_cv_columns(state, old_names=NEW, new_names=NEW)
    assert same is state and not st["changed"]


def test_rows_of_another_width_are_left_alone_and_counted():
    state = _state_with_cvs((0.2, 2.14), None)
    out, stats = align_run_state_cv_columns(state, old_names=OLD, new_names=NEW)
    assert stats["samples"] == 0 and stats["skipped"] == len(state.replica0_samples) + len(state.all_replica_samples)
    assert out.replica0_samples[0].cv == (0.2, 2.14) and out.replicas[0].cv_committed is None


def test_roundtrip_through_the_checkpoint_payload():
    state = _state_with_cvs((0.2, 2.14, 0.6), [0.2, 2.14, 0.6])
    restored, _ = unpack_run_state_payload(pack_run_state_payload(state))
    out, stats = align_run_state_cv_columns(restored, old_names=OLD, new_names=NEW)
    assert stats["samples"] > 0 and len(out.all_replica_samples[0].cv) == 5


def test_without_padding_old_and_new_rows_cannot_be_stacked():
    """The failure the padding prevents: rows of two widths make the CV dump arrays ragged."""
    import pytest

    old_row = Replica0Sample(mc_step=1, cv=(0.2, 2.14, 0.6), explore_bias_kbt=0.1)
    new_row = Replica0Sample(mc_step=2, cv=(0.2, 2.14, 0.6, 3.5, 0.4), explore_bias_kbt=0.1)
    with pytest.raises(ValueError):
        samples_to_arrays([old_row, new_row])
