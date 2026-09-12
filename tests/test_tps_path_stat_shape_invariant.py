"""Path-stat reductions must refuse un-sliced batched paths.

``TPSPath`` stores per-step tempering statistics as ``(L,)`` for a single
walker or ``(L, B)`` for a batched ``generate_suffix`` call. Every reduction
that collapses them to a path scalar -- :meth:`TPSPath.stat_sums`,
:meth:`TPSPath.stat_sum_tensors`, :meth:`TPSPath.score_tempering_log_weight`
and :meth:`TPSPath.joint_tempering_log_weight` -- reduces with ``.sum()`` over
*all* elements. On a ``(L, B>1)`` path that silently sums across walkers and
returns a plausible-looking number instead of failing.

The driver upholds the invariant today by slicing with
``slice_suffix_to_walker`` before it reduces, but nothing enforced it. These
tests pin the guard so a future batching change cannot reintroduce a silent
cross-walker sum.
"""

from __future__ import annotations

import pytest
import torch

from tps_cofolding.evaluation.tps.kernel import TPSPath

N_STEPS = 4
N_ATOMS = 3


def _path(batch: int, *, stat_batch: int | None) -> TPSPath:
    """Build a path whose stats are ``(L,)`` (``stat_batch=None``) or ``(L, S)``."""
    shape: tuple[int, ...] = (N_STEPS,) if stat_batch is None else (N_STEPS, stat_batch)
    ones = torch.ones(shape, dtype=torch.float64)
    return TPSPath(
        trajectory=torch.zeros(N_STEPS + 1, batch, N_ATOMS, 3),
        sigmas=torch.linspace(1.0, 0.0, N_STEPS + 1),
        step_score_linear=ones.clone(),
        step_score_quadratic=ones.clone(),
        step_eps_quadratic=ones.clone(),
        step_noise_dof=ones.clone() * (3 * N_ATOMS),
    )


@pytest.mark.parametrize(
    "reduce_fn",
    [
        lambda p: p.stat_sums(),
        lambda p: p.stat_sum_tensors(),
        lambda p: p.score_tempering_log_weight(0.7),
        lambda p: p.joint_tempering_log_weight(score_scale=0.7),
    ],
    ids=[
        "stat_sums",
        "stat_sum_tensors",
        "score_tempering_log_weight",
        "joint_tempering_log_weight",
    ],
)
def test_reductions_refuse_unsliced_batched_stats(reduce_fn) -> None:
    """A ``(L, B>1)`` path must raise, not silently sum across walkers."""
    path = _path(batch=3, stat_batch=3)
    with pytest.raises(ValueError, match="slice_suffix_to_walker"):
        reduce_fn(path)


@pytest.mark.parametrize("stat_batch", [None, 1], ids=["1d_stats", "2d_single_walker"])
def test_reductions_allow_single_walker_stats(stat_batch: int | None) -> None:
    """``(L,)`` and ``(L, 1)`` are both single-walker layouts and must reduce."""
    path = _path(batch=1, stat_batch=stat_batch)

    sums = path.stat_sums()
    assert sums is not None
    assert sums.linear == pytest.approx(float(N_STEPS))
    assert sums.quadratic == pytest.approx(float(N_STEPS))
    assert sums.eps_quadratic == pytest.approx(float(N_STEPS))
    assert sums.noise_dof == pytest.approx(float(N_STEPS * 3 * N_ATOMS))

    tensors = path.stat_sum_tensors()
    assert tensors is not None
    assert all(t.ndim == 0 for t in tensors)

    # gamma == 1 is the documented zero-weight fast path.
    assert path.score_tempering_log_weight(1.0) == pytest.approx(0.0)
    assert path.joint_tempering_log_weight(score_scale=1.0) == pytest.approx(0.0)


def test_guard_names_the_offending_field_and_width() -> None:
    """The message has to say which stat and how wide, or it is unactionable."""
    path = _path(batch=7, stat_batch=7)
    with pytest.raises(ValueError) as excinfo:
        path.stat_sums()
    message = str(excinfo.value)
    assert "step_score_linear" in message
    assert "7" in message
