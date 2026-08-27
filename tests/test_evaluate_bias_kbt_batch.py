"""Batched dimensionless-bias evaluation, for group-aware ITRE bias history.

``evaluate_bias_kbt_batch`` must agree with the existing scalar
``evaluate_bias_kbt`` row by row, and must apply the same conventions
(ignore ``ScaledExploreBias.bias_scale``, divide by ``kbt``) so that a
cross-evaluator built from it stays consistent with how ``explore_bias_kbt``
was originally recorded on a sample.
"""

from __future__ import annotations

import numpy as np
import torch

from tps_cofolding.evaluation.tps.replica_exchange import ScaledExploreBias
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.bias.reweighting import (
    evaluate_bias_kbt,
    evaluate_bias_kbt_batch,
)


def _deposited_bias(kbt: float = 2.0) -> TorchOPESBias:
    bias = TorchOPESBias(ndim=1, kbt=kbt, barrier=5.0, explore=True, pace=1, device="cpu")
    for cv in (-1.0, 0.0, 0.5, 1.2):
        bias.update(torch.tensor([cv], dtype=torch.float64), mc_step=1)
    return bias


def test_none_bias_is_zero_everywhere() -> None:
    out = evaluate_bias_kbt_batch(None, np.array([0.0, 1.0, -2.0]))
    np.testing.assert_allclose(out, [0.0, 0.0, 0.0])


def test_matches_scalar_evaluate_row_by_row() -> None:
    bias = _deposited_bias()
    cv = np.array([-0.8, 0.0, 0.3, 1.5, 2.4])
    batch = evaluate_bias_kbt_batch(bias, cv)
    scalar = np.array([evaluate_bias_kbt(bias, float(c)) for c in cv])
    np.testing.assert_allclose(batch, scalar, atol=1e-10)
    # Sanity: the deposited kernels actually make this bias vary with cv.
    assert not np.allclose(batch, batch[0])


def test_scaled_wrapper_ignores_bias_scale_like_the_scalar_path() -> None:
    inner = _deposited_bias()
    scaled = ScaledExploreBias(inner, bias_scale=3.7)
    cv = np.array([-0.8, 0.0, 0.3, 1.5])
    batch_scaled = evaluate_bias_kbt_batch(scaled, cv)
    batch_inner = evaluate_bias_kbt_batch(inner, cv)
    np.testing.assert_allclose(batch_scaled, batch_inner)


def test_extra_trailing_cv_columns_are_ignored_like_leading_cv() -> None:
    """A bias only ever evaluates its own leading CVs (ndim=1 here).

    A caller passing the full recorded CV tuple -- including trailing
    columns the bias never saw, e.g. diagnostic CVs dumped alongside the
    ones actually biased -- must get the same answer as passing just the
    leading column, mirroring ``_leading_cv_for_bias`` in the live loop.
    """
    bias = _deposited_bias()
    cv_leading = np.array([-0.8, 0.0, 0.3, 1.5])
    cv_full = np.stack([cv_leading, np.array([9.0, -9.0, 3.0, -3.0])], axis=1)
    np.testing.assert_allclose(
        evaluate_bias_kbt_batch(bias, cv_full),
        evaluate_bias_kbt_batch(bias, cv_leading),
    )


def test_1d_cv_input_is_treated_as_one_column() -> None:
    bias = _deposited_bias()
    cv_1d = np.array([-0.8, 0.0, 0.3])
    cv_2d = cv_1d.reshape(-1, 1)
    np.testing.assert_allclose(
        evaluate_bias_kbt_batch(bias, cv_1d), evaluate_bias_kbt_batch(bias, cv_2d),
    )
