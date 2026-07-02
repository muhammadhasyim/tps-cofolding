"""WS-A bugs 2 & 3: moment-estimator normalization in preconditioning."""

from __future__ import annotations

import torch

from tps_cofolding.core.bridge import subtract_com
from tps_cofolding.core import preconditioning as pc


def _batch_centered_full_mean(x, g):
    xf = x.reshape(x.shape[0], -1)
    gf = g.reshape(g.shape[0], -1)
    xc = xf - xf.mean(dim=0, keepdim=True)
    gc = gf - gf.mean(dim=0, keepdim=True)
    return xc, gc


def test_estimate_c_xg_batch_no_double_divide():
    """Bug 2: C_Xg = (1/d) Tr Cov == full-tensor mean of batch-centered product."""
    torch.manual_seed(0)
    x1 = torch.randn(5, 4, 3, dtype=torch.float64)
    grad = torch.randn(5, 4, 3, dtype=torch.float64)

    xc, gc = _batch_centered_full_mean(subtract_com(x1), subtract_com(grad))
    expected = float((xc * gc).mean().item())

    got = pc.estimate_c_xg_batch(x1, grad)
    assert abs(got - expected) < 1e-8
    # Guard against the double-division regression (extra 1/dim, dim=12).
    assert abs(got - expected / 12.0) > 1e-6


def test_estimate_sigma_e_sq_batch_no_double_divide():
    """Bug 2: sigma_E^2 == full-tensor mean of batch-centered squared grad."""
    torch.manual_seed(1)
    grad = torch.randn(6, 3, 3, dtype=torch.float64)

    gf = subtract_com(grad).reshape(6, -1)
    gc = gf - gf.mean(dim=0, keepdim=True)
    expected = float(gc.pow(2).mean().item())

    got = pc.estimate_sigma_e_sq_batch(grad)
    assert abs(got - expected) < 1e-8
    assert abs(got - expected / 9.0) > 1e-6


def test_bms_control_batch_stats_uses_per_row_means():
    """Bug 3: variances/covariance must center each row by its own spatial mean."""
    # Rows with distinct per-row means so per-row vs global-scalar centering differ.
    x = torch.tensor(
        [
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            [[-3.0, -1.0, 0.0], [2.0, 1.0, -2.0]],
            [[10.0, 12.0, 8.0], [9.0, 11.0, 10.0]],
        ],
        dtype=torch.float64,
    )
    z = torch.tensor(
        [
            [[0.5, -0.5, 1.0], [2.0, 0.0, -1.0]],
            [[1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]],
            [[3.0, 2.0, 1.0], [0.0, -2.0, 4.0]],
        ],
        dtype=torch.float64,
    )

    xf = x.reshape(3, -1)
    zf = z.reshape(3, -1)
    n = xf.shape[1]
    mu_x_row = xf.mean(dim=1, keepdim=True)
    mu_z_row = zf.mean(dim=1, keepdim=True)
    xc = xf - mu_x_row
    zc = zf - mu_z_row
    exp_s_x = float((xc.pow(2).sum(dim=1) / n).mean().item())
    exp_s_z = float((zc.pow(2).sum(dim=1) / n).mean().item())
    exp_c_xz = float(((xc * zc).sum(dim=1) / n).mean().item())

    stats = pc.compute_bms_control_batch_stats(x, z)
    # Function accumulates in float32 internally, so allow float32-level slack.
    assert abs(stats["s_x_sq"] - exp_s_x) < 1e-4
    assert abs(stats["s_z_sq"] - exp_s_z) < 1e-4
    assert abs(stats["c_xz"] - exp_c_xz) < 1e-4
