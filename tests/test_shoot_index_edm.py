"""EDM / score-matching shoot-index sampler."""

from __future__ import annotations

import math
import random
from statistics import median

import torch

from tps_cofolding.evaluation.tps.loop import _sample_shoot_index


class _FixedZ(random.Random):
    """``gauss(0, 1)`` returns a fixed standard-normal draw."""

    def __init__(self, z: float) -> None:
        super().__init__(0)
        self._z = float(z)

    def gauss(self, mu: float = 0.0, sigma: float = 1.0) -> float:
        if float(mu) != 0.0 or float(sigma) != 1.0:
            raise AssertionError(f"expected gauss(0, 1), got gauss({mu}, {sigma})")
        return self._z


def _karras_path_sigmas(
    n_steps: int = 32,
    *,
    sigma_min: float = 0.0004,
    sigma_max: float = 160.0,
    rho: float = 7.0,
    sigma_data: float = 16.0,
) -> torch.Tensor:
    """Boltz ``sample_schedule`` nodes plus a padded terminal 0."""
    inv_rho = 1.0 / rho
    idx = torch.arange(n_steps, dtype=torch.float64)
    ramp = idx / (n_steps - 1)
    raw = (
        sigma_max**inv_rho + ramp * (sigma_min**inv_rho - sigma_max**inv_rho)
    ) ** rho
    net = raw * sigma_data
    return torch.cat([net.to(torch.float32), torch.zeros(1)])


def test_uniform_shoot_index_stays_on_open_interior() -> None:
    rng = random.Random(0)
    L = 20
    draws = [_sample_shoot_index(L, rng) for _ in range(200)]
    assert all(1 <= k <= L - 1 for k in draws)
    assert min(draws) == 1
    assert max(draws) == L - 1


def test_edm_shoot_index_picks_nearest_log_sigma() -> None:
    """σ = σ_data · exp(P_mean + P_std · Z); k is nearest in log σ, including 0."""
    p_mean = -1.2
    p_std = 1.5
    sigma_data = 16.0
    # Hand ladder: k=2 is exactly the Z=0 training sigma.
    sigma_z0 = sigma_data * math.exp(p_mean)
    sigmas = torch.tensor([100.0, 20.0, sigma_z0, 1.0, 0.1, 0.0])
    L = 5
    k = _sample_shoot_index(
        L,
        _FixedZ(0.0),
        sigmas=sigmas,
        mode="edm",
        p_mean=p_mean,
        p_std=p_std,
        sigma_data=sigma_data,
    )
    assert k == 2


def test_edm_shoot_index_allows_k0_when_sigma_hits_path_max() -> None:
    sigmas = torch.tensor([2560.0, 1570.0, 100.0, 5.0, 0.5, 0.0])
    L = 5
    # Huge Z → σ far above 2560 → nearest log node is k=0.
    k = _sample_shoot_index(
        L,
        _FixedZ(20.0),
        sigmas=sigmas,
        mode="edm",
    )
    assert k == 0


def test_edm_shoot_index_support_includes_zero_and_excludes_terminal() -> None:
    sigmas = torch.tensor([10.0, 4.0, 1.0, 0.3, 0.0])
    L = 4
    draws = [
        _sample_shoot_index(L, random.Random(i), sigmas=sigmas, mode="edm")
        for i in range(200)
    ]
    assert all(0 <= k <= L - 1 for k in draws)


def test_edm_on_boltz_heun_ladder_puts_negligible_mass_at_k0() -> None:
    sigmas = _karras_path_sigmas(32)
    L = 32
    rng = random.Random(20260724)
    draws = [
        _sample_shoot_index(L, rng, sigmas=sigmas, mode="edm") for _ in range(20_000)
    ]
    assert all(0 <= k <= L - 1 for k in draws)
    p0 = sum(k == 0 for k in draws) / len(draws)
    assert p0 < 1e-3
    mid = median(draws)
    assert 1 < mid < L - 1


def test_parse_shoot_index_config_defaults_uniform_and_boltz_edm() -> None:
    from tps_cofolding.evaluation.tps.loop import parse_shoot_index_config

    default = parse_shoot_index_config(None)
    assert default.mode == "uniform"
    assert default.p_mean == -1.2
    assert default.p_std == 1.5
    assert default.sigma_data == 16.0

    edm = parse_shoot_index_config(
        {
            "shoot_index_mode": "edm",
            "shoot_edm_p_mean": -1.2,
            "shoot_edm_p_std": 1.5,
            "shoot_edm_sigma_data": 16.0,
        }
    )
    assert edm.mode == "edm"
    assert edm.p_std == 1.5


def test_parse_shoot_index_config_rejects_unknown_mode() -> None:
    from tps_cofolding.evaluation.tps.loop import parse_shoot_index_config

    try:
        parse_shoot_index_config({"shoot_index_mode": "stretched"})
    except ValueError as exc:
        assert "shoot_index_mode" in str(exc)
    else:
        raise AssertionError("expected ValueError for unknown shoot_index_mode")
