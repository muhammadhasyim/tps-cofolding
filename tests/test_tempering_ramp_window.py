"""The tempering ramp profile has to be per-campaign on the OF3p backend.

``c(sigma) = ((log s_max - log s)/(log s_max - log s_min))^power`` was tuned on
Boltz, which spans 3.44 log-sigma units. OF3p spans 12.72 (sigma 2560 down to
0.00769), and over that range the default ``power=2`` leaves ``c`` below 0.1 for
the first 104 of 200 steps. Since a score rung's cost is
``0.5 (dgamma)^2 Q`` with ``Q = sum_k c_k^2 h_k |s_k|^2``, a near-zero ``c``
makes every rung nearly the same law -- the ladder goes degenerate and every
neighbour swap is accepted for free.

Two independent levers shape the ramp, and they move ``c`` in *opposite*
directions:

``sigma_max`` (ceiling)
    ``c`` is exactly 0 above it. Lowers average ``c``. Already honoured on the
    Boltz reverse-SDE path; the OF3p builder used to drop it silently even
    though the ConforNet campaign YAMLs set it.
``tempering_sigma_min`` (floor)
    ``c`` is exactly 1 below it. Raises average ``c``, and unlike ``power`` it
    does so without flattening the high-sigma roll-off, where ``h`` is O(1e6)
    and aggressive tempering is least safe.

These tests pin both directions, both levers, and the config plumbing.
"""

from __future__ import annotations

import pytest
import torch

from tps_cofolding.enhanced.tempering.gate import resolve_tempering_window, tempering_schedule_c
from tps_cofolding.enhanced.tempering.options import resolve_tempering_bounds

# The OF3p 200-step AF3 ladder, from OF3pConditioning's defaults.
OF3P_SIGMA_MAX = 2560.0
OF3P_SIGMA_MIN = 0.00768949


def _of3p_schedule(n: int = 200) -> torch.Tensor:
    sigma_data, s_max, s_min, rho = 16.0, 160.0, 4e-4, 7.0
    i = torch.arange(n + 1, dtype=torch.float64)
    sigmas = sigma_data * (
        s_max ** (1 / rho) + i * (1.0 / n) * (s_min ** (1 / rho) - s_max ** (1 / rho))
    ) ** rho
    sigmas[-1] = 0.0
    return sigmas


def _mean_c(*, ceiling: float, floor: float, power: float) -> float:
    sigmas = [float(s) for s in _of3p_schedule(200).tolist() if s > 0.0]
    values = [
        tempering_schedule_c(s, sigma_max=ceiling, sigma_min=floor, power=power)
        for s in sigmas
    ]
    return sum(values) / len(values)


class _LinearCore:
    """Analytic denoiser ``D(x) = 0``, so the exact score is ``-x / sigma^2``."""

    def __init__(self, n_steps: int = 200, n_atoms: int = 4) -> None:
        self._schedule = _of3p_schedule(n_steps)
        self.num_sampling_steps = n_steps
        self.n_atoms = n_atoms
        self.device = torch.device("cpu")

    def build_schedule(self, n: int | None = None) -> None:
        if n is not None:
            self._schedule = _of3p_schedule(int(n))
            self.num_sampling_steps = int(n)

    def call_denoiser(self, x: torch.Tensor, sigma: float) -> torch.Tensor:
        del sigma
        return torch.zeros_like(x)

    def sample_initial_noise(self, batch_size: int | None = None) -> torch.Tensor:
        rows = 1 if batch_size is None else int(batch_size)
        return torch.randn(rows, self.n_atoms, 3, dtype=torch.float64) * float(
            self._schedule[0],
        )


class _Session:
    def __init__(self, core: _LinearCore) -> None:
        self.core = core
        self.n_sde_steps = core.num_sampling_steps
        self.cfg: dict = {}


# --- the diagnosis, pinned so a future retune cannot quietly undo it ----------


def test_the_default_ramp_is_negligible_over_most_of_the_of3p_schedule() -> None:
    sigmas = [float(s) for s in _of3p_schedule(200).tolist() if s > 0.0]
    c = [
        tempering_schedule_c(
            s, sigma_max=OF3P_SIGMA_MAX, sigma_min=OF3P_SIGMA_MIN, power=2.0,
        )
        for s in sigmas
    ]
    assert sum(1 for v in c if v >= 0.1) < len(c) // 2
    assert sum(c) / len(c) < 0.25


def test_the_ceiling_lowers_the_ramp_and_the_floor_lifts_it() -> None:
    """The two levers are not interchangeable; they act in opposite directions.

    Getting this backwards is the easy mistake: a ceiling *sounds* like it
    narrows the ramp into the bulk, but ``tempering_schedule_c`` returns exactly
    0 above it, so it deletes tempering from the head instead.
    """
    native = _mean_c(ceiling=OF3P_SIGMA_MAX, floor=OF3P_SIGMA_MIN, power=2.0)
    lower_ceiling = _mean_c(ceiling=160.0, floor=OF3P_SIGMA_MIN, power=2.0)
    higher_floor = _mean_c(ceiling=OF3P_SIGMA_MAX, floor=4.0, power=2.0)

    assert lower_ceiling < native < higher_floor


def test_the_floor_reaches_the_bulk_without_softening_the_high_sigma_rolloff() -> None:
    """Why the floor earns its place next to ``power``.

    Dropping ``power`` to lift the bulk also lifts ``c`` where ``h`` is enormous.
    The floor lifts the bulk while leaving the head as steep as ``power=2``.
    """
    head_sigma = 1000.0
    shallow_power = tempering_schedule_c(
        head_sigma, sigma_max=OF3P_SIGMA_MAX, sigma_min=OF3P_SIGMA_MIN, power=0.5,
    )
    raised_floor = tempering_schedule_c(
        head_sigma, sigma_max=OF3P_SIGMA_MAX, sigma_min=4.0, power=2.0,
    )
    assert raised_floor < shallow_power

    # ...and yet the floor still buys more bulk coverage than the default.
    assert _mean_c(ceiling=OF3P_SIGMA_MAX, floor=4.0, power=2.0) > _mean_c(
        ceiling=OF3P_SIGMA_MAX, floor=OF3P_SIGMA_MIN, power=2.0,
    )


# --- the shared window resolver ----------------------------------------------


def test_the_window_defaults_to_the_native_schedule() -> None:
    assert resolve_tempering_window(OF3P_SIGMA_MAX, OF3P_SIGMA_MIN) == (
        OF3P_SIGMA_MAX,
        OF3P_SIGMA_MIN,
    )


def test_neither_override_may_widen_the_window() -> None:
    """Extrapolating the ramp outside the visited sigmas would leave [0, 1]."""
    top, bottom = resolve_tempering_window(
        OF3P_SIGMA_MAX,
        OF3P_SIGMA_MIN,
        sigma_tempering_max=1.0e6,
        sigma_tempering_min=1.0e-9,
    )
    assert (top, bottom) == (OF3P_SIGMA_MAX, OF3P_SIGMA_MIN)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_a_nonpositive_or_nonfinite_bound_is_rejected(bad: float) -> None:
    with pytest.raises(ValueError, match="sigma_tempering_max"):
        resolve_tempering_window(
            OF3P_SIGMA_MAX, OF3P_SIGMA_MIN, sigma_tempering_max=bad,
        )
    with pytest.raises(ValueError, match="sigma_tempering_min"):
        resolve_tempering_window(
            OF3P_SIGMA_MAX, OF3P_SIGMA_MIN, sigma_tempering_min=bad,
        )


def test_a_collapsed_window_is_rejected_rather_than_silently_saturating() -> None:
    with pytest.raises(ValueError, match="window collapsed"):
        resolve_tempering_window(
            OF3P_SIGMA_MAX,
            OF3P_SIGMA_MIN,
            sigma_tempering_max=1.0,
            sigma_tempering_min=10.0,
        )


def test_a_zero_native_floor_is_not_treated_as_an_error() -> None:
    """Boltz schedules end at sigma 0; only *overrides* must be positive."""
    assert resolve_tempering_window(160.0, 0.0) == (160.0, 0.0)


# --- the kernel ---------------------------------------------------------------


# --- the campaign plumbing ----------------------------------------------------


def test_the_config_reader_separates_the_ramp_floor_from_the_schedule_cut() -> None:
    """``schedule_sigma_min`` truncates the schedule; it is not a ramp bound."""
    ceiling, floor = resolve_tempering_bounds(
        {
            "adjoint_sde": {
                "sigma_max": 160.0,
                "tempering_sigma_min": 4.0,
                "schedule_sigma_min": 0.032,
            },
        },
    )
    assert ceiling == pytest.approx(160.0)
    assert floor == pytest.approx(4.0)


def test_the_config_reader_defaults_to_the_native_profile() -> None:
    assert resolve_tempering_bounds({}) == (None, None)
    assert resolve_tempering_bounds({"adjoint_sde": {"schedule_sigma_min": 0.032}}) == (
        None,
        None,
    )
