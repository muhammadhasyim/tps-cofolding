"""Stored noise re-standardized against the rung that holds the path.

A step drawn on rung ``g`` realised the innovation ``s_g d + c_g sqrt(q) z_g``.
The same innovation seen from rung ``j`` has base draw
``(c_g sqrt(q) z_g + (s_g - s_j) d) / c_j``. pCN must refresh that draw, not
the one standardized against ``g``, once a swap has moved the path.
"""

from __future__ import annotations

import math

import pytest
import torch

from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore
from tps_cofolding.evaluation.tps.boltz_heun_kernel import BoltzHeunKernel
from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.pcn import rung_base_draws
from tests.mock_boltz_diffusion import GaussianPosteriorMockDiffusion

N_ATOMS = 3
N_STEPS = 8


def _path(
    *,
    batch: int = 2,
    shift: float | None = -0.1,
    noise_scale: float = 1.0,
    with_dir: bool = True,
) -> TPSPath:
    torch.manual_seed(0)
    n_steps = 4
    tags = {}
    if with_dir:
        tags = {
            "step_tilt_dir": torch.randn(n_steps, batch, N_ATOMS, 3),
            "step_tilt_shift": torch.full(
                (n_steps, batch), float("nan") if shift is None else shift,
                dtype=torch.float64,
            ),
            "step_noise_scale": torch.full(
                (n_steps, batch), noise_scale, dtype=torch.float64,
            ),
        }
    return TPSPath(
        trajectory=torch.randn(n_steps + 1, batch, N_ATOMS, 3),
        sigmas=torch.linspace(2.0, 0.1, n_steps + 1),
        step_eps=torch.randn(n_steps, batch, N_ATOMS, 3),
        step_noise_var=torch.full((n_steps,), 0.25, dtype=torch.float64),
        **tags,
    )


def test_draws_are_unchanged_on_the_generating_rung() -> None:
    path = _path(shift=-0.1, noise_scale=1.2)
    out = rung_base_draws(path, shift=-0.1, noise_scale=1.2)
    assert torch.allclose(out, path.step_eps, atol=1e-6)


def test_draws_move_along_the_tilt_direction_on_another_rung() -> None:
    path = _path(shift=-0.1)
    out = rung_base_draws(path, shift=-0.25, noise_scale=1.0)
    expected = path.step_eps + (-0.1 + 0.25) * path.step_tilt_dir
    assert torch.allclose(out, expected, atol=1e-6)


def test_draws_rescale_under_another_noise_scale() -> None:
    path = _path(shift=0.0, noise_scale=1.3)
    out = rung_base_draws(path, shift=0.0, noise_scale=1.0)
    assert torch.allclose(out, 1.3 * path.step_eps, atol=1e-6)


def test_holder_rung_may_differ_per_walker() -> None:
    path = _path(shift=-0.1)
    holder = torch.tensor([-0.1, -0.3], dtype=torch.float64)
    out = rung_base_draws(path, shift=holder, noise_scale=1.0)
    assert torch.allclose(out[:, 0], path.step_eps[:, 0], atol=1e-6)
    assert torch.allclose(
        out[:, 1], path.step_eps[:, 1] + 0.2 * path.step_tilt_dir[:, 1], atol=1e-6,
    )


def test_suffix_is_returned_from_the_shoot_index() -> None:
    path = _path(shift=-0.1)
    out = rung_base_draws(path, shift=-0.2, noise_scale=1.0, start_step=3)
    assert out.shape[0] == 1
    assert torch.allclose(
        out[0], path.step_eps[3] + 0.1 * path.step_tilt_dir[3], atol=1e-6,
    )


def test_steps_of_unknown_origin_are_left_as_stored() -> None:
    path = _path(shift=None)
    out = rung_base_draws(path, shift=-0.2, noise_scale=1.0)
    assert torch.equal(out, path.step_eps)


def test_paths_without_a_tilt_direction_are_left_as_stored() -> None:
    path = _path(with_dir=False)
    out = rung_base_draws(path, shift=-0.2, noise_scale=1.0)
    assert torch.equal(out, path.step_eps)


def test_tilt_fields_must_come_together() -> None:
    good = _path()
    with pytest.raises(ValueError, match="step_tilt"):
        TPSPath(
            trajectory=good.trajectory,
            sigmas=good.sigmas,
            step_eps=good.step_eps,
            step_noise_var=good.step_noise_var,
            step_tilt_dir=good.step_tilt_dir,
        )
    with pytest.raises(ValueError, match="step_tilt_dir"):
        TPSPath(
            trajectory=good.trajectory,
            sigmas=good.sigmas,
            step_eps=good.step_eps,
            step_noise_var=good.step_noise_var,
            step_tilt_dir=good.step_tilt_dir[:, :, :2],
            step_tilt_shift=good.step_tilt_shift,
            step_noise_scale=good.step_noise_scale,
        )


def _kernel(placement: str = "innovation") -> BoltzHeunKernel:
    core = BoltzSamplerCore(
        GaussianPosteriorMockDiffusion(mode_variance=100.0),
        torch.ones(1, N_ATOMS, dtype=torch.float32),
        {},
        multiplicity=1,
        sampling_solver="stochastic_heun",
        tilt_placement=placement,
        record_tilt_direction=True,
    )
    core.build_schedule(N_STEPS)
    core._always_record_score_tempering_stats = True
    return BoltzHeunKernel(core, n_steps=N_STEPS, schedule_power=0.0)


def test_kernel_records_the_direction_and_rung_of_every_step() -> None:
    kernel = _kernel()
    torch.manual_seed(3)
    path = kernel.generate_path(batch_size=4, score_scale=0.9, noise_scale=1.2)
    assert path.step_tilt_dir is not None
    assert path.step_tilt_dir.shape == path.step_eps.shape
    assert torch.allclose(
        path.step_tilt_shift,
        torch.full_like(path.step_tilt_shift, 1.2**2 * 0.9 - 1.0),
    )
    assert torch.allclose(
        path.step_noise_scale, torch.full_like(path.step_noise_scale, 1.2),
    )
    # The gate is part of the direction: step 0 sits at sigma_max, where it is 0.
    assert float(path.step_tilt_dir[0].abs().max()) == 0.0
    assert float(path.step_tilt_dir[1].abs().max()) > 0.0


def test_kernel_skips_the_direction_unless_asked() -> None:
    core = BoltzSamplerCore(
        GaussianPosteriorMockDiffusion(mode_variance=100.0),
        torch.ones(1, N_ATOMS, dtype=torch.float32),
        {},
        multiplicity=1,
        sampling_solver="stochastic_heun",
    )
    core.build_schedule(N_STEPS)
    path = BoltzHeunKernel(core, n_steps=N_STEPS, schedule_power=0.0).generate_path(
        batch_size=2, score_scale=0.9,
    )
    assert path.step_tilt_dir is None
    assert path.step_tilt_shift is None


@pytest.mark.parametrize(
    ("born", "holder"),
    [((0.9, 1.0), (1.0, 1.0)), ((1.0, 1.0), (0.8, 1.0)), ((0.9, 1.2), (0.85, 1.0))],
)
def test_converted_draws_replay_the_same_path_on_the_holder_rung(born, holder) -> None:
    """The defining property: same path, expressed in the holder's latents."""
    kernel = _kernel()
    torch.manual_seed(5)
    path = kernel.generate_path(batch_size=3, score_scale=born[0], noise_scale=born[1])
    gamma, c = holder
    draws = rung_base_draws(path, shift=c * c * gamma - 1.0, noise_scale=c)
    replay = kernel.generate_suffix(
        path.trajectory[0], 0,
        score_scale=gamma, noise_scale=c,
        step_eps_override=[draws[k] for k in range(N_STEPS)],
    )
    scale = float(path.trajectory.abs().max())
    assert torch.allclose(replay.trajectory, path.trajectory, atol=2e-5 * scale)
    assert torch.allclose(
        replay.step_tilt_shift,
        torch.full_like(replay.step_tilt_shift, c * c * gamma - 1.0),
    )


def test_unconverted_draws_do_not_replay_the_path() -> None:
    """Guards the test above: without conversion the holder builds another path."""
    kernel = _kernel()
    torch.manual_seed(5)
    path = kernel.generate_path(batch_size=3, score_scale=0.9)
    replay = kernel.generate_suffix(
        path.trajectory[0], 0, score_scale=1.0,
        step_eps_override=[path.step_eps[k] for k in range(N_STEPS)],
    )
    gap = float((replay.trajectory[-1] - path.trajectory[-1]).abs().max())
    assert gap > 1e-2 * math.sqrt(100.0)
