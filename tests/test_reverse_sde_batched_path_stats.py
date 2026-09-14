"""Reverse-SDE Euler kernels must record per-walker, rescorable path statistics.

Both Euler kernels -- the backend-agnostic
:class:`~tps_cofolding.evaluation.tps.reverse_sde_kernel.ScoreTemperingReverseSDEKernel`
and the Boltz
:class:`~tps_cofolding.evaluation.tps.boltz_reverse_sde_kernel.BoltzReverseSDEKernel`
-- used to keep only walker 0 of a batched ``generate_suffix`` call, and
neither recorded the ``(E_k, D_k)`` channel that MBAR needs. This module pins
both: the walker axis survives batching, and all four statistics are present.

Parity is checked against a replayed noise tape rather than a seed, because a
B-row ``randn_like`` draw and B serial 1-row draws consume the global generator
in a different order even when the kernel arithmetic is identical.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore
from tps_cofolding.backends.of3p.kernel import build_of3p_session_from_modules
from tps_cofolding.backends.of3p.sampler_core import OF3pConditioning
from tps_cofolding.evaluation.tps.boltz_reverse_sde_kernel import BoltzReverseSDEKernel
from tps_cofolding.evaluation.tps.reverse_sde_kernel import ScoreTemperingReverseSDEKernel
from tests.mock_boltz_diffusion import ShrinkingMockDiffusion

N_ATOMS = 4
N_STEPS = 3

# Captured from the pre-change kernel (seed 20260911, score_scale 0.7, B == 1)
# so the batched-stacking fix is provably value-preserving for one walker.
GOLDEN_LINEAR = [0.0, -0.3019682765007019, -3518.806396484375]
GOLDEN_QUADRATIC = [0.0, 0.35609942674636841, 11881.3251953125]
GOLDEN_LOG_WEIGHT = -521.0568511649966


class _NoiseTape:
    """Replay a fixed ``(L, B, N, 3)`` tape in place of ``torch.randn_like``.

    ``rows`` selects which walkers of the tape this replay serves, so a
    single-row run can be driven by exactly the slice the batched run saw.
    """

    def __init__(self, tape: torch.Tensor, rows: list[int]) -> None:
        self._tape = tape
        self._rows = rows
        self._step = 0

    def __call__(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        del kwargs
        z = self._tape[self._step][self._rows]
        self._step += 1
        if tuple(z.shape) != tuple(x.shape):
            raise AssertionError(
                f"noise tape shape {tuple(z.shape)} != requested {tuple(x.shape)}"
            )
        return z.to(dtype=x.dtype, device=x.device)


def _of3p_kernel(*, multiplicity: int = 1) -> ScoreTemperingReverseSDEKernel:
    """Generic kernel over an OF3p core with a contracting analytic denoiser."""
    cond = OF3pConditioning(
        batch={},
        s_inputs=torch.zeros(1, 2),
        s=torch.zeros(1, 2),
        z=torch.zeros(1, 2, 2),
        n_atoms=N_ATOMS,
    )

    def _denoise(*, x_noisy, t_hat_noise_level, conditioning):
        del t_hat_noise_level, conditioning
        return x_noisy * 0.9

    keys = [("A", i + 1, "CA") for i in range(N_ATOMS)]
    session = build_of3p_session_from_modules(
        _denoise,
        cond,
        n_atoms=N_ATOMS,
        num_sampling_steps=N_STEPS,
        backend_atom_keys=keys,
        boltz_atom_keys=keys,
    )
    session.core.multiplicity = int(multiplicity)
    session.use_reverse_sde = True
    session.cfg = {"use_reverse_sde": True}
    return ScoreTemperingReverseSDEKernel(session, n_steps=N_STEPS)


def _boltz_kernel(*, multiplicity: int = 1) -> BoltzReverseSDEKernel:
    """Boltz Euler kernel over a contracting mock so the score is non-zero."""
    mock = ShrinkingMockDiffusion(device=torch.device("cpu"))
    atom_mask = torch.ones(1, N_ATOMS, dtype=torch.float32)
    core = BoltzSamplerCore(
        mock, atom_mask, {}, multiplicity=multiplicity, sampling_solver="euler",
    )
    return BoltzReverseSDEKernel(core, n_steps=N_STEPS)


KERNEL_BUILDERS = {"generic_of3p": _of3p_kernel, "boltz": _boltz_kernel}


def _initial_noise(kernel, batch: int) -> torch.Tensor:
    torch.manual_seed(4242)
    core = getattr(kernel, "_core", None) or kernel._sde
    one = core.sample_initial_noise()
    return one[:1].expand(batch, -1, -1).contiguous()


# --------------------------------------------------------------------------
# p1-generic-euler-stats: the walker axis must survive, single walker unchanged
# --------------------------------------------------------------------------


def test_single_walker_stats_match_pre_change_golden() -> None:
    """The stacking fix must not move any B == 1 number."""
    kernel = _of3p_kernel()
    torch.manual_seed(20260911)
    path = kernel.generate_path(batch_size=1, score_scale=0.7)

    assert tuple(path.step_score_linear.shape) == (N_STEPS,)
    assert path.step_score_linear.tolist() == pytest.approx(GOLDEN_LINEAR, rel=1e-12)
    assert path.step_score_quadratic.tolist() == pytest.approx(
        GOLDEN_QUADRATIC, rel=1e-12,
    )
    assert path.score_tempering_log_weight(0.7) == pytest.approx(
        GOLDEN_LOG_WEIGHT, rel=1e-12,
    )


def test_of3p_sigmas_are_host_floats() -> None:
    """Diffusers rule: the reverse-SDE schedule must not live on the GPU."""
    kernel = _of3p_kernel()
    sigmas = kernel._sigmas()
    assert sigmas
    assert all(isinstance(s, float) for s in sigmas)
    assert all(not isinstance(s, torch.Tensor) for s in sigmas)


def test_batched_generate_path_accepts_per_walker_score_scale() -> None:
    """Cross-replica seeding passes a (B,) ``score_scale`` tensor."""
    batch = 4
    kernel = _of3p_kernel(multiplicity=batch)
    scales = torch.tensor([1.0, 0.9, 0.8, 0.7], dtype=torch.float64)
    path = kernel.generate_path(batch_size=batch, score_scale=scales)
    assert tuple(path.trajectory.shape[1:2]) == (batch,)


@pytest.mark.parametrize("name", sorted(KERNEL_BUILDERS))
def test_batched_suffix_keeps_the_walker_axis(name: str) -> None:
    """``(L, B)`` for B > 1 and ``(L,)`` for B == 1, matching _cat_stat."""
    batch = 5
    kernel = KERNEL_BUILDERS[name](multiplicity=batch)
    x0 = _initial_noise(kernel, batch)

    path = kernel.generate_suffix(x0, start_step=0, score_scale=0.7)
    n_steps = path.n_steps
    for field in (
        "step_score_linear",
        "step_score_quadratic",
        "step_eps_quadratic",
        "step_noise_dof",
    ):
        tensor = getattr(path, field)
        assert tensor is not None, f"{field} not recorded"
        assert tuple(tensor.shape) == (n_steps, batch), field

    single = kernel.generate_suffix(x0[:1], start_step=0, score_scale=0.7)
    for field in ("step_score_linear", "step_eps_quadratic"):
        assert getattr(single, field).ndim == 1, field


# --------------------------------------------------------------------------
# p1-joint-stats-euler: MBAR needs (E, D) as well as (L, Q)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(KERNEL_BUILDERS))
def test_joint_tempering_stats_are_recorded_and_usable(name: str) -> None:
    """All four PathStatSums channels finite; (E, D) non-zero on a noisy step."""
    kernel = KERNEL_BUILDERS[name]()
    torch.manual_seed(11)
    path = kernel.generate_suffix(
        _initial_noise(kernel, 1), start_step=0, score_scale=0.7,
    )

    assert path.has_score_tempering_stats
    assert path.has_joint_tempering_stats

    sums = path.stat_sums()
    assert sums is not None
    for name_, value in (
        ("eps_quadratic", sums.eps_quadratic),
        ("linear", sums.linear),
        ("quadratic", sums.quadratic),
        ("noise_dof", sums.noise_dof),
    ):
        assert math.isfinite(value), name_
    assert sums.eps_quadratic > 0.0
    assert sums.quadratic > 0.0
    # Every coordinate slot receives an independent increment, so a step
    # contributes 3 * N_atoms and only fully deterministic steps contribute 0.
    assert sums.noise_dof > 0.0
    assert sums.noise_dof % (3 * N_ATOMS) == 0.0

    # c == 1 must still reduce exactly to the score-tempering weight.
    assert path.joint_tempering_log_weight(
        score_scale=0.7, noise_scale=1.0,
    ) == pytest.approx(path.score_tempering_log_weight(0.7), rel=1e-12)


@pytest.mark.parametrize("name", sorted(KERNEL_BUILDERS))
def test_mbar_stats_requirement_is_satisfied(name: str) -> None:
    """mbar_states._require_stats must stop raising MissingPathStatistics."""
    from tps_cofolding.evaluation.tps.mbar_states import MissingPathStatistics

    kernel = KERNEL_BUILDERS[name]()
    torch.manual_seed(12)
    path = kernel.generate_suffix(
        _initial_noise(kernel, 1), start_step=0, score_scale=0.7,
    )
    sums = path.stat_sums()
    assert sums is not None
    try:
        assert math.isfinite(sums.eps_quadratic)
        assert math.isfinite(sums.noise_dof)
    except MissingPathStatistics as exc:  # pragma: no cover - guard
        pytest.fail(f"joint stats still missing: {exc}")


# --------------------------------------------------------------------------
# p1-of3p-batched-init: real batches through generate_path
# --------------------------------------------------------------------------


def test_of3p_generate_path_honours_batch_size() -> None:
    """148 is the campaign walker parity, so it must come straight off the core."""
    batch = 148
    kernel = _of3p_kernel(multiplicity=1)
    torch.manual_seed(5)
    path = kernel.generate_path(batch_size=batch, score_scale=0.7)

    assert tuple(path.trajectory.shape) == (N_STEPS + 1, batch, N_ATOMS, 3)
    assert tuple(path.step_score_linear.shape) == (N_STEPS, batch)
    assert tuple(path.step_noise_dof.shape) == (N_STEPS, batch)


def test_of3p_core_sample_initial_noise_batch_size() -> None:
    """The core itself must accept batch_size, mirroring BoltzSamplerCore."""
    kernel = _of3p_kernel(multiplicity=1)
    core = kernel._core
    assert tuple(core.sample_initial_noise().shape) == (1, N_ATOMS, 3)
    assert tuple(core.sample_initial_noise(batch_size=7).shape) == (7, N_ATOMS, 3)
    with pytest.raises(ValueError, match="batch_size"):
        core.sample_initial_noise(batch_size=0)


# --------------------------------------------------------------------------
# p1-batched-parity-test: row i of a batch == a lone run on the same noise
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(KERNEL_BUILDERS))
def test_batched_suffix_matches_serial_on_the_same_noise(
    name: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every walker and every statistic must be independent of the batching."""
    batch = 4
    kernel = KERNEL_BUILDERS[name](multiplicity=batch)
    x0 = _initial_noise(kernel, batch)
    # Decorrelate the walkers so a cross-walker mix-up cannot pass.
    torch.manual_seed(99)
    x0 = x0 + 0.1 * torch.randn_like(x0)

    torch.manual_seed(1234)
    tape = torch.randn(N_STEPS, batch, N_ATOMS, 3, dtype=x0.dtype)

    monkeypatch.setattr(torch, "randn_like", _NoiseTape(tape, list(range(batch))))
    batched = kernel.generate_suffix(x0, start_step=0, score_scale=0.7)

    fields = (
        "step_score_linear",
        "step_score_quadratic",
        "step_eps_quadratic",
        "step_noise_dof",
    )
    for row in range(batch):
        monkeypatch.setattr(torch, "randn_like", _NoiseTape(tape, [row]))
        serial = kernel.generate_suffix(
            x0[row : row + 1], start_step=0, score_scale=0.7,
        )
        assert torch.allclose(
            serial.trajectory, batched.trajectory[:, row : row + 1], atol=1e-6,
        ), f"trajectory mismatch on walker {row}"
        for field in fields:
            got = getattr(serial, field).reshape(-1)
            want = getattr(batched, field)[:, row]
            assert torch.allclose(got, want, rtol=1e-12, atol=1e-12), (
                f"{field} mismatch on walker {row}"
            )


# --------------------------------------------------------------------------
# p1-integrator-dispatch guard rail lives with the kernel builder tests, but
# the generic kernel must still reject a core it cannot score.
# --------------------------------------------------------------------------


def test_kernel_rejects_core_without_denoiser() -> None:
    session = SimpleNamespace(core=SimpleNamespace())
    with pytest.raises(TypeError, match="call_denoiser"):
        ScoreTemperingReverseSDEKernel(session, n_steps=N_STEPS)
