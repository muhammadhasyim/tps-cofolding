"""An explicit step-count override must re-discretize, not truncate.

Every TPS kernel that accepts ``n_steps`` sits behind a session that has
already called ``core.build_schedule(system.diffusion_steps)``. So by the time
the override reaches the kernel the schedule exists at the campaign's length,
and a guard of the form ``if schedule is None: build_schedule(override)`` never
fires. ``n_steps`` then reports the override while the walk indexes the longer
schedule and stops partway down it -- the path ends at a mid-schedule sigma, on
a partially denoised structure, and nothing in the output says so.

Three classes carry an ``_n_steps_override``. ``BoltzHeunKernel`` is covered in
``test_boltz_heun_kernel.py``; the other two are covered here so the invariant
is asserted at every site rather than only at the one that was noticed first.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import pytest
import torch

from tps_cofolding.backends.base import CofoldBackendCapability
from tps_cofolding.backends.boltz.reverse_sde_sampler import BoltzReverseSDECore
from tps_cofolding.evaluation.tps.generic_kernel import GenericSamplerKernel

#: Sigma range every fake schedule spans, coarse or fine. The whole point of a
#: re-discretization is that the endpoints do not move.
SIGMA_START = 8.0
SIGMA_END = 0.05


@dataclass(frozen=True)
class _Entry:
    sigma_tm: float
    sigma_t: float
    gamma: float = 0.0
    t_hat: float = 0.0
    noise_var: float = 0.01


@dataclass
class _FakeDiffusion:
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))


@dataclass
class FakeCore:
    """Sampler core that records how many times its schedule was built."""

    n_steps: int = 8
    multiplicity: int = 1
    n_atoms: int = 4
    diffusion: _FakeDiffusion = field(default_factory=_FakeDiffusion)
    _schedule: list[_Entry] | None = None
    build_calls: int = 0

    def build_schedule(self, num_sampling_steps: int | None = None) -> None:
        n = int(num_sampling_steps if num_sampling_steps is not None else self.n_steps)
        self.build_calls += 1
        sigmas = torch.linspace(SIGMA_START, SIGMA_END, n + 1).tolist()
        self._schedule = [
            _Entry(sigma_tm=sigmas[i], sigma_t=sigmas[i + 1], t_hat=sigmas[i])
            for i in range(n)
        ]

    @property
    def schedule(self) -> list[_Entry]:
        if self._schedule is None:
            self.build_schedule()
        assert self._schedule is not None
        return self._schedule

    @property
    def num_sampling_steps(self) -> int:
        return len(self.schedule)

    @property
    def device(self) -> torch.device:
        return self.diffusion.device

    def sample_initial_noise(self, batch_size: int | None = None) -> torch.Tensor:
        b = self.multiplicity if batch_size is None else int(batch_size)
        return torch.full((b, self.n_atoms, 3), SIGMA_START)

    def generate_segment(
        self,
        atom_coords: torch.Tensor,
        start_step: int,
        end_step: int,
        *,
        noise_scale: float = 1.0,
        score_scale: float = 1.0,
        schedule_power: float = 2.0,
        eps_overrides: Sequence[torch.Tensor | None] | None = None,
    ) -> tuple[list[torch.Tensor], list[dict[str, Any]]]:
        del noise_scale, score_scale, schedule_power, eps_overrides
        schedule = self.schedule
        traj = [atom_coords.clone()]
        meta: list[dict[str, Any]] = []
        x = atom_coords
        for step in range(int(start_step), int(end_step)):
            x = x * 0.9
            traj.append(x.clone())
            meta.append({"sigma_t": schedule[step].sigma_t})
        return traj, meta


def _capability() -> CofoldBackendCapability:
    return CofoldBackendCapability(
        name="fake", n_atoms=4, has_explicit_hydrogens=False,
    )


# --------------------------------------------------------------------------
# GenericSamplerKernel: backs OF3pKernel, ProtenixKernel and DeCAFKernel
# --------------------------------------------------------------------------


def test_generic_kernel_rebuilds_a_schedule_of_the_wrong_length() -> None:
    core = FakeCore(n_steps=8)
    core.build_schedule(8)
    kernel = GenericSamplerKernel(
        core, capability=_capability(), n_steps=4,  # type: ignore[arg-type]
    )

    path = kernel.generate_path(batch_size=1)

    assert core._schedule is not None
    assert len(core._schedule) == 4
    assert path.n_steps == 4
    # Endpoints unmoved: a coarser walk over the same sigma range. approx
    # because the fake builds its sigmas in float32, as the real cores do.
    assert path.sigmas[0].item() == pytest.approx(SIGMA_START)
    assert path.sigmas[-1].item() == pytest.approx(SIGMA_END)


def test_generic_kernel_leaves_an_agreeing_schedule_alone() -> None:
    core = FakeCore(n_steps=6)
    core.build_schedule(6)
    calls = core.build_calls
    GenericSamplerKernel(
        core, capability=_capability(), n_steps=6,  # type: ignore[arg-type]
    ).generate_path(batch_size=1)
    assert core.build_calls == calls
    GenericSamplerKernel(
        core, capability=_capability(),  # type: ignore[arg-type]
    ).generate_path(batch_size=1)
    assert core.build_calls == calls


def test_generic_kernel_builds_an_absent_schedule_at_the_override() -> None:
    core = FakeCore(n_steps=8)
    assert core._schedule is None
    GenericSamplerKernel(
        core, capability=_capability(), n_steps=3,  # type: ignore[arg-type]
    ).generate_path(batch_size=1)
    assert core._schedule is not None
    assert len(core._schedule) == 3


def test_generic_kernel_rebuild_reaches_generate_suffix() -> None:
    core = FakeCore(n_steps=10)
    core.build_schedule(10)
    kernel = GenericSamplerKernel(
        core, capability=_capability(), n_steps=5,  # type: ignore[arg-type]
    )
    suffix = kernel.generate_suffix(torch.full((1, 4, 3), SIGMA_START), start_step=2)
    assert core._schedule is not None
    assert len(core._schedule) == 5
    assert suffix.n_steps == 3


# --------------------------------------------------------------------------
# BoltzReverseSDECore
# --------------------------------------------------------------------------


def test_reverse_sde_core_rebuilds_and_drops_the_stale_effective_sigmas() -> None:
    """The cached effective sigmas are derived from the schedule.

    Rebuilding without clearing them would leave the core reporting the
    campaign-length sigma list while integrating the coarser schedule, which is
    the same defect one level up.
    """
    core = FakeCore(n_steps=8)
    core.build_schedule(8)
    wrapper = BoltzReverseSDECore(core, n_steps=4)

    # Resolution is lazy, so touch the accessor that drives it before asserting.
    # Recomputed from the rebuilt schedule, not the 8-entry one: one boundary
    # per schedule entry plus the final sigma.
    assert len(wrapper.effective_sigmas) == 4 + 1
    assert core._schedule is not None
    assert len(core._schedule) == 4
    assert wrapper.effective_sigmas[0] == pytest.approx(SIGMA_START)
    assert wrapper.effective_sigmas[-1] == pytest.approx(SIGMA_END)
    # n_steps counts the four stochastic transitions plus the terminal denoise
    # this core appends whenever the last effective sigma is above zero.
    assert wrapper.n_steps == 5


def test_reverse_sde_core_leaves_an_agreeing_schedule_alone() -> None:
    core = FakeCore(n_steps=5)
    core.build_schedule(5)
    calls = core.build_calls
    wrapper = BoltzReverseSDECore(core, n_steps=5)
    assert len(wrapper.effective_sigmas) == 5 + 1
    assert core.build_calls == calls
