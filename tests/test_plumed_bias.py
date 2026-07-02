"""Tests for :class:`~tps_cofolding.physics.bias.plumed_bias.PlumedBias`."""

from __future__ import annotations

import random

import pytest
import torch

from tps_cofolding.evaluation.tps.loop import _sigmas_list, tps_step
from tps_cofolding.physics.bias.factory import build_bias
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.bias.plumed_bias import PlumedBias

from tests.plumed_helpers import (
    SyncCounter,
    harmonic_restraint_energy,
    opes_available,
    pytestmark_plumed,
    requires_opes,
    requires_plumed,
)
from tests.test_tps_loop import LoopFakeKernel, _always_reactive, _terminal_x_cv

pytestmark = [pytestmark_plumed, requires_plumed]

_OPES_PARAMS = {
    "barrier": 5.0,
    "biasfactor": 10.0,
    "sigma": 0.1,
    "no_zed": True,
    "fixed_sigma": True,
}


@requires_plumed
def test_restraint_matches_harmonic_formula(tmp_path) -> None:
    kbt = 2.4943398
    at, kappa = 0.5, 200.0

    with PlumedBias(
        ["cv"],
        kbt=kbt,
        method="restraint",
        params={"at": at, "kappa": kappa},
        work_dir=tmp_path,
    ) as bias:
        for step, cv in enumerate([0.0, 0.5, 1.0, 1.5], start=1):
            v = bias.session.evaluate([cv], step=step)
            expected = harmonic_restraint_energy(cv, at=at, kappa=kappa)
            assert v == pytest.approx(expected, rel=0.0, abs=1e-10)


@requires_opes
def test_opes_parity_acceptance_and_bias_differences(tmp_path) -> None:
    """Identical CV stream (with held/rejected repeats); compare TPS-relevant observables."""
    kbt = 2.4943398
    cv_stream = [0.12, 0.18, 0.18, 0.22, 0.22, 0.15, 0.28, 0.31, 0.31, 0.25, 0.33, 0.40]

    torch_opes = TorchOPESBias(
        ndim=1,
        kbt=kbt,
        barrier=5.0,
        biasfactor=10.0,
        pace=1,
        fixed_sigma=0.1,
        no_zed=True,
        device="cpu",
    )
    with PlumedBias(
        ["cv"],
        kbt=kbt,
        method="opes_metad",
        params=dict(_OPES_PARAMS),
        pace=1,
        work_dir=tmp_path,
        label="opes",
    ) as plumed_opes:
        for step, cv in enumerate(cv_stream, start=1):
            torch_opes.update(cv, step)
            plumed_opes.update(cv, step)

        assert plumed_opes.n_kernels >= 1
        assert torch_opes.n_kernels >= 1

        probe_pairs = [(0.15, 0.22), (0.22, 0.30), (0.30, 0.38), (0.18, 0.25)]
        for cv_a, cv_b in probe_pairs:
            delta_torch = float(torch_opes.evaluate(cv_b).item()) - float(
                torch_opes.evaluate(cv_a).item(),
            )
            delta_plumed = plumed_opes.session.evaluate([cv_b], step=99) - plumed_opes.session.evaluate(
                [cv_a],
                step=99,
            )
            assert delta_plumed == pytest.approx(delta_torch, abs=1.0)

        factor_pairs = [(0.30, 0.35), (0.25, 0.20), (0.33, 0.40)]
        for cv_old, cv_new in factor_pairs:
            f_torch = float(torch_opes.compute_acceptance_factor(cv_old, cv_new).item())
            f_plumed = float(plumed_opes.compute_acceptance_factor(cv_old, cv_new).item())
            assert f_plumed == pytest.approx(f_torch, rel=0.6)


@requires_opes
def test_opes_to_restraint_swap_smoke(tmp_path) -> None:
    """``build_bias`` can swap OPES for umbrella on the same CV names."""
    kbt = 1.0
    cv_names = ["cv"]
    restraint_dir = tmp_path / "restraint"
    opes_dir = tmp_path / "opes"
    restraint_dir.mkdir()
    opes_dir.mkdir()

    restraint = build_bias(
        cv_names,
        engine="plumed",
        method="restraint",
        kbt=kbt,
        params={"at": 0.0, "kappa": 50.0},
        work_dir=restraint_dir,
    )
    for step, cv in enumerate([0.1, 0.2, 0.15], start=1):
        restraint.update(cv, step)
    restraint.finalize()

    opes = build_bias(
        cv_names,
        engine="plumed",
        method="opes_metad",
        kbt=kbt,
        params={"barrier": 5.0, "biasfactor": 10.0, "sigma": 0.1},
        pace=1,
        work_dir=opes_dir,
    )
    for step, cv in enumerate([0.3, 0.35, 0.4], start=1):
        opes.update(cv, step)

    assert isinstance(opes, PlumedBias)
    assert opes.n_kernels >= 0
    opes.finalize()


@requires_plumed
def test_tps_step_sync_budget_cpu(monkeypatch) -> None:
    """``tps_step`` keeps host syncs bounded (one Metropolis ``.item()`` with bias)."""
    counter = SyncCounter()
    counter.patch(monkeypatch)

    kernel = LoopFakeKernel()
    init = kernel.generate_path(batch_size=1)
    opes = TorchOPESBias(ndim=1, kbt=1.0, biasfactor=10.0, device="cpu")
    rng = random.Random(0)

    tps_step(
        kernel,
        init,
        opes,
        _terminal_x_cv,
        shoot_index=2,
        reactivity_fn=_always_reactive,
        mc_step=1,
        rng=rng,
        current_sigmas=_sigmas_list(init),
        cv_committed=_terminal_x_cv(init.terminal),
    )

    assert counter.item_calls <= 2
    assert counter.cpu_calls <= 2


@pytest.mark.cuda
@requires_plumed
def test_tps_step_sync_budget_cuda(monkeypatch, requires_cuda) -> None:
    """GPU CVs + GPU bias: loop keeps acceptance-factor syncs bounded."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    counter = SyncCounter()
    counter.patch(monkeypatch)

    device = requires_cuda
    kernel = LoopFakeKernel()
    init = kernel.generate_path(batch_size=1)
    opes = TorchOPESBias(ndim=1, kbt=1.0, biasfactor=10.0, device=device)

    def cv_fn(x: torch.Tensor) -> torch.Tensor:
        return x[0, 0, 0].reshape(()).to(device)

    rng = random.Random(1)
    tps_step(
        kernel,
        init,
        opes,
        cv_fn,
        shoot_index=2,
        reactivity_fn=_always_reactive,
        mc_step=1,
        rng=rng,
        current_sigmas=_sigmas_list(init),
        cv_committed=cv_fn(init.terminal),
    )

    assert counter.item_calls <= 4
    assert counter.cpu_calls <= 3
