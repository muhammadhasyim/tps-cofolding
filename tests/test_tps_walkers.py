"""Tests for multi-walker (batched) TPS loop and batched OPES acceptance."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.loop import run_tps, run_tps_walkers
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias


@dataclass
class MultiWalkerFakeKernel:
    """Fake kernel that produces walker-distinct terminals for R>1 tests."""

    n_steps: int = 4

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    def generate_path(self, *, batch_size: int = 1) -> TPSPath:
        L = self.n_steps
        base = torch.linspace(10.0, 0.1, L + 1).view(L + 1, 1, 1, 1)
        traj = base.expand(L + 1, batch_size, 2, 3).clone()
        for b in range(batch_size):
            traj[-1, b, 0, 0] = 1.0 + 0.5 * b + float(torch.randn(())) * 0.01
        sigmas = torch.linspace(10.0, 0.1, L + 1)
        return TPSPath(trajectory=traj, sigmas=sigmas)

    def generate_suffix(
        self,
        x_k: torch.Tensor,
        start_step: int,
        *,
        batch_size: int | None = None,
        score_scale: float = 1.0,
        noise_scale: float = 1.0,
    ) -> TPSPath:
        del batch_size, score_scale, noise_scale
        L = self.n_steps
        n_suffix = L - start_step
        frames = [x_k.unsqueeze(0)]
        x = x_k
        for _ in range(n_suffix):
            frame = x.clone()
            frame[:, 0, 0] = frame[:, 0, 0] + torch.randn(frame.shape[0]) * 0.1
            frames.append(frame.unsqueeze(0))
            x = frame
        traj = torch.cat(frames, dim=0)
        sigmas = torch.linspace(5.0, 0.1, n_suffix + 1)
        return TPSPath(trajectory=traj, sigmas=sigmas)


def _first_atom_x_cv(x: torch.Tensor) -> torch.Tensor:
    """CV on a frame: first-atom x coordinate; accepts (N,3) or (1,N,3)."""
    t = x[0] if x.dim() == 3 else x
    return t[0, 0].reshape(())


def _make_opes() -> TorchOPESBias:
    return TorchOPESBias(
        ndim=1,
        kbt=1.0,
        biasfactor=10.0,
        fixed_sigma=0.1,
        device="cpu",
    )


def test_batched_acceptance_factor_matches_scalar() -> None:
    opes = _make_opes()
    for i, c in enumerate([0.1, 0.5, 0.9, 0.3, 0.7]):
        opes.update(torch.tensor([c]), mc_step=i + 1)

    cv_old = torch.tensor([[0.2], [0.6], [0.8]])
    cv_new = torch.tensor([[0.4], [0.5], [0.1]])
    batched = opes.compute_acceptance_factor_batch(cv_old, cv_new)
    assert batched.shape == (3,)
    for i in range(3):
        scalar = opes.compute_acceptance_factor(cv_old[i], cv_new[i]).reshape(())
        assert torch.allclose(batched[i], scalar, atol=1e-5)


def test_batched_acceptance_factor_no_kernels_is_ones() -> None:
    opes = _make_opes()
    cv_old = torch.zeros(4, 1)
    cv_new = torch.ones(4, 1)
    factors = opes.compute_acceptance_factor_batch(cv_old, cv_new)
    assert torch.allclose(factors, torch.ones(4, dtype=factors.dtype))


def test_run_tps_walkers_seeded_accept_sequence_is_stable() -> None:
    """Pin a seeded walker chain. Removing the dead filters is a no-op here."""
    torch.manual_seed(7)
    kernel = MultiWalkerFakeKernel()
    opes = _make_opes()
    path, _bias, stats = run_tps_walkers(
        kernel,
        3,
        n_rounds=8,
        opes_bias=opes,
        cv_fn=_first_atom_x_cv,
        reshuffle_prob=0.25,
        seed=7,
    )
    accepted = [int(row["n_accepted_walkers"]) for row in stats]
    assert accepted == [3, 3, 3, 3, 3, 3, 3, 3]
    assert torch.allclose(
        path.terminal[:, 0, 0],
        torch.tensor([7.2829241753, 7.2991242409, 8.0179948807]),
        atol=1e-6,
        rtol=0.0,
    )


def test_run_tps_walkers_shapes_and_stats() -> None:
    torch.manual_seed(0)
    R = 3
    kernel = MultiWalkerFakeKernel()
    opes = _make_opes()

    collected: list[torch.Tensor] = []

    def _terminal_cb(mc_step: int, terminal: torch.Tensor, accepted: bool) -> None:
        assert accepted is True
        assert terminal.shape == (1, 2, 3)
        collected.append(terminal.detach().clone())

    final_path, bias, stats = run_tps_walkers(
        kernel,
        R,
        n_rounds=6,
        opes_bias=opes,
        cv_fn=_first_atom_x_cv,
        reshuffle_prob=0.5,
        terminal_callback=_terminal_cb,
        seed=0,
    )
    assert len(stats) == 6
    assert final_path.trajectory.shape[1] == R
    for s in stats:
        assert s["n_walkers"] == R
        assert 0 <= s["n_accepted_walkers"] <= R
        assert s["move"] in ("shoot", "reshuffle")
    # Every collected terminal corresponds to one accepted walker.
    total_accepted = sum(s["n_accepted_walkers"] for s in stats)
    assert len(collected) == total_accepted
    # OPES received one deposition per walker per step (step 1 skipped like PLUMED).
    assert int(bias.counter) == 1 + 5 * R


def test_run_tps_walkers_requires_batched_bias() -> None:
    class _NoBatchBias:
        n_kernels = 0

        def compute_acceptance_factor(self, cv_old, cv_new):  # noqa: ANN001
            return torch.ones(())

        def update(self, cv, mc_step):  # noqa: ANN001
            return None

    kernel = MultiWalkerFakeKernel()
    with pytest.raises(RuntimeError, match="torch OPES"):
        run_tps_walkers(
            kernel,
            2,
            n_rounds=2,
            opes_bias=_NoBatchBias(),
            cv_fn=_first_atom_x_cv,
        )


def test_run_tps_collect_walkers_writes_ensemble(tmp_path) -> None:
    """End-to-end runner path (dispatch + per-walker collection + checkpoint)."""
    import numpy as np

    from tps_cofolding.evaluation.tps.fes_runner import _run_tps_collect

    torch.manual_seed(0)
    R = 3
    kernel = MultiWalkerFakeKernel()
    opes = _make_opes()

    (
        coords,
        weights,
        sample_cvs,
        sample_times,
        _reweight,
        final_path,
        _bias,
        stats,
    ) = _run_tps_collect(
        kernel,
        n_mc_steps=8,
        opes_bias=opes,
        cv_fn=_first_atom_x_cv,
        init_path=None,
        reshuffle_prob=0.5,
        checkpoint_root=tmp_path,
        log_path=tmp_path / "tps_mc.jsonl",
        checkpoint_interval=2,
        colvar_recorder=None,
        cv_names=("cvx",),
        n_walkers=R,
    )

    total_accepted = sum(s["n_accepted_walkers"] for s in stats if "n_accepted_walkers" in s)
    assert coords.shape[0] == total_accepted
    assert coords.shape[0] >= 1
    assert sample_cvs.shape[0] == coords.shape[0]
    assert final_path.trajectory.shape[1] == R

    # Final ensemble npz written and loadable (atomic write, no BadZipFile).
    ens = tmp_path / "tps_terminal_ensemble.npz"
    assert ens.is_file()
    z = np.load(ens, allow_pickle=True)
    assert int(z["n_accepted"]) == coords.shape[0]
    assert z["coords"].shape[0] == coords.shape[0]


def test_single_walker_run_tps_unchanged_smoke() -> None:
    """R==1 still uses run_tps; the batched path must not be required for it."""
    torch.manual_seed(1)
    kernel = MultiWalkerFakeKernel()
    init = kernel.generate_path(batch_size=1)
    _, _, stats = run_tps(
        kernel,
        init_path=init,
        n_rounds=4,
        opes_bias=_make_opes(),
        cv_fn=_first_atom_x_cv,
        reshuffle_prob=0.0,
    )
    assert len(stats) == 4


def test_update_batch_matches_sequential_explore() -> None:
    """Batched OPES deposition matches R sequential updates in explore mode."""
    torch.manual_seed(42)
    mc_step = 4
    cvs = torch.tensor([[0.2], [0.5], [0.8], [0.3]])

    seq = TorchOPESBias(ndim=1, kbt=1.0, biasfactor=10.0, device="cpu", explore=True, pace=1)
    bat = TorchOPESBias(ndim=1, kbt=1.0, biasfactor=10.0, device="cpu", explore=True, pace=1)

    for i in range(3):
        seq.update(torch.tensor([0.1 + 0.1 * i]), mc_step=i + 1)
        bat.update_batch(torch.tensor([[0.1 + 0.1 * i]]), mc_step=i + 1)

    for i in range(cvs.shape[0]):
        seq.update(cvs[i], mc_step=mc_step)
    bat.update_batch(cvs, mc_step=mc_step)

    assert seq.n_kernels == bat.n_kernels
    assert torch.allclose(seq.centers[: seq.n_kernels], bat.centers[: bat.n_kernels], atol=1e-4)
    assert torch.allclose(seq.heights[: seq.n_kernels], bat.heights[: bat.n_kernels], atol=1e-4)
    assert torch.allclose(seq.sigmas[: seq.n_kernels], bat.sigmas[: bat.n_kernels], atol=1e-4)
    assert seq.counter == bat.counter
