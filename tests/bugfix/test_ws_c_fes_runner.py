"""Workstream C bugfix tests for tps/fes_runner.py."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from tps_cofolding.evaluation.tps.fes_runner import (
    _finalize_opes_fes,
    _run_tps_collect,
    run_mdd_tps_fes,
    run_tps_fes,
)
from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.bias.opes_postprocess.colvar import OpesColvarRecorder


@dataclass
class FesFakeKernel:
    n_steps: int = 3

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    def generate_path(self, *, batch_size: int = 1) -> TPSPath:
        L = self.n_steps
        traj = torch.zeros(L + 1, batch_size, 4, 3)
        traj[-1, 0, 0, 0] = 1.0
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
        for j in range(n_suffix):
            frame = x_k.clone()
            frame[0, 0] = float(j + 1)
            frames.append(frame.unsqueeze(0))
        traj = torch.cat(frames, dim=0)
        sigmas = torch.linspace(5.0, 0.1, n_suffix + 1)
        return TPSPath(trajectory=traj, sigmas=sigmas)


def _always_reactive(_sigmas: list[float]) -> bool:
    return True


def _scalar_cv(x: torch.Tensor) -> torch.Tensor:
    return x[0, 0, 0].reshape(()).to(dtype=torch.float64)


def _2d_cv(x: torch.Tensor) -> torch.Tensor:
    v = float(x[0, 0, 0].item())
    return torch.tensor([v, v + 0.5], dtype=torch.float64)


class _ColvarTrackingOPES(TorchOPESBias):
    """Track evaluate/update ordering for COLVAR pre-update bias snapshots."""

    def __init__(self, ndim: int = 1) -> None:
        super().__init__(ndim=ndim, kbt=1.0, biasfactor=10.0, device="cpu")
        self.events: list[tuple[str, int]] = []

    def evaluate(self, cv: torch.Tensor) -> torch.Tensor:
        self.events.append(("evaluate", int(self.n_kernels)))
        return super().evaluate(cv)

    def update(self, cv_accepted, mc_step: int, *, defer: bool = False) -> None:
        del defer
        self.events.append(("update", int(self.n_kernels)))
        super().update(cv_accepted, mc_step)


def test_colvar_bias_snapshot_before_opes_update(tmp_path: Path) -> None:
    """COLVAR bias_kbt must reflect pre-deposit bias for reweighting."""
    kernel = FesFakeKernel()
    opes = _ColvarTrackingOPES(ndim=1)
    colvar_path = tmp_path / "COLVAR"
    recorder = OpesColvarRecorder(colvar_path, cv_names=["cv0"], device="cpu")

    _run_tps_collect(
        kernel,
        n_mc_steps=8,
        opes_bias=opes,
        cv_fn=_scalar_cv,
        init_path=None,
        reshuffle_prob=0.0,
        reactivity_fn=_always_reactive,
        checkpoint_root=None,
        log_path=None,
        checkpoint_interval=0,
        colvar_recorder=recorder,
    )

    eval_indices = [i for i, (kind, _) in enumerate(opes.events) if kind == "evaluate"]
    update_indices = [i for i, (kind, _) in enumerate(opes.events) if kind == "update"]
    assert eval_indices, "expected COLVAR evaluate calls"
    assert update_indices, "expected OPES update calls"
    for up_i in update_indices:
        j = up_i - 1
        while j >= 0 and opes.events[j][0] != "evaluate":
            j -= 1
        assert j >= 0, "each update must follow an evaluate snapshot"
        _, n_kernels_at_eval = opes.events[j]
        _, n_kernels_at_update = opes.events[up_i]
        assert n_kernels_at_eval == n_kernels_at_update


def test_live_plot_cvs_getter_does_not_pad_1d_to_2d(tmp_path: Path) -> None:
    """1-D CV live plots must not zero-pad a synthetic second dimension."""
    kernel = FesFakeKernel()
    opes = TorchOPESBias(ndim=1, kbt=1.0, biasfactor=10.0, device="cpu")
    captured: list[np.ndarray] = []

    plot_cfg = {
        "target_name": "t",
        "cv_x": "cv0",
        "cv_y": "cv0",
        "cv_names": ("cv0", "cv0"),
        "output_dir": tmp_path,
        "reference_fes": None,
        "n_grid_points": 8,
        "native_cv": None,
        "device": "cpu",
    }

    with patch(
        "tps_cofolding.evaluation.tps.fes_runner.make_live_opes_fes_plot_callback",
    ) as mock_make_cb:
        def _capture(*_args, **kwargs):
            getter = kwargs["sample_cvs_getter"]

            def cb(_step: int, _entry: dict) -> None:
                captured.append(getter())

            return cb

        mock_make_cb.side_effect = _capture
        _run_tps_collect(
            kernel,
            n_mc_steps=6,
            opes_bias=opes,
            cv_fn=_scalar_cv,
            init_path=None,
            reshuffle_prob=0.0,
            reactivity_fn=_always_reactive,
            checkpoint_root=None,
            log_path=None,
            checkpoint_interval=0,
            colvar_recorder=None,
            fes_plot_interval=1,
            fes_plot_config=plot_cfg,
        )

    assert captured, "live callback should have fired"
    arr = captured[-1]
    assert arr.ndim == 2
    assert arr.shape[1] == 1


def test_finalize_opes_fes_passes_per_dim_sigma_vector(tmp_path: Path) -> None:
    """2-D reweight FES needs per-dimension sigma, not a scalar mean."""
    opes = TorchOPESBias(ndim=2, kbt=1.0, biasfactor=10.0, device="cpu")
    cv = torch.tensor([0.2, 0.8], dtype=torch.float64)
    for step in range(5):
        opes.update(cv + 0.01 * step, step + 1)

    colvar = tmp_path / "COLVAR"
    lines = ["#! FIELDS time cv0 cv1 opes.bias"]
    for i in range(5):
        lines.append(f"{i} 0.2 0.8 {0.1 * i}")
    colvar.write_text("\n".join(lines) + "\n")

    captured_sigma: list[np.ndarray] = []

    def _fake_reweight(*args, **kwargs):
        captured_sigma.append(np.asarray(kwargs["sigma"], dtype=np.float64))
        from tps_cofolding.evaluation.tps.opes_fes_estimate import OpesKernelFesResult

        axis_x = kwargs["axis_x"]
        axis_y = kwargs["axis_y"]
        nx, ny = len(axis_x), len(axis_y)
        return OpesKernelFesResult(
            target_name="t",
            cv_x="cv0",
            cv_y="cv1",
            x_centres=axis_x,
            y_centres=axis_y,
            fes_2d_kbt=np.zeros((ny, nx)),
            fes_x_kbt=np.zeros(nx),
            fes_y_kbt=np.zeros(ny),
            kbt=1.0,
            n_kernels=5,
            method="opes_reweight",
        )

    with patch(
        "tps_cofolding.evaluation.tps.fes_runner.estimate_opes_reweight_fes",
        side_effect=_fake_reweight,
    ):
        _finalize_opes_fes(
            opes,
            "t",
            "cv0",
            "cv1",
            output_dir=None,
            cv_names=("cv0", "cv1"),
            reference_fes=None,
            min_kernels=1,
            n_grid_points=8,
            n_accepted=5,
            fes_reweight=True,
            colvar_path=colvar,
            device="cpu",
        )

    assert captured_sigma
    sig = captured_sigma[0]
    assert sig.shape == (2,)
    assert sig.ndim == 1


def test_run_tps_fes_fills_target_cv_samples_from_sample_cvs() -> None:
    kernel = FesFakeKernel()
    native = np.zeros((4, 3), dtype=np.float64)
    ca_idx = np.arange(4, dtype=np.int64)
    opes = TorchOPESBias(ndim=2, kbt=1.0, biasfactor=10.0, device="cpu")

    _, samples, collection = run_tps_fes(
        kernel,
        native,
        ca_idx,
        "test_target",
        n_mc_steps=6,
        opes_bias=opes,
        cv_fn=_2d_cv,
        reactivity_fn=_always_reactive,
        reshuffle_prob=0.0,
        min_kernels=1,
        cv_x="rg",
        cv_y="rmsd",
    )
    assert collection.sample_cvs is not None
    assert collection.sample_cvs.shape[0] >= 1
    assert samples.rg.shape[0] == collection.sample_cvs.shape[0]
    assert samples.rmsd.shape[0] == collection.sample_cvs.shape[0]
    np.testing.assert_allclose(samples.rg, collection.sample_cvs[:, 0])
    np.testing.assert_allclose(samples.rmsd, collection.sample_cvs[:, 1])


def test_run_mdd_tps_fes_fills_target_cv_samples() -> None:
    kernel = FesFakeKernel()
    native = np.zeros((4, 3), dtype=np.float64)
    opes = TorchOPESBias(ndim=2, kbt=1.0, biasfactor=10.0, device="cpu")

    _, samples, collection = run_mdd_tps_fes(
        kernel,
        native,
        "mdd_target",
        topo_npz="dummy.npz",
        n_mc_steps=6,
        opes_bias=opes,
        cv_fn=_2d_cv,
        reactivity_fn=_always_reactive,
        reshuffle_prob=0.0,
        min_kernels=1,
    )
    assert collection.sample_cvs is not None
    assert samples.ligand_rmsd.shape[0] == collection.sample_cvs.shape[0]
    assert samples.ligand_contacts.shape[0] == collection.sample_cvs.shape[0]
    np.testing.assert_allclose(samples.ligand_rmsd, collection.sample_cvs[:, 0])
    np.testing.assert_allclose(samples.ligand_contacts, collection.sample_cvs[:, 1])
