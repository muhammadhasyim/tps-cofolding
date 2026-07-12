"""TPS+OPES terminal ensemble collection and OPES kernel STATE FES estimation."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tps_cofolding.evaluation.tps.kernel import TPSForwardKernel, TPSPath
from tps_cofolding.evaluation.tps.loop import run_tps
from tps_cofolding.evaluation.tps.opes_fes_estimate import (
    OpesKernelFesResult,
    estimate_opes_kernel_fes,
    estimate_opes_reweight_fes,
    make_live_opes_fes_plot_callback,
    target_fes_result_from_opes_kernel,
    write_opes_fes_plot_artifacts,
)
from tps_cofolding.physics.bias.cv_registry import make_gpu_cv_fn_from_specs
from tps_cofolding.physics.bias import EnhancedSamplingBias
from tps_cofolding.physics.bias.introspection import (
    as_plumed_opes_bias,
    as_torch_opes_bias,
    resolve_bias_method_engine,
)
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.bias.opes_postprocess.colvar import OpesColvarRecorder
from tps_cofolding.physics.bias.reweighting import (
    ReweightResult,
    compute_unbiased_weights_from_bias,
    evaluate_bias_kbt,
)
from tps_cofolding.evaluation.tps.boltzmann import effective_sample_size, summarize_reweight_diagnostics

logger = logging.getLogger(__name__)


def _torch_opes_bias(bias: EnhancedSamplingBias | None) -> TorchOPESBias | None:
    """Return the inner :class:`TorchOPESBias` when wrapped in :class:`CompositeBias`."""
    return as_torch_opes_bias(bias)


def _plumed_bias(bias: EnhancedSamplingBias | None) -> Any | None:
    """Return inner :class:`PlumedBias` for OPES methods when wrapped in :class:`CompositeBias`."""
    return as_plumed_opes_bias(bias)


def estimate_kernel_fes_from_bias(
    opes_bias: EnhancedSamplingBias,
    target_name: str,
    cv_x: str,
    cv_y: str,
    *,
    output_dir: Path | str | None = None,
    cv_names: tuple[str, str] | None = None,
    reference_fes: Path | str | None = None,
    n_grid_points: int = 80,
    min_kernels: int = 1,
    mintozero: bool = True,
    device: torch.device | str | None = None,
    sample_cvs: np.ndarray | None = None,
    native_cv: tuple[float, float] | None = None,
    axis_x_bounds: tuple[float, float] | None = None,
    axis_y_bounds: tuple[float, float] | None = None,
) -> OpesKernelFesResult:
    """Estimate kernel STATE FES from torch or PLUMED OPES bias."""
    torch_opes = _torch_opes_bias(opes_bias)
    if torch_opes is not None:
        return estimate_opes_kernel_fes(
            torch_opes,
            target_name,
            cv_x,
            cv_y,
            output_dir=output_dir,
            cv_names=cv_names,
            reference_fes=reference_fes,
            n_grid_points=n_grid_points,
            min_kernels=min_kernels,
            mintozero=mintozero,
            device=device,
            sample_cvs=sample_cvs,
            native_cv=native_cv,
            axis_x_bounds=axis_x_bounds,
            axis_y_bounds=axis_y_bounds,
        )
    plumed_opes = _plumed_bias(opes_bias)
    if plumed_opes is not None:
        from tps_cofolding.physics.bias.plumed_state import (
            estimate_opes_kernel_fes_from_plumed_bias,
        )

        return estimate_opes_kernel_fes_from_plumed_bias(
            plumed_opes,
            target_name,
            cv_x,
            cv_y,
            output_dir=output_dir,
            cv_names=cv_names,
            reference_fes=reference_fes,
            n_grid_points=n_grid_points,
            min_kernels=min_kernels,
            mintozero=mintozero,
            device=device,
            sample_cvs=sample_cvs,
            native_cv=native_cv,
        )
    raise RuntimeError("OPES bias is required for kernel STATE FES estimation")


__all__ = [
    "TpsFesCollection",
    "make_ca_rg_rmsd_cv_fn",
    "make_chignolin_hill_cv_fn",
    "make_mdd_ligand_cv_fn",
    "opes_unbiased_reweights",
    "run_mdd_tps_fes",
    "run_tps_fes",
]


@dataclass(frozen=True)
class TpsFesCollection:
    """Terminal frames and OPES diagnostics from a TPS+OPES run."""

    terminal_coords_ang: np.ndarray
    opes_weights: np.ndarray
    stats: list[dict[str, Any]]
    final_path: TPSPath
    opes_fes: OpesKernelFesResult | None = None
    opes_reweight_fes: OpesKernelFesResult | None = None
    sample_cvs: np.ndarray | None = None
    cv_names: tuple[str, ...] | None = None
    reweight_method: str | None = None
    sample_times: np.ndarray | None = None
    terminal_energies_kj_mol: np.ndarray | None = None
    boltzmann_diagnostics: dict[str, float | str | bool] | None = None


def _effective_checkpoint_interval(base: int, n_collected: int) -> int:
    """Grow the partial-checkpoint interval with ensemble size.

    Re-serializing the whole ensemble every ``base`` accepted frames makes the
    total partial-write volume O(N^2) and leaves the GPU idle for seconds late
    in long runs. Growing the interval geometrically keeps that write volume
    ~O(N) (roughly a fixed number of partial checkpoints per size decade) while
    still snapshotting often enough for crash recovery.
    """
    if base <= 0:
        return base
    scale = 1
    while base * scale * 20 < max(int(n_collected), 0):
        scale *= 10
    return base * scale


def _save_terminal_ensemble_npz(
    path: Path,
    *,
    coords: np.ndarray,
    weights: np.ndarray,
    sample_cvs: np.ndarray,
    cv_names: tuple[str, ...] | None,
    reweight_method: str,
    sample_times: np.ndarray,
    partial: bool,
    bias_method: str | None = None,
    bias_engine: str | None = None,
    terminal_energies_kj_mol: np.ndarray | None = None,
    n_eff: float | None = None,
    compress: bool = True,
) -> None:
    payload: dict[str, Any] = {
        "coords": coords.astype(np.float32),
        "weights": weights.astype(np.float32),
        "sample_cvs": sample_cvs.astype(np.float32),
        "sample_times": sample_times.astype(np.float64),
        "reweight_method": np.array(reweight_method),
        "n_accepted": np.int64(coords.shape[0]),
        "partial": np.int8(1 if partial else 0),
    }
    if terminal_energies_kj_mol is not None and terminal_energies_kj_mol.size:
        payload["terminal_energies_kj_mol"] = np.asarray(
            terminal_energies_kj_mol,
            dtype=np.float64,
        )
    if n_eff is not None:
        payload["n_eff"] = np.float64(n_eff)
    if cv_names is not None:
        payload["cv_names"] = np.array(list(cv_names))
    if bias_method is not None:
        payload["bias_method"] = np.array(bias_method)
    if bias_engine is not None:
        payload["bias_engine"] = np.array(bias_engine)
    # Write to a temp path then atomically rename so concurrent readers never
    # observe a half-written (BadZipFile) archive. ``np.savez`` appends ".npz"
    # to a path without that suffix, so write to an explicit "<path>.tmp.npz".
    tmp_path = path.with_name(path.name + ".tmp.npz")
    save_fn = np.savez_compressed if compress else np.savez
    save_fn(tmp_path, **payload)
    import os

    os.replace(tmp_path, path)


def make_ca_rg_rmsd_cv_fn(
    native_ang: np.ndarray,
    ca_indices: np.ndarray,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return ``(B,N,3) -> (2,)`` CV function with Rg/RMSD in nm.

    RMSD uses Kabsch-aligned Cα superposition, matching GB99dms reference FES.
    """
    cv_fn, _, _ = make_gpu_cv_fn_from_specs(
        ["rg", "rmsd"],
        reference_coords=native_ang,
        ca_indices=ca_indices,
        scale_distance_to_nm=True,
    )
    return cv_fn


def make_mdd_ligand_cv_fn(
    native_ang: np.ndarray,
    topo_npz: str | Path,
    *,
    cv_names: tuple[str, str] = ("ligand_rmsd", "ligand_contacts"),
    all_atom_topology: Any | None = None,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return ``(B,N,3) -> (2,)`` CV function with ligand RMSD (nm) and contacts."""
    names = tuple(str(n).strip().lower() for n in cv_names)
    cv_fn, _, _ = make_gpu_cv_fn_from_specs(
        list(names),
        reference_coords=native_ang,
        topo_npz=topo_npz,
        all_atom_topology=all_atom_topology,
        scale_distance_to_nm=True,
    )
    return cv_fn


def make_chignolin_hill_cv_fn(
    atom_keys: Sequence[tuple[str, int, str]],
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return ``coords -> (d_asp3n_gly7o, d_asp3n_thr8o)`` in Å."""
    from tps_cofolding.evaluation.chignolin_hill_cvs import make_chignolin_hill_cv_fn as _make

    cv_fn, _, _ = _make(atom_keys)
    return cv_fn


def opes_unbiased_reweights(
    opes_bias: EnhancedSamplingBias | None,
    cv_fn: Callable[[torch.Tensor], torch.Tensor],
    terminal_coords_ang: np.ndarray,
    *,
    terminal_cvs: np.ndarray | None = None,
    terminal_times: np.ndarray | None = None,
    terminal_bias_kbt: np.ndarray | None = None,
) -> np.ndarray:
    """Return unbiased importance weights for terminal frames.

    When terminal CV/bias rows are supplied (from online COLVAR recording),
    delegates to :func:`compute_unbiased_weights_from_bias`. Otherwise falls
    back to evaluating the bias at each terminal frame (torch/PLUMED/umbrella).
    """
    coords = np.asarray(terminal_coords_ang, dtype=np.float64)
    if coords.ndim == 2:
        coords = coords[None]
    n = int(coords.shape[0])
    if n == 0 or opes_bias is None or cv_fn is None:
        return np.ones(max(n, 0), dtype=np.float64)

    if terminal_cvs is not None and terminal_bias_kbt is not None:
        times = (
            np.asarray(terminal_times, dtype=np.float64).ravel()
            if terminal_times is not None
            else np.arange(n, dtype=np.float64)
        )
        result = compute_unbiased_weights_from_bias(
            opes_bias,
            terminal_cvs,
            times,
            np.asarray(terminal_bias_kbt, dtype=np.float64).ravel(),
        )
        return result.weights

    cvs_list: list[np.ndarray] = []
    bias_kbt_list: list[float] = []
    for idx in range(n):
        term = torch.tensor(coords[idx], dtype=torch.float64)
        if term.ndim == 2:
            term = term.unsqueeze(0)
        cv = cv_fn(term)
        if cv.ndim == 0:
            cv = cv.reshape(1)
        cvs_list.append(cv.detach().reshape(-1).cpu().numpy())
        bias_kbt_list.append(evaluate_bias_kbt(opes_bias, cv, mc_step=idx + 1))
    cvs_arr = np.stack(cvs_list, axis=0)
    bias_arr = np.asarray(bias_kbt_list, dtype=np.float64)
    times = np.arange(1, n + 1, dtype=np.float64)
    result = compute_unbiased_weights_from_bias(opes_bias, cvs_arr, times, bias_arr)
    return result.weights


def _fes_plot_config(
    *,
    target_name: str,
    cv_x: str,
    cv_y: str,
    cv_names: tuple[str, str],
    output_dir: Path | str | None,
    reference_fes: Path | str | None,
    n_grid_points: int,
    native_cv: tuple[float, float] | None,
    device: torch.device | str | None,
    axis_x_bounds: tuple[float, float] | None = None,
    axis_y_bounds: tuple[float, float] | None = None,
) -> dict[str, Any] | None:
    if output_dir is None:
        return None
    return {
        "target_name": target_name,
        "cv_x": cv_x,
        "cv_y": cv_y,
        "cv_names": cv_names,
        "output_dir": output_dir,
        "reference_fes": reference_fes,
        "n_grid_points": n_grid_points,
        "native_cv": native_cv,
        "device": device,
        "axis_x_bounds": axis_x_bounds,
        "axis_y_bounds": axis_y_bounds,
    }


def _run_tps_collect(
    kernel: TPSForwardKernel,
    *,
    n_mc_steps: int,
    opes_bias: EnhancedSamplingBias | None,
    cv_fn: Callable[[torch.Tensor], torch.Tensor] | None,
    init_path: TPSPath | None,
    reshuffle_prob: float,
    reactivity_fn: Callable[[list[float]], bool] | None,
    checkpoint_root: Path | str | None,
    log_path: Path | str | None,
    checkpoint_interval: int,
    colvar_recorder: OpesColvarRecorder | None,
    shoot_min_frac: float = 0.0,
    colvar_cv_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    cv_names: tuple[str, ...] | None = None,
    fes_plot_interval: int = 0,
    fes_plot_config: dict[str, Any] | None = None,
    energy_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    kbt: float | None = None,
    amaro_uncalibrated: bool = False,
    n_walkers: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, ReweightResult, TPSPath, EnhancedSamplingBias | None, list[dict[str, Any]], np.ndarray | None, dict[str, float | str | bool]]:
    collected_gpu: list[torch.Tensor] = []
    collected_cvs_gpu: list[torch.Tensor] = []
    collected_times: list[float] = []
    collected_bias_kbt: list[float] = []
    collected_energies: list[float] = []
    ck_root = Path(checkpoint_root) if checkpoint_root is not None else None
    bias_method, bias_engine, _ = resolve_bias_method_engine(opes_bias)

    def _terminals_to_numpy(frames: list[torch.Tensor]) -> np.ndarray:
        stacked = torch.stack(frames, dim=0)
        arr = stacked.detach().cpu().numpy().astype(np.float64)
        if arr.ndim == 4 and arr.shape[1] == 1:
            arr = arr[:, 0]
        return arr

    def _cvs_to_numpy(cvs: list[torch.Tensor]) -> np.ndarray:
        stacked = torch.stack(cvs, dim=0)
        return stacked.detach().cpu().numpy().astype(np.float64)

    def _write_partial_checkpoint() -> None:
        if ck_root is None or not collected_gpu:
            return
        ck_root.mkdir(parents=True, exist_ok=True)
        coords_partial = _terminals_to_numpy(collected_gpu)
        sample_cvs_partial = _cvs_to_numpy(collected_cvs_gpu) if collected_cvs_gpu else np.empty((0, 1))
        times_partial = np.asarray(collected_times, dtype=np.float64)
        bias_partial = np.asarray(collected_bias_kbt, dtype=np.float64)
        rw = compute_unbiased_weights_from_bias(
            opes_bias,
            sample_cvs_partial,
            times_partial,
            bias_partial,
        )
        n_eff_partial = effective_sample_size(rw.weights)
        energies_partial = (
            np.asarray(collected_energies, dtype=np.float64)
            if collected_energies
            else None
        )
        # Partial checkpoints are crash-recovery snapshots; skip zlib so the
        # write does not block the GPU on a growing single-threaded compress.
        _save_terminal_ensemble_npz(
            ck_root / "tps_terminal_ensemble.npz",
            coords=coords_partial,
            weights=rw.weights,
            sample_cvs=sample_cvs_partial,
            cv_names=cv_names,
            reweight_method=rw.reweight_method,
            sample_times=times_partial,
            partial=True,
            bias_method=bias_method,
            bias_engine=bias_engine,
            terminal_energies_kj_mol=energies_partial,
            n_eff=n_eff_partial,
            compress=False,
        )

    last_checkpoint_len = [0]

    def _terminal_cb(mc_step: int, terminal: torch.Tensor, accepted: bool) -> None:
        if accepted:
            # Keep collected frames on the host so accepted-frame accumulation
            # does not grow GPU VRAM over a long run (each terminal is small,
            # but thousands of them add up on-device).
            frame = terminal.detach().to("cpu")
            if frame.ndim == 3 and frame.shape[0] == 1:
                frame = frame.squeeze(0)
            collected_gpu.append(frame)
            if cv_fn is not None:
                cv = cv_fn(terminal)
                if cv.ndim == 0:
                    cv = cv.reshape(1)
                collected_cvs_gpu.append(cv.detach())
                record_cv_fn = colvar_cv_fn if colvar_cv_fn is not None else cv_fn
                record_cv = record_cv_fn(terminal) if record_cv_fn is not None else cv
                if record_cv.ndim == 0:
                    record_cv = record_cv.reshape(1)
                bias_kbt = evaluate_bias_kbt(opes_bias, cv, mc_step=mc_step)
                collected_times.append(float(mc_step))
                collected_bias_kbt.append(bias_kbt)
                if colvar_recorder is not None:
                    device = colvar_recorder.device
                    dtype = colvar_recorder.dtype
                    colvar_recorder.append_batch(
                        record_cv.unsqueeze(0).to(device=device, dtype=dtype),
                        torch.tensor([bias_kbt], device=device, dtype=dtype),
                        time_offset=float(mc_step),
                    )
            if energy_fn is not None:
                u = float(energy_fn(terminal).reshape(()).detach().cpu().item())
                collected_energies.append(u)
            if checkpoint_interval > 0:
                eff_interval = _effective_checkpoint_interval(
                    int(checkpoint_interval), len(collected_gpu)
                )
                if len(collected_gpu) - last_checkpoint_len[0] >= eff_interval:
                    _write_partial_checkpoint()
                    last_checkpoint_len[0] = len(collected_gpu)

    mc_log = Path(log_path) if log_path is not None else None
    step_callback = None
    torch_opes = _torch_opes_bias(opes_bias)
    if (
        fes_plot_interval > 0
        and fes_plot_config is not None
        and torch_opes is not None
        and fes_plot_config.get("output_dir") is not None
    ):
        def _cvs_getter() -> np.ndarray:
            if not collected_cvs_gpu:
                return np.empty((0, 1), dtype=np.float64)
            arr = _cvs_to_numpy(collected_cvs_gpu)
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
            return arr

        step_callback = make_live_opes_fes_plot_callback(
            torch_opes,
            interval=fes_plot_interval,
            sample_cvs_getter=_cvs_getter,
            **fes_plot_config,
        )
    if int(n_walkers) > 1:
        from tps_cofolding.evaluation.tps.loop import run_tps_walkers

        final_path, opes_bias, stats = run_tps_walkers(
            kernel,
            int(n_walkers),
            init_path=init_path,
            n_rounds=int(n_mc_steps),
            opes_bias=opes_bias,
            cv_fn=cv_fn,
            reshuffle_prob=reshuffle_prob,
            shoot_min_frac=shoot_min_frac,
            reactivity_fn=reactivity_fn,
            terminal_callback=_terminal_cb,
            step_callback=step_callback,
            log_path=mc_log,
            energy_fn=energy_fn,
            kbt=kbt,
        )
    else:
        final_path, opes_bias, stats = run_tps(
            kernel,
            init_path=init_path,
            n_rounds=int(n_mc_steps),
            opes_bias=opes_bias,
            cv_fn=cv_fn,
            reshuffle_prob=reshuffle_prob,
            shoot_min_frac=shoot_min_frac,
            reactivity_fn=reactivity_fn,
            terminal_callback=_terminal_cb,
            step_callback=step_callback,
            log_path=mc_log,
            energy_fn=energy_fn,
            kbt=kbt,
        )

    if colvar_recorder is not None:
        colvar_recorder.finalize()

    if not collected_gpu:
        raise RuntimeError("TPS+OPES produced no accepted terminal frames")

    coords = _terminals_to_numpy(collected_gpu)
    sample_cvs = (
        _cvs_to_numpy(collected_cvs_gpu)
        if collected_cvs_gpu
        else np.empty((coords.shape[0], 1), dtype=np.float64)
    )
    sample_times = np.asarray(collected_times, dtype=np.float64)
    if sample_times.size == 0:
        sample_times = np.arange(1, coords.shape[0] + 1, dtype=np.float64)
    bias_kbt_arr = np.asarray(collected_bias_kbt, dtype=np.float64)
    if bias_kbt_arr.size == 0:
        bias_kbt_arr = np.zeros(coords.shape[0], dtype=np.float64)

    if opes_bias is not None and cv_fn is None:
        weights = np.ones(coords.shape[0], dtype=np.float64)
        reweight = ReweightResult(weights=weights, reweight_method="uniform")
    else:
        reweight = compute_unbiased_weights_from_bias(
            opes_bias,
            sample_cvs,
            sample_times,
            bias_kbt_arr,
        )
        weights = reweight.weights

    terminal_energies = (
        np.asarray(collected_energies, dtype=np.float64)
        if collected_energies
        else None
    )
    boltzmann_diag = summarize_reweight_diagnostics(
        weights,
        energies_kj_mol=terminal_energies,
        amaro_uncalibrated=amaro_uncalibrated,
    )
    summary_entry = {
        "summary": True,
        "n_accepted": int(coords.shape[0]),
        "n_eff": float(boltzmann_diag["n_eff"]),
        "reweight_method": reweight.reweight_method,
    }
    if energy_fn is not None:
        summary_entry["boltzmann_sampling"] = True
        summary_entry.update(
            {k: v for k, v in boltzmann_diag.items() if k not in summary_entry}
        )
    stats.append(summary_entry)
    if mc_log is not None:
        import json

        with mc_log.open("a") as fh:
            fh.write(json.dumps(summary_entry) + "\n")

    if ck_root is not None:
        ck_root.mkdir(parents=True, exist_ok=True)
        _save_terminal_ensemble_npz(
            ck_root / "tps_terminal_ensemble.npz",
            coords=coords,
            weights=weights,
            sample_cvs=sample_cvs,
            cv_names=cv_names,
            reweight_method=reweight.reweight_method,
            sample_times=sample_times,
            partial=False,
            bias_method=bias_method,
            bias_engine=bias_engine,
            terminal_energies_kj_mol=terminal_energies,
            n_eff=float(boltzmann_diag["n_eff"]),
        )

    return coords, weights, sample_cvs, sample_times, reweight, final_path, opes_bias, stats, terminal_energies, boltzmann_diag


def _finalize_opes_fes(
    opes_bias: EnhancedSamplingBias | None,
    target_name: str,
    cv_x: str,
    cv_y: str,
    *,
    output_dir: Path | str | None,
    cv_names: tuple[str, str] | None,
    reference_fes: Path | str | None,
    min_kernels: int,
    n_grid_points: int,
    n_accepted: int,
    fes_reweight: bool,
    colvar_path: Path | None,
    device: torch.device | str | None,
    sample_cvs: np.ndarray | None = None,
    native_cv: tuple[float, float] | None = None,
    axis_x_bounds: tuple[float, float] | None = None,
    axis_y_bounds: tuple[float, float] | None = None,
) -> tuple[Any, OpesKernelFesResult, OpesKernelFesResult | None]:
    torch_opes = _torch_opes_bias(opes_bias)
    plumed_opes = _plumed_bias(opes_bias)
    if torch_opes is None and plumed_opes is None:
        raise RuntimeError("OPES bias is required for kernel STATE FES estimation")
    names = cv_names if cv_names is not None else (cv_x, cv_y)
    opes_fes = estimate_kernel_fes_from_bias(
        opes_bias,  # type: ignore[arg-type]
        target_name,
        cv_x,
        cv_y,
        output_dir=output_dir,
        cv_names=names,
        reference_fes=reference_fes,
        n_grid_points=n_grid_points,
        min_kernels=min_kernels,
        device=device,
        sample_cvs=sample_cvs,
        native_cv=native_cv,
        axis_x_bounds=axis_x_bounds,
        axis_y_bounds=axis_y_bounds,
    )
    reweight_fes: OpesKernelFesResult | None = None
    if fes_reweight and colvar_path is not None and colvar_path.is_file():
        from tps_cofolding.physics.bias.opes_postprocess.colvar import read_plumed_colvar

        colvar_data = read_plumed_colvar(colvar_path, cv_names=list(names))
        if torch_opes is not None:
            if torch_opes.fixed_sigma is not None:
                sig = torch_opes.fixed_sigma.detach().cpu().numpy()
            elif hasattr(torch_opes, "sigma_0"):
                sig = torch_opes.sigma_0.detach().cpu().numpy()
            elif torch_opes.n_kernels > 0:
                sig = (
                    torch_opes._active_sigmas()[-1].detach().cpu().numpy()  # noqa: SLF001
                )
            else:
                sig = np.full(int(torch_opes.ndim), 0.5, dtype=np.float64)
        else:
            sig = np.full(len(names), 0.5, dtype=np.float64)
        reweight_fes = estimate_opes_reweight_fes(
            colvar_path,
            (str(names[0]), str(names[1])),
            target_name,
            cv_x,
            cv_y,
            axis_x=opes_fes.x_centres,
            axis_y=opes_fes.y_centres,
            sigma=np.asarray(sig, dtype=np.float64),
            kbt=opes_fes.kbt,
            output_dir=output_dir,
            device=device if device is not None else "cpu",
        )
        _ = colvar_data  # read validates file; reweight uses path directly
    legacy = target_fes_result_from_opes_kernel(opes_fes, n_frames=n_accepted)
    return legacy, opes_fes, reweight_fes


def run_tps_fes(
    kernel: TPSForwardKernel,
    native_ang: np.ndarray,
    ca_indices: np.ndarray,
    target_name: str,
    *,
    n_mc_steps: int = 1000,
    opes_bias: EnhancedSamplingBias | None = None,
    cv_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    init_path: TPSPath | None = None,
    output_dir: Path | str | None = None,
    kbt: float | None = None,
    cv_x: str = "rg",
    cv_y: str = "rmsd",
    cv_names: tuple[str, str] | None = None,
    reshuffle_prob: float = 0.20,
    shoot_min_frac: float = 0.0,
    reactivity_fn: Callable[[list[float]], bool] | None = None,
    checkpoint_root: Path | str | None = None,
    log_path: Path | str | None = None,
    checkpoint_interval: int = 10,
    reference_fes: Path | str | None = None,
    min_kernels: int = 3,
    n_grid_points: int = 80,
    fes_reweight: bool = False,
    colvar_path: Path | str | None = None,
    device: torch.device | str | None = None,
    fes_plot_interval: int = 0,
    native_cv: tuple[float, float] | None = None,
    energy_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    amaro_uncalibrated: bool = False,
    axis_x_bounds: tuple[float, float] | None = None,
    axis_y_bounds: tuple[float, float] | None = None,
    n_walkers: int = 1,
) -> tuple[Any, Any, TpsFesCollection]:
    """Run TPS+OPES and estimate primary FES from OPES kernel STATE."""
    if cv_fn is None:
        cv_fn = make_ca_rg_rmsd_cv_fn(native_ang, ca_indices)
    names = cv_names if cv_names is not None else (cv_x, cv_y)

    colvar_recorder: OpesColvarRecorder | None = None
    colvar_out = Path(colvar_path) if colvar_path is not None else None
    if fes_reweight and colvar_out is not None:
        rec_device = torch.device(device if device is not None else "cpu")
        colvar_recorder = OpesColvarRecorder(
            colvar_out,
            cv_names=list(names),
            device=rec_device,
        )

    plot_cfg = _fes_plot_config(
        target_name=target_name,
        cv_x=cv_x,
        cv_y=cv_y,
        cv_names=names,
        output_dir=output_dir,
        reference_fes=reference_fes,
        n_grid_points=n_grid_points,
        native_cv=native_cv,
        device=device,
        axis_x_bounds=axis_x_bounds,
        axis_y_bounds=axis_y_bounds,
    )
    (
        coords,
        weights,
        sample_cvs,
        sample_times,
        reweight,
        final_path,
        opes_bias,
        stats,
        terminal_energies,
        boltzmann_diag,
    ) = _run_tps_collect(
        kernel,
        n_mc_steps=n_mc_steps,
        opes_bias=opes_bias,
        cv_fn=cv_fn,
        init_path=init_path,
        reshuffle_prob=reshuffle_prob,
        shoot_min_frac=shoot_min_frac,
        reactivity_fn=reactivity_fn,
        checkpoint_root=checkpoint_root,
        log_path=log_path,
        checkpoint_interval=checkpoint_interval,
        colvar_recorder=colvar_recorder,
        cv_names=names,
        fes_plot_interval=fes_plot_interval,
        fes_plot_config=plot_cfg,
        energy_fn=energy_fn,
        kbt=kbt,
        amaro_uncalibrated=amaro_uncalibrated,
        n_walkers=n_walkers,
    )

    legacy, opes_fes, reweight_fes = _finalize_opes_fes(
        opes_bias,
        target_name,
        cv_x,
        cv_y,
        output_dir=output_dir,
        cv_names=names,
        reference_fes=reference_fes,
        min_kernels=min_kernels,
        n_grid_points=n_grid_points,
        n_accepted=coords.shape[0],
        fes_reweight=fes_reweight,
        colvar_path=colvar_out,
        device=device,
        sample_cvs=sample_cvs,
        native_cv=native_cv,
    )
    if output_dir is not None and opes_fes is not None:
        write_opes_fes_plot_artifacts(
            opes_fes,
            output_dir,
            reference_fes=reference_fes,
            native_cv=native_cv,
            opes_bias=_torch_opes_bias(opes_bias),
            sample_cvs=sample_cvs,
        )

    from tps_cofolding.evaluation.gb99dms_fes import TargetCvSamples

    sc = np.asarray(sample_cvs, dtype=np.float64) if sample_cvs is not None else np.empty((0, 2))
    if sc.ndim == 1:
        sc = sc.reshape(-1, 1)
    samples = TargetCvSamples(
        target_name=target_name,
        rg=sc[:, 0] if sc.shape[0] > 0 and sc.shape[1] >= 1 else np.array([]),
        rmsd=sc[:, 1] if sc.shape[0] > 0 and sc.shape[1] >= 2 else np.array([]),
        n_frames=coords.shape[0],
        n_trajectories=1,
    )
    collection = TpsFesCollection(
        terminal_coords_ang=coords,
        opes_weights=weights,
        stats=stats,
        final_path=final_path,
        opes_fes=opes_fes,
        opes_reweight_fes=reweight_fes,
        sample_cvs=sample_cvs,
        cv_names=names,
        reweight_method=reweight.reweight_method,
        sample_times=sample_times,
        terminal_energies_kj_mol=terminal_energies,
        boltzmann_diagnostics=boltzmann_diag,
    )
    return legacy, samples, collection


def run_mdd_tps_fes(
    kernel: TPSForwardKernel,
    native_ang: np.ndarray,
    target_name: str,
    *,
    topo_npz: str | Path,
    n_mc_steps: int = 1000,
    opes_bias: EnhancedSamplingBias | None = None,
    cv_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    init_path: TPSPath | None = None,
    output_dir: Path | str | None = None,
    kbt: float | None = None,
    cv_x: str = "ligand_rmsd",
    cv_y: str = "ligand_contacts",
    cv_names: tuple[str, str] | None = None,
    reshuffle_prob: float = 0.20,
    shoot_min_frac: float = 0.0,
    reactivity_fn: Callable[[list[float]], bool] | None = None,
    checkpoint_root: Path | str | None = None,
    log_path: Path | str | None = None,
    checkpoint_interval: int = 10,
    reference_fes: Path | str | None = None,
    min_kernels: int = 3,
    n_grid_points: int = 80,
    fes_reweight: bool = False,
    colvar_path: Path | str | None = None,
    device: torch.device | str | None = None,
    fes_plot_interval: int = 0,
    native_cv: tuple[float, float] | None = None,
    energy_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    amaro_uncalibrated: bool = False,
    axis_x_bounds: tuple[float, float] | None = None,
    axis_y_bounds: tuple[float, float] | None = None,
    n_walkers: int = 1,
) -> tuple[Any, Any, TpsFesCollection]:
    """Run TPS+OPES on MDD ligand CVs; primary FES from OPES kernel STATE."""
    if cv_fn is None:
        cv_fn = make_mdd_ligand_cv_fn(native_ang, topo_npz)
    names = cv_names if cv_names is not None else (cv_x, cv_y)

    colvar_recorder: OpesColvarRecorder | None = None
    colvar_out = Path(colvar_path) if colvar_path is not None else None
    if fes_reweight and colvar_out is not None:
        rec_device = torch.device(device if device is not None else "cpu")
        colvar_recorder = OpesColvarRecorder(
            colvar_out,
            cv_names=list(names),
            device=rec_device,
        )

    plot_cfg = _fes_plot_config(
        target_name=target_name,
        cv_x=cv_x,
        cv_y=cv_y,
        cv_names=names,
        output_dir=output_dir,
        reference_fes=reference_fes,
        n_grid_points=n_grid_points,
        native_cv=native_cv,
        device=device,
    )
    (
        coords,
        weights,
        sample_cvs,
        sample_times,
        reweight,
        final_path,
        opes_bias,
        stats,
        terminal_energies,
        boltzmann_diag,
    ) = _run_tps_collect(
        kernel,
        n_mc_steps=n_mc_steps,
        opes_bias=opes_bias,
        cv_fn=cv_fn,
        init_path=init_path,
        reshuffle_prob=reshuffle_prob,
        shoot_min_frac=shoot_min_frac,
        reactivity_fn=reactivity_fn,
        checkpoint_root=checkpoint_root,
        log_path=log_path,
        checkpoint_interval=checkpoint_interval,
        colvar_recorder=colvar_recorder,
        cv_names=names,
        fes_plot_interval=fes_plot_interval,
        fes_plot_config=plot_cfg,
        energy_fn=energy_fn,
        kbt=kbt,
        amaro_uncalibrated=amaro_uncalibrated,
        n_walkers=n_walkers,
    )

    legacy, opes_fes, reweight_fes = _finalize_opes_fes(
        opes_bias,
        target_name,
        cv_x,
        cv_y,
        output_dir=output_dir,
        cv_names=names,
        reference_fes=reference_fes,
        min_kernels=min_kernels,
        n_grid_points=n_grid_points,
        n_accepted=coords.shape[0],
        fes_reweight=fes_reweight,
        colvar_path=colvar_out,
        device=device,
        sample_cvs=sample_cvs,
        native_cv=native_cv,
        axis_x_bounds=axis_x_bounds,
        axis_y_bounds=axis_y_bounds,
    )
    if output_dir is not None and opes_fes is not None:
        write_opes_fes_plot_artifacts(
            opes_fes,
            output_dir,
            reference_fes=reference_fes,
            native_cv=native_cv,
            opes_bias=_torch_opes_bias(opes_bias),
            sample_cvs=sample_cvs,
        )

    from tps_cofolding.evaluation.mdd_fes import TargetCvSamples

    sc = np.asarray(sample_cvs, dtype=np.float64) if sample_cvs is not None else np.empty((0, 2))
    if sc.ndim == 1:
        sc = sc.reshape(-1, 1)
    samples = TargetCvSamples(
        target_name=target_name,
        rg=np.array([]),
        ligand_rmsd=sc[:, 0] if sc.shape[0] > 0 and sc.shape[1] >= 1 else np.array([]),
        ligand_contacts=sc[:, 1] if sc.shape[0] > 0 and sc.shape[1] >= 2 else np.array([]),
        n_frames=coords.shape[0],
        n_trajectories=1,
    )
    collection = TpsFesCollection(
        terminal_coords_ang=coords,
        opes_weights=weights,
        stats=stats,
        final_path=final_path,
        opes_fes=opes_fes,
        opes_reweight_fes=reweight_fes,
        sample_cvs=sample_cvs,
        cv_names=names,
        reweight_method=reweight.reweight_method,
        sample_times=sample_times,
        terminal_energies_kj_mol=terminal_energies,
        boltzmann_diagnostics=boltzmann_diag,
    )
    return legacy, samples, collection
