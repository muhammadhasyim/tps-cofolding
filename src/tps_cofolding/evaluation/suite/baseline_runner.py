"""Baseline sampling harness (B0/B1/B2) for apples-to-apples suite scoring.

Baselines emit ``tps_terminal_ensemble.npz`` in the same format as enhanced TPS
runs so ``suite score`` and cross-baseline aggregation apply without special cases.

Modes
-----
- ``single_shot`` (B0): one i.i.d. Boltz-2 draw (``n_samples=1``).
- ``iid`` (B1): independent multi-seed Boltz-2 rollouts.
- ``plain_tps`` (B2): TPS shooting without OPES bias.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tps_cofolding.evaluation.suite.config import BenchmarkCase
from tps_cofolding.evaluation.suite.report import compute_case_metrics, write_case_metrics_json
from tps_cofolding.evaluation.tps.fes_runner import _run_tps_collect
from tps_cofolding.evaluation.tps.kernel import TPSForwardKernel
from tps_cofolding.paths import repo_root as default_repo_root

logger = logging.getLogger(__name__)

TERMINAL_ENSEMBLE_FILENAME = "tps_terminal_ensemble.npz"

__all__ = [
    "BaselineMode",
    "TERMINAL_ENSEMBLE_FILENAME",
    "run_iid_baseline",
    "run_plain_tps_baseline",
    "score_baseline_run",
    "write_terminal_ensemble_npz",
]


class BaselineMode(str, Enum):
    """Paper baseline identifiers stored in ensemble NPZ metadata."""

    SINGLE_SHOT = "single_shot"
    IID = "iid"
    PLAIN_TPS = "plain_tps"
    # External / multi-model baselines (emit same NPZ contract via ensemble_adapter).
    OF3P_IID = "of3p_iid"
    SHALLOW_MSA = "shallow_msa"
    AFSAMPLE3 = "afsample3"
    CONFORNETS = "confornets"
    CONFORMIX = "conformix"


def write_terminal_ensemble_npz(
    path: Path | str,
    *,
    coords: np.ndarray,
    weights: np.ndarray,
    sampling_mode: str,
    sample_cvs: np.ndarray | None = None,
    cv_names: tuple[str, ...] | None = None,
    reweight_method: str = "uniform",
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write a terminal ensemble NPZ compatible with ``suite score``."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "coords": np.asarray(coords, dtype=np.float32),
        "weights": np.asarray(weights, dtype=np.float32),
        "reweight_method": np.array(reweight_method),
        "sampling_mode": np.array(str(sampling_mode)),
        "n_accepted": np.int64(np.asarray(coords).shape[0]),
        "partial": np.int8(0),
    }
    if sample_cvs is not None:
        payload["sample_cvs"] = np.asarray(sample_cvs, dtype=np.float32)
    if cv_names is not None:
        payload["cv_names"] = np.array(list(cv_names))
    if extra:
        for key, value in extra.items():
            if isinstance(value, str):
                payload[key] = np.array(value)
            else:
                payload[key] = value
    np.savez_compressed(out, **payload)
    return out


def run_iid_baseline(
    core: object,
    device: torch.device | str,
    *,
    n_samples: int,
    output_dir: Path | str,
    sampling_mode: BaselineMode | str = BaselineMode.IID,
    seed_base: int = 42,
    progress_every: int = 50,
) -> Path:
    """Sample ``n_samples`` independent Boltz-2 structures (B0/B1)."""
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")
    mode = BaselineMode(sampling_mode) if isinstance(sampling_mode, str) else sampling_mode
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from tps_cofolding.evaluation.tps_runner import generate_structures

    coords = generate_structures(
        core,  # type: ignore[arg-type]
        n_samples,
        torch.device(device),
        progress_every=progress_every,
        rollout_seed_base=seed_base,
    )
    weights = np.ones(coords.shape[0], dtype=np.float64)
    ensemble_path = out_dir / TERMINAL_ENSEMBLE_FILENAME
    write_terminal_ensemble_npz(
        ensemble_path,
        coords=coords,
        weights=weights,
        sampling_mode=mode.value,
        reweight_method="uniform",
        extra={"seed_base": np.int64(seed_base)},
    )
    summary = {
        "baseline_mode": mode.value,
        "n_samples": int(coords.shape[0]),
        "seed_base": int(seed_base),
        "ensemble_npz": str(ensemble_path),
    }
    (out_dir / "baseline_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    logger.info(
        "i.i.d. baseline (%s): wrote %d structures -> %s",
        mode.value,
        coords.shape[0],
        ensemble_path,
    )
    return ensemble_path


def run_plain_tps_baseline(
    kernel: TPSForwardKernel,
    *,
    n_mc_steps: int,
    output_dir: Path | str,
    cv_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    cv_names: tuple[str, ...] | None = None,
    reactivity_fn: Callable[[list[float]], bool] | None = None,
    reshuffle_prob: float = 0.20,
    checkpoint_interval: int = 10,
    log_path: Path | str | None = None,
) -> Path:
    """Run plain TPS (no OPES tilt) and write terminal ensemble NPZ (B2)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mc_log = Path(log_path) if log_path is not None else out_dir / "tps_mc.jsonl"

    (
        coords,
        weights,
        sample_cvs,
        _sample_times,
        reweight,
        _final_path,
        _bias,
        stats,
        *_rest,
    ) = _run_tps_collect(
        kernel,
        n_mc_steps=n_mc_steps,
        opes_bias=None,
        cv_fn=cv_fn,
        init_path=None,
        reshuffle_prob=reshuffle_prob,
        reactivity_fn=reactivity_fn,
        checkpoint_root=out_dir,
        log_path=mc_log,
        checkpoint_interval=checkpoint_interval,
        colvar_recorder=None,
        cv_names=cv_names,
        fes_plot_interval=0,
        fes_plot_config=None,
    )

    ensemble_path = out_dir / TERMINAL_ENSEMBLE_FILENAME
    write_terminal_ensemble_npz(
        ensemble_path,
        coords=coords,
        weights=weights,
        sampling_mode=BaselineMode.PLAIN_TPS.value,
        sample_cvs=sample_cvs if sample_cvs.size else None,
        cv_names=cv_names,
        reweight_method=reweight.reweight_method,
    )
    summary = {
        "baseline_mode": BaselineMode.PLAIN_TPS.value,
        "n_mc_steps": int(n_mc_steps),
        "n_accepted": int(coords.shape[0]),
        "n_stats": len(stats),
        "ensemble_npz": str(ensemble_path),
    }
    (out_dir / "baseline_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    logger.info(
        "plain TPS baseline: %d accepted terminals -> %s",
        coords.shape[0],
        ensemble_path,
    )
    return ensemble_path


def _reject_placeholder_ensemble(data: Any, path: Path) -> None:
    """Refuse to score synthetic placeholder ensembles as real science."""
    if "placeholder" not in data:
        return
    flag = np.asarray(data["placeholder"]).reshape(-1)
    if flag.size and int(flag[0]) != 0:
        raise ValueError(
            f"refusing to score placeholder ensemble at {path}; "
            "re-run with a live sampler (OneOPES / suite external), not "
            "perturbation_ladder_cell --allow-placeholder"
        )


def score_baseline_run(
    case: BenchmarkCase,
    run_dir: Path | str,
    *,
    repo_root: Path | None = None,
    output_dir: Path | str | None = None,
    opes_fes_npz: Path | None = None,
) -> tuple[dict[str, Any], Path]:
    """Score a baseline run directory through the suite metric pipeline."""
    root = repo_root if repo_root is not None else default_repo_root()
    ensemble_path = Path(run_dir) / TERMINAL_ENSEMBLE_FILENAME
    if not ensemble_path.is_file():
        raise FileNotFoundError(f"terminal ensemble not found: {ensemble_path}")

    data = np.load(ensemble_path)
    _reject_placeholder_ensemble(data, ensemble_path)
    terminal_coords_ang = np.asarray(data["coords"], dtype=np.float64)
    opes_weights = np.asarray(data["weights"], dtype=np.float64)

    sample_cvs = None
    cv_names = None
    if "sample_cvs" in data:
        sample_cvs = np.asarray(data["sample_cvs"], dtype=np.float64)
    if "cv_names" in data:
        cv_names = [str(x) for x in np.asarray(data["cv_names"]).tolist()]

    reweighting: dict[str, Any] | None = None
    if "reweight_method" in data:
        reweighting = {"method": str(np.asarray(data["reweight_method"]).item())}
        reweighting["n_colvar_rows"] = int(data["coords"].shape[0])

    opes_fes = None
    if opes_fes_npz is not None:
        from tps_cofolding.evaluation.tps.opes_fes_estimate import load_opes_kernel_fes_npz

        opes_fes = load_opes_kernel_fes_npz(opes_fes_npz)

    metrics = compute_case_metrics(
        case,
        terminal_coords_ang,
        opes_weights=opes_weights,
        opes_fes=opes_fes,
        sample_cvs=sample_cvs,
        cv_names=cv_names,
        reweighting=reweighting,
        repo_root=root,
    )
    if "sampling_mode" in data:
        metrics["baseline_mode"] = str(np.asarray(data["sampling_mode"]).item())
    elif "baseline_mode" in data:
        metrics["baseline_mode"] = str(np.asarray(data["baseline_mode"]).item())

    out_dir = Path(output_dir) if output_dir is not None else Path(run_dir)
    metrics_path = write_case_metrics_json(metrics, out_dir)
    return metrics, metrics_path
