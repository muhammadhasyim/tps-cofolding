#!/usr/bin/env python3
"""Per-stage timings for FES-four journal, MBAR, live STATE, and 1-D mixture.

Example::

    pixi run python scripts/bench_fes_four.py \\
        --run-dir outputs/mek1_fes_survey_fixedsigma_replay_long_slurm
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tps_cofolding.evaluation.tps.deposit_journal import (
    DepositRecord,
    journal_height_scales,
    journal_kernel_fes_1d,
    journal_kernel_fes_2d,
    load_deposit_journal_jsonl,
)
from tps_cofolding.paths import repo_root
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.bias.opes_postprocess.fes_state import fes_state_grid
from tps_cofolding.physics.mbar import solve_mbar_free_energies

logger = logging.getLogger(__name__)


def _synthetic_records(n_deposits: int) -> list[DepositRecord]:
    """Reproducible journal of ``n_deposits`` Gaussians on ``[0, 2]^2``."""
    rng = np.random.default_rng(0)
    records: list[DepositRecord] = []
    for i in range(int(n_deposits)):
        records.append(
            DepositRecord(
                cv=(float(rng.uniform(0.0, 2.0)), float(rng.uniform(0.0, 2.0))),
                sigma=(0.05, 0.05),
                mc_step=i,
                replica_idx=int(i % 8),
                walker_idx=0,
                path_eps_quadratic=1.0,
                path_score_linear=0.0,
                path_score_quadratic=1.0,
                path_noise_dof=4.0,
                explore_bias_kbt=0.0,
                bias_scale=1.0,
                score_scale=1.0,
                noise_scale=1.0,
                height_scale_live=None,
                log_path_weight=0.0,
            ),
        )
    return records


def _time_journal(
    records: list[DepositRecord],
    *,
    n_grid: int,
    backend: str,
    device: str,
) -> float:
    """Seconds for one ``journal_kernel_fes_2d`` pass."""
    axis = np.linspace(0.0, 2.0, int(n_grid))
    t0 = time.perf_counter()
    journal_kernel_fes_2d(
        records,
        "snis",
        axis,
        axis,
        kbt=2.4943398,
        backend=backend,
        device=device,
    )
    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()
    return float(time.perf_counter() - t0)


def _time_mbar(
    u_kn: np.ndarray,
    n_k: np.ndarray,
    *,
    backend: str,
    device: str,
) -> tuple[float, np.ndarray]:
    """Seconds and free energies for one MBAR solve."""
    t0 = time.perf_counter()
    solution = solve_mbar_free_energies(u_kn, n_k, backend=backend, device=device)
    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()
    return float(time.perf_counter() - t0), np.asarray(solution.free_energies)


def _time_journal_1d(
    records: list[DepositRecord],
    *,
    n_grid: int,
    backend: str,
    device: str,
) -> float:
    """Seconds for one ``journal_kernel_fes_1d`` pass."""
    axis = np.linspace(0.0, 2.0, int(n_grid))
    heights = journal_height_scales(records, "snis")
    t0 = time.perf_counter()
    journal_kernel_fes_1d(
        records, heights, axis, backend=backend, device=device,
    )
    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()
    return float(time.perf_counter() - t0)


def _time_live_state(*, n_kernels: int, n_grid: int, device: str) -> float:
    """Seconds for live ``fes_state_grid`` on a copied bank."""
    if str(device).strip().lower() == "auto":
        target = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        target = torch.device(device)
    bias = TorchOPESBias(
        ndim=2,
        kbt=2.4943398,
        barrier=50.0,
        biasfactor=10.0,
        explore=False,
        recursive_merge=False,
        pace=1,
        device=target,
    )
    rng = np.random.default_rng(1)
    for _ in range(int(n_kernels)):
        center = torch.as_tensor(rng.uniform(0.0, 2.0, size=2), dtype=torch.float64, device=target)
        sigma = torch.as_tensor([0.05, 0.05], dtype=torch.float64, device=target)
        bias._add_kernel(center, sigma, 1.0)
    axis = np.linspace(0.0, 2.0, int(n_grid))
    xx, yy = np.meshgrid(axis, axis, indexing="xy")
    grid = torch.as_tensor(
        np.stack([xx.ravel(), yy.ravel()], axis=1),
        dtype=torch.float64,
        device=target,
    )
    t0 = time.perf_counter()
    fes_state_grid(bias, grid, mintozero=True)
    if target.type == "cuda":
        torch.cuda.synchronize()
    return float(time.perf_counter() - t0)


def _synthetic_mbar_matrix(n_states: int = 32, n_per_state: int = 125) -> tuple[np.ndarray, np.ndarray]:
    """Reproducible harmonic ladder for MBAR stage timing."""
    rng = np.random.default_rng(3)
    mus = rng.normal(0.0, 1.0, size=int(n_states))
    sigmas = rng.uniform(0.7, 1.4, size=int(n_states))
    x_n = np.concatenate(
        [rng.normal(mu, sigma, size=int(n_per_state)) for mu, sigma in zip(mus, sigmas)],
    )
    u_kn = np.stack(
        [((x_n - mu) ** 2) / (2.0 * sigma**2) for mu, sigma in zip(mus, sigmas)],
    )
    n_k = np.full(int(n_states), int(n_per_state), dtype=np.float64)
    return u_kn, n_k


def _latest_dump(run_dir: Path) -> Path | None:
    """Newest ``all_replicas_cv_dump.json`` under ``run_dir``."""
    dumps = sorted(run_dir.glob("checkpoints/step_*/all_replicas_cv_dump.json"))
    if not dumps:
        dumps = sorted(run_dir.glob("checkpoints/**/all_replicas_cv_dump.json"))
    return dumps[-1] if dumps else None


def _mbar_matrix_from_dump(dump_path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Build the analytic ``(K, N)`` reduced-potential matrix from a CV dump."""
    from tps_cofolding.evaluation.tps.mbar_states import (
        MissingPathStatistics,
        build_reduced_potential_matrix,
    )
    from tps_cofolding.evaluation.tps.oneopes_fes import filter_replica_samples

    payload = json.loads(Path(dump_path).read_text(encoding="utf-8"))
    rows = filter_replica_samples(payload.get("samples", []))
    ladder = list(payload.get("replica_ladder") or [])
    if not rows or not ladder:
        return None
    n = len(rows)
    start = min(n, max(0, int(0.1 * n)))
    kept = rows[start:]
    try:
        states = build_reduced_potential_matrix(kept, ladder=ladder)
    except (MissingPathStatistics, ValueError) as exc:
        logger.info("dump MBAR matrix unavailable: %s", exc)
        return None
    return states.u_kn, states.n_k


def _latest_journal(run_dir: Path) -> list[Any]:
    """Load the newest checkpoint deposit journal if present."""
    journals = sorted(run_dir.glob("checkpoints/step_*/rank_000/deposit_journal.jsonl"))
    if not journals:
        journals = sorted(run_dir.glob("checkpoints/**/deposit_journal.jsonl"))
    if not journals:
        return []
    return load_deposit_journal_jsonl(journals[-1])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--n-deposits", type=int, default=4000)
    parser.add_argument("--n-grid", type=int, default=160)
    parser.add_argument(
        "--out-json",
        type=Path,
        default=repo_root() / "outputs/analysis/fes_four_bench.json",
    )
    parser.add_argument(
        "--full-plot",
        action="store_true",
        help="also time generate_run on --run-dir (slow)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    records = _synthetic_records(int(args.n_deposits))
    if args.run_dir is not None:
        loaded = _latest_journal(Path(args.run_dir))
        if loaded:
            records = loaded
            logger.info("loaded %s deposits from %s", len(records), args.run_dir)

    timings: dict[str, Any] = {
        "n_deposits": len(records),
        "n_grid": int(args.n_grid),
        "cuda": bool(torch.cuda.is_available()),
    }
    if torch.cuda.is_available():
        _time_journal(records[: min(32, len(records))], n_grid=8, backend="torch", device="auto")
        warm_u, warm_n = _synthetic_mbar_matrix(n_states=4, n_per_state=16)
        _time_mbar(warm_u, warm_n, backend="torch", device="auto")
    t_numpy = _time_journal(records, n_grid=int(args.n_grid), backend="numpy", device="cpu")
    timings["journal_numpy_s"] = t_numpy
    logger.info("journal numpy: %.3f s", t_numpy)
    t_torch = _time_journal(records, n_grid=int(args.n_grid), backend="torch", device="auto")
    timings["journal_torch_s"] = t_torch
    logger.info("journal torch: %.3f s", t_torch)
    if t_torch > 0.0:
        timings["journal_speedup"] = float(t_numpy / t_torch)
        logger.info("journal speedup: %.2f x", timings["journal_speedup"])

    t_1d = _time_journal_1d(records, n_grid=int(args.n_grid), backend="torch", device="auto")
    timings["journal_1d_s"] = t_1d
    logger.info("journal 1d torch: %.3f s", t_1d)

    u_kn, n_k = _synthetic_mbar_matrix()
    timings["mbar_source"] = "synthetic"
    if args.run_dir is not None:
        dump_path = _latest_dump(Path(args.run_dir))
        if dump_path is not None:
            loaded_mbar = _mbar_matrix_from_dump(dump_path)
            if loaded_mbar is not None:
                u_kn, n_k = loaded_mbar
                timings["mbar_source"] = str(dump_path)
                logger.info("loaded MBAR matrix %s from %s", u_kn.shape, dump_path)
    timings["mbar_k"] = int(u_kn.shape[0])
    timings["mbar_n"] = int(u_kn.shape[1])
    t_mbar_numpy, _ = _time_mbar(u_kn, n_k, backend="numpy", device="cpu")
    timings["mbar_numpy_s"] = t_mbar_numpy
    logger.info("mbar numpy: %.3f s  K=%s N=%s", t_mbar_numpy, u_kn.shape[0], u_kn.shape[1])
    t_mbar_torch, _ = _time_mbar(u_kn, n_k, backend="torch", device="auto")
    timings["mbar_torch_s"] = t_mbar_torch
    logger.info("mbar torch: %.3f s", t_mbar_torch)
    if t_mbar_torch > 0.0:
        timings["mbar_speedup"] = float(t_mbar_numpy / t_mbar_torch)
        logger.info("mbar speedup: %.2f x", timings["mbar_speedup"])
        if timings["mbar_speedup"] < 3.0:
            timings["mbar_speedup_note"] = (
                "Torch MBAR < 3x vs NumPy: L-BFGS iteration count, not the "
                "(K, N) GEMM, dominates this matrix size"
            )
            logger.info("%s", timings["mbar_speedup_note"])

    t_live = _time_live_state(n_kernels=min(64, max(4, len(records) // 80)), n_grid=int(args.n_grid), device="auto")
    timings["live_state_s"] = t_live
    logger.info("live state: %.3f s", t_live)

    if args.run_dir is not None and bool(args.full_plot):
        script = repo_root() / "scripts" / "plot_shoot_edm_four_fes.py"
        spec = importlib.util.spec_from_file_location("plot_shoot_edm_four_fes", script)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        t0 = time.perf_counter()
        meta = mod.generate_run(
            Path(args.run_dir),
            Path(args.run_dir) / "fes_four_balanced_bench",
            reuse=False,
            plot_only=False,
            state_height_rule="snis",
            fit_axes_from="balanced",
            balanced_fes_vmax_kbt=50.0,
            device="auto",
            scout_n_bins=64,
            intra_workers=3,
        )
        timings["generate_run_s"] = float(time.perf_counter() - t0)
        timings["mc_step"] = meta.get("mc_step")
        logger.info("generate_run: %.3f s  mc_step=%s", timings["generate_run_s"], timings["mc_step"])

    dest = Path(args.out_json)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(timings, indent=2) + "\n", encoding="utf-8")
    logger.info("wrote %s", dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
