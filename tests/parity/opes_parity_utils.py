"""Shared helpers for TorchOPESBias vs PLUMED OPES parity tests."""

from __future__ import annotations

import json
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.bias.plumed_bias import PlumedBias

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"

# Tolerances (documented in opes_gpu module docstring after parity work).
TOL_KDE = dict(rtol=1e-6, atol=1e-8)
TOL_BIAS = dict(rtol=1e-5, atol=1e-4)
TOL_KERNEL = dict(rtol=1e-4, atol=1e-5)
TOL_SCALAR = dict(rtol=1e-5, atol=1e-6)
TOL_ACCEPT = dict(rtol=0.05, atol=0.02)


@dataclass(frozen=True)
class ParityScenario:
    """One parity test configuration."""

    name: str
    ndim: int = 1
    kbt: float = 2.4943398
    barrier: float = 5.0
    biasfactor: float = 10.0
    pace: int = 1
    explore: bool = False
    fixed_sigma: float | list[float] | None = None
    adaptive_sigma: bool = False
    no_zed: bool = False
    cv_names: tuple[str, ...] = ("cv",)
    cv_stream: tuple[float, ...] | tuple[tuple[float, ...], ...] = ()
    plumed_extra: dict[str, Any] = field(default_factory=dict)
    torch_extra: dict[str, Any] = field(default_factory=dict)


def default_scenarios() -> list[ParityScenario]:
    stream_1d = (
        0.12, 0.18, 0.18, 0.22, 0.22, 0.15, 0.28, 0.31, 0.31, 0.25, 0.33, 0.40,
        0.35, 0.29, 0.27, 0.32, 0.38, 0.41, 0.36, 0.30,
    )
    stream_2d = (
        (0.5, 1.2), (0.55, 1.1), (0.6, 1.0), (0.52, 1.15), (0.48, 1.25),
        (0.58, 0.95), (0.62, 1.05), (0.57, 1.08), (0.53, 1.18), (0.59, 1.02),
        (0.61, 0.98), (0.54, 1.12), (0.56, 1.06), (0.51, 1.22), (0.63, 0.92),
    )
    return [
        ParityScenario(
            name="stage_b_fixed_sigma_no_zed",
            fixed_sigma=0.1,
            no_zed=True,
            cv_stream=stream_1d,
            plumed_extra={"sigma": 0.1, "no_zed": True},
            torch_extra={"fixed_sigma": 0.1, "no_zed": True},
        ),
        ParityScenario(
            name="stage_c_adaptive_zed_metad",
            adaptive_sigma=True,
            no_zed=False,
            cv_stream=stream_1d,
            plumed_extra={"sigma": "ADAPTIVE"},
            torch_extra={},
        ),
        ParityScenario(
            name="stage_d_explore_adaptive",
            explore=True,
            adaptive_sigma=True,
            cv_stream=stream_1d,
            plumed_extra={"sigma": "ADAPTIVE"},
            torch_extra={"explore": True},
        ),
        ParityScenario(
            name="stage_e_explore_fixed_sigma",
            kbt=2.4943398,
            barrier=50.0,
            biasfactor=50.0 / 2.4943398,
            explore=True,
            fixed_sigma=0.2,
            cv_stream=stream_1d,
            plumed_extra={"sigma": 0.2},
            torch_extra={"explore": True, "fixed_sigma": 0.2, "barrier": 50.0},
        ),
        ParityScenario(
            name="stage_b_2d_fixed_sigma",
            ndim=2,
            cv_names=("cv0", "cv1"),
            fixed_sigma=[0.1, 0.1],
            no_zed=True,
            cv_stream=stream_2d,
            plumed_extra={"sigma": [0.1, 0.1], "no_zed": True},
            torch_extra={"fixed_sigma": [0.1, 0.1], "no_zed": True},
        ),
        ParityScenario(
            name="stage_f_recursive_merge_off",
            explore=True,
            fixed_sigma=0.08,
            cv_stream=stream_1d[:12],
            plumed_extra={"sigma": 0.08, "recursive_merge_off": True},
            torch_extra={"fixed_sigma": 0.08, "recursive_merge": False, "compression_threshold": 2.0},
        ),
        ParityScenario(
            name="stage_g_nlist_2d",
            ndim=2,
            explore=True,
            cv_names=("cv0", "cv1"),
            fixed_sigma=[0.1, 0.1],
            cv_stream=stream_2d,
            plumed_extra={"sigma": [0.1, 0.1], "nlist": True, "nlist_parameters": [3.0, 0.5]},
            torch_extra={"fixed_sigma": [0.1, 0.1], "nlist": True, "nlist_param": (3.0, 0.5)},
        ),
    ]


def _cv_to_torch(scenario: ParityScenario, cv: float | tuple[float, ...]) -> torch.Tensor:
    if scenario.ndim == 1:
        return torch.tensor([float(cv)], dtype=torch.float64)
    vals = cv if isinstance(cv, tuple) else (float(cv),)
    return torch.tensor(list(vals), dtype=torch.float64)


def _cv_to_plumed(scenario: ParityScenario, cv: float | tuple[float, ...]) -> list[float]:
    if scenario.ndim == 1:
        return [float(cv)]  # type: ignore[arg-type]
    vals = cv if isinstance(cv, tuple) else (float(cv),)
    return [float(v) for v in vals]


def build_torch_bias(scenario: ParityScenario, *, device: str = "cpu") -> TorchOPESBias:
    kw: dict[str, Any] = dict(
        ndim=scenario.ndim,
        kbt=scenario.kbt,
        barrier=scenario.barrier,
        biasfactor=scenario.biasfactor,
        pace=scenario.pace,
        explore=scenario.explore,
        device=device,
        dtype=torch.float64,
    )
    if scenario.fixed_sigma is not None:
        kw["fixed_sigma"] = scenario.fixed_sigma
    if scenario.adaptive_sigma:
        kw["adaptive_sigma"] = True
    if scenario.no_zed:
        kw["no_zed"] = True
    kw.update(scenario.torch_extra)
    return TorchOPESBias(**kw)


def build_plumed_params(scenario: ParityScenario) -> dict[str, Any]:
    params: dict[str, Any] = {
        "barrier": scenario.barrier,
        "biasfactor": scenario.biasfactor,
    }
    if scenario.fixed_sigma is not None:
        params["sigma"] = scenario.fixed_sigma
    elif scenario.adaptive_sigma:
        params["sigma"] = "ADAPTIVE"
    if scenario.no_zed:
        params["no_zed"] = True
    params.update(scenario.plumed_extra)
    return params


@contextmanager
def build_plumed_bias(scenario: ParityScenario, work_dir: Path):
    method = "opes_explore" if scenario.explore else "opes_metad"
    bias = PlumedBias(
        list(scenario.cv_names),
        kbt=scenario.kbt,
        method=method,
        params=build_plumed_params(scenario),
        pace=scenario.pace,
        work_dir=work_dir,
        label="opes",
    )
    try:
        yield bias
    finally:
        bias.finalize()


def drive_cv_stream_torch(bias: TorchOPESBias, scenario: ParityScenario) -> None:
    for step, cv in enumerate(scenario.cv_stream, start=1):
        bias.update(_cv_to_torch(scenario, cv), step)


def drive_cv_stream_plumed(bias: PlumedBias, scenario: ParityScenario) -> None:
    for step, cv in enumerate(scenario.cv_stream, start=1):
        bias.update(_cv_to_plumed(scenario, cv), step)


def make_bias_grid_1d(lo: float = 0.0, hi: float = 1.0, n: int = 41) -> torch.Tensor:
    return torch.linspace(lo, hi, n, dtype=torch.float64).unsqueeze(1)


def bias_grid_torch(bias: TorchOPESBias, grid: torch.Tensor) -> np.ndarray:
    return bias.bias_grid(grid.to(device=bias.device, dtype=bias.dtype)).detach().cpu().numpy()


def bias_grid_plumed(bias: PlumedBias, grid: torch.Tensor, *, step: int = 999) -> np.ndarray:
    out = np.empty(grid.shape[0], dtype=np.float64)
    for i in range(grid.shape[0]):
        out[i] = bias.session.evaluate(grid[i].tolist(), step=step)
    return out


def kernel_arrays_torch(bias: TorchOPESBias) -> dict[str, np.ndarray]:
    n = bias.n_kernels
    if n == 0:
        return {
            "centers": np.empty((0, bias.ndim)),
            "sigmas": np.empty((0, bias.ndim)),
            "heights": np.empty(0),
        }
    c = bias.centers[:n].detach().cpu().numpy()
    s = bias.sigmas[:n].detach().cpu().numpy()
    h = bias.heights[:n].detach().cpu().numpy()
    order = np.lexsort((c[:, 0] if c.ndim > 1 else c, h))
    return {"centers": c[order], "sigmas": s[order], "heights": h[order]}


def scalars_torch(bias: TorchOPESBias) -> dict[str, float]:
    return {
        "n_kernels": float(bias.n_kernels),
        "counter": float(bias.counter),
        "sum_weights": float(bias.sum_weights.item()),
        "sum_weights2": float(bias.sum_weights2.item()),
        "zed": float(bias.zed.item()),
        "kde_norm": float(bias.kde_norm.item()),
        "n_effective": float(bias.n_effective.item()),
        "rct": float(bias.rct.item()),
    }


def plant_kernels_torch(
    bias: TorchOPESBias,
    centers: Sequence[Sequence[float]],
    sigmas: Sequence[Sequence[float]],
    heights: Sequence[float],
) -> None:
    """Directly populate kernel bank (Stage A frozen-kernel tests)."""
    bias.reset_kernels()
    for c, s, h in zip(centers, sigmas, heights, strict=True):
        bias._add_kernel(  # noqa: SLF001
            torch.tensor(c, device=bias.device, dtype=bias.dtype),
            torch.tensor(s, device=bias.device, dtype=bias.dtype),
            float(h),
        )
    bias.kde_norm = torch.tensor(float(len(heights)), device=bias.device, dtype=bias.dtype)
    bias._update_zed()  # noqa: SLF001


def golden_path(scenario_name: str) -> Path:
    return GOLDEN_DIR / f"{scenario_name}.npz"


def save_golden(scenario: ParityScenario, payload: dict[str, Any], path: Path | None = None) -> Path:
    out = path or golden_path(scenario.name)
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, str] = {}
    for key, val in payload.items():
        if isinstance(val, np.ndarray):
            arrays[key] = val
        elif isinstance(val, (list, tuple)) and key != "config":
            arrays[key] = np.asarray(val, dtype=np.float64)
        elif isinstance(val, dict):
            meta[key] = json.dumps(val)
        elif isinstance(val, (int, float, str, bool)):
            meta[key] = json.dumps(val)
        else:
            meta[key] = json.dumps(val)
    np.savez(out, **arrays, **{f"meta_{k}": v for k, v in meta.items()})
    return out


def load_golden(path: Path) -> dict[str, Any]:
    z = np.load(path, allow_pickle=True)
    out: dict[str, Any] = {}
    for key in z.files:
        if key.startswith("meta_"):
            raw = str(z[key])
            try:
                out[key[5:]] = json.loads(raw)
            except json.JSONDecodeError:
                out[key[5:]] = raw
        else:
            out[key] = z[key]
    return out


def assert_arrays_close(
    a: np.ndarray,
    b: np.ndarray,
    *,
    label: str,
    **tol: float,
) -> None:
    np.testing.assert_allclose(a, b, err_msg=label, **tol)


def assert_scalars_close(
    got: dict[str, float],
    ref: dict[str, float],
    *,
    keys: Sequence[str] | None = None,
    **tol: float,
) -> None:
    for key in keys or ref:
        assert key in got, f"missing scalar {key}"
        np.testing.assert_allclose(
            got[key],
            ref[key],
            err_msg=f"scalar {key}",
            **tol,
        )
