"""PLUMED-native OPES STATE / KERNELS I/O and FES estimation.

Live :class:`~tps_cofolding.physics.bias.plumed_bias.PlumedBias` runs write
``FILE=KERNELS`` and ``STATE_WFILE`` via PLUMED; this module reads those
artifacts and feeds :func:`~tps_cofolding.physics.bias.opes_postprocess.fes_state.fes_state_grid_2d`
for postprocessing parity with the torch ``opes_postprocess`` path.
"""

from __future__ import annotations

import math
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tps_cofolding.physics.bias.opes_postprocess.fes_state import fes_state_grid, fes_state_grid_2d
from tps_cofolding.physics.bias.opes_postprocess.state_io import load_plumed_state

__all__ = [
    "estimate_fes_from_plumed_state",
    "estimate_opes_kernel_fes_from_plumed_bias",
    "read_plumed_kernels_state",
    "write_plumed_checkpoint",
]


def _fields_block_starts(lines: Sequence[str]) -> list[int]:
    return [i for i, line in enumerate(lines) if line.startswith("#! FIELDS")]


def _parse_set_line(line: str) -> tuple[str, str] | None:
    if not line.startswith("#! SET"):
        return None
    parts = line.split()
    if len(parts) < 4:
        return None
    return parts[2], parts[3]


def _infer_ndim_from_fields_header(header: str) -> tuple[int, list[str]]:
    """Infer CV count and names from a PLUMED ``#! FIELDS`` header line."""
    parts = header.split()
    if len(parts) < 4 or parts[1] != "FIELDS":
        raise ValueError(f"unsupported FIELDS header: {header!r}")
    fields = parts[2:]
    if not fields or fields[0] != "time":
        raise ValueError(f"unsupported FIELDS header (expected time column): {header!r}")
    cv_names: list[str] = []
    for name in fields[1:]:
        if name in {"height", "logweight"}:
            break
        if not name.startswith("sigma_"):
            cv_names.append(name)
    if not cv_names:
        raise ValueError(f"no CV names found in FIELDS header: {header!r}")
    return len(cv_names), cv_names


def _parse_float_value(raw: str) -> float | str:
    if raw.lower() in {"inf", "-inf"}:
        return math.inf if raw.lower() == "inf" else -math.inf
    if raw in {"-pi", "pi"}:
        return -math.pi if raw == "-pi" else math.pi
    try:
        return float(raw)
    except ValueError:
        return raw


def _parse_state_block(lines: Sequence[str], start: int, end: int) -> dict[str, Any]:
    """Parse one OPES ``*_state`` block (PLUMED ``STATE_WFILE`` format)."""
    header = lines[start]
    explore = False
    meta: dict[str, Any] = {"kernels": []}
    ndim, cv_names = _infer_ndim_from_fields_header(header)
    meta["ndim"] = ndim
    meta["cv_names"] = cv_names

    idx = start + 1
    while idx < end:
        line = lines[idx]
        if line.startswith("#! SET"):
            key_val = _parse_set_line(line)
            if key_val is None:
                idx += 1
                continue
            key, val = key_val
            if key == "action":
                explore = "EXPLORE" in val.upper()
            elif key == "biasfactor":
                meta[key] = math.inf if val.lower() == "inf" else float(val)
            elif key == "counter":
                meta[key] = int(float(val))
            elif key == "pace":
                meta[key] = int(float(val))
            elif key == "explore":
                meta[key] = bool(int(float(val)))
            elif key == "adaptive_sigma":
                meta[key] = bool(int(float(val)))
            elif key == "fixed_sigma":
                meta[key] = [float(x) for x in line.split()[3:]]
            elif key == "adaptive_counter":
                meta[key] = int(float(val))
            else:
                parsed = _parse_float_value(val)
                meta[key] = parsed if isinstance(parsed, str) else float(parsed)
            idx += 1
            continue
        if line.startswith("# tps_cofolding"):
            parts = line.split()
            if len(parts) >= 4:
                key, val = parts[2], parts[3]
                if key == "pace":
                    meta[key] = int(float(val))
                else:
                    parsed = _parse_float_value(val)
                    meta[key] = parsed if isinstance(parsed, str) else float(parsed)
            idx += 1
            continue
        if line.startswith("#!"):
            idx += 1
            continue
        break

    kernels: list[dict[str, Any]] = meta["kernels"]
    ndim = int(meta["ndim"])
    for line in lines[idx:end]:
        if not line.strip() or line.startswith("#"):
            continue
        row = [float(x) for x in line.split()]
        # Optional leading time; optional trailing logweight.
        payload = row
        if len(row) >= 1 + 2 * ndim + 1:
            payload = row[1:]
        if len(payload) == 2 * ndim + 2:
            payload = payload[:-1]
        if len(payload) != 2 * ndim + 1:
            continue
        center = payload[:ndim]
        sigma = payload[ndim : 2 * ndim]
        height = payload[2 * ndim]
        kernels.append({"center": center, "sigma": sigma, "height": height})

    meta["explore"] = explore
    meta.setdefault("adaptive_sigma", False)
    if meta.get("fixed_sigma"):
        meta["adaptive_sigma"] = False
    meta.setdefault("kbt", 1.0)
    meta.setdefault("barrier", 5.0)
    meta.setdefault("pace", 1)
    meta.setdefault("epsilon", 1e-3)
    meta.setdefault("kernel_cutoff", 6.0)
    meta.setdefault("compression_threshold", 1.0)
    meta.setdefault("sigma_min", [0.0] * ndim)
    meta.setdefault("welford_n", 0)
    meta.setdefault("welford_mean", [0.0] * ndim)
    meta.setdefault("welford_m2", [0.0] * ndim)
    meta.setdefault("n_merges", 0)
    meta["ndim"] = ndim if kernels else ndim
    if explore:
        meta["kde_norm"] = float(meta.get("counter", max(len(kernels), 1)))
    else:
        meta["kde_norm"] = float(meta.get("sum_weights", max(len(kernels), 1)))
    meta["zed"] = float(meta.get("zed", 1.0))
    bf = meta.get("biasfactor", 10.0)
    if explore and bf != math.inf:
        meta["bias_prefactor"] = float(bf) - 1.0
    elif bf == math.inf:
        meta["bias_prefactor"] = 1.0
    else:
        meta["bias_prefactor"] = 1.0 - 1.0 / float(bf)
    return meta


def _parse_kernels_block(
    lines: Sequence[str],
    start: int,
    end: int,
    *,
    assume_defaults: bool = False,
) -> dict[str, Any]:
    """Parse one OPES ``*_kernels`` block (PLUMED ``FILE=KERNELS`` format)."""
    header = lines[start]
    if len(header.split()) < 7:
        raise ValueError(f"unsupported KERNELS FIELDS header: {header!r}")
    ncv, cv_names = _infer_ndim_from_fields_header(header)
    explore = False
    explicit_scalars: set[str] = set()
    meta: dict[str, Any] = {
        "ndim": ncv,
        "cv_names": cv_names,
        "kernels": [],
    }

    idx = start + 1
    while idx < end:
        line = lines[idx]
        if line.startswith("#! SET"):
            key_val = _parse_set_line(line)
            if key_val is None:
                idx += 1
                continue
            key, val = key_val
            if key == "action":
                explore = "EXPLORE" in val.upper()
            elif key == "biasfactor":
                meta[key] = math.inf if val.lower() == "inf" else float(val)
                explicit_scalars.add(key)
            elif key in {"zed", "counter", "sum_weights", "sum_weights2"}:
                parsed = _parse_float_value(val)
                meta[key] = parsed if isinstance(parsed, str) else float(parsed)
                explicit_scalars.add(key)
            else:
                parsed = _parse_float_value(val)
                meta[key] = parsed if isinstance(parsed, str) else float(parsed)
            idx += 1
            continue
        if line.startswith("#!"):
            idx += 1
            continue
        break

    kernels: list[dict[str, Any]] = meta["kernels"]
    has_logweight = "logweight" in header
    for line in lines[idx:end]:
        if not line.strip() or line.startswith("#"):
            continue
        row = [float(x) for x in line.split()]
        # time + ndim centers + ndim sigmas + height [+ logweight]
        if len(row) < 1 + 2 * ncv + 1:
            continue
        center = row[1 : 1 + ncv]
        sigma = row[1 + ncv : 1 + 2 * ncv]
        height = row[1 + 2 * ncv]
        kernel: dict[str, Any] = {"center": center, "sigma": sigma, "height": height}
        if has_logweight and len(row) >= 1 + 2 * ncv + 2:
            kernel["logweight"] = row[1 + 2 * ncv + 1]
        kernels.append(kernel)

    meta["explore"] = explore
    meta.setdefault("kbt", 1.0)
    meta.setdefault("barrier", 5.0)
    meta.setdefault("pace", 1)
    meta.setdefault("epsilon", 1e-3)
    meta.setdefault("kernel_cutoff", 6.0)
    meta.setdefault("compression_threshold", 1.0)
    meta.setdefault("counter", len(kernels))
    if has_logweight and kernels:
        meta["sum_weights"] = float(
            sum(math.exp(k["logweight"]) for k in kernels if "logweight" in k),
        ) or 1.0
    else:
        meta.setdefault(
            "sum_weights",
            float(meta.get("counter", len(kernels))) or 1.0,
        )
    meta.setdefault("sum_weights2", meta["sum_weights"])
    meta.setdefault("zed", 1.0)
    required = {"zed", "counter", "sum_weights"}
    missing = required - explicit_scalars
    if missing and not assume_defaults:
        raise ValueError(
            "KERNELS block missing required OPES scalars "
            f"{sorted(missing)}; pass assume_defaults=True to use approximate values",
        )
    meta.setdefault("sigma_min", [0.0] * ncv)
    meta.setdefault("welford_n", 0)
    meta.setdefault("welford_mean", [0.0] * ncv)
    meta.setdefault("welford_m2", [0.0] * ncv)
    meta.setdefault("n_merges", 0)
    if explore:
        meta["kde_norm"] = float(meta["counter"])
    else:
        meta["kde_norm"] = float(meta["sum_weights"])
    bf = meta.get("biasfactor", 10.0)
    if explore and bf != math.inf:
        meta["bias_prefactor"] = float(bf) - 1.0
    elif bf == math.inf:
        meta["bias_prefactor"] = 1.0
    else:
        meta["bias_prefactor"] = 1.0 - 1.0 / float(bf)
    return meta


def read_plumed_kernels_state(
    path: Path | str,
    *,
    assume_defaults: bool = False,
) -> dict[str, Any]:
    """Parse a PLUMED OPES ``STATE_WFILE`` or ``FILE=KERNELS`` artifact.

    Returns a dict compatible with :meth:`TorchOPESBias.load_state_dict` /
    :func:`fes_state_grid_2d`. When multiple blocks are stored (``STORE_STATES``),
    the last block is used (PLUMED ``FES_from_State.py`` default).
    """
    text = Path(path).read_text(encoding="utf-8").splitlines()
    if not text:
        raise ValueError(f"empty PLUMED state/kernels file: {path}")
    block_starts = _fields_block_starts(text)
    if not block_starts:
        raise ValueError(f'no "#! FIELDS" header in {path}')

    start = block_starts[-1]
    end = block_starts[-1] + 1
    while end < len(text) and not text[end].startswith("#! FIELDS"):
        end += 1

    action_line = next(
        (line for line in text[start:end] if line.startswith("#! SET action")),
        "",
    )
    if "_kernels" in action_line:
        return _parse_kernels_block(
            text, start, end, assume_defaults=assume_defaults,
        )
    if "_state" in action_line:
        return _parse_state_block(text, start, end)

    # Fall back to torch-path parser for single-block STATE files.
    return load_plumed_state(Path(path))


def write_plumed_checkpoint(
    session: Any,
    state_wfile: Path | str,
    *,
    dest: Path | str | None = None,
) -> Path:
    """Force a PLUMED OPES STATE checkpoint and optionally copy it to ``dest``.

    Requires ``STATE_WFILE`` on the OPES action. With ``STATE_WSTRIDE=1`` (the
    default injected by :class:`~tps_cofolding.physics.bias.plumed_bias.PlumedBias`),
    the file is normally already fresh after the latest :meth:`PlumedMDSession.commit`;
    this routine still triggers a CPT flush for ``STATE_WSTRIDE=-1`` setups.
    """
    src = Path(state_wfile)
    out = Path(dest) if dest is not None else src
    if not src.is_file() or src.stat().st_size == 0:
        session.trigger_checkpoint()
    if not src.is_file() or src.stat().st_size == 0:
        raise FileNotFoundError(
            f"PLUMED STATE file {src} was not created; ensure STATE_WFILE is set on the OPES action",
        )
    if out.resolve() != src.resolve():
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out)
    return out


def estimate_fes_from_plumed_state(
    path: Path | str,
    axis0: np.ndarray,
    axis1: np.ndarray | None = None,
    *,
    device: str = "cpu",
    mintozero: bool = True,
) -> np.ndarray:
    """Evaluate F/kBT on a grid from a native PLUMED STATE or KERNELS file."""
    state = read_plumed_kernels_state(path)
    if not state.get("kernels"):
        raise ValueError(f"no OPES kernels found in {path}")
    if axis1 is None:
        axis = np.asarray(axis0, dtype=np.float64)
        grid = axis.reshape(-1, 1)
        fes_1d = fes_state_grid(
            state,
            torch.as_tensor(grid, device=device, dtype=torch.float64),
            mintozero=mintozero,
        )
        return fes_1d.detach().cpu().numpy().ravel()
    return fes_state_grid_2d(
        state,
        np.asarray(axis0, dtype=np.float64),
        np.asarray(axis1, dtype=np.float64),
        device=device,
        mintozero=mintozero,
    )


def estimate_opes_kernel_fes_from_plumed_bias(
    plumed_bias: Any,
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
) -> Any:
    """Primary TPS+OPES FES from a live :class:`PlumedBias` STATE checkpoint."""
    from tps_cofolding.evaluation.tps.opes_fes_estimate import (
        OpesKernelFesResult,
        _marginals_from_2d_kbt,
        _reference_fes_overlap_warning,
        resolve_cv_axes_from_state,
    )

    n_kernels = int(getattr(plumed_bias, "n_kernels", 0))
    if n_kernels < min_kernels:
        raise RuntimeError(
            f"OPES kernel STATE FES requires at least {min_kernels} deposited kernels; "
            f"got {n_kernels}. Increase --n-mc-steps and/or set --opes-pace 1.",
        )

    names = cv_names if cv_names is not None else (cv_x, cv_y)
    state_path = plumed_bias.work_dir / "STATE_final"
    plumed_bias.save_state(state_path)
    state = read_plumed_kernels_state(state_path)
    if not state.get("kernels"):
        raise ValueError(f"no OPES kernels found in {state_path}")

    axis_x, axis_y = resolve_cv_axes_from_state(
        state,
        (str(names[0]), str(names[1])),
        n_points=n_grid_points,
        sample_cvs=sample_cvs,
        native_cv=native_cv,
    )
    if reference_fes is not None:
        _reference_fes_overlap_warning(axis_x, axis_y, reference_fes, cv_x=cv_x, cv_y=cv_y)

    dev = device if device is not None else "cpu"
    fes_2d_kbt = fes_state_grid_2d(
        state,
        axis_x,
        axis_y,
        device=dev,
        mintozero=mintozero,
    )
    fes_x_kbt, fes_y_kbt = _marginals_from_2d_kbt(fes_2d_kbt)
    kbt = float(state.get("kbt", getattr(plumed_bias, "kbt", 1.0)))
    bf = state.get("biasfactor", 0.0)
    result = OpesKernelFesResult(
        target_name=target_name,
        cv_x=str(cv_x),
        cv_y=str(cv_y),
        x_centres=axis_x,
        y_centres=axis_y,
        fes_2d_kbt=fes_2d_kbt,
        fes_x_kbt=fes_x_kbt,
        fes_y_kbt=fes_y_kbt,
        kbt=kbt,
        n_kernels=len(state["kernels"]),
        method="opes_state",
        zed=float(state.get("zed", 0.0)),
        biasfactor=(
            None
            if bf == "inf" or (isinstance(bf, float) and math.isinf(bf))
            else float(bf)
        ),
    )
    if output_dir is not None:
        from tps_cofolding.evaluation.tps.opes_fes_estimate import save_opes_kernel_fes_npz

        save_opes_kernel_fes_npz(result, Path(output_dir))
    return result
