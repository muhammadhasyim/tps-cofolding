# SPDX-License-Identifier: MIT
# An independent PyTorch implementation of OPES (Invernizzi & Parrinello, J. Phys. Chem. Lett. 11, 2731 (2020);
# Invernizzi, Piaggi & Parrinello, Phys. Rev. X 10, 041034 (2020); Invernizzi & Parrinello, J. Chem. Theory Comput.
# 18, 3988 (2022)), written to give the numbers of OPES_METAD in PLUMED 2 (src/opes/OPESmetad.cpp, by Michele
# Invernizzi) and to read and write its state files. PLUMED is credited in THIRD_PARTY.md.
"""JSON checkpointing, frozen snapshots, and PLUMED STATE/KERNELS I/O for OPES banks."""

from __future__ import annotations

import copy as _copy
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from tps_cofolding.enhanced.opes.adaptive_sigma import (
    coerce_walker_matrix,
    resize_bool_list,
    resize_int_list,
)
from tps_cofolding.enhanced.opes.kernel_bank import normalize_deposit_weight_mode

if TYPE_CHECKING:
    from tps_cofolding.enhanced.opes.bias import TorchOPESBias

__all__ = [
    "bias_to_checkpoint_state_dict",
    "bias_to_json_state_dict",
    "copy_restored_state_into",
    "dump_plumed_kernels",
    "dump_plumed_state",
    "load_plumed_state",
    "restore_bias_from_parsed_state",
    "save_bias_state_json",
    "snapshot_bias",
    "state_dict_from_plumed_state",
    "tensor_to_checkpoint_list",
]


def tensor_to_checkpoint_list(tensor: torch.Tensor | None) -> list[float] | None:
    """Convert an optional tensor to a flat Python float list on the host."""
    if tensor is None:
        return None
    return [float(v) for v in tensor.detach().cpu().reshape(-1).tolist()]


def _common_bias_state_payload(bias: TorchOPESBias) -> dict[str, Any]:
    c = bias._active_centers().detach().cpu().tolist() if bias.n_kernels else []
    s = bias._active_sigmas().detach().cpu().tolist() if bias.n_kernels else []
    h = bias._active_heights().detach().cpu().tolist() if bias.n_kernels else []
    return {
        "ndim": bias.ndim,
        "kbt": bias.kbt,
        "barrier": bias.barrier,
        "biasfactor": bias.biasfactor if not math.isinf(bias.biasfactor) else "inf",
        "epsilon": bias.epsilon,
        "kernel_cutoff": bias.kernel_cutoff,
        "compression_threshold": bias.compression_threshold,
        "recursive_merge": bias.recursive_merge,
        "pace": bias.pace,
        "update_until": bias.update_until,
        "sigma_min": bias.sigma_min.detach().cpu().tolist(),
        "sigma_max": bias.sigma_max.detach().cpu().tolist(),
        "fixed_sigma": (
            bias.fixed_sigma.detach().cpu().tolist()
            if bias.fixed_sigma is not None
            else None
        ),
        "fixed_sigma_no_shrink": bias.fixed_sigma_no_shrink,
        "adaptive_counter": list(bias._adaptive_counter),
        "adaptive_sigma_stride": bias.adaptive_sigma_stride,
        "av_cv": bias.av_cv.detach().cpu().tolist(),
        "av_M2": bias.av_M2.detach().cpu().tolist(),
        "av_m2_biasfactor_applied": list(bias._av_m2_biasfactor_applied),
        "skip_welford": list(bias._skip_welford),
        "sigma_0_from_adaptive": bool(bias._sigma_0_from_adaptive),
        "explore": bias.explore,
        "deposition_mode": bias.deposition_mode,
        "max_bias_height_kbt": bias.max_bias_height_kbt,
        "no_zed": bias.no_zed,
        "cv_period": (
            bias.cv_period.detach().cpu().tolist()
            if bias.cv_period is not None
            else None
        ),
        "nlist_distance": bias.nlist_distance,
        "nlist": bias.nlist,
        "nlist_param": list(bias.nlist_param),
        "nlist_pace_reset": bias.nlist_pace_reset,
        "bias_prefactor": bias.bias_prefactor,
        "sigma_0": bias.sigma_0.detach().cpu().tolist(),
        "sum_weights": float(bias.sum_weights.item()),
        "sum_weights2": float(bias.sum_weights2.item()),
        "counter": bias.counter,
        "pace_counter": bias._pace_counter,
        "zed": float(bias.zed.item()),
        "kde_norm": float(bias.kde_norm.item()),
        "welford_n": bias._welford_n,
        "welford_mean": bias._welford_mean.detach().cpu().tolist(),
        "welford_m2": bias._welford_m2.detach().cpu().tolist(),
        "n_merges": bias._n_merges,
        "adaptive_sigma": bias.adaptive_sigma,
        "calc_work": bias.calc_work,
        "work": bias.work,
        "num_walkers": bias.num_walkers,
        "deposit_weight_mode": bias.deposit_weight_mode,
        "kernels": [
            {"center": c[i], "sigma": s[i], "height": h[i]}
            for i in range(bias.n_kernels)
        ],
    }


def bias_to_json_state_dict(
    bias: TorchOPESBias,
    *,
    bias_cv: str | None = None,
    bias_cv_names: list[str] | None = None,
) -> dict[str, Any]:
    """Build the JSON state dict emitted by :meth:`TorchOPESBias.save_state`."""
    state = _common_bias_state_payload(bias)
    if bias_cv is not None:
        state["bias_cv"] = str(bias_cv)
    if bias_cv_names is not None:
        state["bias_cv_names"] = [str(x) for x in bias_cv_names]
    return state


def save_bias_state_json(
    bias: TorchOPESBias,
    path: Path | str,
    *,
    bias_cv: str | None = None,
    bias_cv_names: list[str] | None = None,
) -> None:
    """Write ``bias`` state to JSON at ``path``."""
    state = bias_to_json_state_dict(
        bias,
        bias_cv=bias_cv,
        bias_cv_names=bias_cv_names,
    )
    Path(path).write_text(json.dumps(state, indent=2))


def bias_to_checkpoint_state_dict(bias: TorchOPESBias) -> dict[str, Any]:
    """Build the checkpoint ``state_dict`` payload (schema version 2)."""
    state = _common_bias_state_payload(bias)
    state["is_first_step"] = bias._is_first_step
    state["last_committed_cv"] = tensor_to_checkpoint_list(bias._last_committed_cv)
    state["last_accepted_cv"] = tensor_to_checkpoint_list(bias.last_accepted_cv)
    state["checkpoint_schema_version"] = 2
    return state


def restore_bias_from_parsed_state(
    cls: type[TorchOPESBias],
    state: dict[str, Any],
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float64,
    initial_capacity: int = 512,
) -> TorchOPESBias:
    """Reconstruct an instance of ``cls`` from a parsed JSON or checkpoint state dict."""
    ndim = int(state.get("ndim", 1))

    def _load_list(key: str, default: list[Any]) -> list[Any]:
        val = state.get(key, default)
        if isinstance(val, (int, float)):
            return [val] * ndim
        return list(val)

    sigma_min_list = _load_list("sigma_min", [0.0] * ndim)
    sigma_max_list = _load_list("sigma_max", [0.0] * ndim)
    fixed_sigma_list = state.get("fixed_sigma", None)
    if fixed_sigma_list is not None and isinstance(fixed_sigma_list, (int, float)):
        fixed_sigma_list = [fixed_sigma_list] * ndim

    bf_raw = state["biasfactor"]
    biasfactor = math.inf if str(bf_raw).lower() == "inf" else float(bf_raw)

    bias = cls(
        ndim=ndim,
        kbt=state["kbt"],
        barrier=state["barrier"],
        biasfactor=biasfactor,
        epsilon=state["epsilon"],
        kernel_cutoff=state["kernel_cutoff"],
        compression_threshold=state["compression_threshold"],
        pace=state["pace"],
        sigma_min=torch.tensor(sigma_min_list, dtype=dtype),
        sigma_max=torch.tensor(sigma_max_list, dtype=dtype),
        fixed_sigma=(
            torch.tensor(fixed_sigma_list, dtype=dtype)
            if fixed_sigma_list is not None
            else None
        ),
        explore=state.get("explore", False),
        deposition_mode=state.get("deposition_mode", "standard"),
        deposit_weight_mode=normalize_deposit_weight_mode(
            state.get("deposit_weight_mode", "vanilla"),
        ),
        max_bias_height_kbt=state.get("max_bias_height_kbt", None),
        no_zed=bool(state.get("no_zed", False)),
        fixed_sigma_no_shrink=bool(state.get("fixed_sigma_no_shrink", False)),
        adaptive_sigma=bool(
            state.get("adaptive_sigma", fixed_sigma_list is None),
        ),
        cv_period=state.get("cv_period"),
        nlist_distance=state.get("nlist_distance"),
        update_until=(
            int(state["update_until"])
            if state.get("update_until") is not None
            else None
        ),
        num_walkers=max(1, int(state.get("num_walkers", 1))),
        device=device,
        dtype=dtype,
        capacity=max(initial_capacity, len(state.get("kernels", [])) * 2 + 16),
    )

    bias.sum_weights = torch.tensor(state["sum_weights"], device=bias.device, dtype=dtype)
    bias.sum_weights2 = torch.tensor(state["sum_weights2"], device=bias.device, dtype=dtype)
    bias.counter = int(state["counter"])
    bias._pace_counter = int(state.get("pace_counter", 0))
    bias.zed = torch.tensor(state["zed"], device=bias.device, dtype=dtype)
    bias.kde_norm = torch.tensor(state["kde_norm"], device=bias.device, dtype=dtype)
    bias._welford_n = int(state["welford_n"])

    wm = state["welford_mean"]
    wm2 = state["welford_m2"]
    if isinstance(wm, (int, float)):
        wm = [wm] * ndim
    if isinstance(wm2, (int, float)):
        wm2 = [wm2] * ndim
    bias._welford_mean = torch.tensor(wm, device=bias.device, dtype=dtype)
    bias._welford_m2 = torch.tensor(wm2, device=bias.device, dtype=dtype)

    bias._n_merges = int(state.get("n_merges", 0))
    bias.recursive_merge = bool(state.get("recursive_merge", True))
    bias.adaptive_sigma = bool(state.get("adaptive_sigma", bias.adaptive_sigma))
    bias.calc_work = bool(state.get("calc_work", False))
    bias.work = float(state.get("work", 0.0))
    bias.num_walkers = max(1, int(state.get("num_walkers", 1)))

    bias.nlist = bool(state.get("nlist", bias.nlist))
    if "nlist_param" in state:
        p = state["nlist_param"]
        bias.nlist_param = (float(p[0]), float(p[1]))
    bias.nlist_pace_reset = bool(state.get("nlist_pace_reset", bias.nlist_pace_reset))
    bias._nlist_update = True
    bias._nlist_index = None

    default_s0 = [math.sqrt(2.0 * float(state["barrier"]) / float(state["kbt"]))] * ndim
    s0 = _load_list("sigma_0", default_s0)
    bias.sigma_0 = torch.tensor(s0, device=bias.device, dtype=dtype)

    if "adaptive_sigma_stride" in state:
        bias.adaptive_sigma_stride = int(state["adaptive_sigma_stride"])
    n_walkers = int(bias.num_walkers)
    bias.av_cv = coerce_walker_matrix(
        state.get("av_cv"),
        n_walkers=n_walkers,
        ndim=ndim,
        device=bias.device,
        dtype=dtype,
    )
    bias.av_M2 = coerce_walker_matrix(
        state.get("av_M2"),
        n_walkers=n_walkers,
        ndim=ndim,
        device=bias.device,
        dtype=dtype,
    )
    raw_counter = state.get("adaptive_counter", 0)
    if isinstance(raw_counter, (int, float)):
        counters = [0] * n_walkers
        counters[0] = int(raw_counter)
    else:
        counters = resize_int_list(raw_counter, n_walkers, 0)
    bias._adaptive_counter = counters

    raw_applied = state.get("av_m2_biasfactor_applied")
    if raw_applied is None:
        inferred = int(state.get("counter", 1)) > (1 + n_walkers)
        applied = [inferred] + [False] * (n_walkers - 1)
    elif isinstance(raw_applied, bool):
        applied = [raw_applied] + [False] * (n_walkers - 1)
    else:
        applied = resize_bool_list(raw_applied, n_walkers, False)
    bias._av_m2_biasfactor_applied = applied

    raw_skip = state.get("skip_welford")
    if raw_skip is None:
        bias._skip_welford = [False] * n_walkers
    elif isinstance(raw_skip, bool):
        bias._skip_welford = [raw_skip] + [False] * (n_walkers - 1)
    else:
        bias._skip_welford = resize_bool_list(raw_skip, n_walkers, False)
    bias._sigma_0_from_adaptive = bool(
        state.get("sigma_0_from_adaptive", any(applied)),
    )

    kernels = state.get("kernels", [])
    n = len(kernels)
    if n > 0:
        bias._capacity = max(bias._capacity, n * 2 + 16)
        bias.centers = torch.zeros(bias._capacity, ndim, device=bias.device, dtype=dtype)
        bias.sigmas = torch.ones(bias._capacity, ndim, device=bias.device, dtype=dtype)
        bias.heights = torch.zeros(bias._capacity, device=bias.device, dtype=dtype)
        for i, k in enumerate(kernels):
            c = k["center"]
            s = k["sigma"]
            if isinstance(c, (int, float)):
                c = [c]
            if isinstance(s, (int, float)):
                s = [s]
            bias.centers[i] = torch.tensor(c, dtype=dtype, device=bias.device)
            bias.sigmas[i] = torch.tensor(s, dtype=dtype, device=bias.device)
            bias.heights[i] = float(k["height"])
        bias.n_kernels = n
        bias._sync_has_kernels()

    bias.saved_bias_cv = state.get("bias_cv")
    bnames = state.get("bias_cv_names")
    bias.saved_bias_cv_names = (
        [str(x) for x in bnames] if isinstance(bnames, list) else None
    )
    bias._is_first_step = bool(state.get("is_first_step", False))
    bias._restore_committed_cvs(state)
    return bias


def copy_restored_state_into(target: TorchOPESBias, restored: TorchOPESBias) -> None:
    """Copy dynamic kernel-bank and Welford state from ``restored`` into ``target``."""
    target.n_kernels = restored.n_kernels
    target._has_kernels = restored._has_kernels
    target._capacity = restored._capacity
    target.centers = restored.centers
    target.sigmas = restored.sigmas
    target.heights = restored.heights
    target.sum_weights = restored.sum_weights
    target.sum_weights2 = restored.sum_weights2
    target.counter = restored.counter
    target._pace_counter = restored._pace_counter
    target.zed = restored.zed
    target.kde_norm = restored.kde_norm
    target._welford_n = restored._welford_n
    target._welford_mean = restored._welford_mean
    target._welford_m2 = restored._welford_m2
    target._n_merges = restored._n_merges
    target.recursive_merge = restored.recursive_merge
    target.sigma_0 = restored.sigma_0
    target.adaptive_sigma_stride = restored.adaptive_sigma_stride
    target._num_walkers = restored.num_walkers
    target.av_cv = restored.av_cv
    target.av_M2 = restored.av_M2
    target._adaptive_counter = list(restored._adaptive_counter)
    target._av_m2_biasfactor_applied = list(restored._av_m2_biasfactor_applied)
    target._skip_welford = list(restored._skip_welford)
    target._sigma_0_from_adaptive = bool(restored._sigma_0_from_adaptive)
    target.adaptive_sigma = restored.adaptive_sigma
    target.calc_work = restored.calc_work
    target.work = restored.work
    target._is_first_step = restored._is_first_step
    target.last_accepted_cv = restored.last_accepted_cv
    target._last_committed_cv = restored._last_committed_cv


def snapshot_bias(bias: TorchOPESBias) -> TorchOPESBias:
    """Return a lightweight detached leaf copy of ``bias`` for reweighting."""
    new = _copy.copy(bias)
    for attr in (
        "centers",
        "sigmas",
        "heights",
        "sum_weights",
        "sum_weights2",
        "zed",
        "kde_norm",
        "sigma_0",
        "sigma_min",
        "sigma_max",
        "_welford_mean",
        "_welford_m2",
        "av_cv",
        "av_M2",
    ):
        val = getattr(bias, attr, None)
        if isinstance(val, torch.Tensor):
            setattr(new, attr, val.detach().clone())

    new.fixed_sigma = (
        bias.fixed_sigma.detach().clone()
        if bias.fixed_sigma is not None
        else None
    )
    new.cv_period = (
        bias.cv_period.detach().clone()
        if bias.cv_period is not None
        else None
    )
    new.last_accepted_cv = (
        bias.last_accepted_cv.detach().clone()
        if bias.last_accepted_cv is not None
        else None
    )
    new._adaptive_counter = list(bias._adaptive_counter)
    new._av_m2_biasfactor_applied = list(bias._av_m2_biasfactor_applied)
    new._skip_welford = list(bias._skip_welford)
    new._sigma_0_from_adaptive = bool(bias._sigma_0_from_adaptive)
    return new


def _action_tag(explore: bool) -> str:
    return "OPES_METAD_EXPLORE_state" if explore else "OPES_METAD_state"


def _kernels_action_tag(explore: bool) -> str:
    return "OPES_METAD_EXPLORE_kernels" if explore else "OPES_METAD_kernels"


def _biasfactor_line(bias: TorchOPESBias) -> str:
    if math.isinf(bias.biasfactor):
        return "#! SET biasfactor inf"
    return f"#! SET biasfactor {bias.biasfactor:g}"


def _parse_tps_cofolding_comment(line: str) -> tuple[str, str] | None:
    """Parse ``# tps_cofolding <key> <value>`` metadata PLUMED IFile ignores."""
    parts = line.split()
    if len(parts) < 4 or parts[0] != "#" or parts[1] != "tps_cofolding":
        return None
    return parts[2], parts[3]


def _state_constant_lines(
    bias: TorchOPESBias,
    *,
    cv_names: list[str] | None = None,
) -> list[str]:
    if cv_names is None:
        cv_names = [f"cv{i}" for i in range(bias.ndim)]
    lines = [
        f"#! SET action {_action_tag(bias.explore)}",
        _biasfactor_line(bias),
        f"#! SET epsilon {bias.epsilon:g}",
        f"#! SET kernel_cutoff {bias.kernel_cutoff:g}",
        f"#! SET compression_threshold {bias.compression_threshold:g}",
        f"#! SET zed {float(bias.zed.item()):g}",
        f"#! SET sum_weights {float(bias.sum_weights.item()):g}",
        f"#! SET sum_weights2 {float(bias.sum_weights2.item()):g}",
        f"#! SET counter {bias.counter}",
    ]
    if bias.adaptive_sigma:
        lines.append(f"#! SET adaptive_counter {bias._export_adaptive_counter()}")
        av_cv = bias._export_av_cv()
        av_m2 = bias._export_av_M2()
        for name, idx in zip(cv_names, range(bias.ndim), strict=True):
            lines.append(f"#! SET sigma0_{name} {float(bias.sigma_0[idx].item()):g}")
            lines.append(f"#! SET av_cv_{name} {float(av_cv[idx].item()):g}")
            lines.append(f"#! SET av_M2_{name} {float(av_m2[idx].item()):g}")
    lines.extend(
        [
            f"# tps_cofolding kbt {bias.kbt:g}",
            f"# tps_cofolding barrier {bias.barrier:g}",
            f"# tps_cofolding pace {bias.pace}",
        ]
    )
    return lines


def dump_plumed_state(
    bias: TorchOPESBias,
    path: Path,
    *,
    cv_names: list[str] | None = None,
) -> None:
    """Write PLUMED-compatible STATE for ``FES_from_State.py`` / ``STATE_RFILE``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ndim = bias.ndim
    if cv_names is None:
        cv_names = [f"cv{i}" for i in range(ndim)]
    sigma_labels = [f"sigma_{name}" for name in cv_names]
    lines: list[str] = [
        "#! FIELDS time " + " ".join(cv_names + sigma_labels + ["height"]),
        *_state_constant_lines(bias, cv_names=cv_names),
    ]
    state = bias.state_dict()
    for kernel in state.get("kernels", []):
        height = float(kernel["height"])
        row = ["0.0"]
        row += [f"{float(c):.8g}" for c in kernel["center"]]
        row += [f"{float(s):.8g}" for s in kernel["sigma"]]
        row.append(f"{height:.8g}")
        lines.append(" ".join(row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_plumed_state(path: Path) -> dict[str, Any]:
    """Parse PLUMED STATE into a dict compatible with :meth:`TorchOPESBias.load_state_dict`."""
    text = Path(path).read_text(encoding="utf-8").splitlines()
    explore = False
    adaptive = False
    kernels: list[dict[str, Any]] = []
    meta: dict[str, Any] = {
        "kernels": kernels,
        "ndim": 1,
    }
    cv_names: list[str] = []
    data_start = 0
    for i, line in enumerate(text):
        if line.startswith("#! FIELDS"):
            parts = line.split()
            fields = parts[2:]
            if fields and fields[0] == "time":
                fields = fields[1:]
            for name in fields:
                if name.startswith("sigma_"):
                    break
                if name in {"height", "logweight"}:
                    break
                cv_names.append(name)
            if not cv_names:
                raise ValueError(f"no CV names in FIELDS header: {line!r}")
            meta["ndim"] = len(cv_names)
            meta["cv_names"] = cv_names
        elif "OPES_METAD_EXPLORE_state" in line:
            explore = True
        elif line.startswith("#! SET"):
            parts = line.split()
            if len(parts) >= 4:
                key = parts[2]
                val = parts[3]
                if key == "biasfactor":
                    meta[key] = math.inf if val.lower() == "inf" else float(val)
                elif key == "counter":
                    meta[key] = int(float(val))
                elif key == "adaptive_counter":
                    adaptive = True
                    meta[key] = int(float(val))
                elif key.startswith(("sigma0_", "av_cv_", "av_M2_")):
                    meta[key] = float(val)
                else:
                    try:
                        meta[key] = float(val)
                    except ValueError:
                        meta[key] = val
        elif line.startswith("# tps_cofolding"):
            parsed = _parse_tps_cofolding_comment(line)
            if parsed is not None:
                key, val = parsed
                if key == "pace":
                    meta[key] = int(float(val))
                else:
                    try:
                        meta[key] = float(val)
                    except ValueError:
                        meta[key] = val
        elif line.strip() and not line.startswith("#"):
            data_start = i
            break
    meta["explore"] = explore
    meta["adaptive_sigma"] = adaptive
    meta.setdefault("kbt", 1.0)
    meta.setdefault("barrier", 5.0)
    meta.setdefault("pace", 1)
    meta.setdefault("sigma_min", [0.0] * meta["ndim"])
    meta.setdefault("welford_n", 0)
    meta.setdefault("welford_mean", [0.0] * meta["ndim"])
    meta.setdefault("welford_m2", [0.0] * meta["ndim"])
    meta.setdefault("n_merges", 0)
    meta.setdefault("compression_threshold", 1.0)
    ndim = int(meta["ndim"])
    for line in text[data_start:]:
        if not line.strip() or line.startswith("#"):
            continue
        parts = [float(x) for x in line.split()]
        offset = 1 if len(parts) >= 2 * ndim + 3 else 0
        if len(parts) - offset < 2 * ndim + 1:
            continue
        center = parts[offset : offset + ndim]
        sigma = parts[offset + ndim : offset + 2 * ndim]
        height = parts[offset + 2 * ndim]
        kernel: dict[str, Any] = {
            "center": center,
            "sigma": sigma,
            "height": height,
        }
        if len(parts) - offset >= 2 * ndim + 2:
            kernel["logweight"] = parts[offset + 2 * ndim + 1]
        kernels.append(kernel)
    if adaptive and cv_names:
        meta["sigma_0"] = [
            float(meta.get(f"sigma0_{name}", meta.get("sigma0_cv0", 0.1)))
            for name in cv_names
        ]
        meta["av_cv"] = [
            float(meta.get(f"av_cv_{name}", 0.0)) for name in cv_names
        ]
        meta["av_M2"] = [
            float(meta.get(f"av_M2_{name}", 0.0)) for name in cv_names
        ]
    if explore:
        meta["kde_norm"] = float(meta.get("counter", 1))
    else:
        meta["kde_norm"] = float(meta.get("sum_weights", 1.0))
    meta["zed"] = float(meta.get("zed", 1.0))
    bf = meta.get("biasfactor", 10.0)
    if explore and bf != math.inf:
        meta["bias_prefactor"] = float(bf) - 1.0
    elif bf == math.inf:
        meta["bias_prefactor"] = 1.0
    else:
        meta["bias_prefactor"] = 1.0 - 1.0 / float(bf)
    return meta


def state_dict_from_plumed_state(path: Path) -> dict[str, Any]:
    """Load STATE file as TorchOPESBias ``state_dict``."""
    return load_plumed_state(path)


def dump_plumed_kernels(
    bias: TorchOPESBias,
    path: Path,
    *,
    cv_names: list[str] | None = None,
) -> None:
    """Append one KERNELS block (PLUMED restart format)."""
    path = Path(path)
    ndim = bias.ndim
    if cv_names is None:
        cv_names = [f"cv{i}" for i in range(ndim)]
    sigma_labels = [f"sigma_{n}" for n in cv_names]
    state = bias.state_dict()
    header = (
        "#! FIELDS "
        + " ".join(["time"] + cv_names + sigma_labels + ["height", "logweight"])
        + f"\n#! SET action {_kernels_action_tag(bias.explore)}\n"
    )
    header += _biasfactor_line(bias) + "\n"
    header += (
        f"#! SET epsilon {bias.epsilon:g}\n"
        f"#! SET kernel_cutoff {bias.kernel_cutoff:g}\n"
        f"#! SET compression_threshold {bias.compression_threshold:g}\n"
        f"#! SET zed {float(state.get('zed', 1.0)):g}\n"
        f"#! SET counter {int(state.get('counter', 1))}\n"
        f"#! SET sum_weights {float(state.get('sum_weights', 1.0)):g}\n"
    )
    rows = []
    for kernel in state.get("kernels", []):
        height = float(kernel["height"])
        logweight = math.log(max(height, 1e-300))
        row = ["0.0"] + [f"{float(c):.8g}" for c in kernel["center"]]
        row += [f"{float(s):.8g}" for s in kernel["sigma"]]
        row.append(f"{height:.8g}")
        row.append(f"{logweight:.8g}")
        rows.append(" ".join(row))
    block = header + "\n".join(rows) + "\n"
    if path.exists():
        with path.open("a", encoding="utf-8") as fh:
            fh.write(block)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(block, encoding="utf-8")
