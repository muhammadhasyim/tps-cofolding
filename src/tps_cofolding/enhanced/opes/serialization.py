# SPDX-License-Identifier: MIT
# An independent PyTorch implementation of OPES (Invernizzi & Parrinello, J. Phys. Chem. Lett. 11, 2731 (2020);
# Invernizzi, Piaggi & Parrinello, Phys. Rev. X 10, 041034 (2020); Invernizzi & Parrinello, J. Chem. Theory Comput.
# 18, 3988 (2022)), written to give the numbers of OPES_METAD in PLUMED 2 (src/opes/OPESmetad.cpp, by Michele
# Invernizzi) and to read and write its state files. PLUMED is credited in THIRD_PARTY.md.
"""An OPES kernel bank written and read as a PLUMED state file."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any


from tps_cofolding.enhanced.opes.bias import TorchOPESBias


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
    # Only SET keys PLUMED STATE_RFILE consumes (OPESmetad.cpp:605-647).
    # Extra ``#! SET`` fields abort IFile with "field X was not read".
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
    # Torch / landscape extras. Plain ``#`` comments, not ``#! SET``.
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
    # STATE_RFILE is a STATE block, not KERNELS: PLUMED's IFile reader has
    # no logweight field and aborts if the header lists a field it does not
    # consume. logweight belongs on KERNELS dumps only.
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
