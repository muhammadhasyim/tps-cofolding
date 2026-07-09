"""PLUMED STATE file read/write for OPES kernel checkpoints."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias


def _action_tag(explore: bool) -> str:
    return "OPES_METAD_EXPLORE_state" if explore else "OPES_METAD_state"


def dump_plumed_state(
    bias: TorchOPESBias,
    path: Path,
    *,
    cv_names: list[str] | None = None,
) -> None:
    """Write PLUMED-compatible STATE for ``FES_from_State.py``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ndim = bias.ndim
    if cv_names is None:
        cv_names = [f"cv{i}" for i in range(ndim)]
    explore = bias.explore
    lines: list[str] = []
    cv_fields = " ".join(cv_names)
    lines.append(f"#! FIELDS . . {cv_fields} . .")
    lines.append(f"#! SET action {_action_tag(explore)}")
    lines.append("#! SET biasfactor " + (
        "inf" if math.isinf(bias.biasfactor) else f"{bias.biasfactor:g}"
    ))
    lines.append(f"#! SET epsilon {bias.epsilon:g}")
    lines.append(f"#! SET kernel_cutoff {bias.kernel_cutoff:g}")
    lines.append(f"#! SET compression_threshold {bias.compression_threshold:g}")
    lines.append(f"#! SET zed {float(bias.zed.item()):g}")
    lines.append(f"#! SET sum_weights {float(bias.sum_weights.item()):g}")
    lines.append(f"#! SET sum_weights2 {float(bias.sum_weights2.item()):g}")
    lines.append(f"#! SET counter {bias.counter}")
    state = bias.state_dict()
    for k in state.get("kernels", []):
        row = [f"{c:.8g}" for c in k["center"]]
        row += [f"{s:.8g}" for s in k["sigma"]]
        row.append(f"{k['height']:.8g}")
        lines.append(" ".join(row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_plumed_state(path: Path) -> dict[str, Any]:
    """Parse PLUMED STATE into a dict compatible with :meth:`TorchOPESBias.load_state_dict`."""
    text = Path(path).read_text(encoding="utf-8").splitlines()
    explore = False
    kernels: list[dict[str, Any]] = []
    meta: dict[str, Any] = {
        "kernels": kernels,
        "ndim": 1,
    }
    data_start = 0
    for i, line in enumerate(text):
        if line.startswith("#! FIELDS"):
            parts = line.split()
            if len(parts) < 6:
                raise ValueError(f"unsupported FIELDS header: {line!r}")
            cv_names: list[str] = []
            idx = 4
            while idx < len(parts) and parts[idx] != ".":
                cv_names.append(parts[idx])
                idx += 1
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
                else:
                    try:
                        meta[key] = float(val)
                    except ValueError:
                        meta[key] = val
        elif line.strip() and not line.startswith("#"):
            data_start = i
            break
    meta["explore"] = explore
    meta.setdefault("kbt", 1.0)
    meta.setdefault("barrier", 5.0)
    meta.setdefault("pace", 1)
    meta.setdefault("sigma_min", [0.0] * meta["ndim"])
    meta.setdefault("welford_n", 0)
    meta.setdefault("welford_mean", [0.0] * meta["ndim"])
    meta.setdefault("welford_m2", [0.0] * meta["ndim"])
    meta.setdefault("n_merges", 0)
    meta.setdefault("compression_threshold", 1.0)
    for line in text[data_start:]:
        if not line.strip() or line.startswith("#"):
            continue
        parts = [float(x) for x in line.split()]
        # center (ndim) + sigma (ndim) + height (1)
        d = (len(parts) - 1) // 2
        if d < 1 or len(parts) != 2 * d + 1:
            continue
        meta["ndim"] = d
        kernels.append({
            "center": parts[:d],
            "sigma": parts[d : 2 * d],
            "height": parts[2 * d],
        })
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
    explore = bias.explore
    tag = "OPES_METAD_EXPLORE_kernels" if explore else "OPES_METAD_kernels"
    sigma_labels = [f"sigma_{n}" for n in cv_names]
    state = bias.state_dict()
    header = (
        "#! FIELDS "
        + " ".join(["time"] + cv_names + sigma_labels + ["height"])
        + f"\n#! SET action {tag}\n"
    )
    header += f"#! SET biasfactor {bias.biasfactor:g}\n" if not math.isinf(
        bias.biasfactor,
    ) else "#! SET biasfactor inf\n"
    header += (
        f"#! SET epsilon {bias.epsilon:g}\n"
        f"#! SET kernel_cutoff {bias.kernel_cutoff:g}\n"
        f"#! SET compression_threshold {bias.compression_threshold:g}\n"
        f"#! SET zed {float(state.get('zed', 1.0)):g}\n"
        f"#! SET counter {int(state.get('counter', 1))}\n"
        f"#! SET sum_weights {float(state.get('sum_weights', 1.0)):g}\n"
    )
    rows = []
    for k in state.get("kernels", []):
        row = ["0.0"] + [f"{c:.8g}" for c in k["center"]]
        row += [f"{s:.8g}" for s in k["sigma"]]
        row.append(f"{k['height']:.8g}")
        rows.append(" ".join(row))
    block = header + "\n".join(rows) + "\n"
    if path.exists():
        with path.open("a", encoding="utf-8") as fh:
            fh.write(block)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(block, encoding="utf-8")
