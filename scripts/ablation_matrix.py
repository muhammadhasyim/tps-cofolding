#!/usr/bin/env python3
"""Single source of truth for the 5-method × 11-target ablation matrix.

YAML paths follow ``data/campaigns/studies/`` plus the ``oneopes_<slug>_<suffix>``
stems from ``generate_opes_composite_score_pt_yamls.py`` /
``generate_transfer_ladder_campaigns.py``, nested under ``ablation_5x11/`` so
the 55 generated campaign files do not overwrite the existing composite
studies that those generators must keep byte-identical.
"""

from __future__ import annotations

import argparse
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

METHODS: tuple[str, ...] = (
    "iid",
    "opes_metad",
    "opes_explore",
    "composite_metad",
    "composite_explore",
)
BOLTZ_TARGETS: tuple[str, ...] = (
    "chignolin",
    "mek1",
    "1a9u",
    "kinase",
    "cryptic",
)
OF3P_TARGETS: tuple[str, ...] = (
    "PF0708",
    "OCC_13226",
    "TSIB_1728",
    "TM_1701",
    "mdfA",
    "ptsG",
)
TARGETS: tuple[str, ...] = BOLTZ_TARGETS + OF3P_TARGETS

TARGET_SLUGS: dict[str, str] = {
    "chignolin": "chignolin",
    "mek1": "mek1_fzc",
    "1a9u": "mdd_1a9u",
    "kinase": "kinase_dfg",
    "cryptic": "cryptic",
    "PF0708": "confornets_PF0708",
    "OCC_13226": "confornets_OCC_13226",
    "TSIB_1728": "confornets_TSIB_1728",
    "TM_1701": "confornets_TM_1701",
    "mdfA": "confornets_mdfA",
    "ptsG": "confornets_ptsG",
}
METHOD_YAML_SUFFIX: dict[str, str] = {
    "iid": "iid",
    "opes_metad": "opes_metad",
    "opes_explore": "opes_explore",
    "composite_metad": "opes_composite_pt_metad",
    "composite_explore": "opes_composite_pt_explore",
}

STUDIES_ROOT = Path("data/campaigns/studies/ablation_5x11")
OUTPUT_ROOT = Path("outputs/ablation_5x11")
N_CELLS = len(TARGETS) * len(METHODS)
DEFAULT_N_ROUNDS = 10_000
DEFAULT_RESUME = "auto"
DEFAULT_SEED = 20260724
BOLTZ_MODEL_ID = "boltz2"
OF3P_MODEL_ID = "of3p_confornet_pf0708"


@dataclass(frozen=True)
class AblationCell:
    index: int
    target: str
    method: str
    yaml_path: Path
    output_dir: Path
    pixi_env: str
    model_id: str
    query_json: Path | None
    family: str

    @property
    def label(self) -> str:
        return f"{self.target}:{self.method}"


def _cell_from_pair(index: int, target: str, method: str) -> AblationCell:
    if target not in TARGET_SLUGS:
        raise KeyError(f"unknown target={target!r}; known={list(TARGETS)}")
    if method not in METHOD_YAML_SUFFIX:
        raise KeyError(f"unknown method={method!r}; known={list(METHODS)}")
    slug = TARGET_SLUGS[target]
    suffix = METHOD_YAML_SUFFIX[method]
    of3p = target in OF3P_TARGETS
    return AblationCell(
        index=index,
        target=target,
        method=method,
        yaml_path=STUDIES_ROOT / f"oneopes_{slug}_{suffix}.yaml",
        output_dir=OUTPUT_ROOT / target / method,
        pixi_env="of3p" if of3p else "default",
        model_id=OF3P_MODEL_ID if of3p else BOLTZ_MODEL_ID,
        query_json=Path(f"data/of3p_queries/confornets/{target}.json") if of3p else None,
        family="of3p" if of3p else "boltz",
    )


def all_cells() -> tuple[AblationCell, ...]:
    cells = []
    index = 0
    for target in TARGETS:
        for method in METHODS:
            cells.append(_cell_from_pair(index, target, method))
            index += 1
    return tuple(cells)


def decode_cell(index: int) -> AblationCell:
    if index < 0 or index >= N_CELLS:
        raise IndexError(f"cell index {index} out of range 0..{N_CELLS - 1}")
    target = TARGETS[index // len(METHODS)]
    method = METHODS[index % len(METHODS)]
    return _cell_from_pair(index, target, method)


def decode_pair(target: str, method: str) -> AblationCell:
    try:
        t_idx = TARGETS.index(target)
        m_idx = METHODS.index(method)
    except ValueError as exc:
        raise KeyError(f"unknown target/method pair {target!r}/{method!r}") from exc
    return _cell_from_pair(t_idx * len(METHODS) + m_idx, target, method)


def oneopes_cli_args(
    cell: AblationCell,
    *,
    resume: str = DEFAULT_RESUME,
    n_rounds: int = DEFAULT_N_ROUNDS,
    device: str = "cuda:0",
    seed: int = DEFAULT_SEED,
) -> list[str]:
    """CLI for ``python -m tps_cofolding.evaluation.tps.studies.oneopes``.

    ``--resume auto`` without ``--resume-from`` lets the study driver call
    ``discover_latest()``, which reads ``checkpoints/LATEST``.
    A fixed ``--seed`` is required so a wall-time resubmit does not generate a
    new master seed and then refuse the checkpoint.
    """
    args = [
        "--yaml",
        str(cell.yaml_path),
        "--output",
        str(cell.output_dir),
        "--n-rounds",
        str(int(n_rounds)),
        "--device",
        device,
        "--resume",
        str(resume),
        "--seed",
        str(int(seed)),
        "--model-id",
        cell.model_id,
        "--n-walkers",
        "1",
    ]
    if cell.query_json is not None:
        args.extend(["--query-json", str(cell.query_json)])
    return args


def _expand_array_spec(spec: str) -> set[int]:
    spec = spec.strip()
    if spec.startswith("[") and spec.endswith("]"):
        spec = spec[1:-1]
    ids: set[int] = set()
    if not spec:
        return ids
    for part in spec.split(","):
        part = part.strip().split("%", 1)[0]
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            ids.update(range(int(lo_s), int(hi_s) + 1))
        else:
            ids.add(int(part))
    return ids


def parse_squeue_array_task_ids(lines: Iterable[str]) -> set[int]:
    """Parse ``squeue -o '%i'`` tokens such as ``12345_3`` or ``12345_[0-2,10]``."""
    ids: set[int] = set()
    for raw in lines:
        token = raw.strip().split()[0] if raw.strip() else ""
        if "_" not in token:
            continue
        ids.update(_expand_array_spec(token.rsplit("_", 1)[1]))
    return ids


def slurm_array_spec(indices: Sequence[int], throttle: int) -> str:
    ids = sorted({int(i) for i in indices})
    if not ids:
        raise ValueError("no array indices to submit")
    if ids == list(range(ids[0], ids[-1] + 1)):
        body = f"{ids[0]}-{ids[-1]}" if len(ids) > 1 else str(ids[0])
    else:
        body = ",".join(str(i) for i in ids)
    return f"{body}%{int(throttle)}"


def export_shell(cell: AblationCell) -> str:
    from ablation_5x11_campaigns import ablation_shoot_batch, ablation_slot_count

    slots = ablation_slot_count(
        cell.target, composite=cell.method.startswith("composite_"),
    )
    pairs = {
        "INDEX": str(cell.index),
        "TARGET": cell.target,
        "METHOD": cell.method,
        "LABEL": cell.label,
        "YAML": str(cell.yaml_path),
        "OUTPUT": str(cell.output_dir),
        "PIXI_ENV": cell.pixi_env,
        "MODEL_ID": cell.model_id,
        "FAMILY": cell.family,
        "QUERY_JSON": "" if cell.query_json is None else str(cell.query_json),
        "N_WALKERS": str(slots),
        "SHOOT_BATCH": str(ablation_shoot_batch(cell.target, slots)),
    }
    return "".join(f"{key}={shlex.quote(val)}\n" for key, val in pairs.items())


def format_cell_row(cell: AblationCell) -> str:
    return (
        f"{cell.index:2d}  {cell.target:12s}  {cell.method:18s}  "
        f"{cell.pixi_env:7s}  {cell.yaml_path}  {cell.output_dir}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, default=None)
    parser.add_argument("--target", default=None)
    parser.add_argument("--method", default=None)
    parser.add_argument("--export-shell", action="store_true")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--print-cmd", action="store_true")
    parser.add_argument("--parse-squeue", action="store_true")
    parser.add_argument("--list-pairs", action="store_true")
    parser.add_argument("--array-spec", nargs="+", type=int, default=None)
    parser.add_argument("--throttle", type=int, default=8)
    parser.add_argument("--n-rounds", type=int, default=DEFAULT_N_ROUNDS)
    parser.add_argument("--resume", default=DEFAULT_RESUME)
    args = parser.parse_args(argv)

    if args.parse_squeue:
        ids = sorted(parse_squeue_array_task_ids(sys.stdin))
        print(" ".join(str(i) for i in ids))
        return 0

    if args.array_spec is not None:
        print(slurm_array_spec(args.array_spec, args.throttle))
        return 0
    if args.list:
        for cell in all_cells():
            print(format_cell_row(cell))
        return 0
    if args.list_pairs:
        for cell in all_cells():
            print(f"{cell.index}\t{cell.target}\t{cell.method}")
        return 0

    if args.index is not None:
        cell = decode_cell(args.index)
    elif args.target and args.method:
        cell = decode_pair(args.target, args.method)
    else:
        parser.error("provide --index, --target/--method, --list, or --parse-squeue")

    if args.print_cmd:
        print(shlex.join(oneopes_cli_args(cell, resume=args.resume, n_rounds=args.n_rounds)))
        return 0
    if args.export_shell:
        sys.stdout.write(export_shell(cell))
        return 0
    print(format_cell_row(cell))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
