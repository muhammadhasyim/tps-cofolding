"""The tables of the paper's comparison of methods: targets, cells, compute, law parameters, walks, model runs.

The cells of a target, their run folders and their last rounds are those of the landscapes
(:func:`tps_cofolding_paper.landscapes.paper_targets`); the tables beside this module add what the comparison
needs on top:

``targets.tsv``     the eight targets with the extent of their scoring grid, the compute of one round of their
                    independent generation, and which of them count as narrow or broad;
``compute.tsv``     the compute of every cell at its scoring rounds;
``laws.tsv``        the walkers and the barrier each coverage law was evaluated with;
``walks.tsv``       the cells read one walker at a time, and for which analyses;
``model_runs.tsv``  the runs of the Gaussian model of the shooting move.

The landscapes store the two OPES cells of p38alpha with SB203580 under names of their own (the reruns without the
occupancy freeze); here every cell goes by the method of the index.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, replace
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from tps_cofolding.analysis.settings import WalkModelSettings
from tps_cofolding_paper.landscapes.targets import PaperCell, paper_targets

__all__ = [
    "METHODS",
    "ComparisonTarget",
    "LawParameters",
    "campaign_parameters",
    "comparison_targets",
    "law_parameters",
    "model_runs",
    "stored_compute",
    "walk_cells",
]

#: The methods in the order they are pooled and tabulated; the first is independent generation.
METHODS = ("iid", "opes_metad", "opes_explore", "composite_metad", "composite_explore")

_HERE = resources.files("tps_cofolding_paper.methods_comparison")


def _rows(name: str) -> list[dict[str, str]]:
    with (_HERE / name).open(encoding="utf-8") as fh:
        return list(csv.DictReader((line for line in fh if not line.startswith("#")), delimiter="\t"))


@dataclass(frozen=True)
class ComparisonTarget:
    """A target of the comparison of methods.

    Attributes
    ----------
    name, stored_name :
        The target in the index, and the name its stored products carry.
    plane :
        The two collective variables of its scoring grid.
    x_range, y_range :
        Extent of the grid, in the units the runs store.
    unit_hours :
        Device-hours of one round of its independent generation.
    narrow_domain, broad_map :
        Whether its shared domain holds a handful of bins, and whether it is one of the targets with a broad map
        and OPES cells.
    tracked :
        Collective variables its runs store without biasing them.
    cells :
        Its cells, in the order of :data:`METHODS`.
    """

    name: str
    stored_name: str
    plane: tuple[str, str]
    x_range: tuple[float, float]
    y_range: tuple[float, float]
    unit_hours: float
    narrow_domain: bool
    broad_map: bool
    tracked: tuple[str, ...]
    cells: tuple[PaperCell, ...]

    def cell(self, method: str) -> PaperCell:
        for c in self.cells:
            if c.method == method:
                return c
        raise KeyError(f"{self.name} has no cell {method!r}")

    @property
    def methods(self) -> tuple[str, ...]:
        return tuple(c.method for c in self.cells)


def comparison_targets(reproduce: Path | str) -> dict[str, ComparisonTarget]:
    """The targets of the comparison by name, in the order of ``targets.tsv``, with their cells from the table of
    the landscapes."""
    landscapes = paper_targets(reproduce)
    out = {}
    for r in _rows("targets.tsv"):
        t = landscapes[r["target"]]
        cells = tuple(sorted(t.cells, key=lambda c: METHODS.index(c.method)))
        out[t.name] = ComparisonTarget(
            name=t.name, stored_name=t.stored_name, plane=(r["cv_x"], r["cv_y"]),
            x_range=(float(r["x_low"]), float(r["x_high"])), y_range=(float(r["y_low"]), float(r["y_high"])),
            unit_hours=float(r["unit_hours"]), narrow_domain=r["narrow_domain"] == "yes",
            broad_map=r["broad_map"] == "yes", tracked=() if r["tracked"] == "-" else tuple(r["tracked"].split(",")),
            cells=cells,
        )
    return out


def stored_compute() -> dict[tuple[str, str], dict[int, float]]:
    """``(target, method) -> {round: device-hours up to that round}`` of ``compute.tsv``."""
    out: dict[tuple[str, str], dict[int, float]] = {}
    for r in _rows("compute.tsv"):
        out.setdefault((r["target"], r["method"]), {})[int(r["round"])] = float(r["hours"])
    return out


@dataclass(frozen=True)
class LawParameters:
    """What a coverage law is evaluated with: draws per round of the exploring replica, and the barrier of the
    bias in kJ/mol (``None`` for independent generation)."""

    walkers: int
    barrier_kj_mol: float | None


def law_parameters() -> dict[tuple[str, str], LawParameters]:
    """``(target, method) -> parameters`` as the paper's numbers used them (``laws.tsv``)."""
    return {(r["target"], r["method"]): LawParameters(
        int(r["walkers"]), None if r["barrier_kj_mol"] == "-" else float(r["barrier_kj_mol"])) for r in _rows("laws.tsv")}


def campaign_parameters(reproduce: Path | str, target: str, method: str) -> LawParameters:
    """The same parameters as the cell's campaign sets them: the walkers of its first replica (from the index) and
    ``bias.params.barrier``."""
    reproduce = Path(reproduce)
    index = yaml.safe_load((reproduce / "index.yaml").read_text(encoding="utf-8"))["cells"]
    cell = next(c for c in index if c["target"] == target and c["method"] == method)
    campaign = yaml.safe_load((reproduce.parent / cell["campaign"]).read_text(encoding="utf-8"))
    barrier = ((campaign.get("bias") or {}).get("params") or {}).get("barrier")
    return LawParameters(int(cell["walkers_base_replica"]), None if barrier is None else float(barrier))


def walk_cells() -> list[tuple[str, str, frozenset[str]]]:
    """``(target, method, analyses)`` of the cells read one walker at a time, in the order of ``walks.tsv``."""
    return [(r["target"], r["method"], frozenset(r["analyses"].split(","))) for r in _rows("walks.tsv")]


def _value(text: str) -> Any:
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            continue
    return text


def model_runs(analysis: str) -> dict[str, WalkModelSettings]:
    """``name -> settings`` of the runs of the Gaussian model for one analysis, in the order of
    ``model_runs.tsv``."""
    out = {}
    for r in _rows("model_runs.tsv"):
        if r["analysis"] != analysis:
            continue
        changes = {} if r["changes"] == "-" else {k: _value(v) for k, v in (kv.split("=") for kv in r["changes"].split(";"))}
        out[r["name"]] = replace(WalkModelSettings(), **changes)
    return out
