"""The landscapes of the paper: which targets and cells, what is particular to them, and the driver that takes a
target from its run folders to its product documents with :mod:`tps_cofolding.analysis`. Where runs and products
are is said by :class:`tps_cofolding_paper.settings.PaperPaths`.

``targets``
    the targets and their cells (the index of all cells joined with ``cells.tsv``), units, per-target rules;
``cells``
    the weighted samples of every cell, kept in one file per cell;
``driver``
    the chain for one target (two scales, pooled and per method, consensus, merge) and its command line;
``regions``
    named regions and state marks, and the chances the paper quotes for them.
"""
from tps_cofolding_paper.landscapes.cells import cache_cell, cell_order, load_cells, read_cell_file, write_cell_file
from tps_cofolding_paper.landscapes.driver import (
    SCALES,
    TargetProducts,
    analyze_cells,
    analyze_target,
    cache_target,
    reading_order,
    stored_consensus,
    write_products,
)
from tps_cofolding_paper.landscapes.regions import (
    MARKS,
    REGIONS,
    Region,
    chance_text,
    region_chance,
    state_chances,
    weighted_region_chance,
)
from tps_cofolding_paper.landscapes.targets import (
    INDEPENDENT_ALONE,
    NM_CVS,
    RNP_PLANE,
    PaperCell,
    PaperTarget,
    paper_cells,
    paper_targets,
    scale,
)

__all__ = [
    "INDEPENDENT_ALONE",
    "MARKS",
    "NM_CVS",
    "REGIONS",
    "RNP_PLANE",
    "SCALES",
    "PaperCell",
    "PaperTarget",
    "Region",
    "TargetProducts",
    "analyze_cells",
    "analyze_target",
    "cache_cell",
    "cache_target",
    "cell_order",
    "chance_text",
    "load_cells",
    "paper_cells",
    "paper_targets",
    "read_cell_file",
    "reading_order",
    "region_chance",
    "scale",
    "state_chances",
    "stored_consensus",
    "weighted_region_chance",
    "write_cell_file",
    "write_products",
]
