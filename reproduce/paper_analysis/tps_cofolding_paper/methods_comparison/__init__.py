"""The comparison of methods of the paper: how fast each method explores and how accurately it estimates, and the
scaling laws fitted to that.

``tables``     the eight targets with their scoring grids and compute, the parameters of the coverage laws, the
               cells read one walker at a time and the runs of the Gaussian model (tables beside the module);
``histories``  the histories of the cells of a target on its scoring grid, from the run folders, kept in one file;
``driver``     the steps from the histories to the numbers behind the figures, and their command line.
"""
from tps_cofolding_paper.methods_comparison.driver import (
    closed_forms,
    laws,
    model,
    read_scores,
    sample_table,
    scores,
    stationary_laws,
    trade_off_numbers,
    walk_summary,
    walks,
)
from tps_cofolding_paper.methods_comparison.histories import (
    gather_cell,
    gather_target,
    histories_file,
    load_rows_for_comparison,
    read_histories,
    write_histories,
)
from tps_cofolding_paper.methods_comparison.tables import (
    METHODS,
    ComparisonTarget,
    LawParameters,
    campaign_parameters,
    comparison_targets,
    law_parameters,
    model_runs,
    stored_compute,
    walk_cells,
)

__all__ = [
    "METHODS",
    "ComparisonTarget",
    "LawParameters",
    "campaign_parameters",
    "closed_forms",
    "comparison_targets",
    "gather_cell",
    "gather_target",
    "histories_file",
    "law_parameters",
    "laws",
    "load_rows_for_comparison",
    "model",
    "model_runs",
    "read_histories",
    "read_scores",
    "sample_table",
    "scores",
    "stationary_laws",
    "stored_compute",
    "trade_off_numbers",
    "walk_cells",
    "walk_summary",
    "walks",
    "write_histories",
]
