"""TPS-OPES Evaluation Suite core metrics (recall, precision, ranking, landscape)."""

from tps_cofolding._deprecation import warn_deprecated
from tps_cofolding.evaluation.suite.aggregate import (
    PUBLISHED_REFERENCE,
    collect_metrics_from_dir,
    compare_to_reference,
    load_metrics_json,
    summarize_by_tier,
    summarize_table,
    write_aggregate_report,
)
from tps_cofolding.evaluation.suite.basins import (
    basin_membership,
    compute_case_cv_values,
    load_case_references,
    load_reference_coords,
    rmsd_by_state_matrix,
    sigma_reactivity_fn_from_thresholds,
)
from tps_cofolding.evaluation.suite.config import (
    BenchmarkCase,
    ReferenceSpec,
    load_benchmark_case,
)
from tps_cofolding.evaluation.suite.landscape import (
    barrier_error,
    fes_rmse_kbt,
    population_js_from_fes,
)
from tps_cofolding.evaluation.suite.precision import (
    basin_purity,
    pb_valid_precision,
    per_state_precision,
    population_error,
    thermodynamic_populations,
)
from tps_cofolding.evaluation.suite.ranking import (
    ranking_auroc,
    ranking_decomposition,
)
from tps_cofolding.evaluation.suite.recall import (
    BootStat,
    both_states_coverage,
    counts_within,
    coverage_curve,
    draw_subset_indices,
    expected_min_rmsd,
    success_at_b,
)
from tps_cofolding.evaluation.suite.validity import (
    compute_validity_arrays,
    evaluate_posebusters_optional,
    lddt_pli_proxy,
)
from tps_cofolding.evaluation.suite.report import (
    compute_case_metrics,
    write_case_metrics_json,
)
from tps_cofolding.evaluation.suite.stratify import (
    SimilarityBin,
    aggregate_by_sucos_bin,
    assign_sucos_bin,
    generalization_slope,
    parse_sucos_bins,
    stratify_metrics_by_bin,
)

warn_deprecated(
    "tps_cofolding.evaluation.suite",
    replacement="tps_cofolding.evaluation.tps FES estimation (run_tps_fes, oneopes)",
)

__all__ = [
    "BenchmarkCase",
    "BootStat",
    "PUBLISHED_REFERENCE",
    "ReferenceSpec",
    "SimilarityBin",
    "aggregate_by_sucos_bin",
    "collect_metrics_from_dir",
    "compare_to_reference",
    "assign_sucos_bin",
    "barrier_error",
    "basin_membership",
    "basin_purity",
    "both_states_coverage",
    "compute_case_cv_values",
    "compute_case_metrics",
    "compute_validity_arrays",
    "counts_within",
    "coverage_curve",
    "draw_subset_indices",
    "evaluate_posebusters_optional",
    "expected_min_rmsd",
    "fes_rmse_kbt",
    "generalization_slope",
    "load_benchmark_case",
    "load_case_references",
    "load_metrics_json",
    "lddt_pli_proxy",
    "load_reference_coords",
    "pb_valid_precision",
    "per_state_precision",
    "population_error",
    "population_js_from_fes",
    "parse_sucos_bins",
    "ranking_auroc",
    "ranking_decomposition",
    "rmsd_by_state_matrix",
    "sigma_reactivity_fn_from_thresholds",
    "stratify_metrics_by_bin",
    "success_at_b",
    "summarize_by_tier",
    "summarize_table",
    "thermodynamic_populations",
    "write_aggregate_report",
    "write_case_metrics_json",
]
