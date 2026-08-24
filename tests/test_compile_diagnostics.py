"""Compile / CUDA-graph diagnostics for the Boltz denoiser path."""

from __future__ import annotations

from types import SimpleNamespace

from tps_cofolding.backends.boltz import compile_diagnostics as diag


def test_compile_status_reports_eager_when_compile_is_off() -> None:
    core = SimpleNamespace(
        _preconditioned_pfn_compiled=None,
        sampling_solver="stochastic_heun",
        inference_dtype=None,
        _num_sampling_steps=32,
    )
    status = diag.compile_status(core)
    assert status["compile_requested"] is False
    assert "eager" in diag.format_compile_status(status)


def test_compile_status_reports_captured_graph_count() -> None:
    core = SimpleNamespace(
        _preconditioned_pfn_compiled=object(),
        compile_mode="reduce-overhead",
        compile_dynamic_batch=True,
        sampling_solver="stochastic_heun",
        inference_dtype=None,
        _num_sampling_steps=32,
    )
    status = diag.compile_status(core)
    assert status["compile_requested"] is True
    assert status["compile_mode"] == "reduce-overhead"
    assert status["compile_dynamic_batch"] is True
    assert isinstance(status["cudagraphs_recorded"], int)
    line = diag.format_compile_status(status)
    assert "compiled" in line
    assert "cuda-graph" in line


def test_config_default_and_recorded_count_are_separate_questions() -> None:
    """``triton.cudagraphs`` is the global default; reduce-overhead ignores it."""
    assert isinstance(diag.cudagraphs_config_default(), bool)
    assert diag.cudagraphs_recorded() >= 0


def test_counters_reset_and_report_shape() -> None:
    diag.reset_dynamo_counters()
    snapshot = diag.dynamo_counters()
    assert isinstance(snapshot, dict)
    assert diag.graph_breaks(snapshot) == {}
    assert diag.recompile_count(snapshot) == 0


def test_graph_breaks_reads_the_break_bucket() -> None:
    snapshot = {"graph_break": {"reason A": 2, "reason B": 1}, "frames": {"ok": 3}}
    assert diag.graph_breaks(snapshot) == {"reason A": 2, "reason B": 1}
    assert diag.recompile_count(snapshot) == 2
