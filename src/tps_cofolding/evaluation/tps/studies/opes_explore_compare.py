"""OPES vs OPES-Explore matched TPS comparison study."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from tps_cofolding._deprecation import warn_deprecated
from tps_cofolding.evaluation.suite.landscape import (
    count_basins_discovered,
    first_passage_kmc_times,
)
from tps_cofolding.evaluation.tps.fes_runner import (
    TpsFesCollection,
    run_mdd_tps_fes,
    run_tps_fes,
)
from tps_cofolding.evaluation.tps.kernel import TPSForwardKernel
from tps_cofolding.evaluation.tps.opes_fes_estimate import (
    OpesKernelFesResult,
    plot_opes_kernel_fes_compare,
    plot_opes_kernel_fes_with_native,
)
from tps_cofolding.physics.bias import build_bias_from_config
from tps_cofolding.physics.bias.cv_registry import make_gpu_cv_fn_from_specs
from tps_cofolding.evaluation.tps.studies._kernel_build import build_live_boltz_kernel
from tps_cofolding.physics.bias.factory import (
    BiasConfig,
    composite_cv_names_for_bias,
    resolve_bias_config_from_campaign,
)

warn_deprecated(
    "tps_cofolding.evaluation.tps.studies.opes_explore_compare",
    replacement="tps_cofolding.evaluation.tps.studies.oneopes",
)

logger = logging.getLogger(__name__)

BenchmarkName = Literal["torchmd", "trypsin"]
MethodName = Literal["opes_metad", "opes_explore"]

__all__ = [
    "OpesMethodRunResult",
    "OpesExploreComparisonResult",
    "load_study_config",
    "run_opes_explore_comparison",
    "write_comparison_report",
]


@dataclass(frozen=True)
class OpesMethodRunResult:
    """One matched TPS+OPES arm (metad or explore)."""

    method: str
    n_accepted: int
    n_kernels: int
    basins_discovered: int
    first_passage_kmc: dict[str, int | None]
    opes_fes: OpesKernelFesResult | None
    output_dir: Path


@dataclass(frozen=True)
class OpesExploreComparisonResult:
    """Side-by-side OPES vs OPES-Explore study output."""

    benchmark: str
    target: str
    seed: int
    n_mc_steps: int
    methods: dict[str, OpesMethodRunResult]
    report_path: Path


def load_study_config(campaign_cfg: dict[str, Any]) -> dict[str, Any]:
    """Return the ``study:`` block from a campaign YAML (may be empty)."""
    study = campaign_cfg.get("study") or {}
    if not isinstance(study, dict):
        raise ValueError("campaign config 'study' must be a mapping")
    return study


def _parse_basin_defs(
    campaign_cfg: dict[str, Any],
) -> dict[str, dict[str, list[float] | tuple[float, float]]]:
    basins = campaign_cfg.get("basins") or {}
    if not isinstance(basins, dict):
        raise ValueError("campaign config 'basins' must be a mapping")
    return basins


def _cv_names_from_bias(bias_cfg: BiasConfig) -> tuple[str, ...]:
    if not bias_cfg.cvs:
        raise ValueError("campaign bias.cvs must list at least one CV")
    return composite_cv_names_for_bias(bias_cfg)


def _tensor_cv_to_dict(cv: torch.Tensor, cv_names: tuple[str, ...]) -> dict[str, float]:
    arr = cv.detach().reshape(-1).cpu().numpy().astype(np.float64)
    return {name: float(arr[i]) for i, name in enumerate(cv_names)}


def _sample_cvs_to_terminals(
    sample_cvs: np.ndarray | None,
    cv_names: tuple[str, ...],
) -> dict[str, np.ndarray]:
    if sample_cvs is None or sample_cvs.size == 0:
        return {name: np.array([], dtype=np.float64) for name in cv_names}
    arr = np.asarray(sample_cvs, dtype=np.float64)
    if arr.ndim == 1:
        if len(cv_names) != 1:
            raise ValueError(
                f"sample_cvs width 1 incompatible with {len(cv_names)} cv_names",
            )
        arr = arr.reshape(-1, 1)
    elif arr.shape[1] != len(cv_names):
        raise ValueError(
            f"sample_cvs width {arr.shape[1]} incompatible with "
            f"{len(cv_names)} cv_names",
        )
    return {name: arr[:, i] for i, name in enumerate(cv_names)}


def _fes_summary(opes_fes: OpesKernelFesResult | None) -> dict[str, Any]:
    if opes_fes is None:
        return {}
    finite = opes_fes.fes_2d_kbt[np.isfinite(opes_fes.fes_2d_kbt)]
    return {
        "cv_x": opes_fes.cv_x,
        "cv_y": opes_fes.cv_y,
        "n_kernels": int(opes_fes.n_kernels),
        "min_fes_kbt": float(finite.min()) if finite.size else None,
        "kbt": float(opes_fes.kbt),
    }


def _method_result_to_json(result: OpesMethodRunResult) -> dict[str, Any]:
    return {
        "method": result.method,
        "n_accepted": result.n_accepted,
        "n_kernels": result.n_kernels,
        "basins_discovered": result.basins_discovered,
        "first_passage_kmc": result.first_passage_kmc,
        "output_dir": str(result.output_dir),
        "opes_fes": _fes_summary(result.opes_fes),
    }


def write_comparison_report(
    result: OpesExploreComparisonResult,
    *,
    output_dir: Path | None = None,
) -> Path:
    """Write ``opes_explore_comparison.json`` under ``output_dir``."""
    out = output_dir or result.report_path.parent
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": result.benchmark,
        "target": result.target,
        "seed": result.seed,
        "n_mc_steps": result.n_mc_steps,
        "methods": {
            name: _method_result_to_json(arm)
            for name, arm in result.methods.items()
        },
    }
    report_path = out / "opes_explore_comparison.json"
    report_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return report_path


def _run_torchmd_arm(
    kernel: TPSForwardKernel,
    *,
    method: str,
    target_name: str,
    native_ang: np.ndarray,
    ca_indices: np.ndarray,
    bias_cfg: BiasConfig,
    cv_names: tuple[str, ...],
    cv_x: str,
    cv_y: str,
    n_mc_steps: int,
    seed: int,
    output_dir: Path,
    basin_defs: dict[str, dict],
    reference_fes: Path | str | None,
    native_cv: tuple[float, float] | None,
    device: torch.device | str,
    write_plots: bool,
) -> OpesMethodRunResult:
    method_cfg = replace(bias_cfg, method=method)
    cv_fn, _, _ = make_gpu_cv_fn_from_specs(
        list(cv_names),
        reference_coords=native_ang,
        ca_indices=ca_indices,
        scale_distance_to_nm=True,
    )
    opes_bias = build_bias_from_config(method_cfg, device=device)
    terminal_stream: list[tuple[int, dict[str, float], bool]] = []

    def _terminal_cb(mc_step: int, terminal: torch.Tensor, accepted: bool) -> None:
        if not accepted:
            return
        cv = cv_fn(terminal)
        terminal_stream.append(
            (int(mc_step), _tensor_cv_to_dict(cv, cv_names), True),
        )

    from tps_cofolding.evaluation.tps import loop as tps_loop

    orig_run_tps = tps_loop.run_tps

    def _run_tps_with_stream(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("seed", seed)
        orig_terminal_cb = kwargs.get("terminal_callback")

        def _combined_terminal_cb(mc_step: int, terminal: torch.Tensor, accepted: bool) -> None:
            _terminal_cb(mc_step, terminal, accepted)
            if orig_terminal_cb is not None:
                orig_terminal_cb(mc_step, terminal, accepted)

        kwargs["terminal_callback"] = _combined_terminal_cb
        return orig_run_tps(*args, **kwargs)

    tps_loop.run_tps = _run_tps_with_stream
    try:
        _, _, collection = run_tps_fes(
            kernel,
            native_ang,
            ca_indices,
            target_name,
            n_mc_steps=n_mc_steps,
            opes_bias=opes_bias,
            cv_fn=cv_fn,
            output_dir=output_dir,
            cv_x=cv_x,
            cv_y=cv_y,
            cv_names=cv_names,
            checkpoint_root=output_dir,
            log_path=output_dir / "tps_mc.jsonl",
            reference_fes=reference_fes,
            device=device,
        )
    finally:
        tps_loop.run_tps = orig_run_tps

    return _finalize_method_result(
        method,
        collection,
        cv_names,
        basin_defs,
        terminal_stream,
        output_dir,
        reference_fes=reference_fes,
        native_cv=native_cv,
        write_plots=write_plots,
    )


def _run_trypsin_arm(
    kernel: TPSForwardKernel,
    *,
    method: str,
    target_name: str,
    native_ang: np.ndarray,
    topo_npz: str | Path,
    bias_cfg: BiasConfig,
    cv_names: tuple[str, ...],
    cv_x: str,
    cv_y: str,
    n_mc_steps: int,
    seed: int,
    output_dir: Path,
    basin_defs: dict[str, dict],
    reference_fes: Path | str | None,
    native_cv: tuple[float, float] | None,
    device: torch.device | str,
    write_plots: bool,
) -> OpesMethodRunResult:
    method_cfg = replace(bias_cfg, method=method)
    cv_fn, _, _ = make_gpu_cv_fn_from_specs(
        list(cv_names),
        reference_coords=native_ang,
        topo_npz=topo_npz,
        scale_distance_to_nm=True,
    )
    opes_bias = build_bias_from_config(method_cfg, device=device)
    terminal_stream: list[tuple[int, dict[str, float], bool]] = []

    def _terminal_cb(mc_step: int, terminal: torch.Tensor, accepted: bool) -> None:
        if not accepted:
            return
        cv = cv_fn(terminal)
        terminal_stream.append(
            (int(mc_step), _tensor_cv_to_dict(cv, cv_names), True),
        )

    from tps_cofolding.evaluation.tps import loop as tps_loop

    orig_run_tps = tps_loop.run_tps

    def _run_tps_with_stream(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("seed", seed)
        orig_terminal_cb = kwargs.get("terminal_callback")

        def _combined_terminal_cb(mc_step: int, terminal: torch.Tensor, accepted: bool) -> None:
            _terminal_cb(mc_step, terminal, accepted)
            if orig_terminal_cb is not None:
                orig_terminal_cb(mc_step, terminal, accepted)

        kwargs["terminal_callback"] = _combined_terminal_cb
        return orig_run_tps(*args, **kwargs)

    tps_loop.run_tps = _run_tps_with_stream
    try:
        _, _, collection = run_mdd_tps_fes(
            kernel,
            native_ang,
            target_name,
            topo_npz=topo_npz,
            n_mc_steps=n_mc_steps,
            opes_bias=opes_bias,
            cv_fn=cv_fn,
            output_dir=output_dir,
            cv_x=cv_x,
            cv_y=cv_y,
            cv_names=cv_names,
            checkpoint_root=output_dir,
            log_path=output_dir / "tps_mc.jsonl",
            reference_fes=reference_fes,
            device=device,
        )
    finally:
        tps_loop.run_tps = orig_run_tps

    return _finalize_method_result(
        method,
        collection,
        cv_names,
        basin_defs,
        terminal_stream,
        output_dir,
        reference_fes=reference_fes,
        native_cv=native_cv,
        write_plots=write_plots,
    )


def _finalize_method_result(
    method: str,
    collection: TpsFesCollection,
    cv_names: tuple[str, ...],
    basin_defs: dict[str, dict],
    terminal_stream: list[tuple[int, dict[str, float], bool]],
    output_dir: Path,
    *,
    reference_fes: Path | str | None,
    native_cv: tuple[float, float] | None,
    write_plots: bool,
) -> OpesMethodRunResult:
    terminals = _sample_cvs_to_terminals(collection.sample_cvs, cv_names)
    basins_discovered = count_basins_discovered(terminals, basin_defs)
    first_passage = first_passage_kmc_times(terminal_stream, basin_defs)
    opes_fes = collection.opes_fes
    n_kernels = int(opes_fes.n_kernels) if opes_fes is not None else 0

    if write_plots and opes_fes is not None:
        stem = f"opes_fes_{opes_fes.cv_x}_{opes_fes.cv_y}"
        plot_opes_kernel_fes_with_native(
            opes_fes,
            output_dir / f"{stem}_native.png",
            native_cv=native_cv,
        )
        if reference_fes is not None:
            plot_opes_kernel_fes_compare(
                opes_fes,
                reference_fes,
                output_dir / f"{stem}_compare.png",
                native_cv=native_cv,
            )

    return OpesMethodRunResult(
        method=method,
        n_accepted=int(collection.terminal_coords_ang.shape[0]),
        n_kernels=n_kernels,
        basins_discovered=basins_discovered,
        first_passage_kmc=first_passage,
        opes_fes=opes_fes,
        output_dir=output_dir,
    )


def _build_live_kernel(
    benchmark: BenchmarkName,
    campaign_cfg: dict[str, Any],
    *,
    yaml_path: Path,
    device: str,
    n_sde_steps: int | None,
    integrator: str,
) -> tuple[TPSForwardKernel, dict[str, Any]]:
    return build_live_boltz_kernel(
        campaign_cfg,
        yaml_path=yaml_path,
        device=device,
        n_sde_steps=n_sde_steps,
        integrator=integrator,
    )


def run_opes_explore_comparison(
    benchmark: BenchmarkName,
    target: str,
    campaign_cfg: dict[str, Any],
    *,
    output_dir: Path | str,
    yaml_path: Path | str | None = None,
    seed: int | None = None,
    n_mc_steps: int | None = None,
    methods: tuple[str, str] = ("opes_metad", "opes_explore"),
    device: str = "cuda:0",
    n_sde_steps: int | None = None,
    integrator: str = "heun",
    write_plots: bool = True,
    run_method_fn: Callable[..., OpesMethodRunResult] | None = None,
) -> OpesExploreComparisonResult:
    """Run matched TPS with ``opes_metad`` vs ``opes_explore`` and compare basins/FES.

    Parameters
    ----------
    run_method_fn:
        Optional injection hook for unit tests (``method``, ``output_dir``, ...).
    """
    study = load_study_config(campaign_cfg)
    basin_defs = _parse_basin_defs(campaign_cfg)
    bias_cfg = resolve_bias_config_from_campaign(campaign_cfg, {})
    cv_names = _cv_names_from_bias(bias_cfg)
    cv_x = str(study.get("cv_x", cv_names[0]))
    cv_y = str(study.get("cv_y", cv_names[1] if len(cv_names) > 1 else cv_names[0]))
    resolved_seed = int(seed if seed is not None else study.get("seed", 42))
    resolved_steps = int(
        n_mc_steps if n_mc_steps is not None else study.get("n_mc_steps", 200)
    )
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    reference_fes_raw = study.get("reference_fes")
    reference_fes = Path(reference_fes_raw) if reference_fes_raw else None

    if run_method_fn is not None:
        method_results = {
            method: run_method_fn(
                benchmark=benchmark,
                target=target,
                method=method,
                output_dir=out_root / method,
                seed=resolved_seed,
                n_mc_steps=resolved_steps,
                cv_names=cv_names,
                basin_defs=basin_defs,
            )
            for method in methods
        }
        result = OpesExploreComparisonResult(
            benchmark=benchmark,
            target=target,
            seed=resolved_seed,
            n_mc_steps=resolved_steps,
            methods=method_results,
            report_path=out_root / "opes_explore_comparison.json",
        )
        write_comparison_report(result, output_dir=out_root)
        return result

    yaml_resolved = Path(yaml_path) if yaml_path is not None else None
    if yaml_resolved is None:
        raise ValueError("yaml_path is required when run_method_fn is not provided")

    kernel, context = _build_live_kernel(
        benchmark,
        campaign_cfg,
        yaml_path=yaml_resolved,
        device=device,
        n_sde_steps=n_sde_steps,
        integrator=integrator,
    )
    session = context["session"]
    session_device = session.device

    method_results: dict[str, OpesMethodRunResult] = {}
    if benchmark == "torchmd":
        from tps_cofolding.evaluation.asbs_sampler_evaluator import ca_indices_from_atom_keys
        from tps_cofolding.evaluation.fes_reference import load_native_coords_angstrom

        aa_topo = getattr(session.bundle, "all_atom_topology", None)
        if aa_topo is None:
            raise RuntimeError("all_atom_topology required for torchmd study")
        ca_indices = ca_indices_from_atom_keys(aa_topo.atom_keys)
        cache_dir = Path(study.get("native_cache_dir", "cache/bm_targets/torchmd_all_atom"))
        native_ang = load_native_coords_angstrom(target, cache_dir=cache_dir)
        native_cv = None
        if len(cv_names) >= 2:
            cv_fn_probe, _, _ = make_gpu_cv_fn_from_specs(
                list(cv_names),
                reference_coords=native_ang,
                ca_indices=ca_indices,
                scale_distance_to_nm=True,
            )
            native_t = torch.tensor(native_ang, dtype=torch.float64).unsqueeze(0)
            cv_native = cv_fn_probe(native_t)
            native_cv = (
                float(cv_native[0].item()),
                float(cv_native[1].item()),
            )

        for method in methods:
            arm_dir = out_root / method
            arm_dir.mkdir(parents=True, exist_ok=True)
            torch.manual_seed(resolved_seed)
            method_results[method] = _run_torchmd_arm(
                kernel,
                method=method,
                target_name=target,
                native_ang=native_ang,
                ca_indices=ca_indices,
                bias_cfg=bias_cfg,
                cv_names=cv_names,
                cv_x=cv_x,
                cv_y=cv_y,
                n_mc_steps=resolved_steps,
                seed=resolved_seed,
                output_dir=arm_dir,
                basin_defs=basin_defs,
                reference_fes=reference_fes,
                native_cv=native_cv,
                device=session_device,
                write_plots=write_plots,
            )
    elif benchmark == "trypsin":
        from tps_cofolding.evaluation.mdd_fes import load_native_coords_angstrom, native_boltz_cv_values

        cache_dir = Path(study.get("native_cache_dir", "cache/bm_targets/trypsin"))
        native_ang = load_native_coords_angstrom(target, cache_dir=cache_dir)
        topo_npz = study.get("topo_npz")
        if topo_npz is None:
            raise ValueError("study.topo_npz is required for trypsin benchmark")
        native_cv_vals = native_boltz_cv_values(
            native_ang,
            cv_names,
            topo_npz=topo_npz,
        )
        native_cv = (float(native_cv_vals[0]), float(native_cv_vals[1]))

        for method in methods:
            arm_dir = out_root / method
            arm_dir.mkdir(parents=True, exist_ok=True)
            torch.manual_seed(resolved_seed)
            method_results[method] = _run_trypsin_arm(
                kernel,
                method=method,
                target_name=target,
                native_ang=native_ang,
                topo_npz=topo_npz,
                bias_cfg=bias_cfg,
                cv_names=cv_names,
                cv_x=cv_x,
                cv_y=cv_y,
                n_mc_steps=resolved_steps,
                seed=resolved_seed,
                output_dir=arm_dir,
                basin_defs=basin_defs,
                reference_fes=reference_fes,
                native_cv=native_cv,
                device=session_device,
                write_plots=write_plots,
            )
    else:
        raise ValueError(f"unsupported benchmark {benchmark!r}; use torchmd or trypsin")

    result = OpesExploreComparisonResult(
        benchmark=benchmark,
        target=target,
        seed=resolved_seed,
        n_mc_steps=resolved_steps,
        methods=method_results,
        report_path=out_root / "opes_explore_comparison.json",
    )
    write_comparison_report(result, output_dir=out_root)
    logger.info("Wrote OPES explore comparison report: %s", result.report_path)
    return result
