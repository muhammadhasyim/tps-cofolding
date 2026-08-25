"""Funnel MetaD (FM) study driver for TPS+OPES.

Biases ligand pose in funnel coordinates ``[funnel_proj, funnel_radial]``
with an optional upper wall on the derived ``funnel_wall`` scalar.  After
sampling, estimates a 1-D binding free energy along ``funnel_proj`` and
applies the PLUMED masterclass 22.1 cylinder standard-state correction.
"""

from __future__ import annotations

import dataclasses
import json
import logging
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from tps_cofolding._deprecation import warn_deprecated
from tps_cofolding.evaluation.tps.fes_runner import (
    TpsFesCollection,
    _run_tps_collect,
    _plumed_bias,
    _torch_opes_bias,
    estimate_kernel_fes_from_bias,
)
from tps_cofolding.evaluation.tps.kernel import TPSForwardKernel, TPSPath
from tps_cofolding.evaluation.tps.opes_fes_estimate import (
    OpesKernelFesResult,
)
from tps_cofolding.physics.bias import EnhancedSamplingBias
from tps_cofolding.physics.bias.cv_registry import make_gpu_cv_fn_from_specs
from tps_cofolding.physics.bias.factory import BiasConfig, composite_cv_names_for_bias
from tps_cofolding.physics.bias.opes_postprocess.funnel_binding import standard_state_dg_bind
from tps_cofolding.paths import repo_root

warn_deprecated(
    "tps_cofolding.evaluation.tps.studies.funnel_metad",
    replacement="tps_cofolding.evaluation.tps.studies.oneopes",
)

logger = logging.getLogger(__name__)

FUNNEL_METAD_BIAS_CVS: tuple[str, str] = ("funnel_proj", "funnel_radial")

__all__ = [
    "FUNNEL_METAD_BIAS_CVS",
    "FunnelMetadStudyConfig",
    "FunnelMetadStudyResult",
    "composite_cv_names_for_bias",
    "funnel_binding_params_from_config",
    "load_funnel_metad_study_config",
    "make_funnel_metad_cv_fn",
    "resolve_funnel_metad_campaign_path",
    "run_funnel_metad_study",
]


@dataclasses.dataclass(frozen=True)
class FunnelMetadStudyConfig:
    """Parsed ``funnel_metad:`` block from a study campaign YAML."""

    rcyl_a: float = 2.0
    z_max_a: float = 37.0
    zcc_a: float = 18.0
    bound_lo_nm: float = -0.5
    bound_hi_nm: float = 0.5
    unbound_lo_nm: float = 2.5
    unbound_hi_nm: float = 3.5
    funnel_alpha: float = 0.55
    funnel_cone_offset_a: float = 16.0
    n_grid_points: int = 80

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "FunnelMetadStudyConfig":
        raw = dict(data or {})
        return cls(
            rcyl_a=float(raw.get("rcyl_a", 2.0)),
            z_max_a=float(raw.get("z_max_a", 37.0)),
            zcc_a=float(raw.get("zcc_a", 18.0)),
            bound_lo_nm=float(raw.get("bound_lo_nm", -0.5)),
            bound_hi_nm=float(raw.get("bound_hi_nm", 0.5)),
            unbound_lo_nm=float(raw.get("unbound_lo_nm", 2.5)),
            unbound_hi_nm=float(raw.get("unbound_hi_nm", 3.5)),
            funnel_alpha=float(raw.get("funnel_alpha", 0.55)),
            funnel_cone_offset_a=float(raw.get("funnel_cone_offset_a", 16.0)),
            n_grid_points=int(raw.get("n_grid_points", 80)),
        )


@dataclasses.dataclass(frozen=True)
class FunnelMetadStudyResult:
    """Artifacts from a completed funnel MetaD study run."""

    target_name: str
    collection: TpsFesCollection
    opes_fes: OpesKernelFesResult | None
    dg_metad_kj_mol: float | None = None
    dg_standard_kj_mol: float | None = None


def resolve_funnel_metad_campaign_path(target: str) -> Path:
    """Return the default campaign YAML for ``target`` (e.g. ``1a9u``, ``trypsin``)."""
    slug = target.strip().lower()
    if slug in {"trypsin", "trypsin_benzamidine", "benzamidine"}:
        name = "funnel_metad_trypsin.yaml"
    else:
        name = f"funnel_metad_{slug}.yaml"
    return repo_root() / "data" / "campaigns" / "studies" / name


def load_funnel_metad_study_config(campaign: Mapping[str, Any]) -> FunnelMetadStudyConfig:
    """Parse the ``funnel_metad:`` section from a loaded campaign dict."""
    section = campaign.get("funnel_metad") or {}
    if not isinstance(section, dict):
        raise ValueError("campaign 'funnel_metad' must be a mapping")
    return FunnelMetadStudyConfig.from_dict(section)


def funnel_binding_params_from_config(config: FunnelMetadStudyConfig) -> dict[str, float]:
    """Build ``funnel_params`` for :func:`standard_state_dg_bind` (windows in nm)."""
    return {
        "rcyl_a": config.rcyl_a,
        "z_max_a": config.z_max_a,
        "zcc_a": config.zcc_a,
        "bound_lo": config.bound_lo_nm,
        "bound_hi": config.bound_hi_nm,
        "unbound_lo": config.unbound_lo_nm,
        "unbound_hi": config.unbound_hi_nm,
    }


def make_funnel_metad_cv_fn(
    native_ang: np.ndarray,
    topo_npz: str | Path,
    *,
    cv_names: tuple[str, ...],
    study_config: FunnelMetadStudyConfig | None = None,
    funnel_anchor: np.ndarray | None = None,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return the CV function matching ``composite_cv_names_for_bias`` order."""
    cfg = study_config or FunnelMetadStudyConfig()
    kwargs: dict[str, Any] = {
        "reference_coords": native_ang,
        "topo_npz": topo_npz,
        "scale_distance_to_nm": True,
        "funnel_alpha": cfg.funnel_alpha,
        "funnel_zcc_a": cfg.zcc_a,
        "funnel_rcyl_a": cfg.rcyl_a,
        "funnel_cone_offset_a": cfg.funnel_cone_offset_a,
    }
    if funnel_anchor is not None:
        kwargs["funnel_anchor"] = funnel_anchor
    cv_fn, _, _ = make_gpu_cv_fn_from_specs(list(cv_names), **kwargs)
    return cv_fn


def _estimate_binding_dg(
    opes_bias: EnhancedSamplingBias,
    *,
    target_name: str,
    study_config: FunnelMetadStudyConfig,
    sample_cvs: np.ndarray | None,
    output_dir: Path | None,
    device: torch.device | str | None,
) -> tuple[OpesKernelFesResult | None, float | None, float | None]:
    if _torch_opes_bias(opes_bias) is None and _plumed_bias(opes_bias) is None:
        return None, None, None

    dev = device if device is not None else "cpu"
    try:
        opes_fes = estimate_kernel_fes_from_bias(
            opes_bias,
            target_name,
            FUNNEL_METAD_BIAS_CVS[0],
            FUNNEL_METAD_BIAS_CVS[1],
            output_dir=output_dir,
            n_grid_points=study_config.n_grid_points,
            sample_cvs=sample_cvs,
            device=dev,
            cv_names=FUNNEL_METAD_BIAS_CVS,
            min_kernels=1,
        )
    except RuntimeError as exc:
        logger.warning("Funnel MetaD kernel FES estimate skipped: %s", exc)
        return None, None, None

    params = funnel_binding_params_from_config(study_config)
    try:
        dg_standard = standard_state_dg_bind(
            opes_fes.fes_x_kbt,
            opes_fes.x_centres,
            funnel_params=params,
            kbt=float(opes_fes.kbt),
        )
    except ValueError as exc:
        logger.warning("Funnel MetaD dG estimate skipped: %s", exc)
        return opes_fes, None, None

    bound = (opes_fes.x_centres >= params["bound_lo"]) & (
        opes_fes.x_centres <= params["bound_hi"]
    )
    unbound = (opes_fes.x_centres >= params["unbound_lo"]) & (
        opes_fes.x_centres <= params["unbound_hi"]
    )
    dg_metad = float(
        np.min(opes_fes.fes_x_kbt[unbound]) - np.min(opes_fes.fes_x_kbt[bound]),
    ) * float(opes_fes.kbt)
    return opes_fes, dg_metad, dg_standard


def run_funnel_metad_study(
    kernel: TPSForwardKernel,
    native_ang: np.ndarray,
    target_name: str,
    *,
    topo_npz: str | Path,
    bias_cfg: BiasConfig,
    opes_bias: EnhancedSamplingBias | None = None,
    study_config: FunnelMetadStudyConfig | None = None,
    n_mc_steps: int = 200,
    init_path: TPSPath | None = None,
    output_dir: Path | str | None = None,
    device: torch.device | str | None = None,
    reshuffle_prob: float = 0.20,
    reactivity_fn: Callable[[list[float]], bool] | None = None,
    checkpoint_root: Path | str | None = None,
    log_path: Path | str | None = None,
    checkpoint_interval: int = 10,
    funnel_anchor: np.ndarray | None = None,
) -> FunnelMetadStudyResult:
    """Run TPS+OPES with funnel MetaD bias and estimate standard-state ``dG0``."""
    config = study_config or FunnelMetadStudyConfig()
    cv_names = composite_cv_names_for_bias(bias_cfg)
    cv_fn = make_funnel_metad_cv_fn(
        native_ang,
        topo_npz,
        cv_names=cv_names,
        study_config=config,
        funnel_anchor=funnel_anchor,
    )

    out = Path(output_dir) if output_dir is not None else None

    coords, weights, sample_cvs, final_path, opes_bias, stats = _run_tps_collect(
        kernel,
        n_mc_steps=n_mc_steps,
        opes_bias=opes_bias,
        cv_fn=cv_fn,
        init_path=init_path,
        reshuffle_prob=reshuffle_prob,
        reactivity_fn=reactivity_fn,
        checkpoint_root=checkpoint_root,
        log_path=log_path,
        checkpoint_interval=checkpoint_interval,
        colvar_recorder=None,
        fes_plot_interval=0,
        fes_plot_config=None,
    )

    opes_fes: OpesKernelFesResult | None = None
    dg_metad: float | None = None
    dg_standard: float | None = None

    if _torch_opes_bias(opes_bias) is not None or _plumed_bias(opes_bias) is not None:
        opes_fes, dg_metad, dg_standard = _estimate_binding_dg(
            opes_bias,
            target_name=target_name,
            study_config=config,
            sample_cvs=sample_cvs,
            output_dir=out,
            device=device,
        )

    if out is not None and dg_standard is not None:
        summary = {
            "target_name": target_name,
            "bias_cvs": list(bias_cfg.cvs),
            "wall_cvs": [w.cv for w in bias_cfg.walls],
            "dg_metad_kj_mol": dg_metad,
            "dg_standard_kj_mol": dg_standard,
            **funnel_binding_params_from_config(config),
        }
        (out / "funnel_metad_binding_summary.json").write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )

    collection = TpsFesCollection(
        terminal_coords_ang=coords,
        opes_weights=weights,
        stats=stats,
        final_path=final_path,
        opes_fes=opes_fes,
        sample_cvs=sample_cvs,
    )
    return FunnelMetadStudyResult(
        target_name=target_name,
        collection=collection,
        opes_fes=opes_fes,
        dg_metad_kj_mol=dg_metad,
        dg_standard_kj_mol=dg_standard,
    )


def load_campaign_yaml(path: Path | str) -> dict[str, Any]:
    """Load a study campaign YAML file."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"expected mapping at root of {path}")
    return data
