"""Volume MetaD (VMetaD) study driver for TPS+OPES.

Biases ligand pose in spherical host-frame coordinates
``[ligand_rho, ligand_theta, ligand_phi]`` with an optional upper wall on
``ligand_rho``.  Postprocessing reweights COLVAR samples onto
``(ligand_rho, ligand_contacts)`` and optionally extracts 3-D pocket
pathways from the deposited OPES kernel STATE.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from tps_cofolding._deprecation import warn_deprecated
from tps_cofolding.evaluation.tps.fes_runner import TpsFesCollection, _run_tps_collect, _torch_opes_bias
from tps_cofolding.evaluation.tps.kernel import TPSForwardKernel, TPSPath
from tps_cofolding.evaluation.tps.opes_fes_estimate import (
    OpesKernelFesResult,
    estimate_opes_reweight_fes,
    resolve_cv_axes,
)
from tps_cofolding.physics.bias import EnhancedSamplingBias
from tps_cofolding.physics.bias.cv_registry import make_gpu_cv_fn_from_specs
from tps_cofolding.physics.bias.factory import BiasConfig, composite_cv_names_for_bias
from tps_cofolding.physics.bias.opes_postprocess.colvar import OpesColvarRecorder
from tps_cofolding.physics.bias.opes_postprocess.fes_state import (
    PocketPathway,
    extract_pocket_pathways,
    fes_state_grid_3d,
)
from tps_cofolding.physics.bias.opes_postprocess.funnel_binding import standard_state_dg_sphere
from tps_cofolding.paths import repo_root

warn_deprecated(
    "tps_cofolding.evaluation.tps.studies.vmetad",
    replacement="tps_cofolding.evaluation.tps.studies.oneopes",
)

logger = logging.getLogger(__name__)

VMETAD_BIAS_CVS: tuple[str, str, str] = ("ligand_rho", "ligand_theta", "ligand_phi")
VMETAD_COLVAR_CVS: tuple[str, ...] = (
    "ligand_rho",
    "ligand_theta",
    "ligand_phi",
    "ligand_contacts",
)

__all__ = [
    "VMETAD_BIAS_CVS",
    "VMETAD_COLVAR_CVS",
    "VmetadStudyConfig",
    "VmetadStudyResult",
    "load_vmetad_study_config",
    "make_vmetad_bias_cv_fn",
    "make_vmetad_colvar_cv_fn",
    "resolve_vmetad_campaign_path",
    "run_vmetad_study",
]


@dataclasses.dataclass(frozen=True)
class VmetadStudyConfig:
    """Parsed ``vmetad:`` block from a study campaign YAML."""

    reweight_cv_x: str = "ligand_rho"
    reweight_cv_y: str = "ligand_contacts"
    rho_s_a: float = 3.5
    v_host_a3: float = 200.0
    bound_rho_lo_a: float = 0.0
    bound_rho_hi_a: float = 1.5
    unbound_rho_lo_a: float = 2.0
    unbound_rho_hi_a: float = 3.5
    extract_pathways: bool = False
    pathway_threshold_kbt: float = 3.0
    n_grid_points_2d: int = 80
    n_grid_points_3d: int = 24

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "VmetadStudyConfig":
        raw = dict(data or {})
        return cls(
            reweight_cv_x=str(raw.get("reweight_cv_x", "ligand_rho")),
            reweight_cv_y=str(raw.get("reweight_cv_y", "ligand_contacts")),
            rho_s_a=float(raw.get("rho_s_a", 3.5)),
            v_host_a3=float(raw.get("v_host_a3", 200.0)),
            bound_rho_lo_a=float(raw.get("bound_rho_lo_a", 0.0)),
            bound_rho_hi_a=float(raw.get("bound_rho_hi_a", 1.5)),
            unbound_rho_lo_a=float(raw.get("unbound_rho_lo_a", 2.0)),
            unbound_rho_hi_a=float(raw.get("unbound_rho_hi_a", 3.5)),
            extract_pathways=bool(raw.get("extract_pathways", False)),
            pathway_threshold_kbt=float(raw.get("pathway_threshold_kbt", 3.0)),
            n_grid_points_2d=int(raw.get("n_grid_points_2d", 80)),
            n_grid_points_3d=int(raw.get("n_grid_points_3d", 24)),
        )


@dataclasses.dataclass(frozen=True)
class VmetadStudyResult:
    """Artifacts from a completed VMetaD study run."""

    target_name: str
    collection: TpsFesCollection
    reweight_fes: OpesKernelFesResult | None
    fes_3d_kbt: np.ndarray | None = None
    pathways: tuple[PocketPathway, ...] = ()
    dg_metad_kj_mol: float | None = None
    dg_standard_kj_mol: float | None = None


def resolve_vmetad_campaign_path(target: str) -> Path:
    """Return the default campaign YAML for ``target`` (e.g. ``1a9u``, ``trypsin``)."""
    slug = target.strip().lower()
    if slug in {"trypsin", "trypsin_benzamidine", "benzamidine"}:
        name = "vmetad_trypsin.yaml"
    else:
        name = f"vmetad_{slug}.yaml"
    path = repo_root() / "data" / "campaigns" / "studies" / name
    return path


def load_vmetad_study_config(campaign: Mapping[str, Any]) -> VmetadStudyConfig:
    """Parse the ``vmetad:`` section from a loaded campaign dict."""
    section = campaign.get("vmetad") or {}
    if not isinstance(section, dict):
        raise ValueError("campaign 'vmetad' must be a mapping")
    return VmetadStudyConfig.from_dict(section)


def make_vmetad_bias_cv_fn(
    native_ang: np.ndarray,
    topo_npz: str | Path,
    *,
    bias_cfg: BiasConfig | None = None,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return the spherical CV function used by the OPES bias."""
    cv_names = composite_cv_names_for_bias(bias_cfg) if bias_cfg is not None else VMETAD_BIAS_CVS
    cv_fn, _, _ = make_gpu_cv_fn_from_specs(
        list(cv_names),
        reference_coords=native_ang,
        topo_npz=topo_npz,
        scale_distance_to_nm=True,
    )
    return cv_fn


def make_vmetad_colvar_cv_fn(
    native_ang: np.ndarray,
    topo_npz: str | Path,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return CVs recorded to COLVAR (bias CVs + ``ligand_contacts``)."""
    cv_fn, _, _ = make_gpu_cv_fn_from_specs(
        list(VMETAD_COLVAR_CVS),
        reference_coords=native_ang,
        topo_npz=topo_npz,
        scale_distance_to_nm=True,
    )
    return cv_fn


def _reweight_sigma_from_bias(opes_bias: EnhancedSamplingBias, cv_x: str, cv_y: str) -> np.ndarray:
    torch_opes = _torch_opes_bias(opes_bias)
    if torch_opes is None:
        return np.array([0.5, 0.5], dtype=np.float64)
    if torch_opes.n_kernels > 0:
        sig = torch_opes._active_sigmas().mean(dim=0).detach().cpu().numpy()  # noqa: SLF001
    else:
        sig = np.full(int(torch_opes.ndim), 0.5, dtype=np.float64)
    name_to_idx = {name: idx for idx, name in enumerate(VMETAD_BIAS_CVS)}
    sx = float(sig[name_to_idx[cv_x]]) if cv_x in name_to_idx else float(sig[0])
    sy = 0.5
    if cv_y in name_to_idx:
        sy = float(sig[name_to_idx[cv_y]])
    return np.array([sx, sy], dtype=np.float64)


def _dg_metad_from_reweight_fes(
    result: OpesKernelFesResult,
    config: VmetadStudyConfig,
) -> float | None:
    if result.cv_x != "ligand_rho":
        return None
    axis = result.x_centres
    fes_x = result.fes_x_kbt
    bound = (axis >= config.bound_rho_lo_a * 0.1) & (axis <= config.bound_rho_hi_a * 0.1)
    unbound = (axis >= config.unbound_rho_lo_a * 0.1) & (axis <= config.unbound_rho_hi_a * 0.1)
    if not bound.any() or not unbound.any():
        logger.warning("VMetaD dG windows do not overlap reweight axis; skipping dG estimate")
        return None
    return float(np.min(fes_x[unbound]) - np.min(fes_x[bound])) * result.kbt


def _build_3d_axes(
    opes_bias: EnhancedSamplingBias,
    config: VmetadStudyConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    torch_opes = _torch_opes_bias(opes_bias)
    if torch_opes is None:
        raise ValueError("3D FES axes require TorchOPESBias kernels")
    state = torch_opes.state_dict()
    kernels = state.get("kernels") or []
    if kernels:
        centers = np.asarray([k["center"] for k in kernels], dtype=np.float64)
        rho_lo = max(0.0, float(centers[:, 0].min()) - 0.05)
        rho_hi = float(centers[:, 0].max()) + 0.05
    else:
        rho_lo, rho_hi = 0.0, config.rho_s_a * 0.1
    n = config.n_grid_points_3d
    axis_rho = np.linspace(rho_lo, rho_hi, n)
    axis_theta = np.linspace(0.05, math.pi - 0.05, n)
    axis_phi = np.linspace(-math.pi, math.pi, n, endpoint=False)
    return axis_rho, axis_theta, axis_phi


def run_vmetad_study(
    kernel: TPSForwardKernel,
    native_ang: np.ndarray,
    target_name: str,
    *,
    topo_npz: str | Path,
    opes_bias: EnhancedSamplingBias | None = None,
    bias_cfg: BiasConfig | None = None,
    study_config: VmetadStudyConfig | None = None,
    n_mc_steps: int = 200,
    init_path: TPSPath | None = None,
    output_dir: Path | str | None = None,
    device: torch.device | str | None = None,
    reshuffle_prob: float = 0.20,
    reactivity_fn: Callable[[list[float]], bool] | None = None,
    checkpoint_root: Path | str | None = None,
    log_path: Path | str | None = None,
    checkpoint_interval: int = 10,
    colvar_path: Path | str | None = None,
) -> VmetadStudyResult:
    """Run TPS+OPES with spherical VMetaD bias and postprocess binding FES."""
    config = study_config or VmetadStudyConfig()
    bias_cv_fn = make_vmetad_bias_cv_fn(native_ang, topo_npz, bias_cfg=bias_cfg)
    colvar_cv_fn = make_vmetad_colvar_cv_fn(native_ang, topo_npz)

    out = Path(output_dir) if output_dir is not None else None
    colvar_out = Path(colvar_path) if colvar_path is not None else (
        out / "COLVAR" if out is not None else None
    )

    colvar_recorder: OpesColvarRecorder | None = None
    torch_opes = _torch_opes_bias(opes_bias)
    if colvar_out is not None and torch_opes is not None:
        colvar_recorder = OpesColvarRecorder(
            colvar_out,
            cv_names=list(VMETAD_COLVAR_CVS),
            device=torch_opes.device,
        )

    coords, weights, sample_cvs, final_path, opes_bias, stats = _run_tps_collect(
        kernel,
        n_mc_steps=n_mc_steps,
        opes_bias=opes_bias,
        cv_fn=bias_cv_fn,
        init_path=init_path,
        reshuffle_prob=reshuffle_prob,
        reactivity_fn=reactivity_fn,
        checkpoint_root=checkpoint_root,
        log_path=log_path,
        checkpoint_interval=checkpoint_interval,
        colvar_recorder=colvar_recorder,
        colvar_cv_fn=colvar_cv_fn,
        fes_plot_interval=0,
        fes_plot_config=None,
    )

    reweight_fes: OpesKernelFesResult | None = None
    fes_3d: np.ndarray | None = None
    pathways: tuple[PocketPathway, ...] = ()
    dg_metad: float | None = None
    dg_standard: float | None = None

    if torch_opes is not None and colvar_out is not None and colvar_out.is_file():
        dev = device if device is not None else torch_opes.device
        axis_x, axis_y = resolve_cv_axes(
            torch_opes,
            (config.reweight_cv_x, config.reweight_cv_y),
            n_points=config.n_grid_points_2d,
            sample_cvs=sample_cvs,
        )
        sigma = _reweight_sigma_from_bias(opes_bias, config.reweight_cv_x, config.reweight_cv_y)
        reweight_fes = estimate_opes_reweight_fes(
            colvar_out,
            VMETAD_COLVAR_CVS,
            target_name,
            config.reweight_cv_x,
            config.reweight_cv_y,
            axis_x=axis_x,
            axis_y=axis_y,
            sigma=sigma,
            kbt=float(torch_opes.kbt),
            output_dir=out,
            device=dev,
        )
        dg_metad = _dg_metad_from_reweight_fes(reweight_fes, config)
        if dg_metad is not None:
            dg_standard = standard_state_dg_sphere(
                dg_metad,
                rho_s_a=config.rho_s_a,
                v_host_a3=config.v_host_a3,
                kbt=float(torch_opes.kbt),
            )

        if config.extract_pathways and int(torch_opes.n_kernels) > 0:
            axis_rho, axis_theta, axis_phi = _build_3d_axes(opes_bias, config)
            fes_3d = fes_state_grid_3d(
                torch_opes,
                axis_rho,
                axis_theta,
                axis_phi,
                device=dev,
            )
            pathways = tuple(
                extract_pocket_pathways(
                    fes_3d,
                    config.pathway_threshold_kbt,
                    axis_rho=axis_rho,
                    axis_theta=axis_theta,
                    axis_phi=axis_phi,
                ),
            )
            if out is not None:
                np.savez_compressed(
                    out / "vmetad_fes_3d.npz",
                    axis_rho=axis_rho,
                    axis_theta=axis_theta,
                    axis_phi=axis_phi,
                    fes_3d_kbt=fes_3d,
                )
                pathway_json = [
                    dataclasses.asdict(p) for p in pathways
                ]
                (out / "vmetad_pathways.json").write_text(
                    json.dumps(pathway_json, indent=2),
                    encoding="utf-8",
                )
    elif colvar_out is not None and colvar_out.is_file() and torch_opes is None:
        logger.warning(
            "VMetaD COLVAR reweight FES is torch-only; skipping reweight for PLUMED-engine bias",
        )

    if out is not None and dg_standard is not None:
        summary = {
            "target_name": target_name,
            "dg_metad_kj_mol": dg_metad,
            "dg_standard_kj_mol": dg_standard,
            "rho_s_a": config.rho_s_a,
            "v_host_a3": config.v_host_a3,
            "n_pathways": len(pathways),
        }
        (out / "vmetad_binding_summary.json").write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )

    collection = TpsFesCollection(
        terminal_coords_ang=coords,
        opes_weights=weights,
        stats=stats,
        final_path=final_path,
        opes_fes=None,
        opes_reweight_fes=reweight_fes,
        sample_cvs=sample_cvs,
    )
    return VmetadStudyResult(
        target_name=target_name,
        collection=collection,
        reweight_fes=reweight_fes,
        fes_3d_kbt=fes_3d,
        pathways=pathways,
        dg_metad_kj_mol=dg_metad,
        dg_standard_kj_mol=dg_standard,
    )


def load_campaign_yaml(path: Path | str) -> dict[str, Any]:
    """Load a study campaign YAML file."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"expected mapping at root of {path}")
    return data
