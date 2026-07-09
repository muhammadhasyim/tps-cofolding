"""Shared Boltz kernel and CV callback builders for TPS study drivers."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import torch

from tps_cofolding.evaluation.tps.kernel import TPSForwardKernel
from tps_cofolding.evaluation.tps.replica_config import ReplicaExchangeConfig
from tps_cofolding.physics.bias.factory import BiasConfig, composite_cv_names_for_bias
from tps_cofolding.physics.bias.cv_registry import make_gpu_cv_fn_from_specs

BenchmarkName = Literal["torchmd", "trypsin", "mdd"]

__all__ = [
    "BenchmarkName",
    "build_live_boltz_kernel",
    "build_study_cv_fn_with_context",
    "build_study_energy_fn",
]


def build_live_boltz_kernel(
    campaign_cfg: dict[str, Any],
    *,
    yaml_path: Path,
    device: str,
    n_sde_steps: int | None = None,
    integrator: str = "heun",
) -> tuple[TPSForwardKernel, dict[str, Any]]:
    """Build a :class:`BoltzHeunKernel` and session context from campaign YAML."""
    from tps_cofolding.core.inference.boltz_eval_session import build_boltz_eval_session
    from tps_cofolding.evaluation.tps.boltz_heun_kernel import BoltzHeunKernel

    session = build_boltz_eval_session(
        yaml_path,
        out_dir=Path("."),
        device=device,
        cfg=campaign_cfg,
    )
    sys_cfg = campaign_cfg.get("system") or {}
    diffusion_steps = int(sys_cfg.get("diffusion_steps", 32))
    rollout_steps = int(session.n_sde_steps)
    resolved_steps = (
        int(n_sde_steps)
        if n_sde_steps is not None
        else min(diffusion_steps, rollout_steps)
    )
    kernel = BoltzHeunKernel(session.bundle.core, n_steps=resolved_steps)
    context = {
        "session": session,
        "integrator": integrator,
        "n_sde_steps": resolved_steps,
    }
    return kernel, context


def _resolve_benchmark(campaign_cfg: dict[str, Any]) -> str:
    system = campaign_cfg.get("system") or {}
    benchmark = str(system.get("benchmark", "mdd")).strip().lower()
    if benchmark in {"trypsin", "trypsin_benzamidine", "benzamidine"}:
        return "trypsin"
    if benchmark in {"chignolin", "torchmd_chignolin"}:
        return "chignolin"
    if benchmark in {"alanine", "ala2", "alanine_dipeptide"}:
        return "alanine"
    return benchmark


def _study_block(campaign_cfg: dict[str, Any]) -> dict[str, Any]:
    study = campaign_cfg.get("study") or {}
    return study if isinstance(study, dict) else {}


def _resolve_target_name(campaign_cfg: dict[str, Any]) -> str:
    system = campaign_cfg.get("system") or {}
    boltz_yaml = system.get("boltz_yaml")
    if boltz_yaml:
        return Path(str(boltz_yaml)).stem
    name = str(campaign_cfg.get("name", "target"))
    for prefix in ("oneopes_", "funnel_metad_", "vmetad_", "opes_explore_"):
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


def _resolve_topo_npz(campaign_cfg: dict[str, Any]) -> Path:
    study = _study_block(campaign_cfg)
    topo_raw = study.get("topo_npz")
    if topo_raw is not None:
        return Path(str(topo_raw))
    system = campaign_cfg.get("system") or {}
    prep_dir = system.get("boltz_prep_dir")
    boltz_yaml = system.get("boltz_yaml")
    if prep_dir and boltz_yaml:
        stem = Path(str(boltz_yaml)).stem
        return Path(str(prep_dir)) / stem / "processed" / "structures" / f"{stem}.npz"
    if boltz_yaml:
        yaml_path = Path(str(boltz_yaml))
        stem = yaml_path.stem
        parts = yaml_path.parts
        if len(parts) >= 3 and parts[0] == "data" and parts[1] in {"benchmarks", "boltz_yamls"}:
            bench = parts[2]
            return Path("cache/boltz_prep") / bench / stem / "processed" / "structures" / f"{stem}.npz"
    raise ValueError(
        "Cannot resolve topo_npz: set study.topo_npz or system.boltz_prep_dir + boltz_yaml",
    )


def _resolve_native_cache_dir(campaign_cfg: dict[str, Any], benchmark: str) -> Path:
    study = _study_block(campaign_cfg)
    default = "cache/bm_targets/trypsin" if benchmark == "trypsin" else f"cache/bm_targets/{benchmark}"
    return Path(str(study.get("native_cache_dir", default)))


def build_study_cv_fn_with_context(
    campaign_cfg: dict[str, Any],
    bias_cfg: BiasConfig,
    *,
    target: str | None = None,
    kernel_context: dict[str, Any] | None = None,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Build CV function using optional kernel session context (torchmd ca_indices)."""
    cv_names = composite_cv_names_for_bias(bias_cfg)
    benchmark = _resolve_benchmark(campaign_cfg)
    resolved_target = target or _resolve_target_name(campaign_cfg)
    study = _study_block(campaign_cfg)

    if benchmark == "chignolin":
        from tps_cofolding.evaluation.chignolin_hill_cvs import make_chignolin_hill_cv_fn

        if kernel_context is None or kernel_context.get("session") is None:
            raise ValueError("chignolin CV build requires kernel_context with session")
        session = kernel_context["session"]
        aa_topo = getattr(session.bundle, "all_atom_topology", None)
        if aa_topo is None:
            raise RuntimeError("all_atom_topology required for chignolin Hill CVs")
        from tps_cofolding.evaluation.chignolin_hill_cvs import atom_keys_from_boltz_bundle

        atom_keys = atom_keys_from_boltz_bundle(session.bundle)
        return make_chignolin_hill_cv_fn(atom_keys)

    if benchmark == "alanine":
        from tps_cofolding.evaluation.alanine_dipeptide_cvs import make_alanine_ramachandran_cv_fn

        if kernel_context is None or kernel_context.get("session") is None:
            raise ValueError("alanine CV build requires kernel_context with session")
        session = kernel_context["session"]
        aa_topo = getattr(session.bundle, "all_atom_topology", None)
        atom_keys = aa_topo.atom_keys if aa_topo is not None else []
        return make_alanine_ramachandran_cv_fn(atom_keys)

    if benchmark == "torchmd":
        from tps_cofolding.evaluation.asbs_sampler_evaluator import ca_indices_from_atom_keys
        from tps_cofolding.evaluation.torchmd_fes import load_native_coords_angstrom

        if kernel_context is None or kernel_context.get("session") is None:
            raise ValueError("torchmd CV build requires kernel_context with session")
        session = kernel_context["session"]
        aa_topo = getattr(session.bundle, "all_atom_topology", None)
        if aa_topo is None:
            raise RuntimeError("all_atom_topology required for torchmd study")
        ca_indices = ca_indices_from_atom_keys(aa_topo.atom_keys)
        cache_dir = Path(study.get("native_cache_dir", "cache/bm_targets/torchmd_all_atom"))
        native_ang = load_native_coords_angstrom(resolved_target, cache_dir=cache_dir)
        cv_fn, _, _ = make_gpu_cv_fn_from_specs(
            list(cv_names),
            reference_coords=native_ang,
            ca_indices=ca_indices,
            scale_distance_to_nm=True,
        )
        return cv_fn

    from tps_cofolding.evaluation.mdd_fes import load_native_coords_angstrom

    cache_dir = _resolve_native_cache_dir(campaign_cfg, benchmark)
    native_ang = load_native_coords_angstrom(resolved_target, cache_dir=cache_dir)
    topo_npz = _resolve_topo_npz(campaign_cfg)
    cv_fn, _, _ = make_gpu_cv_fn_from_specs(
        list(cv_names),
        reference_coords=native_ang,
        topo_npz=topo_npz,
        scale_distance_to_nm=True,
    )
    return cv_fn


def build_study_energy_fn(
    campaign_cfg: dict[str, Any],
    replica_cfg: ReplicaExchangeConfig,
) -> Callable[[torch.Tensor], torch.Tensor] | None:
    """Return a physical-energy CV fn when any replica uses multithermal expansion."""
    if not any(rep.multithermal_temp_max is not None for rep in replica_cfg.replicas):
        return None

    energy_backend = (
        campaign_cfg.get("energy_backend")
        or (campaign_cfg.get("system") or {}).get("energy_backend")
    )
    topo_npz = _resolve_topo_npz(campaign_cfg)

    if energy_backend in (None, "openmm", "openmm_energy"):
        pytest_import = __import__("importlib").import_module
        try:
            pytest_import("openmm")
        except ImportError as exc:
            raise ValueError(
                "multithermal OneOPES requires a physical energy backend (OpenMM/Amber/GB); "
                "install OpenMM or set system.energy_backend to a supported backend",
            ) from exc
        energy_fn, _, _ = make_gpu_cv_fn_from_specs(
            ["openmm_energy"],
            topo_npz=topo_npz,
        )
        return energy_fn

    raise ValueError(
        f"multithermal OneOPES requires a resolvable physical energy backend; "
        f"got {energy_backend!r}",
    )
