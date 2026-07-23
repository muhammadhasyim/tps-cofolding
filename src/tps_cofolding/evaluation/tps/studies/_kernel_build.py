"""Shared Boltz kernel and CV callback builders for TPS study drivers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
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
    "build_live_boltz_score_tempering_kernel",
    "build_oneopes_boltzmann_energy_fn",
    "build_oneopes_study_cv_fn",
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
    multiplicity: int = 1,
    seed: int | None = None,
) -> tuple[TPSForwardKernel, dict[str, Any]]:
    """Build a :class:`BoltzHeunKernel` and session context from campaign YAML."""
    from tps_cofolding.core.inference.boltz_eval_session import build_boltz_eval_session
    from tps_cofolding.evaluation.tps.boltz_heun_kernel import BoltzHeunKernel

    session = build_boltz_eval_session(
        yaml_path,
        out_dir=Path("."),
        device=device,
        cfg=campaign_cfg,
        multiplicity=multiplicity,
        seed=seed,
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


def build_live_boltz_score_tempering_kernel(
    campaign_cfg: dict[str, Any],
    *,
    yaml_path: Path,
    device: str,
    n_sde_steps: int | None = None,
    multiplicity: int = 1,
    seed: int | None = None,
    schedule_power: float = 2.0,
) -> tuple[TPSForwardKernel, dict[str, Any]]:
    """Build :class:`BoltzReverseSDEKernel` for score-tempering OneOPES."""
    from tps_cofolding.core.inference.boltz_eval_session import build_boltz_eval_session
    from tps_cofolding.evaluation.tps.boltz_reverse_sde_kernel import BoltzReverseSDEKernel

    session = build_boltz_eval_session(
        yaml_path,
        out_dir=Path("."),
        device=device,
        cfg=campaign_cfg,
        multiplicity=multiplicity,
        seed=seed,
    )
    sys_cfg = campaign_cfg.get("system") or {}
    diffusion_steps = int(sys_cfg.get("diffusion_steps", 32))
    rollout_steps = int(session.n_sde_steps)
    resolved_steps = (
        int(n_sde_steps)
        if n_sde_steps is not None
        else min(diffusion_steps, rollout_steps)
    )
    adjoint = campaign_cfg.get("adjoint_sde") or {}
    sigma_min_stop = adjoint.get("schedule_sigma_min")
    sigma_tempering_max = adjoint.get("sigma_max")
    kernel = BoltzReverseSDEKernel(
        session.bundle.core,
        n_steps=resolved_steps,
        schedule_power=float(schedule_power),
        sigma_min_stop=float(sigma_min_stop) if sigma_min_stop is not None else None,
        sigma_tempering_max=(
            float(sigma_tempering_max) if sigma_tempering_max is not None else None
        ),
    )
    context = {
        "session": session,
        "integrator": "reverse_sde_euler",
        "n_sde_steps": resolved_steps,
        "schedule_power": float(schedule_power),
        "sigma_min_stop": float(sigma_min_stop) if sigma_min_stop is not None else None,
        "sigma_tempering_max": (
            float(sigma_tempering_max) if sigma_tempering_max is not None else None
        ),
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
    candidates: list[Path] = []
    if prep_dir and boltz_yaml:
        stem = Path(str(boltz_yaml)).stem
        root = Path(str(prep_dir))
        candidates.extend(
            [
                root / f"boltz_prep_{stem}" / "processed" / "structures" / f"{stem}.npz",
                root / stem / "processed" / "structures" / f"{stem}.npz",
            ],
        )
    if boltz_yaml:
        yaml_path = Path(str(boltz_yaml))
        stem = yaml_path.stem
        parts = yaml_path.parts
        if len(parts) >= 3 and parts[0] == "data" and parts[1] in {"benchmarks", "boltz_yamls"}:
            bench = parts[2]
            root = Path("cache/boltz_prep") / bench
            candidates.extend(
                [
                    root / f"boltz_prep_{stem}" / "processed" / "structures" / f"{stem}.npz",
                    root / stem / "processed" / "structures" / f"{stem}.npz",
                ],
            )
    for path in candidates:
        if path.is_file():
            return path
    if candidates:
        return candidates[0]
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
        from tps_cofolding.evaluation.chignolin_hill_cvs import (
            atom_keys_from_boltz_bundle,
            make_chignolin_hill_cv_fn,
        )

        if kernel_context is None or kernel_context.get("session") is None:
            raise ValueError("chignolin CV build requires kernel_context with session")
        session = kernel_context["session"]
        atom_keys = atom_keys_from_boltz_bundle(session.bundle)
        cv_fn, _, _ = make_chignolin_hill_cv_fn(atom_keys)
        return cv_fn

    if benchmark == "alanine":
        from tps_cofolding.evaluation.alanine_dipeptide_cvs import (
            atom_keys_from_boltz_bundle,
            make_alanine_oneopes_cv_fn,
            make_alanine_ramachandran_cv_fn,
        )

        if kernel_context is None or kernel_context.get("session") is None:
            raise ValueError("alanine CV build requires kernel_context with session")
        session = kernel_context["session"]
        atom_keys = atom_keys_from_boltz_bundle(session.bundle)
        leading = composite_cv_names_for_bias(bias_cfg)
        aux = [n for n in cv_names if n not in leading]
        if aux:
            return make_alanine_oneopes_cv_fn(atom_keys, aux_cvs=aux)
        full_cv_fn = make_alanine_ramachandran_cv_fn(atom_keys)
        if tuple(leading) == ("phi", "psi"):
            return full_cv_fn
        from tps_cofolding.evaluation.alanine_dipeptide_cvs import CV_PHI, CV_PSI

        name_to_idx = {CV_PHI: 0, CV_PSI: 1}
        indices = [name_to_idx[str(n)] for n in leading]

        def _slice_leading(coords: torch.Tensor) -> torch.Tensor:
            vals = full_cv_fn(coords)
            picked = vals[indices] if len(indices) > 1 else vals[indices[0] : indices[0] + 1]
            return picked.reshape(-1)

        return _slice_leading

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
    funnel_kwargs = _funnel_factory_kwargs(study)
    cv_fn, _, _ = make_gpu_cv_fn_from_specs(
        list(cv_names),
        reference_coords=native_ang,
        topo_npz=topo_npz,
        scale_distance_to_nm=True,
        **funnel_kwargs,
    )
    return cv_fn


def _funnel_factory_kwargs(study: dict[str, Any]) -> dict[str, Any]:
    """Optional ``study.funnel:`` overrides for trypsin-style funnel CVs (Å)."""
    block = study.get("funnel")
    if not isinstance(block, dict):
        return {}
    out: dict[str, Any] = {}
    if block.get("anchor") is not None:
        out["funnel_anchor"] = block["anchor"]
    if block.get("axis") is not None:
        out["funnel_axis"] = block["axis"]
    if block.get("alpha") is not None:
        out["funnel_alpha"] = float(block["alpha"])
    if block.get("zcc_a") is not None:
        out["funnel_zcc_a"] = float(block["zcc_a"])
    if block.get("rcyl_a") is not None:
        out["funnel_rcyl_a"] = float(block["rcyl_a"])
    if block.get("cone_offset_a") is not None:
        out["funnel_cone_offset_a"] = float(block["cone_offset_a"])
    return out


def build_oneopes_study_cv_fn(
    campaign_cfg: dict[str, Any],
    bias_cfg: BiasConfig,
    *,
    aux_cvs: Sequence[str] | None = None,
    dump_cvs: Sequence[str] | None = None,
    kernel_context: dict[str, Any] | None = None,
) -> tuple[Callable[[torch.Tensor], torch.Tensor], int, tuple[str, ...]]:
    """Build CV fn returning leading + dump extras + auxiliary CVs.

    Stored order is ``bias.cvs`` then dump CVs not already present then aux.
    ``leading_ndim`` remains ``len(bias.cvs)`` so OPES bias still sees only
    the leading prefix.
    """
    leading_names = composite_cv_names_for_bias(bias_cfg)
    aux = tuple(str(c) for c in (aux_cvs or ()))
    dump = tuple(str(c) for c in (dump_cvs or ()))
    all_names = list(leading_names)
    for name in dump:
        if name not in all_names:
            all_names.append(name)
    for name in aux:
        if name not in all_names:
            all_names.append(name)

    extended_cfg = BiasConfig(
        engine=bias_cfg.engine,
        method=bias_cfg.method,
        cvs=tuple(all_names),
        kbt=bias_cfg.kbt,
        pace=bias_cfg.pace,
        params=dict(bias_cfg.params),
        walls=bias_cfg.walls,
    )
    cv_fn = build_study_cv_fn_with_context(
        campaign_cfg,
        extended_cfg,
        kernel_context=kernel_context,
    )
    return cv_fn, len(bias_cfg.cvs), aux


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


def build_oneopes_boltzmann_energy_fn(
    campaign_cfg: dict[str, Any],
    kernel_context: dict[str, Any] | None,
    *,
    device: str | None = None,
) -> tuple[Callable[[torch.Tensor], torch.Tensor] | None, dict[str, Any]]:
    """Build AMARO/GB Boltzmann ``energy_fn`` for non-multithermal OneOPES studies.

    Returns ``(None, meta)`` when ``system.energy_backend`` is missing or ``none``.
    Requires ``kernel_context["session"]`` for Boltz bead assignment / capability.
    """
    system = campaign_cfg.get("system") or {}
    requested = campaign_cfg.get("energy_backend") or system.get("energy_backend")
    meta: dict[str, Any] = {
        "energy_backend_requested": requested,
        "energy_backend_resolved": None,
    }
    if requested is None or str(requested).strip().lower() in {"", "none"}:
        return None, meta

    if kernel_context is None or kernel_context.get("session") is None:
        raise ValueError(
            "build_oneopes_boltzmann_energy_fn requires kernel_context with a Boltz session "
            f"(energy_backend={requested!r})",
        )

    from tps_cofolding.evaluation.tps.backend_setup import (
        assign_amaro_bead_types_from_boltz_feats,
        build_boltzmann_energy_fn,
        capability_for_eval_session,
    )
    from tps_cofolding.paths import repo_root

    session = kernel_context["session"]
    capability = capability_for_eval_session(session, "boltz2")
    amaro_beads = assign_amaro_bead_types_from_boltz_feats(session.bundle.batch)
    resolved_device = (
        str(system["amaro_device"])
        if system.get("amaro_device") is not None
        else (device or str(getattr(session, "device", "cpu")))
    )
    energy_fn, energy_meta = build_boltzmann_energy_fn(
        capability,
        energy_backend=str(requested).strip().lower(),  # type: ignore[arg-type]
        amaro_bead_assignment=amaro_beads,
        all_atom_topology=getattr(session.bundle, "all_atom_topology", None),
        device=resolved_device,
        amaro_device=resolved_device,
        repo=repo_root(),
    )
    meta.update(energy_meta)
    return energy_fn, meta
