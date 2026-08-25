"""Boltz-2 evaluation session for TPS+OPES FES (pretrained weights only)."""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tps_cofolding.config.yaml_config import load_yaml
from tps_cofolding.paths import repo_root
from tps_cofolding.core.bridge import fdt_schedule_kwargs_from_mapping, make_schedule, make_x_dirac
from tps_cofolding.core.controller import BoltzAdjointController
from tps_cofolding.core.factory import (
    apply_bms_training_defaults,
    build_adjoint_symmetry_config,
    maybe_build_control_adapter,
)
from tps_cofolding.core.inference.edm_sampler import edm_bridge_rollout_config_from_dict
from tps_cofolding.core.rollout_support.adjoint_symmetry import AdjointSymmetryConfig
from tps_cofolding.core.rollout_support.asbs_rollout_steps import resolve_n_sde_steps
from tps_cofolding.core.rollout_support.energy_safety import build_r_safe_matrix
from tps_cofolding.utils.random_seeds import seed_all

logger = logging.getLogger(__name__)

__all__ = [
    "BoltzEvalSession",
    "AdjointInferenceSession",
    "build_boltz_eval_session",
    "build_adjoint_inference_session",
    "load_adjoint_checkpoint",
]


@dataclasses.dataclass
class BoltzEvalSession:
    """Boltz bundle + minimal controller shell for TPS forward kernels."""

    cfg: dict[str, Any]
    yaml_path: Path
    bundle: Any
    controller: BoltzAdjointController
    schedule: Any
    x_dirac: torch.Tensor
    atom_mask: torch.Tensor
    z_np: np.ndarray
    n_real: int
    device: torch.device
    network_condition_kwargs: dict[str, Any]
    symmetry: AdjointSymmetryConfig
    recycling_steps: int
    n_sde_steps: int
    time_grid_scheme: str
    rollout_sampler: str
    edm_rollout_cfg: Any
    sigma_max: float
    tau: float
    cache: Path | None = None


# Backward-compatible alias used by ported eval scripts.
AdjointInferenceSession = BoltzEvalSession


def _resolve_boltz_yaml(
    sys_cfg: dict[str, Any],
    campaign_yaml: Path,
    boltz_yaml_override: Path | None,
) -> Path:
    if boltz_yaml_override is not None:
        path = boltz_yaml_override.expanduser()
        if path.is_file():
            return path.resolve()
        raise FileNotFoundError(f"boltz_yaml override not found: {path}")
    raw = sys_cfg.get("boltz_yaml")
    if raw is None:
        raise KeyError("system.boltz_yaml is required")
    path = Path(str(raw)).expanduser()
    if path.is_file():
        return path.resolve()
    candidate = (campaign_yaml.resolve().parent / path).resolve()
    if candidate.is_file():
        return candidate.resolve()
    repo_candidate = (repo_root() / path).resolve()
    if repo_candidate.is_file():
        return repo_candidate.resolve()
    raise FileNotFoundError(f"boltz_yaml not found: {raw!r}")


def _resolve_boltz_prep_dir(
    sys_cfg: dict[str, Any],
    campaign_yaml: Path,
    out_dir: Path,
) -> Path:
    raw = sys_cfg.get("boltz_prep_dir")
    if raw is None:
        return (out_dir / "boltz_prep").resolve()
    path = Path(str(raw)).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (repo_root() / path).resolve()


def build_boltz_eval_session(
    yaml: Path | str,
    *,
    out_dir: Path,
    device: torch.device | str,
    cache: Path | None = None,
    boltz_yaml_override: Path | None = None,
    cfg: dict[str, Any] | None = None,
    seed: int | None = None,
    multiplicity: int | None = None,
    feats_perturbation: Any | None = None,
    z_affine_fn: Any | None = None,
) -> BoltzEvalSession:
    """Build a Boltz-2 session for TPS+OPES evaluation (no checkpoint required)."""
    from tps_cofolding.backends.boltz.cache_paths import default_boltz_cache_dir
    from tps_cofolding.backends.boltz.inference import build_boltz_inference_session
    from tps_cofolding.backends.boltz.utils import atomic_numbers_from_boltz_batch
    from tps_cofolding.models.registry import resolve_denoiser_variant
    from tps_cofolding.utils.runtime_env import configure_runtime_defaults

    yaml_path = Path(yaml).expanduser().resolve()
    if cfg is None:
        cfg = load_yaml(yaml_path)

    sys_cfg = dict(cfg.get("system") or {})
    sde_cfg = dict(cfg.get("adjoint_sde") or cfg.get("bridge_matching") or {})
    rollout_cfg = dict(cfg.get("rollout") or {})

    device = torch.device(device)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_device(device.index if device.index is not None else 0)

    configure_runtime_defaults()
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    if seed is not None:
        seed_all(int(seed))

    apply_bms_training_defaults(sde_cfg)

    boltz_yaml_path = _resolve_boltz_yaml(sys_cfg, yaml_path, boltz_yaml_override)
    cache = cache or default_boltz_cache_dir()

    diffusion_steps = int(sys_cfg.get("diffusion_steps", 32))
    recycling_steps = int(
        rollout_cfg.get("recycling_steps", sys_cfg.get("recycling_steps", 1))
    )
    boltz_inference_dtype_str = str(sys_cfg.get("boltz_inference_dtype", "float32"))
    boltz_inference_dtype = getattr(torch, boltz_inference_dtype_str, None)

    # Number of parallel TPS walkers batched into one rollout (multiplicity).
    # An explicit ``multiplicity`` arg (e.g. from a --n-walkers CLI flag) wins
    # over ``system.tps_walkers``; default is 1 (unchanged single-chain path).
    if multiplicity is not None:
        tps_walkers = int(multiplicity)
    else:
        tps_walkers = int(sys_cfg.get("tps_walkers", 1))
    if tps_walkers < 1:
        raise ValueError(f"tps_walkers/multiplicity must be >= 1, got {tps_walkers}")

    logger.info("Building Boltz inference session from %s ...", boltz_yaml_path)
    from tps_cofolding.config.boltz_all_atom import (
        boltz_all_atom_enabled,
        boltz_inference_needs_all_atom_extension,
    )

    boltz_all_atom = boltz_all_atom_enabled(cfg)
    extend_all_atom = boltz_inference_needs_all_atom_extension(cfg)
    bundle = build_boltz_inference_session(
        yaml_path=boltz_yaml_path,
        cache=cache,
        boltz_prep_dir=_resolve_boltz_prep_dir(sys_cfg, yaml_path, out_dir),
        device=device,
        diffusion_steps=diffusion_steps,
        recycling_steps=recycling_steps,
        activation_checkpointing=bool(sys_cfg.get("boltz_activation_checkpointing", True)),
        inference_dtype=boltz_inference_dtype,
        compile_model=bool(sys_cfg.get("boltz_compile", False)),
        compile_mode=str(sys_cfg.get("boltz_compile_mode", "reduce-overhead")),
        compile_batch_pad=(
            int(sys_cfg["boltz_compile_batch_pad"])
            if sys_cfg.get("boltz_compile_batch_pad") is not None
            else None
        ),
        denoiser_variant=resolve_denoiser_variant(sys_cfg),
        boltz_all_atom=boltz_all_atom,
        extend_all_atom=extend_all_atom,
        use_msa_server=bool(sys_cfg.get("use_msa_server", False)),
        msa_server_url=str(sys_cfg.get("msa_server_url", "https://api.colabfold.com")),
        multiplicity=tps_walkers,
        feats_perturbation=feats_perturbation,
        z_affine_fn=z_affine_fn,
    )

    z_np = atomic_numbers_from_boltz_batch(bundle.batch)
    n_real = int((z_np > 0).sum())
    atom_mask = bundle.atom_mask.to(device)
    valid_nck = {
        "s_inputs",
        "s_trunk",
        "s_atom",
        "feats",
        "multiplicity",
        "diffusion_conditioning",
    }
    network_condition_kwargs = {
        key: val for key, val in bundle.network_kwargs.items() if key in valid_nck
    }

    x_dirac = make_x_dirac(atom_mask, device=device)
    sigma_max = float(sde_cfg.get("sigma_max", 1.0))
    schedule = make_schedule(
        str(sde_cfg.get("schedule_type", "geometric")),
        sigma_max=sigma_max,
        sigma_min=sde_cfg.get("schedule_sigma_min"),
        **fdt_schedule_kwargs_from_mapping(sde_cfg),
    )

    symmetry = build_adjoint_symmetry_config(sde_cfg)
    control_adapter = maybe_build_control_adapter(sde_cfg, device)

    adapter_cfg = sde_cfg.get("control_adapter") or {}
    r_safe_ij = build_r_safe_matrix(
        z_np[:n_real],
        fraction=float(adapter_cfg.get("vdw_envelope_fraction", 0.4)),
        device=device,
    )
    n_padded = len(z_np)
    if n_real < n_padded:
        padded = torch.ones(n_padded, n_padded, device=device, dtype=r_safe_ij.dtype)
        padded[:n_real, :n_real] = r_safe_ij
        r_safe_ij = padded

    controller = BoltzAdjointController(
        boltz_diffusion=bundle.core.diffusion,
        schedule=schedule,
        control_adapter=control_adapter,
        tau=float(sde_cfg.get("tau", 1.0 / float(sde_cfg.get("beta_phys", 38.68)))),
        energy_fn=None,
        r_safe_ij=r_safe_ij,
        crash_guard_dist=float(adapter_cfg.get("crash_guard_dist", 0.01)),
        envelope_p=int(adapter_cfg.get("envelope_p", 2)),
        max_force_norm=float(sde_cfg.get("max_force_norm", 0.0)),
        karras_head_mode=str(sde_cfg.get("karras_head_mode", "boltz_y")),
        sigma_data=float(sde_cfg.get("sigma_data", 16.0)),
    ).to(device)
    controller.eval()
    controller.symmetry_config = symmetry

    n_sde_steps = resolve_n_sde_steps(rollout_cfg, sde_cfg)
    time_grid_scheme = str(
        rollout_cfg.get("time_grid_scheme", sde_cfg.get("time_grid_scheme", "uniform"))
    )
    rollout_sampler = str(
        rollout_cfg.get("sampler", sde_cfg.get("sampler", "edm_bridge"))
    )
    edm_rollout_cfg = edm_bridge_rollout_config_from_dict(rollout_cfg, sde_cfg=sde_cfg)
    tau = float(sde_cfg.get("tau", 1.0 / float(sde_cfg.get("beta_phys", 38.68))))

    return BoltzEvalSession(
        cfg=cfg,
        yaml_path=yaml_path,
        bundle=bundle,
        controller=controller,
        schedule=schedule,
        x_dirac=x_dirac,
        atom_mask=atom_mask,
        z_np=z_np,
        n_real=n_real,
        device=device,
        network_condition_kwargs=network_condition_kwargs,
        symmetry=symmetry,
        recycling_steps=recycling_steps,
        n_sde_steps=n_sde_steps,
        time_grid_scheme=time_grid_scheme,
        rollout_sampler=rollout_sampler,
        edm_rollout_cfg=edm_rollout_cfg,
        sigma_max=sigma_max,
        tau=tau,
        cache=cache,
    )


def build_adjoint_inference_session(
    yaml: Path | str,
    *,
    out_dir: Path,
    device: torch.device | str,
    cache: Path | None = None,
    boltz_yaml_override: Path | None = None,
    cfg: dict[str, Any] | None = None,
) -> BoltzEvalSession:
    """Alias for :func:`build_boltz_eval_session` (ported eval scripts)."""
    return build_boltz_eval_session(
        yaml,
        out_dir=out_dir,
        device=device,
        cache=cache,
        boltz_yaml_override=boltz_yaml_override,
        cfg=cfg,
    )


def load_adjoint_checkpoint(
    session: BoltzEvalSession,
    checkpoint_path: Path | str,
    *,
    load_full_boltz: bool = True,
    strict: bool = False,
    use_ema: bool = False,
) -> dict[str, Any]:
    """Checkpoint loading is not supported in standalone v1 (pretrained Boltz-2 only)."""
    del session, load_full_boltz, strict, use_ema
    path = Path(checkpoint_path).expanduser().resolve()
    raise NotImplementedError(
        f"Checkpoint loading is disabled in tps-cofolding v1 (pretrained Boltz-2 only). "
        f"Refusing to load {path}. Use --kernel boltz without --checkpoint."
    )
