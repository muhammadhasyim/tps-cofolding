"""The Boltz-2 session of a sampling run: the loaded model with its conditioning, and what the sampler reads from it."""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tps_cofolding.campaign import files as campaign_files
from tps_cofolding.campaign.load import load_yaml
from tps_cofolding.diffusion.seeds import seed_all

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_N_SDE_STEPS",
    "Boltz2Session",
    "build_boltz2_session",
    "resolve_n_sde_steps",
]

DEFAULT_N_SDE_STEPS = 64


@dataclasses.dataclass
class Boltz2Session:
    """Pretrained Boltz-2 on one input, ready for the sampling kernels.

    ``bundle`` is the :class:`~tps_cofolding.backends.boltz2.inference.BoltzInferenceBundle`
    (model, sampler core, batch, conditioning); the other fields are read off it or off the
    run definition ``cfg``.
    """

    cfg: dict[str, Any]
    yaml_path: Path
    bundle: Any
    atom_mask: torch.Tensor
    z_np: np.ndarray
    n_real: int
    device: torch.device
    network_condition_kwargs: dict[str, Any]
    recycling_steps: int
    n_sde_steps: int
    cache: Path | None = None


def _coerce_n_sde_steps(value: Any) -> int | None:
    """Return an integer step count, or ``None`` when the value is absent/blank."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        return int(text)
    return int(value)


def resolve_n_sde_steps(
    rollout_cfg: dict[str, Any] | None,
    sde_cfg: dict[str, Any] | None,
) -> int:
    """Return the number of integration steps of a rollout.

    ``rollout.n_sde_steps`` takes precedence over ``adjoint_sde.n_sde_steps``.  Default: ``64``.
    """
    rc = dict(rollout_cfg or {})
    sc = dict(sde_cfg or {})
    rollout_steps = _coerce_n_sde_steps(rc.get("n_sde_steps"))
    sde_steps = _coerce_n_sde_steps(sc.get("n_sde_steps"))
    if rollout_steps is not None and sde_steps is not None:
        if rollout_steps != sde_steps:
            logger.warning(
                "adjoint_sde.n_sde_steps=%s differs from rollout.n_sde_steps=%s; "
                "using the rollout value",
                sde_steps,
                rollout_steps,
            )
    steps = rollout_steps if rollout_steps is not None else sde_steps
    if steps is None:
        steps = DEFAULT_N_SDE_STEPS
    return steps


def _resolve_boltz_yaml(
    sys_cfg: dict[str, Any],
    campaign_yaml: Path,
    boltz_yaml_override: Path | None,
) -> Path:
    if boltz_yaml_override is not None:
        return campaign_files.existing_path(
            boltz_yaml_override, key="boltz_yaml_override", campaign_file=campaign_yaml
        ).resolve()
    raw = sys_cfg.get("boltz_yaml")
    if raw is None:
        raise KeyError("system.boltz_yaml is required")
    return campaign_files.existing_path(raw, key="system.boltz_yaml", campaign_file=campaign_yaml).resolve()


def _resolve_boltz_prep_dir(
    sys_cfg: dict[str, Any],
    campaign_yaml: Path,
    out_dir: Path,
) -> Path:
    raw = sys_cfg.get("boltz_prep_dir")
    if raw is None:
        return campaign_files.output_path(out_dir / "boltz_prep").resolve()
    # prepared inputs are read where they exist, and written under the explicit root or the working directory
    return campaign_files.candidate_path(raw, campaign_file=campaign_yaml).resolve()


def _refuse_unsupported_settings(cfg: dict[str, Any]) -> None:
    """Raise for the settings of the training code, which this release does not contain."""
    sys_cfg = cfg.get("system") or {}
    for key in ("denoiser_variant", "boltz_ipa_endpoint"):
        value = sys_cfg.get(key)
        if value is not None and value is not False:
            raise ValueError(
                f"system.{key} is not supported: this release samples the pretrained Boltz-2 "
                "score model only; remove the key"
            )
    for section in ("adjoint_sde", "bridge_matching"):
        sde_cfg = cfg.get(section) or {}
        if str(sde_cfg.get("training_mode", "") or "").strip():
            raise ValueError(
                f"{section}.training_mode is not supported: this release contains no training "
                "code; remove the key"
            )
        adapter_cfg = sde_cfg.get("control_adapter")
        if adapter_cfg is None:
            continue
        enabled = bool(adapter_cfg.get("enabled", False))
        if str(sde_cfg.get("ram_loss_mode", "")).lower() == "endpoint_adjoint":
            enabled = bool(adapter_cfg.get("enabled", True))
        if enabled:
            raise ValueError(
                f"{section}.control_adapter is not supported: this release contains no trained "
                "control adapter; remove the block or set enabled: false"
            )


def build_boltz2_session(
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
) -> Boltz2Session:
    """Load pretrained Boltz-2 on the input a run definition names and return its session.

    ``yaml`` is the run definition (``cfg`` overrides its content); ``system.boltz_yaml`` in it,
    or ``boltz_yaml_override``, names the Boltz-2 input.  ``multiplicity`` is the number of
    walkers batched into one rollout and wins over ``system.tps_walkers``.  The weights are read
    from ``cache``, else ``system.boltz_cache``, else ``BOLTZ_CACHE``, else ``~/.boltz``.  Relative
    paths follow :mod:`tps_cofolding.campaign.files`.
    """
    from tps_cofolding.backends.boltz2.cache_dir import boltz_cache_dir
    from tps_cofolding.backends.boltz2.inference import build_boltz_inference_session
    from tps_cofolding.backends.boltz2.network_kwargs import atomic_numbers_from_boltz_batch
    from tps_cofolding.backends.boltz2.runtime_env import configure_runtime_defaults

    yaml_path = Path(yaml).expanduser().resolve()
    if cfg is None:
        cfg = load_yaml(yaml_path)
    _refuse_unsupported_settings(cfg)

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

    boltz_yaml_path = _resolve_boltz_yaml(sys_cfg, yaml_path, boltz_yaml_override)
    if cache is None and sys_cfg.get("boltz_cache"):
        cache = campaign_files.candidate_path(sys_cfg["boltz_cache"], campaign_file=yaml_path)
    cache = boltz_cache_dir(cache)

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
    from tps_cofolding.backends.boltz2.all_atom_mode import (
        boltz_all_atom_enabled,
        boltz_inference_needs_all_atom_extension,
    )

    boltz_all_atom = boltz_all_atom_enabled(cfg)
    extend_all_atom = boltz_inference_needs_all_atom_extension(cfg)
    from tps_cofolding.backends.boltz2.properties import normalize_boltz_method

    boltz_method = normalize_boltz_method(sys_cfg.get("boltz_method"))
    use_potentials = bool(sys_cfg.get("boltz_use_potentials", False))
    if use_potentials:
        logger.warning(
            "system.boltz_use_potentials=True enabled on Boltz-2 model; note that reverse-diffusion TPS "
            "rollouts remain unsteered so path-space reweighting to p_theta(x) stays exact",
        )
    extra_inference_kwargs: dict[str, Any] = {}
    if boltz_method is not None:
        extra_inference_kwargs["override_method"] = boltz_method
    if use_potentials:
        extra_inference_kwargs["use_potentials"] = True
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
        boltz_all_atom=boltz_all_atom,
        extend_all_atom=extend_all_atom,
        use_msa_server=bool(sys_cfg.get("use_msa_server", False)),
        msa_server_url=str(sys_cfg.get("msa_server_url", "https://api.colabfold.com")),
        multiplicity=tps_walkers,
        feats_perturbation=feats_perturbation,
        z_affine_fn=z_affine_fn,
        ccd_cif_path=(
            campaign_files.existing_path(
                sys_cfg["ccd_components"], key="system.ccd_components", campaign_file=yaml_path,
            )
            if sys_cfg.get("ccd_components")
            else None
        ),
        **extra_inference_kwargs,
    )
    # The sampler never trains the score network.
    bundle.core.diffusion.eval()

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

    return Boltz2Session(
        cfg=cfg,
        yaml_path=yaml_path,
        bundle=bundle,
        atom_mask=atom_mask,
        z_np=z_np,
        n_real=n_real,
        device=device,
        network_condition_kwargs=network_condition_kwargs,
        recycling_steps=recycling_steps,
        n_sde_steps=resolve_n_sde_steps(rollout_cfg, sde_cfg),
        cache=cache,
    )
