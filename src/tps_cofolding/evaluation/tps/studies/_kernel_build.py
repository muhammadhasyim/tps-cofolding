"""Shared Boltz kernel and CV callback builders for TPS study drivers."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from tps_cofolding.backends.boltz.cv_factory import cv_names_require_topo_npz
from tps_cofolding.backends.boltz.reverse_sde_sampler import validate_tempering_bound
from tps_cofolding.evaluation.confidence_rescore import build_confidence_network_kwargs
from tps_cofolding.evaluation.tps.integrators import AF3_INTEGRATOR_ALIASES, INTEGRATOR_AF3
from tps_cofolding.evaluation.tps.kernel import TPSForwardKernel
from tps_cofolding.physics.bias.factory import BiasConfig, composite_cv_names_for_bias
from tps_cofolding.physics.bias.cv_registry import (
    ReferenceStateTensors,
    domain_cv_parts,
    is_rmsd_to_state_cv_name,
    make_gpu_cv_fn_from_specs,
    rmsd_to_state_from_cv_name,
)

BenchmarkName = Literal["torchmd", "trypsin", "mdd"]

__all__ = [
    "BenchmarkName",
    "build_live_boltz_kernel",
    "build_live_boltz_score_tempering_kernel",
    "build_live_decaf_score_tempering_kernel",
    "build_live_kernel_for_backend",
    "build_live_of3p_score_tempering_kernel",
    "build_live_protenix_score_tempering_kernel",
    "build_oneopes_study_cv_fn",
    "build_study_cv_fn_with_context",
    "resolve_backend_weight_checkpoint",
    "resolve_decaf_input_yaml",
    "resolve_schedule_power",
    "resolve_tempering_bounds",
]


def resolve_backend_weight_checkpoint(
    study: dict[str, Any],
    keys: Sequence[str],
) -> Path | None:
    """Return a model-weight path from ``study``, ignoring OneOPES resume dicts.

    Focused-paper YAMLs put the resume/checkpoint policy under ``study.checkpoint``
    as a dict. OF3p/Protenix builders historically treated that key as a weight
    path and crashed with ``Path(dict)``.
    """
    for key in keys:
        raw = study.get(key)
        if raw is None:
            continue
        if isinstance(raw, dict):
            # Generic study.checkpoint is the OneOPES resume policy block.
            if key == "checkpoint":
                continue
            raise TypeError(
                f"study.{key} weight checkpoint must be a path string, got dict"
            )
        if isinstance(raw, (str, Path)):
            return Path(raw)
        raise TypeError(
            f"study.{key} weight checkpoint must be a path string, got {type(raw)!r}"
        )
    return None


def resolve_schedule_power(
    campaign_cfg: dict[str, Any] | None,
    *,
    default: float = 2.0,
) -> float:
    """Return ``adjoint_sde.schedule_power``, else ``default`` (production gate).

    ``0`` ungates Heun/Euler score tempering on every interior churn step.
    Omitted campaigns keep the historical ``2.0`` ramp.
    """
    if campaign_cfg is None:
        return float(default)
    adjoint = campaign_cfg.get("adjoint_sde") or {}
    raw = adjoint.get("schedule_power")
    if raw is None:
        return float(default)
    value = float(raw)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(
            f"adjoint_sde.schedule_power must be finite and >= 0; got {raw!r}",
        )
    return value


def resolve_tilt_placement(campaign_cfg: dict[str, Any] | None) -> str:
    """Return ``adjoint_sde.tilt_placement``, else the exact ``innovation``.

    ``innovation`` passes the rung tilt through the stochastic-Heun predictor,
    which keeps path weights exact. ``legacy_corrector`` reproduces runs made
    before the placement was configurable; it is the only way to resume them.
    """
    from tps_cofolding.backends.boltz.stochastic_heun import normalize_tilt_placement

    adjoint = (campaign_cfg or {}).get("adjoint_sde") or {}
    return normalize_tilt_placement(adjoint.get("tilt_placement"))


_TEMPERING_GATE_KEYS = frozenset(
    {"kind", "sigma_off_below", "sigma_off_above", "taper_log_width"},
)
#: Legacy ramp knobs a band gate replaces. ``tempering_sigma_min`` in
#: particular means the opposite of a band floor (full tilt *below* it).
_LEGACY_RAMP_KEYS = ("schedule_power", "tempering_sigma_min")


def resolve_tempering_gate(campaign_cfg: dict[str, Any] | None) -> Any | None:
    """Return ``adjoint_sde.tempering_gate`` as a gate, or ``None`` for the legacy ramp.

    ``kind: band`` switches the tilt off below ``sigma_off_below`` and above
    ``sigma_off_above``. It cannot be combined with the legacy ramp knobs:
    mixing them would leave it unclear which of two opposite floors applies.
    """
    from tps_cofolding.backends.boltz.reverse_sde_sampler import (
        GATE_BAND,
        TemperingGate,
    )

    adjoint = (campaign_cfg or {}).get("adjoint_sde") or {}
    raw = adjoint.get("tempering_gate")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(
            f"adjoint_sde.tempering_gate must be a mapping; got {type(raw).__name__}",
        )
    unknown = sorted(set(raw) - _TEMPERING_GATE_KEYS)
    if unknown:
        raise ValueError(
            f"unknown adjoint_sde.tempering_gate keys {unknown}; "
            f"allowed {sorted(_TEMPERING_GATE_KEYS)}",
        )
    lo = raw.get("sigma_off_below")
    hi = raw.get("sigma_off_above")
    gate = TemperingGate(
        kind=str(raw.get("kind", GATE_BAND)).strip().lower(),
        sigma_off_below=float(lo) if lo is not None else None,
        sigma_off_above=float(hi) if hi is not None else None,
        taper_log_width=float(raw.get("taper_log_width", 0.0)),
    )
    if gate.kind == GATE_BAND:
        clash = [key for key in _LEGACY_RAMP_KEYS if adjoint.get(key) is not None]
        if clash:
            raise ValueError(
                f"adjoint_sde.tempering_gate kind=band replaces the legacy ramp; "
                f"remove adjoint_sde.{clash[0]}"
                + ("" if len(clash) == 1 else f" and adjoint_sde.{clash[1]}"),
            )
    return gate


def _sampler_objects(target: Any) -> list[Any]:
    """``target``, the kernel a layout wrapper holds, and the samplers inside them."""
    found: list[Any] = []
    for obj in (target, getattr(target, "inner", None)):
        if obj is None:
            continue
        found.append(obj)
        for attr in ("_sde", "_core"):
            sampler = getattr(obj, attr, None)
            if sampler is not None and sampler not in found:
                found.append(sampler)
    return found


def apply_tempering_gate(gate: Any | None, *targets: Any) -> None:
    """Hand ``gate`` to sampler cores, kernels, wrapped kernels and their samplers."""
    for target in targets:
        for obj in _sampler_objects(target):
            if hasattr(obj, "tempering_gate"):
                obj.tempering_gate = gate
            if hasattr(obj, "_tempering_gate"):
                obj._tempering_gate = gate


def refuse_unsupported_tempering(
    campaign_cfg: dict[str, Any] | None,
    *,
    backend: str,
) -> None:
    """Refuse tempering settings the sampler of ``backend`` does not read.

    Raises
    ------
    ValueError
        If the campaign sets ``adjoint_sde.tempering_gate`` or asks for the
        band-pass direction. Accepting them would record a gate that was never
        applied, or apply a band-pass amplitude along the drift direction.
    """
    adjoint = (campaign_cfg or {}).get("adjoint_sde") or {}
    if adjoint.get("tempering_gate") is not None:
        raise ValueError(
            f"adjoint_sde.tempering_gate is not applied by the {backend} sampler; "
            "remove it, or run the ladder on a backend that reads it",
        )
    if resolve_tempering_direction(campaign_cfg) != "drift":
        raise ValueError(
            f"adjoint_sde.tempering_direction: bandpass is not available on the "
            f"{backend} sampler",
        )


def resolve_tempering_direction(
    campaign_cfg: dict[str, Any] | None, *, integrator: str | None = None,
) -> str:
    """``adjoint_sde.tempering_direction`` for the sampler in use.

    Algorithm 18 (``af3``) tilts along ``prefix_velocity`` (default) or
    ``pre_noise_score``; the reverse-SDE kernels along ``drift`` (default) or
    ``bandpass``. A direction of the other family is refused: it names a
    quantity the sampler does not compute.
    """
    from tps_cofolding.backends.af3.step import AF3_TILT_DIRECTIONS, normalize_af3_direction
    from tps_cofolding.backends.boltz.stochastic_heun import TILT_DIRECTIONS, normalize_tilt_direction

    adjoint = (campaign_cfg or {}).get("adjoint_sde") or {}
    raw = adjoint.get("tempering_direction")
    name = None if raw is None else str(raw).strip().lower()
    if integrator == INTEGRATOR_AF3:
        if name in TILT_DIRECTIONS:
            raise ValueError(
                f"tempering_direction {raw!r} belongs to the reverse-SDE kernels; on "
                f"Algorithm 18 use one of {sorted(AF3_TILT_DIRECTIONS)}",
            )
        return normalize_af3_direction(name)
    if name in AF3_TILT_DIRECTIONS:
        raise ValueError(
            f"tempering_direction {raw!r} belongs to Algorithm 18 (rollout.integrator: af3); "
            f"the {integrator or 'reverse-SDE'} kernel takes one of {sorted(TILT_DIRECTIONS)}",
        )
    return normalize_tilt_direction(name)


def apply_tempering_direction(direction: str, *targets: Any) -> None:
    """Hand the tilt direction to sampler cores, kernels, and wrapped kernels."""
    for target in targets:
        for obj in _sampler_objects(target):
            if hasattr(obj, "tempering_direction"):
                obj.tempering_direction = direction
            if hasattr(obj, "_tempering_direction"):
                obj._tempering_direction = direction


def _gate_record(gate: Any | None) -> dict[str, Any] | None:
    return None if gate is None else gate.canonical_dict()


def campaign_has_tempered_rungs(campaign_cfg: dict[str, Any] | None) -> bool:
    """Whether any rung of ``replicas.configs`` moves the sampler off the base law."""
    block = (campaign_cfg or {}).get("replicas") or {}
    configs = block.get("configs", block.get("replicas")) or []
    for item in configs:
        for key in ("score_scale", "noise_scale", "beta_scale"):
            value = (item or {}).get(key)
            if value is not None and abs(float(value) - 1.0) > 1e-15:
                return True
    return False


def resolve_pcn_noise_frame(campaign_cfg: dict[str, Any] | None) -> str:
    """Return ``study.pcn.noise_frame``, else ``holder``."""
    from tps_cofolding.evaluation.tps.pcn import NOISE_FRAME_HOLDER, normalize_noise_frame

    block = ((campaign_cfg or {}).get("study") or {}).get("pcn") or {}
    if "noise_frame" not in block:
        return NOISE_FRAME_HOLDER
    return normalize_noise_frame(block["noise_frame"])


def effective_pcn_noise_frame(
    campaign_cfg: dict[str, Any] | None,
    *,
    tilt_placement: str | None = None,
) -> str:
    """Frame stored noise is refreshed in, as the run will actually do it.

    ``holder`` only for a tempered ladder that asks for it; a ladder whose
    rungs all sample the base law has nothing to convert. This is the value
    that enters the checkpoint fingerprint.

    Raises
    ------
    ValueError
        For a tempered ladder under ``tilt_placement: legacy_corrector`` with
        the holder frame: there the Heun map depends on the rung, so noise
        converted to another rung does not reproduce the path.
    """
    from tps_cofolding.backends.boltz.stochastic_heun import TILT_PLACEMENT_LEGACY
    from tps_cofolding.evaluation.tps.pcn import NOISE_FRAME_HOLDER, NOISE_FRAME_STORED

    frame = resolve_pcn_noise_frame(campaign_cfg)
    if not campaign_has_tempered_rungs(campaign_cfg) or frame == NOISE_FRAME_STORED:
        return NOISE_FRAME_STORED
    if tilt_placement == TILT_PLACEMENT_LEGACY:
        raise ValueError(
            "adjoint_sde.tilt_placement: legacy_corrector cannot refresh stored noise "
            "in the holder rung's frame, because its Heun step depends on the rung. "
            "Set study.pcn.noise_frame: stored to run the ladder as it ran before "
            "the setting existed.",
        )
    return NOISE_FRAME_HOLDER


def enable_tilt_recording(campaign_cfg: dict[str, Any] | None, *targets: Any) -> bool:
    """Record per-step tilt directions on ``targets`` when pCN will need them.

    A path that a swap moves to another rung has to be re-standardized before
    pCN refreshes its noise, and that needs the direction each step was drawn
    against. The directions cost one more trajectory-sized tensor per path, so
    they are recorded only for a tempered ladder whose
    ``study.pcn.noise_frame`` is ``holder``. Without them
    :func:`~tps_cofolding.evaluation.tps.pcn.rung_base_draws` returns the
    noise as stored.

    ``targets`` may be sampler cores, kernels, or layout wrappers holding the
    kernel as ``inner``; ``None`` entries are skipped.
    """
    from tps_cofolding.evaluation.tps.pcn import NOISE_FRAME_HOLDER

    record = (
        campaign_has_tempered_rungs(campaign_cfg)
        and resolve_pcn_noise_frame(campaign_cfg) == NOISE_FRAME_HOLDER
    )
    shifts = campaign_has_shifted_rungs(campaign_cfg)
    for target in targets:
        for obj in _sampler_objects(target):
            if hasattr(obj, "record_tilt_direction"):
                obj.record_tilt_direction = record
            if hasattr(obj, "_record_tilt_direction"):
                obj._record_tilt_direction = record
            # Algorithm 18 cores build a direction only when some rung shifts along it.
            if hasattr(obj, "always_direction"):
                obj.always_direction = bool(shifts)
    return record


def campaign_has_shifted_rungs(campaign_cfg: dict[str, Any] | None) -> bool:
    """Whether any rung of ``replicas.configs`` has a non-zero mean shift ``c^2 gamma - 1``.

    A ``noise`` or ``thermal`` (Algorithm 18) rung scales the noise without a
    shift; only such ladders can skip the tilt direction.
    """
    from tps_cofolding.evaluation.tps.replica_config import replica_configs_from_campaign
    from tps_cofolding.physics.tilt import drift_shift_scale

    try:
        configs = replica_configs_from_campaign(campaign_cfg or {})
    except Exception:  # noqa: BLE001 - a malformed block is reported by the real parser
        return campaign_has_tempered_rungs(campaign_cfg)
    for cfg in configs.replicas:
        gamma, c = cfg.tempering_params
        if abs(float(drift_shift_scale(score_scale=float(gamma), noise_scale=float(c)))) > 1e-15:
            return True
    return False


def resolve_tempering_bounds(
    campaign_cfg: dict[str, Any] | None,
) -> tuple[float | None, float | None]:
    """Return the ``(ceiling, floor)`` ramp overrides from ``adjoint_sde``.

    Reads ``sigma_max`` (historical key for the ramp ceiling, where ``c`` hits 0)
    and ``tempering_sigma_min`` (the floor, where ``c`` hits 1). The floor gets a
    distinct name because ``adjoint_sde.schedule_sigma_min`` already means
    something else entirely -- it truncates the *schedule* (``sigma_min_stop``)
    rather than shaping the ramp -- and conflating the two would silently change
    which sigmas the sampler visits.

    Returns ``(None, None)`` when neither key is present, which keeps the ramp
    pinned to the native schedule bounds.
    """
    if campaign_cfg is None:
        return None, None
    adjoint = campaign_cfg.get("adjoint_sde") or {}
    ceiling = adjoint.get("sigma_max")
    floor = adjoint.get("tempering_sigma_min")
    return (
        float(ceiling) if ceiling is not None else None,
        float(floor) if floor is not None else None,
    )


def build_live_kernel_for_backend(
    campaign_cfg: dict[str, Any],
    *,
    yaml_path: Path,
    device: str,
    backend: str = "boltz2",
    n_sde_steps: int | None = None,
    multiplicity: int = 1,
    seed: int | None = None,
    score_tempering: bool = False,
    schedule_power: float = 2.0,
    model_id: str | None = None,
) -> tuple[TPSForwardKernel, dict[str, Any]]:
    """Dispatch TPS kernel construction by backend name."""
    from tps_cofolding.evaluation.tps.backend_setup import resolve_cli_backend

    schedule_power = resolve_schedule_power(campaign_cfg, default=schedule_power)
    name = resolve_cli_backend(backend=backend)
    if name == "boltz2":
        if score_tempering:
            return build_live_boltz_score_tempering_kernel(
                campaign_cfg,
                yaml_path=yaml_path,
                device=device,
                n_sde_steps=n_sde_steps,
                multiplicity=multiplicity,
                seed=seed,
                schedule_power=schedule_power,
                model_id=model_id,
            )
        return build_live_boltz_kernel(
            campaign_cfg,
            yaml_path=yaml_path,
            device=device,
            n_sde_steps=n_sde_steps,
            multiplicity=multiplicity,
            seed=seed,
        )
    if name == "decaf_boltz1":
        return build_live_decaf_score_tempering_kernel(
            campaign_cfg,
            yaml_path=yaml_path,
            device=device,
            n_sde_steps=n_sde_steps,
            multiplicity=multiplicity,
            schedule_power=schedule_power,
        )
    if name == "protenix":
        return build_live_protenix_score_tempering_kernel(
            campaign_cfg,
            yaml_path=yaml_path,
            device=device,
            n_sde_steps=n_sde_steps,
            multiplicity=multiplicity,
            schedule_power=schedule_power,
        )
    if name == "of3p":
        return build_live_of3p_score_tempering_kernel(
            campaign_cfg,
            yaml_path=yaml_path,
            device=device,
            n_sde_steps=n_sde_steps,
            multiplicity=multiplicity,
            schedule_power=schedule_power,
            model_id=model_id,
        )
    raise NotImplementedError(
        f"Campaign-driven live kernel for backend={name!r} is not wired yet. "
        "See docs/multimodel/BACKENDS.md."
    )


def _boltz_keys_from_campaign(campaign_cfg: dict[str, Any]) -> list[tuple[str, int, str]] | None:
    """Boltz atom-key inventory for layout remapping.

    Precedence: explicit ``study/system.boltz_atom_keys``, else keys loaded from
    ``study.topo_npz`` (or resolved prep structure). Returns ``None`` only when
    neither source is available.
    """
    study = campaign_cfg.get("study") or {}
    keys = study.get("boltz_atom_keys") or (campaign_cfg.get("system") or {}).get(
        "boltz_atom_keys"
    )
    if keys is not None:
        return [(str(c), int(r), str(a).upper()) for c, r, a in keys]
    try:
        topo_npz = _resolve_topo_npz(campaign_cfg)
    except ValueError:
        return None
    if not topo_npz.is_file():
        return None
    from tps_cofolding.io.all_atom_topology import boltz_atom_keys_from_topo_npz

    try:
        return boltz_atom_keys_from_topo_npz(topo_npz)
    except RuntimeError:
        return None


def _resolved_n_steps(
    campaign_cfg: dict[str, Any],
    *,
    n_sde_steps: int | None,
    default: int,
) -> int:
    sys_cfg = campaign_cfg.get("system") or {}
    diffusion_steps = int(sys_cfg.get("diffusion_steps", default))
    if n_sde_steps is not None:
        return int(n_sde_steps)
    return diffusion_steps


def resolve_decaf_input_yaml(campaign_cfg: dict[str, Any], yaml_path: Path) -> Path:
    """Return the Boltz sequence YAML for DeCAF, not the OneOPES campaign YAML.

    Campaign studies put sequences under ``system.boltz_yaml``. Passing the
    campaign path into DeCAF's parser raises ``KeyError: 'sequences'`` and an
    empty dataloader (``StopIteration``).
    """
    from tps_cofolding.paths import repo_root

    system = campaign_cfg.get("system") or {}
    boltz_yaml = system.get("boltz_yaml")
    if boltz_yaml:
        path = Path(str(boltz_yaml))
        if not path.is_absolute():
            path = repo_root() / path
        return path
    # Backward-compatible: some callers already pass a Boltz sequence YAML.
    return Path(yaml_path)


def _resolve_decaf_boltz_run_dir(campaign_cfg: dict[str, Any], yaml_path: Path) -> Path:
    """Resolve DeCAF Boltz-1 preprocessing dir (never reuse Boltz-2 prep caches)."""
    study = campaign_cfg.get("study") or {}
    explicit = study.get("decaf_run_dir")
    if explicit:
        return Path(str(explicit))
    system = campaign_cfg.get("system") or {}
    prep_dir = system.get("boltz_prep_dir")
    input_yaml = resolve_decaf_input_yaml(campaign_cfg, yaml_path)
    stem = input_yaml.stem
    if prep_dir:
        return Path(str(prep_dir)) / f"decaf_boltz_prep_{stem}"
    return Path(f"outputs/decaf_boltz_prep_{stem}")


def build_live_decaf_score_tempering_kernel(
    campaign_cfg: dict[str, Any],
    *,
    yaml_path: Path,
    device: str,
    n_sde_steps: int | None = None,
    multiplicity: int = 1,
    schedule_power: float = 2.0,
) -> tuple[TPSForwardKernel, dict[str, Any]]:
    """Build a native DeCAF SDE kernel with churn-style score tempering."""
    from tps_cofolding.backends.cache_paths import default_decaf_cache
    from tps_cofolding.backends.decaf.kernel import DeCAFKernel
    from tps_cofolding.backends.decaf.session import build_decaf_session

    study = campaign_cfg.get("study") or {}
    cache = Path(study.get("decaf_cache", default_decaf_cache()))
    input_yaml = resolve_decaf_input_yaml(campaign_cfg, yaml_path)
    run_dir = _resolve_decaf_boltz_run_dir(campaign_cfg, yaml_path)
    ckpt_raw = study.get("decaf_checkpoint")
    ckpt_path = Path(str(ckpt_raw)) if ckpt_raw else None
    resolved_steps = _resolved_n_steps(
        campaign_cfg, n_sde_steps=n_sde_steps, default=10
    )
    system = campaign_cfg.get("system") or {}
    # DeCAF Boltz-1 prep fails without MSA unless the server (or empty MSA) is enabled.
    use_msa_server = bool(system.get("use_msa_server", True))
    session = build_decaf_session(
        yaml_path=input_yaml,
        cache=cache,
        boltz_run_dir=run_dir,
        device=torch.device(device),
        checkpoint=ckpt_path,
        num_sampling_steps=resolved_steps,
        multiplicity=multiplicity,
        use_msa_server=use_msa_server,
    )
    boltz_keys = _boltz_keys_from_campaign(campaign_cfg) or session.boltz_atom_keys
    if boltz_keys is not None:
        session.boltz_atom_keys = list(boltz_keys)
    refuse_unsupported_tempering(campaign_cfg, backend="decaf")
    decaf_session = session.session
    decaf_session.use_reverse_sde = False
    session.use_reverse_sde = False
    decaf_session.core.use_sde = True
    kernel = DeCAFKernel(decaf_session, n_steps=resolved_steps)
    kernel._schedule_power = float(schedule_power)  # type: ignore[attr-defined]
    context = {
        "session": session,
        "integrator": "decaf_sde",
        "n_sde_steps": resolved_steps,
        "schedule_power": float(schedule_power),
        "model_id": "decaf",
        "backend": "decaf_boltz1",
    }
    return kernel, context


def _matrix_input_candidates(
    campaign_cfg: dict[str, Any],
    *,
    yaml_path: Path,
    kind: Literal["of3p_queries", "protenix_inputs"],
) -> list[Path]:
    """Candidate JSON paths under ``data/{kind}/{group}/{tid}.json``."""
    from tps_cofolding.paths import repo_root

    study = campaign_cfg.get("study") or {}
    system = campaign_cfg.get("system") or {}
    tid = str(
        study.get("target_id")
        or system.get("target")
        or yaml_path.stem
    )
    group = str(study.get("target_group") or system.get("group") or "")
    root = repo_root()
    candidates: list[Path] = []
    if group:
        candidates.append(root / "data" / kind / group / f"{tid}.json")
    for sub in ("pilot", "hero", "mdd", "confornets"):
        candidates.append(root / "data" / kind / sub / f"{tid}.json")
    return candidates


def _resolve_protenix_json(campaign_cfg: dict[str, Any], yaml_path: Path) -> Path:
    """Resolve Protenix JSON from study CLI flag or matrix layout (never YAML)."""
    study = campaign_cfg.get("study") or {}
    explicit = study.get("protenix_json")
    if explicit:
        path = Path(str(explicit))
        if not path.is_file():
            raise FileNotFoundError(f"protenix_json not found: {path}")
        return path
    for cand in _matrix_input_candidates(
        campaign_cfg, yaml_path=yaml_path, kind="protenix_inputs"
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "Protenix JSON not found; pass --protenix-json or place under "
        "data/protenix_inputs/{group}/{target_id}.json"
    )


def _require_layout_from_study(study: dict[str, Any]) -> bool:
    """Default True for non-Boltz kernels; honor explicit study.strict_layout."""
    if "strict_layout" in study:
        return bool(study["strict_layout"])
    return True


def build_live_protenix_score_tempering_kernel(
    campaign_cfg: dict[str, Any],
    *,
    yaml_path: Path,
    device: str,
    n_sde_steps: int | None = None,
    multiplicity: int = 1,
    schedule_power: float = 2.0,
) -> tuple[TPSForwardKernel, dict[str, Any]]:
    """Build a Protenix reverse-SDE score-tempering kernel."""
    from tps_cofolding.backends.cache_paths import default_protenix_checkpoint
    from tps_cofolding.backends.factory import build_tps_kernel_from_session
    from tps_cofolding.backends.protenix.session import build_protenix_session

    study = campaign_cfg.get("study") or {}
    input_path = _resolve_protenix_json(campaign_cfg, yaml_path)
    ckpt_path = resolve_backend_weight_checkpoint(
        study, ("protenix_checkpoint", "checkpoint")
    ) or default_protenix_checkpoint(
        model_name=str(
            study.get("protenix_model_name", "protenix_base_default_v1.0.0")
        )
    )
    resolved_steps = _resolved_n_steps(
        campaign_cfg, n_sde_steps=n_sde_steps, default=32
    )
    cfg = {
        "use_reverse_sde": True,
        "boltz_atom_keys": _boltz_keys_from_campaign(campaign_cfg),
        "model_name": study.get("protenix_model_name", "protenix_base_default_v1.0.0"),
    }
    session = build_protenix_session(
        input_path,
        checkpoint=ckpt_path,
        device=device,
        num_sampling_steps=resolved_steps,
        multiplicity=multiplicity,
        cfg=cfg,
    )
    kernel = build_tps_kernel_from_session(
        session,
        "protenix",
        n_sde_steps=resolved_steps,
        boltz_atom_keys=cfg.get("boltz_atom_keys"),
        require_layout=_require_layout_from_study(study),
    )
    if hasattr(kernel, "_schedule_power"):
        kernel._schedule_power = float(schedule_power)  # type: ignore[attr-defined]
    if hasattr(getattr(kernel, "inner", None), "_schedule_power"):
        kernel.inner._schedule_power = float(schedule_power)  # type: ignore[attr-defined]
    enable_tilt_recording(campaign_cfg, kernel)
    tempering_gate = resolve_tempering_gate(campaign_cfg)
    apply_tempering_gate(tempering_gate, kernel)
    tempering_direction = resolve_tempering_direction(campaign_cfg)
    apply_tempering_direction(tempering_direction, kernel)
    context = {
        "session": session,
        "integrator": "reverse_sde_euler",
        "n_sde_steps": resolved_steps,
        "schedule_power": float(schedule_power),
        "tempering_gate": _gate_record(tempering_gate),
        "tempering_direction": tempering_direction,
        "pcn_noise_frame": effective_pcn_noise_frame(campaign_cfg),
        "model_id": "protenix",
        "backend": "protenix",
    }
    return kernel, context


#: OF3p only ships the VE reverse-SDE Euler kernel. ``euler`` /
#: ``reverse_sde`` are the aliases the Boltz builder accepts for the same
#: integrator, kept here so one campaign YAML can name either backend.
OF3P_LEGACY_REVERSE_SDE_ALIASES = frozenset({"euler", "reverse_sde", "reverse_sde_euler"})
OF3P_SUPPORTED_INTEGRATORS = OF3P_LEGACY_REVERSE_SDE_ALIASES | AF3_INTEGRATOR_ALIASES


def resolve_of3p_integrator(campaign_cfg: dict[str, Any]) -> str:
    """The campaign's integrator on the OF3p path: ``af3`` (default) or the legacy reverse SDE.

    Reads ``rollout.integrator``, then ``system.integrator``, then
    ``study.integrator``. Algorithm 18 (``af3``) is OpenFold3's own sampler
    and the one every arm of the study runs; ``reverse_sde_euler`` and its
    aliases keep the VE Euler–Maruyama kernel of earlier OF3p runs. Stochastic
    Heun exists only on the Boltz core and is refused here.
    """
    study = campaign_cfg.get("study") or {}
    sys_cfg = campaign_cfg.get("system") or {}
    rollout = campaign_cfg.get("rollout") or {}
    requested = (
        rollout.get("integrator")
        or sys_cfg.get("integrator")
        or study.get("integrator")
    )
    if requested is None:
        return INTEGRATOR_AF3
    name = str(requested).strip().lower()
    if name in AF3_INTEGRATOR_ALIASES:
        return INTEGRATOR_AF3
    if name not in OF3P_LEGACY_REVERSE_SDE_ALIASES:
        raise ValueError(
            f"integrator {name!r} is not available on the OF3p backend; "
            f"supported: {sorted(OF3P_SUPPORTED_INTEGRATORS)}. OF3p samples "
            "with Algorithm 18 (af3) or the legacy VE reverse-SDE Euler; "
            "stochastic Heun exists only on the Boltz core.",
        )
    return "reverse_sde_euler"


def build_live_of3p_score_tempering_kernel(
    campaign_cfg: dict[str, Any],
    *,
    yaml_path: Path,
    device: str,
    n_sde_steps: int | None = None,
    multiplicity: int = 1,
    schedule_power: float = 2.0,
    model_id: str | None = None,
) -> tuple[TPSForwardKernel, dict[str, Any]]:
    """Build an OF3p reverse-SDE score-tempering kernel.

    ``model_id`` selects an OF3p-chassis perturbation (``of3p``, or a
    ConforNet variant registered with a real ``W``/``b`` pair-channel affine,
    e.g. ``of3p_confornet_tm0287v2``).

    Raises ``ValueError`` up front for an unsupported ``rollout.integrator``;
    see :func:`resolve_of3p_integrator`.
    """
    from tps_cofolding.backends.cache_paths import default_of3p_checkpoint
    from tps_cofolding.backends.factory import build_tps_kernel_from_session
    from tps_cofolding.backends.of3p.session import build_of3p_session

    # Before any query-JSON lookup or weight load: a rejected integrator
    # should cost nothing.
    integrator = resolve_of3p_integrator(campaign_cfg)

    study = campaign_cfg.get("study") or {}
    resolved_model = str(
        model_id
        or study.get("model_id")
        or (campaign_cfg.get("system") or {}).get("model_id")
        or "of3p"
    ).strip()
    confornet_ckpt = study.get("confornet_ckpt") or (campaign_cfg.get("system") or {}).get(
        "confornet_ckpt"
    )
    if confornet_ckpt is None and resolved_model != "of3p":
        from tps_cofolding.config.model_registry import get_model

        spec = get_model(resolved_model)
        if spec.confornet_ckpt is not None:
            confornet_ckpt = str(spec.confornet_ckpt)
    query_json = study.get("query_json") or study.get("of3p_query_json")
    if query_json is None:
        query_json = next(
            (
                p
                for p in _matrix_input_candidates(
                    campaign_cfg, yaml_path=yaml_path, kind="of3p_queries"
                )
                if p.is_file()
            ),
            None,
        )
    if query_json is None:
        raise FileNotFoundError(
            "OF3p query JSON not found; pass --query-json or place under "
            "data/of3p_queries/{group}/{target_id}.json"
        )
    query_json = Path(query_json)
    ckpt_path = resolve_backend_weight_checkpoint(
        study, ("of3p_checkpoint", "checkpoint")
    ) or default_of3p_checkpoint()
    resolved_steps = _resolved_n_steps(
        campaign_cfg, n_sde_steps=n_sde_steps, default=32
    )
    # ``system.boltz_compile`` and friends were previously ignored on the OF3p
    # path -- the flags were in the ConforNet YAMLs but nothing read them.
    from tps_cofolding.backends.of3p.denoiser_accel import OF3pAccelConfig

    accel_config = OF3pAccelConfig.from_campaign(campaign_cfg)
    cfg = {
        "use_reverse_sde": integrator != INTEGRATOR_AF3,
        "boltz_atom_keys": _boltz_keys_from_campaign(campaign_cfg),
        "num_recycles": int(study.get("num_recycles", 10)),
        "batch_cache_dir": study.get("of3p_batch_cache"),
        "confornet_ckpt": confornet_ckpt,
        "accel_config": accel_config,
    }
    session = build_of3p_session(
        query_json,
        checkpoint=ckpt_path,
        device=device,
        num_sampling_steps=resolved_steps,
        multiplicity=multiplicity,
        cfg=cfg,
    )
    kernel = build_tps_kernel_from_session(
        session,
        "of3p",
        n_sde_steps=resolved_steps,
        boltz_atom_keys=cfg.get("boltz_atom_keys"),
        require_layout=_require_layout_from_study(study),
    )
    # The ramp profile is per-campaign, not a constant: OF3p spans ~12.7 log-sigma
    # units against Boltz's 3.44, so the ``power=2`` default leaves ``c`` under 0.1
    # for the first half of the trajectory and the score rungs go near-degenerate.
    # ``adjoint_sde.sigma_max`` was already being set in the ConforNet YAMLs and
    # silently dropped here; ``tempering_sigma_min`` is the lever that lifts ``c``
    # over the bulk without flattening the high-sigma roll-off.
    # Resolved here as well as in ``build_live_kernel_for_backend`` so the three
    # ramp knobs are read from one place. Idempotent: the campaign value wins if
    # present, otherwise the caller's already-resolved value flows through.
    schedule_power = resolve_schedule_power(
        campaign_cfg, default=0.0 if integrator == INTEGRATOR_AF3 else schedule_power,
    )
    sigma_tempering_max, sigma_tempering_min = resolve_tempering_bounds(campaign_cfg)
    for target in (kernel, getattr(kernel, "inner", None)):
        if target is None:
            continue
        if hasattr(target, "_schedule_power"):
            target._schedule_power = float(schedule_power)
        if hasattr(target, "_sigma_tempering_max"):
            target._sigma_tempering_max = validate_tempering_bound(
                "adjoint_sde.sigma_max", sigma_tempering_max,
            )
        if hasattr(target, "_sigma_tempering_min"):
            target._sigma_tempering_min = validate_tempering_bound(
                "adjoint_sde.tempering_sigma_min", sigma_tempering_min,
            )
    enable_tilt_recording(campaign_cfg, kernel)
    tempering_gate = resolve_tempering_gate(campaign_cfg)
    apply_tempering_gate(tempering_gate, kernel)
    tempering_direction = resolve_tempering_direction(campaign_cfg, integrator=integrator)
    apply_tempering_direction(tempering_direction, kernel)
    # Read the live wrapper rather than the config: the cache can be requested
    # and still not built (e.g. a loader path that bypasses it).
    session_core = getattr(getattr(session, "bundle", None), "core", None) or getattr(
        session, "core", None,
    )
    live_accel = getattr(getattr(session_core, "denoise_net", None), "accel", None)
    context = {
        "session": session,
        "integrator": integrator,
        "n_sde_steps": resolved_steps,
        "schedule_power": float(schedule_power),
        "sigma_tempering_max": sigma_tempering_max,
        "sigma_tempering_min": sigma_tempering_min,
        "tempering_gate": _gate_record(tempering_gate),
        "tempering_direction": tempering_direction,
        "pcn_noise_frame": effective_pcn_noise_frame(campaign_cfg),
        "model_id": resolved_model,
        "backend": "of3p",
        "sampler_params": (
            session_core.af3_params.fingerprint_dict()
            if integrator == INTEGRATOR_AF3 and hasattr(session_core, "af3_params")
            else None
        ),
        "compile_model": bool(accel_config.compile_model),
        "compile_mode": str(accel_config.compile_mode),
        "compile_batch_pad": accel_config.compile_batch_pad,
        "inference_dtype": (
            str(accel_config.inference_dtype)
            if accel_config.inference_dtype is not None
            else None
        ),
        "denoiser_matmul_precision": str(accel_config.matmul_precision),
        "denoiser_cached_conditioning": (
            bool(live_accel.uses_cached_conditioning)
            if live_accel is not None
            else bool(accel_config.cache_conditioning)
        ),
    }
    return kernel, context


def _rmsd_to_state_names(cv_names: Sequence[str]) -> list[str]:
    """Return ordered unique state keys referenced by ``rmsd_to_*`` CV names."""
    out: list[str] = []
    for name in cv_names:
        key = str(name)
        if not is_rmsd_to_state_cv_name(key):
            continue
        state = rmsd_to_state_from_cv_name(key)
        if state not in out:
            out.append(state)
    return out


#: Atom names a ``reference_states[state].atoms`` selection stands for.
_REFERENCE_SELECTION_ATOMS: dict[str, frozenset[str] | None] = {
    "CA": frozenset({"CA"}),
    "BACKBONE": frozenset({"N", "CA", "C", "O"}),
    "HEAVY": None,
}


def _reference_state_selection_specs(
    campaign_cfg: dict[str, Any],
    cv_names: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """``align_residues`` / ``measure_residues`` / ``atoms`` per ``rmsd_to_*`` state.

    A state RMSD that superposes on the part of the protein that does not
    move and reads the part that does is written as::

        reference_states:
          dfg_in:
            native_x1_npz: ...
            align_residues: [[270, 520]]     # live residue numbers, inclusive
            measure_residues: [[404, 432]]
            atoms: CA                        # CA (default) | backbone | heavy
    """
    ref_block = (_study_block(campaign_cfg).get("reference_states") or {})
    out: dict[str, dict[str, Any]] = {}
    for state in _rmsd_to_state_names(cv_names):
        spec = ref_block.get(state) if isinstance(ref_block, dict) else None
        if not isinstance(spec, dict):
            continue
        align = spec.get("align_residues")
        measure = spec.get("measure_residues")
        if align is None and measure is None:
            continue
        if align is None or measure is None:
            raise ValueError(
                f"study.reference_states[{state!r}]: align_residues and measure_residues "
                "go together (superpose on one, read the other)",
            )
        atoms = str(spec.get("atoms", "CA")).upper()
        if atoms not in _REFERENCE_SELECTION_ATOMS:
            raise ValueError(
                f"study.reference_states[{state!r}].atoms must be one of "
                f"{sorted(_REFERENCE_SELECTION_ATOMS)}, got {atoms!r}",
            )
        out[state] = {
            "align_residues": [(int(a), int(b)) for a, b in align],
            "measure_residues": [(int(a), int(b)) for a, b in measure],
            "atoms": atoms,
            "chain": spec.get("chain"),
        }
    return out


def _selection_masks_from_atom_keys(
    spec: Mapping[str, Any],
    atom_keys: Sequence[tuple[str, int, str]],
    n_live: int,
    *,
    state: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(align_mask, measure_mask)`` over the live rows for one selection spec."""
    names = _REFERENCE_SELECTION_ATOMS[str(spec["atoms"])]
    chain = spec.get("chain")
    out = []
    for key in ("align_residues", "measure_residues"):
        mask = torch.zeros(n_live, dtype=torch.bool)
        for i, (c, resseq, atom) in enumerate(atom_keys[:n_live]):
            if chain is not None and str(c) != str(chain):
                continue
            atom_u = str(atom).upper()
            if names is not None and atom_u not in names:
                continue
            if atom_u.startswith("H"):
                continue
            if any(lo <= int(resseq) <= hi for lo, hi in spec[key]):
                mask[i] = True
        if int(mask.sum()) == 0:
            raise ValueError(
                f"study.reference_states[{state!r}].{key} {spec[key]} selects no "
                f"{spec['atoms']} atom of the live topology",
            )
        out.append(mask)
    return out[0], out[1]


def _coords_from_native_npz(path: Path) -> np.ndarray:
    coords, _mask, _source = _coords_and_mask_from_native_npz(path)
    return coords


def _reference_atom_mask_from_npz(
    coords: np.ndarray,
    atom_mask_np: np.ndarray | None,
) -> torch.Tensor | None:
    """Build a boolean atom mask for ``rmsd_to_state`` from cache metadata.

    An atom the reference builder could not place sits at the origin. Such a
    row is never a real atom, however few there are: the kinase references
    carry 31 of 3629, which added ~5 A to every reading while they were kept.
    """
    mask_bool = np.ones(coords.shape[0], dtype=bool)
    if atom_mask_np is not None:
        flat = np.asarray(atom_mask_np, dtype=np.float64).reshape(-1)
        if flat.shape[0] == coords.shape[0]:
            mask_bool &= flat > 0.5
    if coords.shape[0] > 0:
        mask_bool &= np.linalg.norm(coords, axis=1) >= 1.0
    if int(mask_bool.sum()) < int(mask_bool.size):
        return torch.as_tensor(mask_bool, dtype=torch.bool)
    return None


def _coords_and_mask_from_native_npz(
    path: Path,
) -> tuple[np.ndarray, torch.Tensor | None, str]:
    """Read a native cache as ``(coords, mask, x1_source)``.

    ``x1_source`` records which atom layout the coordinates are in, which is the
    only thing that distinguishes a reference occupying a prefix of the live
    layout from one compacted to a subset of atoms. See
    :data:`COMPACTED_REFERENCE_LAYOUTS`.
    """
    from tps_cofolding.data.native_targets.bm_target_pdb import load_x1_cache

    x1, atom_mask, _, provenance = load_x1_cache(path)
    arr = x1.detach().cpu().numpy()
    mask_np = atom_mask.detach().cpu().numpy()
    if arr.ndim == 3:
        arr = arr[0]
    if mask_np.ndim >= 2:
        mask_np = mask_np.reshape(-1)
    coords = np.asarray(arr, dtype=np.float64)
    mask_t = _reference_atom_mask_from_npz(coords, mask_np)
    return coords, mask_t, str((provenance or {}).get("x1_source", ""))


#: ``x1_source`` values whose coordinates were compacted to a subset of atoms
#: rather than left in a backend's atom layout. ``query_aligned_ca`` keeps only
#: the Cα atoms both reference structures resolve and then closes the gaps, so
#: its row order encodes neither the query's residue numbering nor any sampler's
#: atom order. Such a reference cannot be index-aligned against live
#: coordinates; see :func:`_pad_reference_state`.
COMPACTED_REFERENCE_LAYOUTS: frozenset[str] = frozenset({"query_aligned_ca"})

#: ``x1_source`` values holding one row per query residue, that residue's Cα.
#: These are compared against the live Cα atoms rather than the live rows, so
#: they are portable across backends; see :func:`_reference_state_atom_indices`.
CA_BY_RESIDUE_REFERENCE_LAYOUTS: frozenset[str] = frozenset({"query_ca_by_residue"})


def _load_reference_states(
    campaign_cfg: dict[str, Any],
    cv_names: Sequence[str],
) -> tuple[dict[str, ReferenceStateTensors], dict[str, str]]:
    """Load ``study.reference_states`` for dual-state ``rmsd_to_*`` bias CVs.

    Each entry may be:
    - a stem resolved under ``study.native_cache_dir`` as ``{stem}_native_x1.npz``
    - a mapping with ``native_x1_npz`` (absolute or repo-relative path) and optional
      ``region_atom_indices``

    Returns
    -------
    tuple
        ``(states, sources)``, where ``sources`` maps each state to the
        ``x1_source`` recorded in its cache (empty when it came from a path with
        no provenance). The layout has to travel with the coordinates because
        widening one is only valid for some layouts.
    """
    needed = _rmsd_to_state_names(cv_names)
    if not needed:
        return {}, {}

    study = _study_block(campaign_cfg)
    ref_block = study.get("reference_states")
    if not isinstance(ref_block, dict):
        raise ValueError(
            "rmsd_to_* CVs require study.reference_states: {state: stem|path-spec}",
        )

    from tps_cofolding.evaluation.mdd_fes import load_native_coords_angstrom
    from tps_cofolding.paths import repo_root

    missing = [state for state in needed if state not in ref_block]
    if missing:
        raise ValueError(
            "missing reference_states for rmsd_to_* CVs: "
            + ", ".join(repr(s) for s in missing),
        )

    root = repo_root()
    cache_dir = Path(str(study.get("native_cache_dir", "cache/bm_targets")))
    out: dict[str, ReferenceStateTensors] = {}
    sources: dict[str, str] = {}

    for state in needed:
        spec = ref_block[state]
        region: tuple[int, ...] | None = None
        coords: np.ndarray | None = None
        mask: torch.Tensor | None = None
        source = ""

        if isinstance(spec, str):
            raw = str(spec).strip()
            path = Path(raw)
            if not path.is_absolute():
                cand = root / path
                path = cand if cand.is_file() else path
            if path.suffix == ".npz" and path.is_file():
                coords, mask, source = _coords_and_mask_from_native_npz(path)
            else:
                from tps_cofolding.data.native_targets.bm_target_pool import resolve_bm_target_cache_path

                npz_path = resolve_bm_target_cache_path(root / cache_dir, raw)
                if npz_path.is_file():
                    coords, mask, source = _coords_and_mask_from_native_npz(npz_path)
                else:
                    coords = load_native_coords_angstrom(
                        raw,
                        cache_dir=cache_dir,
                        repo_root=root,
                    )
                    mask = _reference_atom_mask_from_npz(coords, None)
        elif isinstance(spec, dict):
            npz_raw = spec.get("native_x1_npz") or spec.get("path")
            if npz_raw is None:
                raise ValueError(
                    f"study.reference_states[{state!r}] must set native_x1_npz or path",
                )
            path = Path(str(npz_raw))
            if not path.is_absolute():
                path = root / path
            if not path.is_file():
                raise FileNotFoundError(path)
            coords, mask, source = _coords_and_mask_from_native_npz(path)
            region_raw = spec.get("region_atom_indices")
            if region_raw is not None:
                region = tuple(int(i) for i in region_raw)
        else:
            raise TypeError(
                f"study.reference_states[{state!r}] must be a stem string or mapping",
            )

        assert coords is not None
        if source in COMPACTED_REFERENCE_LAYOUTS:
            raise ValueError(
                f"study.reference_states[{state!r}] was built as {source!r}, which "
                "keeps only the atoms both reference structures resolve and then "
                f"closes the gaps. Its {int(coords.shape[0])} rows are therefore an "
                "arbitrary subset in an order no sampler reproduces. rmsd_to_state "
                "compares mobile row i against reference row i and never remaps "
                "atom keys, so this would return a finite but meaningless distance "
                "rather than fail. Rebuild the native pair in the sampler's own "
                "atom layout -- every ConforNet target with a usable two-state FES "
                "ships rcsb_heavy_aligned caches -- or extend the CV with an "
                "explicit atom-index map.",
            )
        ref_t = torch.as_tensor(coords, dtype=torch.float64)
        if region is not None:
            mask = torch.zeros(int(ref_t.shape[0]), dtype=torch.bool)
            mask[list(region)] = True
        out[state] = (ref_t, mask)
        sources[state] = source

    return out, sources


def build_live_boltz_kernel(
    campaign_cfg: dict[str, Any],
    *,
    yaml_path: Path,
    device: str,
    n_sde_steps: int | None = None,
    integrator: str | None = None,
    multiplicity: int = 1,
    seed: int | None = None,
) -> tuple[TPSForwardKernel, dict[str, Any]]:
    """Build the untempered Boltz kernel: Algorithm 18 through the shared step.

    The label written to the checkpoint is ``af3`` when the campaign asks for
    it (or names no integrator) and ``heun_churn`` when it names one of the
    Heun kernels: an untempered ladder always ran the churn branch, and that
    branch is Algorithm 18 with the pre-noise score direction.
    """
    from tps_cofolding.core.inference.boltz_eval_session import build_boltz_eval_session
    from tps_cofolding.evaluation.tps.boltz_heun_kernel import BoltzHeunKernel
    from tps_cofolding.evaluation.tps.integrators import (
        INTEGRATOR_HEUN_CHURN,
        resolve_campaign_integrator,
    )

    if integrator is None:
        integrator = resolve_campaign_integrator(campaign_cfg)
        if integrator != INTEGRATOR_AF3:
            integrator = INTEGRATOR_HEUN_CHURN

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
    core = session.bundle.core
    core.sampling_solver = "af3"
    core.always_direction = False
    if integrator == INTEGRATOR_AF3:
        apply_tempering_direction(resolve_tempering_direction(campaign_cfg, integrator=INTEGRATOR_AF3), core)
    kernel = BoltzHeunKernel(core, n_steps=resolved_steps, schedule_power=resolve_schedule_power(campaign_cfg, default=0.0))
    context = {
        "session": session,
        "integrator": integrator,
        "n_sde_steps": resolved_steps,
        "sampler_params": core.af3_params.fingerprint_dict(),
        "tempering_direction": core.tempering_direction,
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
    model_id: str | None = None,
) -> tuple[TPSForwardKernel, dict[str, Any]]:
    """Build a Boltz score-tempering kernel for OneOPES.

    Integrator selection (from ``rollout.integrator`` / ``system.integrator``):

    * ``euler`` / ``reverse_sde`` / ``reverse_sde_euler`` → :class:`BoltzReverseSDEKernel`
      (matches perturbation-ladder checkpoints written before the Heun migration).
    * ``heun`` / ``heun_churn`` → :class:`BoltzHeunKernel` with churn mean-shift.
    * ``stochastic_heun`` / ``heun_sde`` → :class:`BoltzHeunKernel` with
      ``sampling_solver="stochastic_heun"`` (prefix-measurable γ tilt).

    ``model_id`` selects a Boltz-chassis perturbation baked into the trunk
    (``boltz2``, ``shallow_msa_8``, ``afsample3_p0.2``, ``confornet_phi``, …).
    """
    from tps_cofolding.backends.conditioning import (
        ConforNetPhi,
        IdentityConditioning,
        perturbation_from_id,
    )
    from tps_cofolding.core.inference.boltz_eval_session import build_boltz_eval_session

    resolved_model = str(
        model_id
        or (campaign_cfg.get("study") or {}).get("model_id")
        or (campaign_cfg.get("system") or {}).get("model_id")
        or "boltz2"
    ).strip()
    study = campaign_cfg.get("study") or {}
    confornet_ckpt = study.get("confornet_ckpt") or (campaign_cfg.get("system") or {}).get(
        "confornet_ckpt"
    )
    allow_identity = bool(study.get("allow_confornet_identity", False))
    if resolved_model.startswith("confornet") and confornet_ckpt is None:
        from tps_cofolding.config.model_registry import ensure_default_confornet_ckpt

        confornet_ckpt = str(ensure_default_confornet_ckpt())
    perturbation = perturbation_from_id(
        resolved_model,
        confornet_ckpt=confornet_ckpt,
        allow_confornet_identity=allow_identity,
    )
    feats_perturbation = None
    z_affine_fn = None
    if not isinstance(perturbation, IdentityConditioning):
        # MSA-level perturbations must run before the trunk.
        if hasattr(perturbation, "perturb_feats") and not isinstance(
            perturbation, ConforNetPhi
        ):
            feats_perturbation = perturbation
        if isinstance(perturbation, ConforNetPhi):
            z_affine_fn = perturbation.apply_to_z

    session = build_boltz_eval_session(
        yaml_path,
        out_dir=Path("."),
        device=device,
        cfg=campaign_cfg,
        multiplicity=multiplicity,
        seed=seed,
        feats_perturbation=feats_perturbation,
        z_affine_fn=z_affine_fn,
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
    schedule_power = resolve_schedule_power(campaign_cfg, default=schedule_power)
    sigma_min_stop = adjoint.get("schedule_sigma_min")
    sigma_tempering_max, sigma_tempering_min = resolve_tempering_bounds(campaign_cfg)
    from tps_cofolding.evaluation.tps.integrators import (
        INTEGRATOR_HEUN_CHURN,
        INTEGRATOR_STOCHASTIC_HEUN,
        resolve_campaign_integrator,
    )

    integrator_name = resolve_campaign_integrator(campaign_cfg)
    use_af3 = integrator_name == INTEGRATOR_AF3
    use_karras_heun = integrator_name == INTEGRATOR_HEUN_CHURN
    use_stochastic_heun = integrator_name == INTEGRATOR_STOCHASTIC_HEUN

    tempering_gate = resolve_tempering_gate(campaign_cfg)
    apply_tempering_gate(tempering_gate, session.bundle.core)
    tempering_direction = resolve_tempering_direction(
        campaign_cfg, integrator=INTEGRATOR_AF3 if use_af3 else integrator_name,
    )
    apply_tempering_direction(tempering_direction, session.bundle.core)
    base_context = {
        "session": session,
        "n_sde_steps": resolved_steps,
        "schedule_power": float(schedule_power),
        "tempering_gate": _gate_record(tempering_gate),
        "tempering_direction": tempering_direction,
        "pcn_noise_frame": effective_pcn_noise_frame(campaign_cfg),
        "model_id": resolved_model,
        "conditioning_id": getattr(perturbation, "conditioning_id", resolved_model),
    }

    if use_af3:
        from tps_cofolding.evaluation.tps.boltz_heun_kernel import BoltzHeunKernel

        core = session.bundle.core
        core.sampling_solver = "af3"
        enable_tilt_recording(campaign_cfg, core)
        # Algorithm 18 has its own noise floor: no ramp unless the campaign asks.
        schedule_power = resolve_schedule_power(campaign_cfg, default=0.0)
        base_context["schedule_power"] = float(schedule_power)
        kernel = BoltzHeunKernel(core, n_steps=resolved_steps, schedule_power=float(schedule_power))
        base_context["integrator"] = INTEGRATOR_AF3
        base_context["sampler_params"] = core.af3_params.fingerprint_dict()
        return kernel, base_context

    if use_karras_heun or use_stochastic_heun:
        from tps_cofolding.evaluation.tps.boltz_heun_kernel import BoltzHeunKernel

        session.bundle.core._always_record_score_tempering_stats = True
        if use_stochastic_heun:
            session.bundle.core.sampling_solver = "stochastic_heun"
            session.bundle.core.tilt_placement = resolve_tilt_placement(campaign_cfg)
            base_context["tilt_placement"] = session.bundle.core.tilt_placement
            base_context["pcn_noise_frame"] = effective_pcn_noise_frame(
                campaign_cfg, tilt_placement=session.bundle.core.tilt_placement,
            )
            enable_tilt_recording(campaign_cfg, session.bundle.core)
        kernel = BoltzHeunKernel(
            session.bundle.core,
            n_steps=resolved_steps,
            schedule_power=float(schedule_power),
        )
        base_context["integrator"] = (
            "stochastic_heun" if use_stochastic_heun else "heun_churn"
        )
        return kernel, base_context

    from tps_cofolding.evaluation.tps.boltz_reverse_sde_kernel import BoltzReverseSDEKernel

    kernel = BoltzReverseSDEKernel(
        session.bundle.core,
        n_steps=resolved_steps,
        schedule_power=float(schedule_power),
        sigma_min_stop=float(sigma_min_stop) if sigma_min_stop is not None else None,
        sigma_tempering_max=sigma_tempering_max,
        sigma_tempering_min=sigma_tempering_min,
    )
    apply_tempering_gate(tempering_gate, kernel)
    if tempering_direction != "drift":
        raise ValueError(
            "adjoint_sde.tempering_direction: bandpass is not available on the "
            "deprecated Boltz reverse-SDE Euler kernel; use rollout.integrator: "
            "stochastic_heun",
        )
    base_context["integrator"] = "reverse_sde_euler"
    # This kernel records no tilt directions, so it refreshes noise as stored.
    base_context["pcn_noise_frame"] = "stored"
    base_context["sigma_min_stop"] = (
        float(sigma_min_stop) if sigma_min_stop is not None else None
    )
    base_context["sigma_tempering_max"] = sigma_tempering_max
    base_context["sigma_tempering_min"] = sigma_tempering_min
    return kernel, base_context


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


def _ensure_mdd_native_ang(
    session: Any,
    native_ang: np.ndarray,
    *,
    target: str,
    topo_npz: Path | None,
    cache_dir: Path,
    repo_root: Path | None = None,
) -> np.ndarray:
    """Refuse collapsed native X1* placeholders; rebuild from holo when possible."""
    from tps_cofolding.evaluation.tps.cv_setup import (
        native_geometry_sanity_check,
        resolve_all_atom_topology_for_mdd_native,
        resolve_mdd_tps_cv_context,
    )
    from tps_cofolding.paths import repo_root as default_repo_root

    native = np.asarray(native_ang, dtype=np.float64)
    if native.ndim == 3:
        native = native[0]
    if session is None:
        return native
    aa_topo = resolve_all_atom_topology_for_mdd_native(session, topo_npz)
    reason = ""
    ok = True
    if aa_topo is not None:
        ok, reason = native_geometry_sanity_check(native, aa_topo)
    elif topo_npz is not None and Path(topo_npz).is_file():
        from tps_cofolding.backends.boltz.cv_pose import build_pose_cv_indexer
        from tps_cofolding.io.boltz_npz_export import load_topo

        structure, _ = load_topo(Path(topo_npz))
        indexer = build_pose_cv_indexer(native, structure=structure)
        if int(indexer.protein_ca_idx.size) >= 3:
            ca = native[indexer.protein_ca_idx]
            ca_rg = float(np.sqrt(np.mean(np.sum((ca - ca.mean(axis=0)) ** 2, axis=1))))
            if ca_rg < 8.0:
                ok = False
                reason = (
                    f"protein Cα Rg {ca_rg:.2f} Å < 8.0 Å "
                    "(collapsed native; rebuild from holo deposition)"
                )
    if ok:
        return native
    if topo_npz is None or aa_topo is None:
        raise RuntimeError(
            f"Native X1* for {target} failed geometry sanity ({reason}) "
            "and cannot rebuild without all_atom_topology and topo_npz."
        )
    try:
        ctx = resolve_mdd_tps_cv_context(
            session,
            target,
            topo_npz=Path(topo_npz),
            cache_dir=Path(cache_dir),
            repo_root=repo_root or default_repo_root(),
            force_rebuild_native=True,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Native X1* for {target} failed geometry sanity ({reason}) "
            f"and rebuild failed: {exc}"
        ) from exc
    return np.asarray(ctx.native_ang, dtype=np.float64)


def _resolve_native_cache_dir(campaign_cfg: dict[str, Any], benchmark: str) -> Path:
    study = _study_block(campaign_cfg)
    default = "cache/bm_targets/trypsin" if benchmark == "trypsin" else f"cache/bm_targets/{benchmark}"
    return Path(str(study.get("native_cache_dir", default)))


def _atom_keys_from_kernel_session(
    session: Any,
    campaign_cfg: dict[str, Any],
) -> list[tuple[str, int, str]]:
    """Resolve ordered atom keys for non-Boltz sessions (OF3p/Protenix/DeCAF).

    Prefer key lists whose length matches ``session.n_atoms`` (Protenix heavy-atom
    inventories can differ from Boltz topo key counts).
    """
    from tps_cofolding.evaluation.chignolin_hill_cvs import atom_keys_from_boltz_bundle

    n_atoms = getattr(session, "n_atoms", None)
    candidates: list[list[tuple[str, int, str]]] = []
    for attr in ("backend_atom_keys", "boltz_atom_keys"):
        keys = getattr(session, attr, None)
        if keys:
            candidates.append([(str(c), int(r), str(a).upper()) for c, r, a in keys])

    bundle = getattr(session, "bundle", None)
    if bundle is not None:
        try:
            candidates.append(atom_keys_from_boltz_bundle(bundle))
        except ValueError:
            pass

    campaign_keys = _boltz_keys_from_campaign(campaign_cfg)
    if campaign_keys:
        candidates.append(campaign_keys)

    if n_atoms is not None:
        for keys in candidates:
            if len(keys) == int(n_atoms):
                return keys
    if candidates:
        return candidates[0]
    raise ValueError(
        "chignolin CV build could not resolve atom keys from session "
        "(boltz_atom_keys/backend_atom_keys/bundle) or campaign topo_npz"
    )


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
        from tps_cofolding.evaluation.asbs_sampler_evaluator import ca_indices_from_atom_keys
        from tps_cofolding.evaluation.chignolin_hill_cvs import (
            HILL_CV_NAMES,
            make_chignolin_hill_cv_fn,
        )

        if kernel_context is None or kernel_context.get("session") is None:
            raise ValueError("chignolin CV build requires kernel_context with session")
        session = kernel_context["session"]
        atom_keys = _atom_keys_from_kernel_session(session, campaign_cfg)
        bundle = getattr(session, "bundle", None)
        extras = [n for n in cv_names if str(n) not in HILL_CV_NAMES]
        reference_coords = None
        ca_indices = None
        needs_reference = any(
            str(n) in {"rmsd", "native_contacts", "lddt"} or str(n).startswith("rmsd_to_")
            for n in extras
        )
        needs_ca = any(str(n) in {"rg", "end_to_end", "rmsd", "native_contacts"} for n in extras)
        if needs_ca:
            aa_topo = getattr(bundle, "all_atom_topology", None) if bundle is not None else None
            if aa_topo is not None and hasattr(aa_topo, "atom_keys"):
                ca_indices = ca_indices_from_atom_keys(aa_topo.atom_keys)
            else:
                ca_indices = np.asarray(
                    [i for i, key in enumerate(atom_keys) if str(key[2]).upper() == "CA"],
                    dtype=np.int64,
                )
        if needs_reference:
            # Must match Boltz rollout atom count, not torchmd_all_atom BM cache.
            ref = getattr(bundle, "reference_coords_angstrom", None) if bundle is not None else None
            if ref is None:
                raise ValueError(
                    "chignolin dump CVs rmsd/native_contacts require "
                    "bundle.reference_coords_angstrom matching live atom count "
                    f"(atom_keys={len(atom_keys)})",
                )
            reference_coords = np.asarray(ref, dtype=np.float64)
            if reference_coords.ndim == 3:
                reference_coords = reference_coords[0]
            if int(reference_coords.shape[0]) != len(atom_keys):
                raise ValueError(
                    "chignolin reference_coords atom count mismatch: "
                    f"ref={reference_coords.shape[0]} atom_keys={len(atom_keys)}",
                )
        prebuilt = _session_cv_factory_kwargs(
            session,
            [str(n) for n in cv_names],
            campaign_cfg=campaign_cfg,
            kernel_context=kernel_context,
            reference_coords=(
                reference_coords
                if reference_coords is not None
                else getattr(bundle, "reference_coords_angstrom", None)
            ),
        )
        cv_fn, _, _ = make_chignolin_hill_cv_fn(
            atom_keys,
            cv_names=cv_names,
            reference_coords=reference_coords,
            ca_indices=ca_indices,
            **prebuilt,
        )
        return cv_fn

    if benchmark == "alanine":
        raise ValueError(
            "alanine dipeptide benchmark support was removed from main; "
            "use chignolin or MDD campaigns instead.",
        )

    if benchmark == "torchmd":
        from tps_cofolding.evaluation.asbs_sampler_evaluator import ca_indices_from_atom_keys
        from tps_cofolding.evaluation.fes_reference import load_native_coords_angstrom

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

    name_list = [str(n) for n in cv_names]
    reference_states, reference_sources = _load_reference_states(
        campaign_cfg, name_list,
    )
    needs_topo = cv_names_require_topo_npz(name_list)
    needs_generic_ref = needs_topo or any(
        n in {"rmsd", "native_contacts", "lddt"} for n in name_list
    )
    native_ang = None
    cache_dir = _resolve_native_cache_dir(campaign_cfg, benchmark)
    if needs_generic_ref:
        native_ang = load_native_coords_angstrom(resolved_target, cache_dir=cache_dir)
    topo_npz = _resolve_topo_npz(campaign_cfg) if needs_topo else None
    session = (kernel_context or {}).get("session")
    if native_ang is not None:
        native_ang = _ensure_mdd_native_ang(
            session,
            native_ang,
            target=resolved_target,
            topo_npz=topo_npz,
            cache_dir=cache_dir,
        )
    # Boltz live coords are window-padded; natives are unpadded structure width.
    n_live = _live_atom_count(kernel_context)
    reference_atom_indices = _reference_state_atom_indices(
        reference_states,
        reference_sources,
        session=session,
        campaign_cfg=campaign_cfg,
    )
    if n_live is not None:
        if reference_states and reference_atom_indices is None:
            from tps_cofolding.evaluation.tps.cv_setup import (
                ensure_mdd_reference_states_match_kernel,
            )

            reference_states = ensure_mdd_reference_states_match_kernel(
                reference_states,
                reference_sources,
                session=session,
                campaign_cfg=campaign_cfg,
                n_live=n_live,
                topo_npz=topo_npz,
            )
            reference_states = {
                state: _pad_reference_state(ref, mask, n_live, state=state)
                for state, (ref, mask) in reference_states.items()
            }
        if native_ang is not None and int(native_ang.shape[0]) < n_live:
            padded = np.zeros((n_live, 3), dtype=np.float64)
            padded[: int(native_ang.shape[0])] = native_ang
            native_ang = padded
    selection_specs = _reference_state_selection_specs(campaign_cfg, name_list)
    reference_state_selections: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None
    if selection_specs:
        if reference_atom_indices is not None:
            raise ValueError(
                "align_residues/measure_residues need reference_states in the live atom "
                "layout; the compacted Cα-by-residue layout cannot be selected by residue",
            )
        atom_keys = _atom_keys_from_kernel_session(session, campaign_cfg)
        width = int(reference_states[next(iter(selection_specs))][0].shape[0])
        reference_state_selections = {
            state: _selection_masks_from_atom_keys(spec, atom_keys, width, state=state)
            for state, spec in selection_specs.items()
        }
    funnel_kwargs = _funnel_factory_kwargs(study)
    domain_kwargs = _domain_factory_kwargs(campaign_cfg, name_list, session)
    all_atom_topology = None
    if session is not None:
        bundle = getattr(session, "bundle", session)
        all_atom_topology = getattr(bundle, "all_atom_topology", None)
    pocket_plddt_kwargs = _pocket_plddt_factory_kwargs(session, name_list)
    session_cv_kwargs = _session_cv_factory_kwargs(
        session,
        name_list,
        campaign_cfg=campaign_cfg,
        kernel_context=kernel_context,
        reference_coords=native_ang,
    )
    cv_fn, _, _ = make_gpu_cv_fn_from_specs(
        name_list,
        reference_coords=native_ang,
        topo_npz=topo_npz,
        all_atom_topology=all_atom_topology,
        scale_distance_to_nm=True,
        reference_states=reference_states or None,
        reference_state_atom_indices=reference_atom_indices,
        reference_state_selections=reference_state_selections,
        **funnel_kwargs,
        **domain_kwargs,
        **pocket_plddt_kwargs,
        **session_cv_kwargs,
    )
    return cv_fn


def domain_atom_indices_from_keys(
    domains: Mapping[str, Any],
    names: Sequence[str],
    atom_keys: Sequence[tuple[str, int, str]],
) -> dict[str, torch.Tensor]:
    """Cα rows of each named domain; a domain is a list of ``{chain, residues: [first, last]}`` parts."""
    out: dict[str, torch.Tensor] = {}
    for name in names:
        parts = domains.get(name) if isinstance(domains, Mapping) else None
        if not parts:
            raise ValueError(f"study.domains has no domain {name!r} (needed by a domain_* CV)")
        rows = [
            i
            for i, (chain, resseq, atom) in enumerate(atom_keys)
            if str(atom).upper() == "CA"
            and any(
                str(chain) == str(p["chain"]) and int(p["residues"][0]) <= int(resseq) <= int(p["residues"][1])
                for p in parts
            )
        ]
        if len(rows) < 3:
            raise ValueError(f"study.domains[{name!r}] selects {len(rows)} Cα atoms of the live topology")
        out[name] = torch.as_tensor(rows, dtype=torch.long)
    return out


def _domain_factory_kwargs(
    campaign_cfg: dict[str, Any],
    name_list: Sequence[str],
    session: Any,
) -> dict[str, Any]:
    """``domain_atom_indices`` for ``domain_distance_*`` / ``domain_angle_*`` CVs, from ``study.domains``::

        domains:
          fab1: [{chain: A, residues: [1, 219]}, {chain: C, residues: [1, 213]}]
          fc:   [{chain: A, residues: [241, 451]}, {chain: B, residues: [241, 451]}]

    Residue numbers are live (per-chain resseq). Empty when the study names no domain CV.
    """
    names = sorted({d for n in name_list if (p := domain_cv_parts(str(n))) is not None for d in p[1]})
    if not names:
        return {}
    if session is None:
        raise ValueError("domain_* CVs need the kernel session's atom keys")
    atom_keys = _atom_keys_from_kernel_session(session, campaign_cfg)
    domains = _study_block(campaign_cfg).get("domains") or {}
    return {"domain_atom_indices": domain_atom_indices_from_keys(domains, names, atom_keys)}


def _session_cv_factory_kwargs(
    session: Any,
    name_list: list[str],
    *,
    campaign_cfg: dict[str, Any],
    kernel_context: dict[str, Any] | None,
    reference_coords: Any | None,
) -> dict[str, Any]:
    """``prebuilt_cv_fns`` for CVs that need the session's atom chemistry.

    AMARO energy CVs (``physics.cv``) label the live slots from the session
    topology; they reach the registry already built. Empty when the study
    names none of them, so other campaigns are untouched.
    """
    from tps_cofolding.physics.cv.session_cvs import (  # noqa: PLC0415
        prebuilt_cv_fns_for_session,
        session_cv_names,
    )

    if not session_cv_names(name_list):
        return {}
    ref = reference_coords
    if ref is None and session is not None:
        bundle = getattr(session, "bundle", session)
        ref = getattr(bundle, "reference_coords_angstrom", None)
    fns = prebuilt_cv_fns_for_session(
        name_list,
        session,
        campaign_cfg=campaign_cfg,
        n_live=_live_atom_count(kernel_context),
        reference_coords=None if ref is None else np.asarray(ref, dtype=np.float64),
    )
    return {"prebuilt_cv_fns": fns}


def _pocket_plddt_factory_kwargs(
    session: Any,
    name_list: list[str],
) -> dict[str, Any]:
    """Confidence-module kwargs for a live ``pocket_plddt`` bias CV."""
    if "pocket_plddt" not in name_list:
        return {}
    if session is None:
        raise ValueError("pocket_plddt requires kernel_context with a Boltz session")
    bundle = getattr(session, "bundle", session)
    model = getattr(bundle, "model", None)
    batch = getattr(bundle, "batch", None)
    if model is None or not hasattr(model, "confidence_module"):
        raise ValueError(
            "pocket_plddt requires a Boltz model loaded with confidence_module",
        )
    if batch is None:
        raise ValueError("pocket_plddt requires session.bundle.batch for the trunk forward")
    steps = int(getattr(session, "recycling_steps", 1))
    network_kwargs = build_confidence_network_kwargs(
        model,
        batch,
        recycling_steps=steps,
    )
    return {
        "confidence_module": model.confidence_module,
        "confidence_network_kwargs": network_kwargs,
    }


def _live_atom_count(kernel_context: dict[str, Any] | None) -> int | None:
    """Return padded live atom count from the session, if available."""
    if kernel_context is None:
        return None
    session = kernel_context.get("session")
    if session is None:
        return None
    for attr in ("n_atoms",):
        n = getattr(session, attr, None)
        if n is not None:
            return int(n)
    bundle = getattr(session, "bundle", None)
    if bundle is not None:
        atom_mask = getattr(bundle, "atom_mask", None)
        if atom_mask is not None:
            return int(atom_mask.shape[-1])
        n = getattr(bundle, "n_atoms", None)
        if n is not None:
            return int(n)
    return None


def _reference_state_atom_indices(
    reference_states: dict[str, ReferenceStateTensors],
    reference_sources: dict[str, str],
    *,
    session: Any,
    campaign_cfg: dict[str, Any],
) -> torch.Tensor | None:
    """Live atom indices lining up with Cα-per-residue references, else ``None``.

    A :data:`CA_BY_RESIDUE_REFERENCE_LAYOUTS` reference holds one row per query
    residue, so it is compared against the live Cα atoms rather than against the
    live rows directly. Selecting the Cα atoms out of the backend's own atom list,
    in that list's order, reproduces the reference's row order for a single-chain
    protein, which is what makes the layout portable between Boltz and OF3p.

    Raises
    ------
    ValueError
        If only some reference states use the layout, if the backend exposes no
        atom keys, or if the Cα count does not match the reference width.
    """
    if not reference_states:
        return None
    ca_states = sorted(
        state
        for state, source in reference_sources.items()
        if source in CA_BY_RESIDUE_REFERENCE_LAYOUTS
    )
    if not ca_states:
        return None
    if len(ca_states) != len(reference_states):
        others = sorted(set(reference_states) - set(ca_states))
        raise ValueError(
            f"reference states {ca_states} are Cα-per-residue but {others} are "
            "not; every rmsd_to_state reference for one campaign has to share a "
            "layout, or their distances are not on a common footing",
        )
    widths = {int(reference_states[state][0].shape[0]) for state in ca_states}
    if len(widths) != 1:
        raise ValueError(
            f"Cα-per-residue reference states disagree on width: {sorted(widths)}",
        )
    n_ref = widths.pop()
    if session is None:
        raise ValueError(
            "Cα-per-residue rmsd_to_state references need the live atom list to "
            "locate the Cα atoms, but no session was supplied",
        )
    from tps_cofolding.evaluation.asbs_sampler_evaluator import ca_indices_from_atom_keys

    atom_keys = _atom_keys_from_kernel_session(session, campaign_cfg)
    ca_idx = ca_indices_from_atom_keys(atom_keys)
    if int(ca_idx.size) != n_ref:
        raise ValueError(
            f"the live atom list has {int(ca_idx.size)} Cα atoms but the "
            f"rmsd_to_state references have {n_ref} rows, one per query residue. "
            "The reference caches were built against a different sequence than "
            "the sampler is running, so rebuild them from this campaign's query.",
        )
    return torch.as_tensor(np.asarray(ca_idx, dtype=np.int64), dtype=torch.long)


def _pad_reference_state(
    ref: torch.Tensor,
    mask: torch.Tensor | None,
    n_live: int,
    *,
    state: str,
) -> ReferenceStateTensors:
    """Widen a native to the live atom width; mask keeps only real atoms.

    Only valid for a reference that already occupies the leading rows of the
    live layout, which is what a backend appending padding after its real atoms
    gives. :func:`_load_reference_states` has already rejected layouts for which
    that does not hold, since the widths alone cannot distinguish them.

    Parameters
    ----------
    ref
        Reference coordinates, ``(n_ref, 3)``, in Angstrom.
    mask
        Optional per-atom validity mask over ``ref``.
    n_live
        Atom width the sampler emits.
    state
        Reference-state name, for error messages.
    """
    n_ref = int(ref.shape[0])
    if n_ref == n_live:
        if mask is None:
            mask = torch.ones(n_live, dtype=torch.bool)
        return ref, mask
    if n_ref > n_live:
        raise ValueError(
            f"reference_states[{state!r}] atom count {n_ref} exceeds live width "
            f"{n_live}",
        )
    padded = torch.zeros((n_live, 3), dtype=ref.dtype)
    padded[:n_ref] = ref
    padded_mask = torch.zeros(n_live, dtype=torch.bool)
    if mask is None:
        padded_mask[:n_ref] = True
    else:
        padded_mask[:n_ref] = mask.to(dtype=torch.bool).reshape(-1)[:n_ref]
    return padded, padded_mask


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
    """Build CV fn returning wall-aware leading + dump extras + auxiliary CVs.

    Stored order is ``composite_cv_names_for_bias(bias)`` (bias CVs plus any
    wall-only derived CVs), then dump CVs not already present, then aux.
    ``leading_ndim`` remains ``len(bias.cvs)`` so OPES bias still sees only
    the leading bias-CV prefix (walls consume later columns).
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
