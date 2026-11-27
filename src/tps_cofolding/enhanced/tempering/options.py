"""Tempering settings of a campaign, applied to a sampler core."""

from __future__ import annotations

from typing import Any

from tps_cofolding.campaign.integrators import INTEGRATOR_AF3

__all__ = [
    "resolve_tempering_bounds",
]


def resolve_tilt_placement(campaign_cfg: dict[str, Any] | None) -> str:
    """Return ``adjoint_sde.tilt_placement``, else the exact ``innovation``.

    ``innovation`` passes the replica tilt through the stochastic-Heun predictor,
    which keeps path weights exact. ``legacy_corrector`` reproduces runs made
    before the placement was configurable; it is the only way to resume them.
    """
    from tps_cofolding.enhanced.tempering.distribution import normalize_tilt_placement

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
    from tps_cofolding.enhanced.tempering.gate import GATE_BAND, TemperingGate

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


def resolve_tempering_direction(
    campaign_cfg: dict[str, Any] | None, *, integrator: str | None = None,
) -> str:
    """``adjoint_sde.tempering_direction`` for the sampler in use.

    Algorithm 18 (``af3``) tilts along ``prefix_velocity`` (default) or
    ``pre_noise_score``; the reverse-SDE kernels along ``drift`` (default) or
    ``bandpass``. A direction of the other family is refused: it names a
    quantity the sampler does not compute.
    """
    from tps_cofolding.diffusion.step import AF3_TILT_DIRECTIONS, normalize_af3_direction
    from tps_cofolding.enhanced.tempering.distribution import TILT_DIRECTIONS, normalize_tilt_direction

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


def campaign_has_tempered_replicas(campaign_cfg: dict[str, Any] | None) -> bool:
    """Whether any replica of ``replicas.configs`` moves the sampler off the base distribution."""
    block = (campaign_cfg or {}).get("replicas") or {}
    configs = block.get("configs", block.get("replicas")) or []
    for item in configs:
        for key in ("score_scale", "noise_scale", "beta_scale"):
            value = (item or {}).get(key)
            if value is not None and abs(float(value) - 1.0) > 1e-15:
                return True
    return False


campaign_has_tempered_rungs = campaign_has_tempered_replicas  # old name, kept for the tests


def resolve_pcn_noise_frame(campaign_cfg: dict[str, Any] | None) -> str:
    """Return ``study.pcn.noise_frame``, else ``holder``."""
    from tps_cofolding.tps.shooting import NOISE_FRAME_HOLDER, normalize_noise_frame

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
    replicas all sample the base distribution has nothing to convert. This is the value
    that enters the checkpoint fingerprint.

    Raises
    ------
    ValueError
        For a tempered ladder under ``tilt_placement: legacy_corrector`` with
        the holder frame: there the Heun map depends on the replica, so noise
        converted to another replica does not reproduce the path.
    """
    from tps_cofolding.enhanced.tempering.distribution import TILT_PLACEMENT_LEGACY
    from tps_cofolding.tps.shooting import NOISE_FRAME_HOLDER, NOISE_FRAME_STORED

    frame = resolve_pcn_noise_frame(campaign_cfg)
    if not campaign_has_tempered_replicas(campaign_cfg) or frame == NOISE_FRAME_STORED:
        return NOISE_FRAME_STORED
    if tilt_placement == TILT_PLACEMENT_LEGACY:
        raise ValueError(
            "adjoint_sde.tilt_placement: legacy_corrector cannot refresh stored noise "
            "in the holder replica's frame, because its Heun step depends on the replica. "
            "Set study.pcn.noise_frame: stored to run the ladder as it ran before "
            "the setting existed.",
        )
    return NOISE_FRAME_HOLDER


def enable_tilt_recording(campaign_cfg: dict[str, Any] | None, *targets: Any) -> bool:
    """Record per-step tilt directions on ``targets`` when the shooting move will need them.

    A path that a swap moves to another replica has to be re-standardized before
    the shooting move refreshes its noise, and that needs the direction each step was drawn
    against. The directions cost one more trajectory-sized tensor per path, so
    they are recorded only for a tempered ladder whose
    ``study.pcn.noise_frame`` is ``holder``. Without them
    :func:`~tps_cofolding.tps.shooting.replica_base_draws` returns the
    noise as stored.

    ``targets`` may be sampler cores, kernels, or layout wrappers holding the
    kernel as ``inner``; ``None`` entries are skipped.
    """
    from tps_cofolding.tps.shooting import NOISE_FRAME_HOLDER

    record = (
        campaign_has_tempered_replicas(campaign_cfg)
        and resolve_pcn_noise_frame(campaign_cfg) == NOISE_FRAME_HOLDER
    )
    shifts = campaign_has_shifted_replicas(campaign_cfg)
    for target in targets:
        for obj in _sampler_objects(target):
            if hasattr(obj, "record_tilt_direction"):
                obj.record_tilt_direction = record
            if hasattr(obj, "_record_tilt_direction"):
                obj._record_tilt_direction = record
            # Algorithm 18 cores build a direction only when some replica shifts along it.
            if hasattr(obj, "always_direction"):
                obj.always_direction = bool(shifts)
    return record


def campaign_has_shifted_replicas(campaign_cfg: dict[str, Any] | None) -> bool:
    """Whether any replica of ``replicas.configs`` has a non-zero mean shift ``c^2 gamma - 1``.

    A ``noise`` or ``thermal`` (Algorithm 18) replica scales the noise without a
    shift; only such ladders can skip the tilt direction.
    """
    from tps_cofolding.campaign.replicas import replica_configs_from_campaign
    from tps_cofolding.enhanced.tempering.distribution import drift_shift_scale

    try:
        configs = replica_configs_from_campaign(campaign_cfg or {})
    except Exception:  # noqa: BLE001 - a malformed block is reported by the real parser
        return campaign_has_tempered_replicas(campaign_cfg)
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
