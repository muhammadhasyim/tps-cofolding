"""Parse ``replicas:`` blocks from replica-exchange campaign YAML."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, replace
from typing import Any, Sequence

__all__ = [
    "MW_BIAS_SHARING_MODES",
    "MW_MODE",
    "PATH_TEMPERING_MODES",
    "PRESET_ALIASES",
    "REMOVED_TEMPERING_MODES",
    "REGROW_EXCHANGE_MODES",
    "REGROW_PAIR_SCHEDULES",
    "TEMPERING_PRESETS",
    "RegrowExchangeConfig",
    "ReplicaConfig",
    "ReplicaExchangeConfig",
    "expand_mw_slots",
    "mw_group_sizes",
    "mw_slot_group_indices",
    "normalize_tempering_preset",
    "replica_configs_from_campaign",
    "resolve_tempering_params",
    "resolved_replica_ladder",
    "validate_cv_umbrella_config",
    "validate_fdt_tempering_config",
    "validate_joint_tempering_config",
    "validate_mw_config",
    "validate_noise_tempering_config",
    "validate_score_tempering_config",
]

REGROW_EXCHANGE_MODES = frozenset({"guided"})
REGROW_PAIR_SCHEDULES = frozenset({"fixed", "staggered_neighbor"})

#: Layout flag for older YAMLs. Walker multiplicity is ``n_walkers``; this
#: name is kept so existing ``mode: mw`` campaigns still parse.
MW_MODE = "mw"

#: ``replicas.bias_sharing``. ``per_group`` gives every rung its own OPES
#: instance (shared only among that rung's walkers); ``global`` puts every
#: rung on one shared kernel.
MW_BIAS_SHARING_MODES = frozenset({"per_group", "global"})

#: Canonical ``(gamma, c)`` corners of the joint tempered seed.
TEMPERING_PRESETS = frozenset({"score", "noise", "joint"})

#: ``replicas.preset`` under which a rung is written as a temperature factor.
#: ``beta_scale`` means ``T = T0 / beta_scale``; it is converted to the internal
#: drift multiplier when the YAML is parsed and the ladder then runs as
#: ``score`` (fixed variance) or ``joint``, so every consumer of
#: ``score_scale`` keeps reading the number the sampler actually applies.
THERMAL_PRESET = "thermal"
PARAMETRIZATION_LEGACY = "legacy"
PARAMETRIZATION_THERMAL = "thermal"
PRESET_ALIASES = {
    "score_tempering": "score",
    "noise_tempering_edm": "noise",
    "joint_tempering": "joint",
}
REMOVED_TEMPERING_MODES = frozenset({"fdt_tempering", "cv_umbrella"})
_LAYOUT_ONLY = frozenset({MW_MODE, "cv_tempering", ""})

# Replica labels whose samples are reweighted by a joint (gamma, c) path weight.
# ``fdt_tempering`` stays here so old dumps still pool; the parser rejects it.
PATH_TEMPERING_MODES = frozenset(
    {
        "score",
        "noise",
        "joint",
        *PRESET_ALIASES.keys(),
        MW_MODE,
        "fdt_tempering",
    },
)


def normalize_tempering_preset(name: str | None) -> str | None:
    """Map a YAML ``mode`` / ``preset`` string onto ``score`` / ``noise`` / ``joint``.

    ``mw`` and ``cv_tempering`` are layout / bias-scale settings, not seed-law
    corners, so they return ``None`` (joint reading of the knobs). Removed
    names raise.
    """
    if name is None:
        return None
    raw = str(name).strip().lower()
    if raw in REMOVED_TEMPERING_MODES:
        if raw == "fdt_tempering":
            raise ValueError(
                "fdt_tempering was removed; use preset: noise with "
                "noise_scale = sqrt(tau) (same seed law, s = 0)"
            )
        raise ValueError(
            "cv_umbrella was removed; use bias.method: restraint for a fixed "
            "window, or opes_explore / opes_composite for adaptive flattening"
        )
    if raw in _LAYOUT_ONLY:
        return None
    if raw in TEMPERING_PRESETS:
        return raw
    if raw in PRESET_ALIASES:
        return PRESET_ALIASES[raw]
    raise ValueError(
        f"unknown replicas.preset/mode {name!r}; expected one of "
        f"{sorted(TEMPERING_PRESETS | set(PRESET_ALIASES) | {MW_MODE, 'cv_tempering'})}"
    )


@dataclass(frozen=True)
class ReplicaConfig:
    """Per-replica thermodynamic target for replica exchange."""

    kbt: float
    multithermal_temp_max: float | None = None
    bias_scale: float = 1.0
    score_scale: float = 1.0
    noise_scale: float = 1.0
    #: Temperature factor this rung was written with under ``preset: thermal``
    #: (``T = T0 / beta_scale``). ``score_scale`` already holds the drift
    #: multiplier derived from it; ``None`` on rungs written the legacy way.
    beta_scale: float | None = None
    temperature_scale: float | None = None
    umbrella_center: float | None = None
    umbrella_kappa: float | None = None
    conditioning_id: str = "full_msa"
    #: ``replicas.mode`` this rung was parsed under. Stamped by
    #: :meth:`ReplicaExchangeConfig.from_dict` so a replica can resolve its own
    #: ``(gamma, c)`` without the ladder being passed around alongside it.
    tempering_mode: str | None = None
    #: Walkers sharing this rung's thermodynamic target and OPES bias
    #: (paper \(n_i\)). Values above 1 expand slots regardless of ``preset``.
    n_walkers: int = 1

    @property
    def tempering_params(self) -> tuple[float, float]:
        """This rung's ``(gamma, c)`` under its own ``tempering_mode``."""
        return resolve_tempering_params(self, mode=self.tempering_mode)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReplicaConfig":
        temp_max = data.get("multithermal_temp_max", data.get("temp_max"))
        bias_scale = data.get("bias_scale", 1.0)
        score_scale = data.get("score_scale", 1.0)
        noise_scale = data.get("noise_scale", 1.0)
        beta_scale = data.get("beta_scale")
        temp_scale = data.get("temperature_scale", data.get("tau"))
        umb_c = data.get("umbrella_center")
        umb_k = data.get("umbrella_kappa")
        cond_id = data.get("conditioning_id", data.get("conditioning", "full_msa"))
        n_walkers = int(data.get("n_walkers", 1))
        if n_walkers < 1:
            raise ValueError(f"replica n_walkers must be >= 1; got {n_walkers}")
        return cls(
            kbt=float(data["kbt"]),
            multithermal_temp_max=float(temp_max) if temp_max is not None else None,
            bias_scale=float(bias_scale),
            score_scale=float(score_scale),
            noise_scale=float(noise_scale),
            beta_scale=float(beta_scale) if beta_scale is not None else None,
            temperature_scale=float(temp_scale) if temp_scale is not None else None,
            umbrella_center=float(umb_c) if umb_c is not None else None,
            umbrella_kappa=float(umb_k) if umb_k is not None else None,
            conditioning_id=str(cond_id),
            n_walkers=n_walkers,
        )


@dataclass(frozen=True)
class RegrowExchangeConfig:
    """Guided terminal-import move that sits on top of neighbour path swap.

    With ``pair_schedule=staggered_neighbor``, pair proposals reuse the same
    staggered even/odd neighbour sweep as replica exchange (layout-derived,
    MW-aware). ``pair_schedule=fixed`` keeps YAML ``pairs`` for endpoint-only
    experiments.
    """

    mode: str
    interval: int = 1
    pair_schedule: str = "staggered_neighbor"
    pairs: tuple[tuple[int, int], ...] = ((0, -1),)
    regrow_pair_batch: int = 12
    guide_lambda_cold: float = 0.0
    guide_lambda_hot: float = 0.0
    guide_sigma_window: tuple[float, float] = (0.25, 0.85)
    import_cv_tol: float = 0.25

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RegrowExchangeConfig":
        mode = str(data.get("mode", "guided")).strip().lower()
        if mode not in REGROW_EXCHANGE_MODES:
            raise ValueError(
                f"regrow_exchange.mode must be one of {sorted(REGROW_EXCHANGE_MODES)}; "
                f"got {mode!r}",
            )
        interval = int(data.get("interval", 1))
        if interval < 0:
            raise ValueError("regrow_exchange.interval must be >= 0 (0 disables the move)")
        pair_schedule = str(data.get("pair_schedule", "staggered_neighbor")).strip().lower()
        if pair_schedule not in REGROW_PAIR_SCHEDULES:
            raise ValueError(
                f"regrow_exchange.pair_schedule must be one of "
                f"{sorted(REGROW_PAIR_SCHEDULES)}; got {pair_schedule!r}",
            )
        regrow_pair_batch = int(data.get("regrow_pair_batch", 12))
        if regrow_pair_batch < 1:
            raise ValueError(
                f"regrow_exchange.regrow_pair_batch must be >= 1; got {regrow_pair_batch}",
            )
        raw_pairs = data.get("pairs", [[0, -1]])
        if pair_schedule == "fixed":
            if not isinstance(raw_pairs, list) or not raw_pairs:
                raise ValueError("regrow_exchange.pairs must be a non-empty list of [i, j]")
        elif "pairs" in data:
            warnings.warn(
                "regrow_exchange.pairs is ignored when pair_schedule=staggered_neighbor",
                stacklevel=2,
            )
        pairs: list[tuple[int, int]] = []
        for item in raw_pairs if isinstance(raw_pairs, list) else [[0, -1]]:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError(f"regrow_exchange pair must be [i, j]; got {item!r}")
            pairs.append((int(item[0]), int(item[1])))
        window = data.get("guide_sigma_window", [0.25, 0.85])
        if not isinstance(window, (list, tuple)) or len(window) != 2:
            raise ValueError("guide_sigma_window must be [lo, hi] in log-σ fractions")
        w_lo, w_hi = float(window[0]), float(window[1])
        if not (0.0 <= w_lo < w_hi <= 1.0):
            raise ValueError(f"guide_sigma_window must satisfy 0 <= lo < hi <= 1; got {window}")
        return cls(
            mode=mode,
            interval=interval,
            pair_schedule=pair_schedule,
            pairs=tuple(pairs),
            regrow_pair_batch=regrow_pair_batch,
            guide_lambda_cold=float(data.get("guide_lambda_cold", 0.0)),
            guide_lambda_hot=float(data.get("guide_lambda_hot", 0.0)),
            guide_sigma_window=(w_lo, w_hi),
            import_cv_tol=float(data.get("import_cv_tol", 0.25)),
        )


@dataclass(frozen=True)
class ReplicaExchangeConfig:
    """Replica-exchange schedule plus per-replica targets.

    Under :data:`MW_MODE` each entry of ``replicas`` is a *group*: one
    thermodynamic target carrying ``n_walkers`` slots. Every other mode keeps
    one walker per rung, so there ``replicas`` indexes slots directly.
    """

    replicas: tuple[ReplicaConfig, ...]
    exchange_interval: int = 1
    mode: str | None = None
    preset: str | None = None
    regrow_exchange: RegrowExchangeConfig | None = None
    bias_sharing: str = "per_group"
    #: How the rungs were written: ``legacy`` (``score_scale`` / ``noise_scale``
    #: as given) or ``thermal`` (``beta_scale`` converted at parse time).
    parametrization: str = PARAMETRIZATION_LEGACY
    #: Tilt direction the thermal rungs were calibrated for (``drift`` or
    #: ``bandpass``); it decides which shift reads ``T = 1 / beta``.
    tilt_direction: str = "drift"

    @property
    def is_mw(self) -> bool:
        """True when any rung has more than one walker, or YAML said ``mode: mw``."""
        return self.mode == MW_MODE or self.has_multi_walkers

    @property
    def has_multi_walkers(self) -> bool:
        """True when any group carries ``n_walkers > 1``."""
        return any(int(rep.n_walkers) > 1 for rep in self.replicas)

    @property
    def n_slots(self) -> int:
        """Total walkers across every group."""
        return sum(int(rep.n_walkers) for rep in self.replicas)

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        tilt_direction: str | None = None,
        integrator: str | None = None,
    ) -> "ReplicaExchangeConfig":
        from tps_cofolding.backends.af3.step import normalize_af3_direction
        from tps_cofolding.backends.boltz.stochastic_heun import (
            TILT_DIRECTION_BANDPASS,
            normalize_tilt_direction,
        )
        from tps_cofolding.evaluation.tps.integrators import INTEGRATOR_AF3, canonical_integrator

        integrator = canonical_integrator(integrator) if integrator is not None else None
        af3 = integrator == INTEGRATOR_AF3
        direction = normalize_af3_direction(tilt_direction) if af3 else normalize_tilt_direction(tilt_direction)
        raw = data.get("configs", data.get("replicas"))
        if raw is None:
            raise ValueError("replicas block requires 'configs' or 'replicas' list")
        if not isinstance(raw, list) or not raw:
            raise ValueError("replicas configs must be a non-empty list")
        interval = int(data.get("exchange_interval", 1))
        if interval < 0:
            raise ValueError("exchange_interval must be >= 0 (0 disables exchange)")
        mode_raw = data.get("mode")
        mode = str(mode_raw).strip().lower() if mode_raw is not None else None
        preset_raw = data.get("preset")
        thermal = (
            preset_raw is not None
            and str(preset_raw).strip().lower() == THERMAL_PRESET
        )
        if direction == TILT_DIRECTION_BANDPASS and not thermal:
            raise ValueError(
                "adjoint_sde.tempering_direction: bandpass needs replicas.preset: "
                f"{THERMAL_PRESET}; its amplitude is calibrated from beta_scale",
            )
        if thermal:
            raw = [
                _thermal_rung_to_internal(item, index=i, tilt_direction=direction, integrator=integrator)
                for i, item in enumerate(raw)
            ]
            fixed_variance = all(
                abs(float(item.get("noise_scale", 1.0)) - 1.0) < 1e-15 for item in raw
            )
            preset_raw = "score" if fixed_variance else "joint"
        else:
            for i, item in enumerate(raw):
                if isinstance(item, dict) and item.get("beta_scale") is not None:
                    raise ValueError(
                        f"replica {i} sets beta_scale, which is read only under "
                        f"replicas.preset: {THERMAL_PRESET}",
                    )
        preset_from_field = (
            normalize_tempering_preset(str(preset_raw))
            if preset_raw is not None
            else None
        )
        preset_from_mode = normalize_tempering_preset(mode)
        if (
            preset_from_field is not None
            and preset_from_mode is not None
            and preset_from_field != preset_from_mode
        ):
            raise ValueError(
                f"replicas.preset {preset_from_field!r} disagrees with "
                f"replicas.mode {mode!r}"
            )
        preset = preset_from_field if preset_from_field is not None else preset_from_mode
        stamp = preset if preset is not None else mode
        configs = tuple(
            replace(ReplicaConfig.from_dict(item), tempering_mode=stamp) for item in raw
        )
        sharing = str(data.get("bias_sharing", "per_group")).strip().lower()
        if sharing not in MW_BIAS_SHARING_MODES:
            raise ValueError(
                f"replicas.bias_sharing must be one of {sorted(MW_BIAS_SHARING_MODES)}; "
                f"got {sharing!r}",
            )
        regrow_raw = data.get("regrow_exchange")
        regrow = None if regrow_raw is None else RegrowExchangeConfig.from_dict(regrow_raw)
        return cls(
            replicas=configs,
            exchange_interval=interval,
            mode=mode,
            preset=preset,
            regrow_exchange=regrow,
            bias_sharing=sharing,
            parametrization=(
                PARAMETRIZATION_THERMAL if thermal else PARAMETRIZATION_LEGACY
            ),
            tilt_direction=direction,
        )


def _thermal_rung_to_internal(
    item: Any,
    *,
    index: int,
    tilt_direction: str = "drift",
    integrator: str | None = None,
) -> dict[str, Any]:
    """Rewrite one ``preset: thermal`` rung onto the internal ``(gamma, c)``.

    Algorithm 18 (``af3``): the temperature knob is the noise scale,
    ``c = 1 / sqrt(beta)`` with ``score_scale = beta`` so the mean shift
    ``c^2 score_scale - 1`` vanishes; every harmonic mode then reads
    ``T = T_native(a) / beta``. A rung may not set ``noise_scale`` itself.

    Reverse SDE, drift direction: ``score_scale = (1 + c^2 beta) / (2 c^2)``
    makes the sampler's shift ``c^2 score_scale - 1`` equal to
    ``(c^2 beta - 1) / 2``: only the thermostat half of the drift is scaled,
    which is what reads ``T = 1 / beta`` for every ``c``.

    Band-pass direction: the shift is ``-theta`` with
    ``(e^{2 theta} - 1) / (2 theta) = 1 / beta``, at fixed variance.
    """
    from tps_cofolding.evaluation.tps.integrators import INTEGRATOR_AF3
    from tps_cofolding.evaluation.tps.tempering_theory import (
        bandpass_amplitude,
        thermal_drift_multiplier,
    )

    if not isinstance(item, dict):
        raise ValueError(f"replica {index} must be a mapping; got {type(item).__name__}")
    if item.get("score_scale") is not None:
        raise ValueError(
            f"replica {index} sets score_scale under replicas.preset: "
            f"{THERMAL_PRESET}; write the rung as beta_scale (T = T0 / beta_scale) "
            "and score_scale is derived from it",
        )
    beta = float(item.get("beta_scale", 1.0) if item.get("beta_scale") is not None else 1.0)
    if beta <= 0.0:
        raise ValueError(f"replica {index}: beta_scale must be positive; got {beta}")
    c = float(item.get("noise_scale", 1.0))
    out = dict(item)
    out["beta_scale"] = beta
    if integrator == INTEGRATOR_AF3:
        if item.get("noise_scale") is not None:
            raise ValueError(
                f"replica {index} sets noise_scale under replicas.preset: {THERMAL_PRESET} "
                "on Algorithm 18, where the noise scale is the temperature knob; drop it",
            )
        out["noise_scale"] = 1.0 / math.sqrt(beta)
        out["score_scale"] = beta
        return out
    if tilt_direction == "bandpass":
        if abs(c - 1.0) > 1e-15:
            raise ValueError(
                f"replica {index} sets noise_scale={c} with a band-pass tilt, "
                "which is calibrated at fixed variance only; drop noise_scale",
            )
        out["score_scale"] = 1.0 - bandpass_amplitude(beta)
    else:
        out["score_scale"] = thermal_drift_multiplier(beta, c)
    return out


def replica_configs_from_campaign(cfg: dict[str, Any]) -> ReplicaExchangeConfig:
    """Parse ``replicas:`` from a campaign YAML mapping."""
    block = cfg.get("replicas")
    if block is None:
        raise ValueError("campaign config missing 'replicas' block")
    if not isinstance(block, dict):
        raise ValueError("campaign config 'replicas' must be a mapping")
    # The direction belongs to the sampler, but it decides which shift a
    # thermal rung needs, so the ladder is parsed with it.
    from tps_cofolding.backends.boltz.stochastic_heun import TILT_DIRECTIONS
    from tps_cofolding.evaluation.tps.integrators import (
        INTEGRATOR_STOCHASTIC_HEUN,
        requested_integrator,
        resolve_campaign_integrator,
    )

    adjoint = cfg.get("adjoint_sde") or {}
    direction = adjoint.get("tempering_direction")
    integrator = resolve_campaign_integrator(cfg)
    # A campaign that names no integrator but a reverse-SDE direction is parsed
    # as the reverse-SDE ladder it describes; the kernel builder still refuses
    # the pair if it runs Algorithm 18.
    if requested_integrator(cfg) is None and direction is not None and str(direction).lower() in TILT_DIRECTIONS:
        integrator = INTEGRATOR_STOCHASTIC_HEUN
    return ReplicaExchangeConfig.from_dict(block, tilt_direction=direction, integrator=integrator)


def resolve_tempering_params(
    cfg: ReplicaConfig,
    *,
    mode: str | None,
) -> tuple[float, float]:
    """Return the joint tempering pair ``(gamma, c)`` for one replica.

    This is the single place the YAML knobs are turned into the two numbers the
    sampler and the weights actually use, so every mode agrees on the drift
    multiplier ``s = c^2 gamma - 1``.

    ==========================  ==========================================
    ``replicas.preset``         ``(gamma, c)``
    ==========================  ==========================================
    ``score``                   ``(score_scale, 1)`` -- fixed variance
    ``noise``                   ``(1/c^2, noise_scale)`` -- ``m = 0``
    ``joint`` / anything else   ``(score_scale, noise_scale)``
    ==========================  ==========================================

    Old YAML names (``score_tempering``, ``noise_tempering_edm``,
    ``joint_tempering``) normalize to these presets. ``mw`` and
    ``cv_tempering`` are layout / ``a_i`` settings and read both knobs.
    """
    preset = normalize_tempering_preset(mode)
    if preset == "score":
        return float(cfg.score_scale), 1.0
    if preset == "noise":
        c = float(cfg.noise_scale)
        if not math.isfinite(c) or c <= 0.0:
            raise ValueError(f"noise_scale must be finite and positive; got {c}")
        return 1.0 / (c * c), c
    return float(cfg.score_scale), float(cfg.noise_scale)


def resolved_replica_ladder(
    replicas: Sequence[ReplicaConfig],
    *,
    mode: str | None = None,
) -> list[dict[str, float | int | None]]:
    """Return each rung's ``(gamma, c, bias_scale)`` as plain JSON records.

    Analysis code cannot re-derive the ladder from the YAML knobs alone:
    ``fdt_tempering`` and ``noise_tempering_edm`` both map a single knob onto a
    ``(gamma, c)`` pair, so ``score_scale`` as written in the config is not the
    ``gamma`` that was sampled. Recording the resolved pair alongside the
    samples keeps downstream reweighting independent of that mapping.

    Pass **groups**, never expanded slots. Under :data:`MW_MODE` a group's
    walkers all sample the identical target, so one ladder entry per walker
    would hand MBAR several states with identical reduced potentials; the
    objective would then depend on them only through their pooled weight, and
    the solve is singular along that null space. One entry per group, with
    ``n_k`` accumulating over the group's walkers, is the well-posed reading.

    Parameters
    ----------
    replicas :
        Groups in ladder order; index in this sequence becomes ``replica_idx``.
    mode :
        ``replicas.mode`` override. Defaults to each rung's stamped
        ``tempering_mode``.
    """
    ladder: list[dict[str, float | int | None]] = []
    for idx, cfg in enumerate(replicas):
        gamma, c = resolve_tempering_params(
            cfg, mode=mode if mode is not None else cfg.tempering_mode,
        )
        ladder.append(
            {
                "replica_idx": int(idx),
                "gamma": float(gamma),
                "c": float(c),
                "beta_scale": (
                    float(cfg.beta_scale) if cfg.beta_scale is not None else None
                ),
                "bias_scale": float(cfg.bias_scale),
                "kbt": float(cfg.kbt),
                "n_walkers": int(cfg.n_walkers),
            },
        )
    return ladder


def mw_group_sizes(replicas: Sequence[ReplicaConfig]) -> tuple[int, ...]:
    """Walkers per group, in ladder order."""
    return tuple(int(rep.n_walkers) for rep in replicas)


def mw_slot_group_indices(replicas: Sequence[ReplicaConfig]) -> tuple[int, ...]:
    """Group index of each slot, in slot order.

    Slots are laid out group-major: group 0's walkers first, then group 1's, and
    so on. This is the mapping every downstream consumer needs in order to talk
    about rungs (``replica_idx``) while the sampler talks about walkers.
    """
    out: list[int] = []
    for group_idx, rep in enumerate(replicas):
        out.extend([int(group_idx)] * int(rep.n_walkers))
    return tuple(out)


def expand_mw_slots(replicas: Sequence[ReplicaConfig]) -> tuple[ReplicaConfig, ...]:
    """Repeat each group's config once per walker, group-major.

    The sampler holds one path per walker, so it wants one config per slot. The
    repeated entries are the *same* thermodynamic target on purpose: that is
    what makes an intra-group swap free and lets walkers be permuted at will.
    """
    out: list[ReplicaConfig] = []
    for rep in replicas:
        out.extend([rep] * int(rep.n_walkers))
    return tuple(out)


def validate_mw_config(cfg: ReplicaExchangeConfig) -> None:
    """Validate a multiple-walker group ladder.

    A bare MW run with a single untempered group and no hot rungs is legal: that
    is plain multiple-walker OPES, which this mode is meant to subsume. What is
    not legal is a ladder without an untempered group, because the FES is built
    from base-law samples, or one whose base is not group 0, because every
    cold-replica diagnostic keys off ``replica_idx == 0``.
    """
    if cfg.mode != MW_MODE and not cfg.has_multi_walkers:
        raise ValueError(
            f"validate_mw_config requires mode={MW_MODE!r} or n_walkers>1; "
            f"got mode={cfg.mode!r}",
        )
    _require_uniform_positive_kbt(cfg, MW_MODE)
    if cfg.bias_sharing not in MW_BIAS_SHARING_MODES:
        raise ValueError(
            f"{MW_MODE} bias_sharing must be one of {sorted(MW_BIAS_SHARING_MODES)}; "
            f"got {cfg.bias_sharing!r}",
        )
    pairs: list[tuple[float, float]] = []
    for i, rep in enumerate(cfg.replicas):
        if int(rep.n_walkers) < 1:
            raise ValueError(
                f"{MW_MODE} group {i} requires n_walkers >= 1; got {rep.n_walkers}",
            )
        gamma = float(rep.score_scale)
        c = float(rep.noise_scale)
        if not math.isfinite(gamma) or gamma <= 0.0:
            raise ValueError(
                f"{MW_MODE} group {i} score_scale must be finite and positive; got {gamma}",
            )
        if not math.isfinite(c) or c <= 0.0:
            raise ValueError(
                f"{MW_MODE} group {i} noise_scale must be finite and positive; got {c}",
            )
        if rep.temperature_scale is not None:
            raise ValueError(
                f"{MW_MODE} takes score_scale and noise_scale directly; "
                "temperature_scale belongs to mode=fdt_tempering",
            )
        if rep.umbrella_center is not None or rep.umbrella_kappa is not None:
            raise ValueError(f"{MW_MODE} does not support umbrella replicas")
        pairs.append((gamma, c))

    def _is_base(pair: tuple[float, float]) -> bool:
        return abs(pair[0] - 1.0) < 1e-12 and abs(pair[1] - 1.0) < 1e-12

    if not any(_is_base(p) for p in pairs):
        raise ValueError(
            f"{MW_MODE} requires one group at score_scale=noise_scale=1.0; got {pairs}",
        )
    if not _is_base(pairs[0]):
        raise ValueError(
            f"{MW_MODE} requires group 0 to be the untempered base "
            f"(score_scale=noise_scale=1.0); got {pairs[0]}",
        )


def validate_fdt_tempering_config(cfg: ReplicaExchangeConfig) -> None:
    """Removed. FDT is ``preset: noise`` with ``noise_scale = sqrt(tau)``."""
    del cfg
    raise ValueError(
        "fdt_tempering was removed; use preset: noise with "
        "noise_scale = sqrt(tau) (same seed law, s = 0)"
    )


def validate_joint_tempering_config(cfg: ReplicaExchangeConfig) -> None:
    """Validate a general ``(gamma, c)`` ladder with both knobs free."""
    if cfg.preset != "joint" and cfg.mode not in {"joint", "joint_tempering"}:
        raise ValueError(
            f"validate_joint_tempering_config requires preset=joint; got "
            f"preset={cfg.preset!r} mode={cfg.mode!r}",
        )
    _require_uniform_positive_kbt(cfg, "joint_tempering")
    pairs: list[tuple[float, float]] = []
    for i, rep in enumerate(cfg.replicas):
        gamma = float(rep.score_scale)
        c = float(rep.noise_scale)
        if not math.isfinite(gamma) or gamma <= 0.0:
            raise ValueError(
                f"joint_tempering replica {i} score_scale must be finite and "
                f"positive; got {gamma}",
            )
        if not math.isfinite(c) or c <= 0.0:
            raise ValueError(
                f"joint_tempering replica {i} noise_scale must be finite and "
                f"positive; got {c}",
            )
        if rep.temperature_scale is not None:
            raise ValueError(
                "joint_tempering takes score_scale and noise_scale directly; "
                "temperature_scale belongs to mode=fdt_tempering",
            )
        pairs.append((gamma, c))
    if not any(abs(g - 1.0) < 1e-12 and abs(c - 1.0) < 1e-12 for g, c in pairs):
        raise ValueError(
            "joint_tempering requires one replica at score_scale=noise_scale=1.0; "
            f"got {pairs}",
        )
    if all(abs(g - 1.0) < 1e-12 and abs(c - 1.0) < 1e-12 for g, c in pairs):
        raise ValueError("joint_tempering requires at least one tempered replica")


def _require_uniform_positive_kbt(cfg: ReplicaExchangeConfig, mode: str) -> None:
    kbts = {float(rep.kbt) for rep in cfg.replicas}
    if len(kbts) != 1:
        raise ValueError(f"{mode} requires uniform kbt across replicas; got {sorted(kbts)}")
    if float(next(iter(kbts))) <= 0.0:
        raise ValueError(f"{mode} kbt must be positive")


def validate_noise_tempering_config(cfg: ReplicaExchangeConfig) -> None:
    """Require uniform ``kbt`` and at least one non-unity ``noise_scale`` ladder."""
    if cfg.preset != "noise" and cfg.mode not in {"noise", "noise_tempering_edm"}:
        raise ValueError(
            f"validate_noise_tempering_config requires preset=noise; got "
            f"preset={cfg.preset!r} mode={cfg.mode!r}",
        )
    kbts = {float(rep.kbt) for rep in cfg.replicas}
    if len(kbts) != 1:
        raise ValueError(
            "noise_tempering_edm requires uniform kbt across replicas; "
            f"got {sorted(kbts)}",
        )
    if float(next(iter(kbts))) <= 0.0:
        raise ValueError("noise_tempering_edm kbt must be positive")
    scales = {float(rep.noise_scale) for rep in cfg.replicas}
    for scale in scales:
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(
                "noise_tempering_edm requires finite positive noise_scale values; "
                f"got {sorted(scales)} (noise_scale is a std-dev multiplier, variance scales as c^2)",
            )
    if len(scales) == 1 and abs(next(iter(scales)) - 1.0) < 1e-12:
        raise ValueError(
            "noise_tempering_edm requires at least one replica with noise_scale != 1.0",
        )
    if int(cfg.exchange_interval) != 0 and not any(
        abs(s - 1.0) < 1e-12 for s in scales
    ):
        # Exchange is now well defined across c, but a ladder still needs an
        # untempered rung for the base-law samples the FES is built from.
        raise ValueError(
            "noise_tempering_edm with exchange requires one replica at "
            f"noise_scale=1.0; got {sorted(scales)}",
        )


def validate_score_tempering_config(
    cfg: ReplicaExchangeConfig,
    *,
    n_walkers_per_replica: int = 1,
) -> None:
    """Validate reverse-SDE score-tempering replica ladder."""
    if cfg.preset != "score" and cfg.mode not in {"score", "score_tempering"}:
        raise ValueError(
            f"validate_score_tempering_config requires preset=score; got "
            f"preset={cfg.preset!r} mode={cfg.mode!r}",
        )
    kbts = {float(rep.kbt) for rep in cfg.replicas}
    if len(kbts) != 1:
        raise ValueError(
            "score_tempering requires uniform kbt across replicas; "
            f"got {sorted(kbts)}",
        )
    kbt0 = float(next(iter(kbts)))
    if kbt0 <= 0.0:
        raise ValueError("score_tempering kbt must be positive")
    scales = [float(rep.score_scale) for rep in cfg.replicas]
    if any(not math.isfinite(s) or s <= 0.0 for s in scales):
        raise ValueError(f"score_scale must be finite and positive; got {scales}")
    if not any(abs(s - 1.0) < 1e-12 for s in scales):
        raise ValueError("score_tempering requires one replica with score_scale=1.0")
    if all(abs(s - 1.0) < 1e-12 for s in scales):
        raise ValueError("score_tempering requires at least one non-unity score_scale")
    if int(n_walkers_per_replica) != 1:
        raise ValueError(
            "score_tempering requires n_walkers_per_replica==1 for now; "
            f"got {n_walkers_per_replica}",
        )


def validate_cv_umbrella_config(cfg: ReplicaExchangeConfig) -> None:
    """Removed. Use ``bias.method: restraint`` or adaptive OPES."""
    del cfg
    raise ValueError(
        "cv_umbrella was removed; use bias.method: restraint for a fixed "
        "window, or opes_explore / opes_composite for adaptive flattening"
    )
