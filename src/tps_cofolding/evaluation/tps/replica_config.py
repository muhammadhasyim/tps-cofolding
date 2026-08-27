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
    "REGROW_EXCHANGE_MODES",
    "REGROW_PAIR_SCHEDULES",
    "RegrowExchangeConfig",
    "ReplicaConfig",
    "ReplicaExchangeConfig",
    "expand_mw_slots",
    "mw_group_sizes",
    "mw_slot_group_indices",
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

#: The multiple-walker replica-exchange mode. Each ladder rung is a
#: *group* of ``n_walkers`` slots that share one OPES bias; groups exchange as
#: ordinary neighbour rungs. Named ``mw`` rather than ``multiple_walkers``
#: because the latter is already taken by ``bias.params.oneopes_mode``, which
#: means something different (PLUMED ``WALKERS_MPI`` across replicas).
MW_MODE = "mw"

#: ``replicas.bias_sharing`` for :data:`MW_MODE`. ``per_group`` gives every rung
#: its own OPES instance (shared only among that rung's walkers); ``global``
#: puts every rung on one shared kernel, reproducing the dense ``score_tempering``
#: ladder so the two can be compared on equal footing.
MW_BIAS_SHARING_MODES = frozenset({"per_group", "global"})

# Replica modes whose replicas differ only through the diffusion kernel, so
# their samples are reweighted by a joint (gamma, c) path weight rather than by
# the bias alone.
PATH_TEMPERING_MODES = frozenset(
    {
        "score_tempering",
        "noise_tempering_edm",
        "fdt_tempering",
        "joint_tempering",
        MW_MODE,
    },
)


@dataclass(frozen=True)
class ReplicaConfig:
    """Per-replica thermodynamic target for replica exchange."""

    kbt: float
    multithermal_temp_max: float | None = None
    bias_scale: float = 1.0
    score_scale: float = 1.0
    noise_scale: float = 1.0
    temperature_scale: float | None = None
    umbrella_center: float | None = None
    umbrella_kappa: float | None = None
    conditioning_id: str = "full_msa"
    #: ``replicas.mode`` this rung was parsed under. Stamped by
    #: :meth:`ReplicaExchangeConfig.from_dict` so a replica can resolve its own
    #: ``(gamma, c)`` without the ladder being passed around alongside it.
    tempering_mode: str | None = None
    #: Walkers sharing this rung's thermodynamic target and OPES bias. Only
    #: :data:`MW_MODE` reads values above 1; every other mode keeps one walker
    #: per rung, so a rung and a slot coincide there.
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
    regrow_exchange: RegrowExchangeConfig | None = None
    bias_sharing: str = "per_group"

    @property
    def is_mw(self) -> bool:
        """True when this ladder is a multiple-walker group ladder."""
        return self.mode == MW_MODE

    @property
    def n_slots(self) -> int:
        """Total walkers across every group."""
        return sum(int(rep.n_walkers) for rep in self.replicas)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReplicaExchangeConfig":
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
        configs = tuple(
            replace(ReplicaConfig.from_dict(item), tempering_mode=mode) for item in raw
        )
        sharing = str(data.get("bias_sharing", "per_group")).strip().lower()
        if sharing not in MW_BIAS_SHARING_MODES:
            raise ValueError(
                f"replicas.bias_sharing must be one of {sorted(MW_BIAS_SHARING_MODES)}; "
                f"got {sharing!r}",
            )
        if mode != MW_MODE:
            offenders = [
                idx for idx, rep in enumerate(configs) if int(rep.n_walkers) != 1
            ]
            if offenders:
                raise ValueError(
                    f"replicas.n_walkers > 1 requires mode={MW_MODE!r}; "
                    f"got mode={mode!r} with multi-walker rungs {offenders}",
                )
            if "bias_sharing" in data:
                raise ValueError(
                    f"replicas.bias_sharing only applies to mode={MW_MODE!r}; "
                    f"got mode={mode!r}",
                )
        regrow_raw = data.get("regrow_exchange")
        regrow = None if regrow_raw is None else RegrowExchangeConfig.from_dict(regrow_raw)
        return cls(
            replicas=configs,
            exchange_interval=interval,
            mode=mode,
            regrow_exchange=regrow,
            bias_sharing=sharing,
        )


def replica_configs_from_campaign(cfg: dict[str, Any]) -> ReplicaExchangeConfig:
    """Parse ``replicas:`` from a campaign YAML mapping."""
    block = cfg.get("replicas")
    if block is None:
        raise ValueError("campaign config missing 'replicas' block")
    if not isinstance(block, dict):
        raise ValueError("campaign config 'replicas' must be a mapping")
    return ReplicaExchangeConfig.from_dict(block)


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
    ``replicas.mode``           ``(gamma, c)``
    ==========================  ==========================================
    ``score_tempering``         ``(score_scale, 1)`` -- fixed variance
    ``noise_tempering_edm``     ``(1/c^2, noise_scale)`` -- ``s = 0``, which
                                is what that mode has always sampled
    ``fdt_tempering``           ``(1/tau, sqrt(tau))`` from
                                ``temperature_scale``
    ``mw``                      ``(score_scale, noise_scale)`` -- a group ladder
                                may temper either knob, or neither
    anything else               ``(score_scale, noise_scale)`` -- the general
                                ``joint_tempering`` reading, which is ``(1, 1)``
                                for a ladder that tempers neither
    ==========================  ==========================================
    """
    name = str(mode).strip().lower() if mode is not None else ""
    if name == "score_tempering":
        return float(cfg.score_scale), 1.0
    if name == "noise_tempering_edm":
        # Pure variance tempering is the FDT ladder at tau = c^2: the drift is
        # unchanged, so gamma must be 1/c^2 rather than the nominal 1.0. Reading
        # noise_scale alone would imply s = c^2 - 1 and shift the drift.
        c = float(cfg.noise_scale)
        if not math.isfinite(c) or c <= 0.0:
            raise ValueError(f"noise_scale must be finite and positive; got {c}")
        return 1.0 / (c * c), c
    if name == "fdt_tempering":
        tau = cfg.temperature_scale
        if tau is None:
            raise ValueError("fdt_tempering replica requires temperature_scale")
        tau = float(tau)
        if not math.isfinite(tau) or tau <= 0.0:
            raise ValueError(
                f"fdt_tempering temperature_scale must be finite and positive; got {tau}",
            )
        return 1.0 / tau, math.sqrt(tau)
    return float(cfg.score_scale), float(cfg.noise_scale)


def resolved_replica_ladder(
    replicas: Sequence[ReplicaConfig],
    *,
    mode: str | None = None,
) -> list[dict[str, float | int]]:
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
    ladder: list[dict[str, float | int]] = []
    for idx, cfg in enumerate(replicas):
        gamma, c = resolve_tempering_params(
            cfg, mode=mode if mode is not None else cfg.tempering_mode,
        )
        ladder.append(
            {
                "replica_idx": int(idx),
                "gamma": float(gamma),
                "c": float(c),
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
    if cfg.mode != MW_MODE:
        raise ValueError(
            f"validate_mw_config requires mode={MW_MODE!r}; got {cfg.mode!r}",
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
    """Validate a fluctuation-dissipation temperature ladder ``T_i = tau_i T_0``."""
    if cfg.mode != "fdt_tempering":
        raise ValueError(
            f"validate_fdt_tempering_config requires mode=fdt_tempering; got {cfg.mode!r}",
        )
    _require_uniform_positive_kbt(cfg, "fdt_tempering")
    taus: list[float] = []
    for i, rep in enumerate(cfg.replicas):
        if rep.temperature_scale is None:
            raise ValueError(f"fdt_tempering replica {i} requires temperature_scale")
        tau = float(rep.temperature_scale)
        if not math.isfinite(tau) or tau <= 0.0:
            raise ValueError(
                f"fdt_tempering replica {i} temperature_scale must be finite and "
                f"positive; got {tau}",
            )
        if abs(float(rep.score_scale) - 1.0) > 1e-12:
            raise ValueError(
                "fdt_tempering derives gamma from temperature_scale; "
                "set score_scale=1.0 (use joint_tempering to move both knobs)",
            )
        if abs(float(rep.noise_scale) - 1.0) > 1e-12:
            raise ValueError(
                "fdt_tempering derives noise_scale from temperature_scale; "
                "leave noise_scale=1.0 (use joint_tempering to move both knobs)",
            )
        taus.append(tau)
    if not any(abs(t - 1.0) < 1e-12 for t in taus):
        raise ValueError(
            f"fdt_tempering requires one replica at temperature_scale=1.0; got {taus}",
        )
    if all(abs(t - 1.0) < 1e-12 for t in taus):
        raise ValueError("fdt_tempering requires at least one non-unity temperature_scale")


def validate_joint_tempering_config(cfg: ReplicaExchangeConfig) -> None:
    """Validate a general ``(gamma, c)`` ladder with both knobs free."""
    if cfg.mode != "joint_tempering":
        raise ValueError(
            f"validate_joint_tempering_config requires mode=joint_tempering; got {cfg.mode!r}",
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
    if cfg.mode != "noise_tempering_edm":
        raise ValueError(
            f"validate_noise_tempering_config requires mode=noise_tempering_edm; got {cfg.mode!r}",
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
    if cfg.mode != "score_tempering":
        raise ValueError(
            f"validate_score_tempering_config requires mode=score_tempering; got {cfg.mode!r}",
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
    """Validate CV-window umbrella ladder (shared OPES + per-replica restraint)."""
    if cfg.mode != "cv_umbrella":
        raise ValueError(
            f"validate_cv_umbrella_config requires mode=cv_umbrella; got {cfg.mode!r}",
        )
    kbts = {float(rep.kbt) for rep in cfg.replicas}
    if len(kbts) != 1:
        raise ValueError(
            "cv_umbrella requires uniform kbt across replicas; "
            f"got {sorted(kbts)}",
        )
    if float(next(iter(kbts))) <= 0.0:
        raise ValueError("cv_umbrella kbt must be positive")
    centers: list[float] = []
    for i, rep in enumerate(cfg.replicas):
        if rep.umbrella_center is None or rep.umbrella_kappa is None:
            raise ValueError(
                f"cv_umbrella replica {i} requires umbrella_center and umbrella_kappa",
            )
        if not math.isfinite(float(rep.umbrella_center)):
            raise ValueError(
                f"cv_umbrella replica {i} umbrella_center must be finite; "
                f"got {rep.umbrella_center}",
            )
        if not math.isfinite(float(rep.umbrella_kappa)) or float(rep.umbrella_kappa) <= 0.0:
            raise ValueError(
                f"cv_umbrella replica {i} umbrella_kappa must be positive; "
                f"got {rep.umbrella_kappa}",
            )
        if abs(float(rep.score_scale) - 1.0) > 1e-12:
            raise ValueError("cv_umbrella does not support score_scale != 1.0")
        if abs(float(rep.noise_scale) - 1.0) > 1e-12:
            raise ValueError("cv_umbrella does not support noise_scale != 1.0")
        centers.append(float(rep.umbrella_center))
    if len(set(centers)) < 2:
        raise ValueError(
            "cv_umbrella requires at least two distinct umbrella_center values; "
            f"got {centers}",
        )
