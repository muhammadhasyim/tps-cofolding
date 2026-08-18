"""Parse ``replicas:`` blocks from OneOPES campaign YAML."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Sequence

__all__ = [
    "PATH_TEMPERING_MODES",
    "REGROW_EXCHANGE_MODES",
    "RegrowExchangeConfig",
    "ReplicaConfig",
    "ReplicaExchangeConfig",
    "replica_configs_from_campaign",
    "resolve_tempering_params",
    "resolved_replica_ladder",
    "validate_cv_umbrella_config",
    "validate_fdt_tempering_config",
    "validate_joint_tempering_config",
    "validate_noise_tempering_config",
    "validate_score_tempering_config",
]

REGROW_EXCHANGE_MODES = frozenset({"prefix_swap", "guided", "guided_cold_only"})

# Replica modes whose replicas differ only through the diffusion kernel, so
# their samples are reweighted by a joint (gamma, c) path weight rather than by
# the bias alone.
PATH_TEMPERING_MODES = frozenset(
    {"score_tempering", "noise_tempering_edm", "fdt_tempering", "joint_tempering"},
)


@dataclass(frozen=True)
class ReplicaConfig:
    """Per-replica thermodynamic target for OneOPES replica exchange."""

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
        )


@dataclass(frozen=True)
class RegrowExchangeConfig:
    """Terminal-import move that sits on top of neighbour path swap.

    Selectors for ``k`` and partner rungs take only ``(rng, n_steps)`` /
    ``(rng, n_replicas, exchange_round)``. They never receive replica state.
    """

    mode: str
    interval: int = 1
    pairs: tuple[tuple[int, int], ...] = ((0, -1),)
    shoot_index_frac: float | None = None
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
        raw_pairs = data.get("pairs", [[0, -1]])
        if not isinstance(raw_pairs, list) or not raw_pairs:
            raise ValueError("regrow_exchange.pairs must be a non-empty list of [i, j]")
        pairs: list[tuple[int, int]] = []
        for item in raw_pairs:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError(f"regrow_exchange pair must be [i, j]; got {item!r}")
            pairs.append((int(item[0]), int(item[1])))
        frac_raw = data.get("shoot_index_frac")
        frac = None if frac_raw is None else float(frac_raw)
        if frac is not None and not (0.0 <= frac <= 1.0):
            raise ValueError(f"shoot_index_frac must be in [0, 1]; got {frac}")
        window = data.get("guide_sigma_window", [0.25, 0.85])
        if not isinstance(window, (list, tuple)) or len(window) != 2:
            raise ValueError("guide_sigma_window must be [lo, hi] in log-σ fractions")
        w_lo, w_hi = float(window[0]), float(window[1])
        if not (0.0 <= w_lo < w_hi <= 1.0):
            raise ValueError(f"guide_sigma_window must satisfy 0 <= lo < hi <= 1; got {window}")
        return cls(
            mode=mode,
            interval=interval,
            pairs=tuple(pairs),
            shoot_index_frac=frac,
            guide_lambda_cold=float(data.get("guide_lambda_cold", 0.0)),
            guide_lambda_hot=float(data.get("guide_lambda_hot", 0.0)),
            guide_sigma_window=(w_lo, w_hi),
            import_cv_tol=float(data.get("import_cv_tol", 0.25)),
        )


@dataclass(frozen=True)
class ReplicaExchangeConfig:
    """Replica-exchange schedule plus per-replica targets."""

    replicas: tuple[ReplicaConfig, ...]
    exchange_interval: int = 1
    mode: str | None = None
    regrow_exchange: RegrowExchangeConfig | None = None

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
        regrow_raw = data.get("regrow_exchange")
        regrow = None if regrow_raw is None else RegrowExchangeConfig.from_dict(regrow_raw)
        return cls(
            replicas=configs,
            exchange_interval=interval,
            mode=mode,
            regrow_exchange=regrow,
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

    Parameters
    ----------
    replicas :
        Rungs in ladder order; index in this sequence becomes ``replica_idx``.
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
            },
        )
    return ladder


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
