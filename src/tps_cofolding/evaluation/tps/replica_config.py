"""Parse ``replicas:`` blocks from OneOPES campaign YAML."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ReplicaConfig",
    "ReplicaExchangeConfig",
    "expand_thermal_tempering_config",
    "replica_configs_from_campaign",
    "validate_cv_umbrella_config",
    "validate_noise_tempering_config",
    "validate_score_tempering_config",
]


@dataclass(frozen=True)
class ReplicaConfig:
    """Per-replica thermodynamic target for OneOPES replica exchange."""

    kbt: float
    multithermal_temp_max: float | None = None
    bias_scale: float = 1.0
    score_scale: float = 1.0
    noise_scale: float = 1.0
    umbrella_center: float | None = None
    umbrella_kappa: float | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReplicaConfig":
        temp_max = data.get("multithermal_temp_max", data.get("temp_max"))
        bias_scale = data.get("bias_scale", 1.0)
        score_scale = data.get("score_scale", 1.0)
        noise_scale = data.get("noise_scale", 1.0)
        umb_c = data.get("umbrella_center")
        umb_k = data.get("umbrella_kappa")
        return cls(
            kbt=float(data["kbt"]),
            multithermal_temp_max=float(temp_max) if temp_max is not None else None,
            bias_scale=float(bias_scale),
            score_scale=float(score_scale),
            noise_scale=float(noise_scale),
            umbrella_center=float(umb_c) if umb_c is not None else None,
            umbrella_kappa=float(umb_k) if umb_k is not None else None,
        )


@dataclass(frozen=True)
class ReplicaExchangeConfig:
    """Replica-exchange schedule plus per-replica targets."""

    replicas: tuple[ReplicaConfig, ...]
    exchange_interval: int = 1
    mode: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReplicaExchangeConfig":
        raw = data.get("configs", data.get("replicas"))
        if raw is None:
            raise ValueError("replicas block requires 'configs' or 'replicas' list")
        if not isinstance(raw, list) or not raw:
            raise ValueError("replicas configs must be a non-empty list")
        configs = tuple(ReplicaConfig.from_dict(item) for item in raw)
        interval = int(data.get("exchange_interval", 1))
        if interval < 0:
            raise ValueError("exchange_interval must be >= 0 (0 disables exchange)")
        mode_raw = data.get("mode")
        mode = str(mode_raw).strip().lower() if mode_raw is not None else None
        return cls(replicas=configs, exchange_interval=interval, mode=mode)


def replica_configs_from_campaign(cfg: dict[str, Any]) -> ReplicaExchangeConfig:
    """Parse ``replicas:`` from a campaign YAML mapping."""
    block = cfg.get("replicas")
    if block is None:
        raise ValueError("campaign config missing 'replicas' block")
    if not isinstance(block, dict):
        raise ValueError("campaign config 'replicas' must be a mapping")
    return ReplicaExchangeConfig.from_dict(block)


def expand_thermal_tempering_config(
    cfg: ReplicaExchangeConfig,
) -> tuple[ReplicaExchangeConfig, float]:
    """Expand ``thermal_tempering`` ladder: ``kbt_i = λ_i * kbt_0``.

    YAML lists a uniform nominal ``kbt`` (= ``k_B T_0``) and ``bias_scale``
    ``λ_i = T_i / T_0``. Returns the expanded config and base ``kbt_0``.
    """
    if cfg.mode != "thermal_tempering":
        raise ValueError(
            f"expand_thermal_tempering_config requires mode=thermal_tempering; "
            f"got {cfg.mode!r}",
        )
    kbts = {float(rep.kbt) for rep in cfg.replicas}
    if len(kbts) != 1:
        raise ValueError(
            "thermal_tempering requires uniform nominal kbt (= k_B T_0) across "
            f"replicas before expansion; got {sorted(kbts)}",
        )
    kbt0 = float(next(iter(kbts)))
    if kbt0 <= 0.0:
        raise ValueError(f"thermal_tempering kbt_0 must be positive; got {kbt0}")
    expanded: list[ReplicaConfig] = []
    for rep in cfg.replicas:
        lam = float(rep.bias_scale)
        if lam < 1.0 - 1e-12:
            raise ValueError(
                "thermal_tempering bias_scale (λ = T_i/T_0) must be >= 1; "
                f"got {lam}",
            )
        if rep.multithermal_temp_max is not None:
            raise ValueError(
                "thermal_tempering cannot be combined with multithermal_temp_max",
            )
        expanded.append(
            ReplicaConfig(
                kbt=float(kbt0 * lam),
                multithermal_temp_max=None,
                bias_scale=lam,
            ),
        )
    return (
        ReplicaExchangeConfig(
            replicas=tuple(expanded),
            exchange_interval=int(cfg.exchange_interval),
            mode=cfg.mode,
        ),
        kbt0,
    )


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
    if int(cfg.exchange_interval) != 0:
        raise ValueError(
            "noise_tempering_edm requires exchange_interval==0 until cross-c rescoring exists; "
            f"got {cfg.exchange_interval}",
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
