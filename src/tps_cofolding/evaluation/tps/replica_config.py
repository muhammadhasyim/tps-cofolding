"""Parse ``replicas:`` blocks from OneOPES campaign YAML."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = [
    "ReplicaConfig",
    "ReplicaExchangeConfig",
    "replica_configs_from_campaign",
]


@dataclass(frozen=True)
class ReplicaConfig:
    """Per-replica thermodynamic target for OneOPES replica exchange."""

    kbt: float
    multithermal_temp_max: float | None = None
    bias_scale: float = 1.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReplicaConfig":
        temp_max = data.get("multithermal_temp_max", data.get("temp_max"))
        bias_scale = data.get("bias_scale", 1.0)
        return cls(
            kbt=float(data["kbt"]),
            multithermal_temp_max=float(temp_max) if temp_max is not None else None,
            bias_scale=float(bias_scale),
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
        if interval < 1:
            raise ValueError("exchange_interval must be >= 1")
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
