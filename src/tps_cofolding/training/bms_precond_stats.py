"""Running statistics for covariance-corrected BMS preconditioning (BatchNorm-style EMA)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
import torch.nn as nn

from tps_cofolding.config.yaml_config import parse_yaml_bool
from tps_cofolding.core.preconditioning import bms_control_c_noise

BmsCSkipMode = Literal["approx", "cov"]
BmsCOutMode = Literal["min", "empirical"]
BmsControlStatMode = Literal["iid", "binned"]
BmsControlTrainingCoeffSource = Literal["ema", "batch"]
BmsControlPrecondVariant = Literal["bm", "bms"]


@dataclass
class BmsPrecondConfig:
    """Opt-in BMS preconditioning covariance / empirical output scaling."""

    c_skip_mode: BmsCSkipMode = "approx"
    c_out_mode: BmsCOutMode = "min"
    c_xg_ema_alpha: float = 1e-3
    c_out_ema_alpha: float = 0.01
    c_xg_init: float = 0.0
    estimate_stats: bool = True
    log_stats: bool = True

    @classmethod
    def from_mapping(cls, raw: dict[str, Any] | None) -> BmsPrecondConfig:
        if not raw:
            return cls()
        c_skip = str(raw.get("c_skip_mode", "approx")).lower()
        if c_skip not in ("approx", "cov"):
            raise ValueError(f"bms_precond.c_skip_mode must be 'approx' or 'cov', got {c_skip!r}")
        c_out = str(raw.get("c_out_mode", "min")).lower()
        if c_out not in ("min", "empirical"):
            raise ValueError(f"bms_precond.c_out_mode must be 'min' or 'empirical', got {c_out!r}")
        estimate_raw = raw.get("estimate_stats")
        if estimate_raw is None:
            estimate = c_skip == "cov" or c_out == "empirical"
        elif isinstance(estimate_raw, bool):
            estimate = estimate_raw
        else:
            estimate = parse_yaml_bool(estimate_raw, default=False)
        return cls(
            c_skip_mode=c_skip,  # type: ignore[arg-type]
            c_out_mode=c_out,  # type: ignore[arg-type]
            c_xg_ema_alpha=float(raw.get("c_xg_ema_alpha", 1e-3)),
            c_out_ema_alpha=float(raw.get("c_out_ema_alpha", 0.01)),
            c_xg_init=float(raw.get("c_xg_init", 0.0)),
            estimate_stats=estimate,
            log_stats=parse_yaml_bool(raw.get("log_stats"), default=True),
        )

    def uses_covariance(self) -> bool:
        return self.c_skip_mode == "cov"

    def uses_empirical_c_out(self) -> bool:
        return self.c_out_mode == "empirical"


@dataclass
class BmsPrecondStats:
    """Frozen / running BMS preconditioning statistics."""

    c_xg_ema: float = 0.0
    c_out_ema: torch.Tensor = field(default_factory=lambda: torch.zeros(0))
    c_out_count: torch.Tensor = field(default_factory=lambda: torch.zeros(0))
    sigma_bin_edges: torch.Tensor = field(default_factory=lambda: torch.zeros(0))
    n_sigma_bins: int = 0


class BmsPrecondStatsTracker:
    """Mode-B tracker: update from batches, use detached EMA in forward/loss."""

    def __init__(
        self,
        *,
        config: BmsPrecondConfig,
        n_sigma_bins: int,
        sigma_min: float,
        sigma_max: float,
        device: torch.device | None = None,
    ) -> None:
        self.config = config
        self.n_sigma_bins = max(int(n_sigma_bins), 1)
        dev = device or torch.device("cpu")
        edges = torch.logspace(
            math_log10(max(float(sigma_min), 1e-12)),
            math_log10(max(float(sigma_max), float(sigma_min) + 1e-12)),
            self.n_sigma_bins + 1,
            device=dev,
            dtype=torch.float32,
        )
        self.stats = BmsPrecondStats(
            c_xg_ema=float(config.c_xg_init),
            c_out_ema=torch.zeros(self.n_sigma_bins, device=dev, dtype=torch.float32),
            c_out_count=torch.zeros(self.n_sigma_bins, device=dev, dtype=torch.float32),
            sigma_bin_edges=edges,
            n_sigma_bins=self.n_sigma_bins,
        )

    def c_xg_used(self) -> float:
        """Detached scalar for coefficient assembly (Mode B)."""
        return float(self.stats.c_xg_ema)

    def update_c_xg(self, batch_estimate: float, *, alpha: float | None = None) -> None:
        alpha_eff = float(self.config.c_xg_ema_alpha if alpha is None else alpha)
        alpha_eff = min(max(alpha_eff, 0.0), 1.0)
        val = float(batch_estimate)
        self.stats.c_xg_ema = (1.0 - alpha_eff) * self.stats.c_xg_ema + alpha_eff * val

    def _bin_indices(self, sigma: torch.Tensor) -> torch.Tensor:
        edges = self.stats.sigma_bin_edges.to(sigma.device)
        sig = sigma.reshape(-1).to(dtype=torch.float32)
        idx = torch.bucketize(sig, edges[1:-1])
        return idx.clamp(min=0, max=self.n_sigma_bins - 1)

    def update_c_out(
        self,
        sigma: torch.Tensor,
        residual_rms_sq: torch.Tensor,
        *,
        alpha: float | None = None,
    ) -> None:
        """Update per-bin ``c_out`` EMA from batch residual RMS squared."""
        alpha_eff = float(self.config.c_out_ema_alpha if alpha is None else alpha)
        alpha_eff = min(max(alpha_eff, 0.0), 1.0)
        idx = self._bin_indices(sigma)
        rms_sq = residual_rms_sq.reshape(-1).to(
            device=self.stats.c_out_ema.device,
            dtype=torch.float32,
        )
        for b in range(self.n_sigma_bins):
            mask = idx == b
            if not bool(mask.any()):
                continue
            batch_val = rms_sq[mask].mean()
            prev = self.stats.c_out_ema[b]
            self.stats.c_out_ema[b] = (1.0 - alpha_eff) * prev + alpha_eff * batch_val
            self.stats.c_out_count[b] += float(mask.sum())

    def c_out_for_sigma(self, sigma: torch.Tensor) -> torch.Tensor:
        """Per-sample ``c_out`` from sigma-bin EMA lookup."""
        idx = self._bin_indices(sigma)
        table = self.stats.c_out_ema.to(sigma.device)
        cout_sq = table[idx].clamp(min=1e-24)
        fallback = table[table > 0]
        if fallback.numel() > 0:
            fill = fallback.mean()
        else:
            fill = torch.tensor(1.0, device=sigma.device, dtype=torch.float32)
        cout_sq = torch.where(cout_sq > 0, cout_sq, fill)
        return cout_sq.sqrt()

    def state_dict(self) -> dict[str, Any]:
        return {
            "c_xg_ema": float(self.stats.c_xg_ema),
            "c_out_ema": self.stats.c_out_ema.detach().cpu(),
            "c_out_count": self.stats.c_out_count.detach().cpu(),
            "sigma_bin_edges": self.stats.sigma_bin_edges.detach().cpu(),
            "n_sigma_bins": int(self.stats.n_sigma_bins),
            "config": {
                "c_skip_mode": self.config.c_skip_mode,
                "c_out_mode": self.config.c_out_mode,
                "c_xg_ema_alpha": self.config.c_xg_ema_alpha,
                "c_out_ema_alpha": self.config.c_out_ema_alpha,
                "c_xg_init": self.config.c_xg_init,
                "estimate_stats": self.config.estimate_stats,
                "log_stats": self.config.log_stats,
            },
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.stats.c_xg_ema = float(state.get("c_xg_ema", self.stats.c_xg_ema))
        if "c_out_ema" in state:
            self.stats.c_out_ema = state["c_out_ema"].to(
                dtype=torch.float32,
                device=self.stats.c_out_ema.device,
            )
        if "c_out_count" in state:
            self.stats.c_out_count = state["c_out_count"].to(
                dtype=torch.float32,
                device=self.stats.c_out_count.device,
            )
        if "sigma_bin_edges" in state:
            self.stats.sigma_bin_edges = state["sigma_bin_edges"].to(
                dtype=torch.float32,
                device=self.stats.sigma_bin_edges.device,
            )
        self.stats.n_sigma_bins = int(state.get("n_sigma_bins", self.n_sigma_bins))
        cfg_raw = state.get("config")
        if isinstance(cfg_raw, dict):
            self.config = BmsPrecondConfig.from_mapping(cfg_raw)


def math_log10(x: float) -> float:

    return math.log10(x)


# ---------------------------------------------------------------------------
# Bridge-native control-space preconditioning statistics (BatchNorm-style EMA)
# ---------------------------------------------------------------------------


@dataclass
class BmsControlPrecondConfig:
    """Configuration for bridge-native BMS control-regression preconditioning.

    Tracks EMA statistics (mu_x, mu_z, s_x_sq, s_z_sq, c_xz) used to derive
    Karras-style coefficients c_in, c_skip, c_out, and the sigma-native c_noise
    embedding (log(sigma)/4, matching Boltz convention).

    ``stat_mode='iid'`` (default) maintains one global EMA over all sampled
    sigma values.  ``stat_mode='binned'`` uses log-spaced sigma bins.

    ``training_coeff_source='batch'`` uses current-minibatch moments for
    ``c_in`` / ``c_skip`` / ``c_out`` during training (BatchNorm-style) while
    still updating EMA buffers for eval/rollout.  ``'ema'`` uses running stats
    in both train and eval (legacy default).
    """

    ema_alpha: float = 0.01
    stat_mode: BmsControlStatMode = "iid"
    n_sigma_bins: int = 16
    sigma_min: float = 0.03
    sigma_max: float = 32.0
    eps_num: float = 1e-6
    estimate_stats: bool = True
    cold_start_n_steps: int = 50
    training_coeff_source: BmsControlTrainingCoeffSource = "ema"
    sigma_data: float = 16.0
    use_analytical_coeffs: bool = True
    precond_variant: BmsControlPrecondVariant = "bm"
    bms_scalar_ema_alpha: float = 0.01

    @classmethod
    def from_mapping(
        cls,
        raw: dict[str, Any] | None,
        *,
        default_training_coeff_source: BmsControlTrainingCoeffSource = "ema",
        default_precond_variant: BmsControlPrecondVariant = "bm",
    ) -> "BmsControlPrecondConfig":
        """Construct from a YAML mapping or return defaults."""
        if not raw:
            return cls(
                training_coeff_source=default_training_coeff_source,
                precond_variant=default_precond_variant,
            )
        stat_mode = str(raw.get("stat_mode", "iid")).lower()
        if stat_mode not in ("iid", "binned"):
            raise ValueError(
                f"control_precond.stat_mode must be 'iid' or 'binned', got {stat_mode!r}",
            )
        training_coeff_source = str(
            raw.get("training_coeff_source", default_training_coeff_source),
        ).lower()
        if training_coeff_source not in ("ema", "batch"):
            raise ValueError(
                "control_precond.training_coeff_source must be 'ema' or 'batch', "
                f"got {training_coeff_source!r}",
            )
        precond_variant = str(
            raw.get("precond_variant", default_precond_variant),
        ).lower()
        if precond_variant not in ("bm", "bms"):
            raise ValueError(
                "control_precond.precond_variant must be 'bm' or 'bms', "
                f"got {precond_variant!r}",
            )
        return cls(
            ema_alpha=float(raw.get("ema_alpha", 0.01)),
            stat_mode=stat_mode,  # type: ignore[arg-type]
            n_sigma_bins=int(raw.get("n_sigma_bins", 16)),
            sigma_min=float(raw.get("sigma_min", 0.03)),
            sigma_max=float(raw.get("sigma_max", 32.0)),
            eps_num=float(raw.get("eps_num", 1e-6)),
            estimate_stats=parse_yaml_bool(raw.get("estimate_stats"), default=True),
            cold_start_n_steps=int(raw.get("cold_start_n_steps", 50)),
            training_coeff_source=training_coeff_source,  # type: ignore[arg-type]
            sigma_data=float(raw.get("sigma_data", 16.0)),
            use_analytical_coeffs=parse_yaml_bool(
                raw.get("use_analytical_coeffs"),
                default=True,
            ),
            precond_variant=precond_variant,  # type: ignore[arg-type]
            bms_scalar_ema_alpha=float(raw.get("bms_scalar_ema_alpha", 0.01)),
        )

    @classmethod
    def resolve_for_head_mode(
        cls,
        raw: dict[str, Any] | BmsControlPrecondConfig | None,
        *,
        karras_head_mode: str,
        pretrain_warmstart: bool = False,
    ) -> "BmsControlPrecondConfig":
        """Resolve scaled-control precond defaults from ``karras_head_mode``.

        ``bm_control`` and adjoint ``bms_control`` both supervise the BMS
        energy-based z-target and therefore default to ``precond_variant='bms'``
        with batch coefficient source.  Pretrain ``bms_control`` warm-start uses
        the BM bridge target and keeps ``precond_variant='bm'`` unless overridden.
        """
        if isinstance(raw, cls):
            return raw
        mode = str(karras_head_mode).lower()
        mapping = raw if isinstance(raw, dict) else None
        if mode == "bm_control":
            return cls.from_mapping(
                mapping,
                default_training_coeff_source="batch",
                default_precond_variant="bms",
            )
        if mode == "bms_control":
            default_variant: BmsControlPrecondVariant = (
                "bm" if pretrain_warmstart else "bms"
            )
            return cls.from_mapping(
                mapping,
                default_training_coeff_source="batch",
                default_precond_variant=default_variant,
            )
        return cls.from_mapping(mapping)


@dataclass
class BmsControlPrecondStats:
    """EMA statistics for bridge-native control preconditioning.

    All per-bin tensors have shape ``(n_sigma_bins,)``.  Scalar stats are
    trace-averaged over spatial dimensions (``(1/d) E[||.||^2]`` style).
    Bins are log-spaced in sigma, matching ``BmsPrecondStatsTracker``.
    """

    mu_x: torch.Tensor
    mu_z: torch.Tensor
    s_x_sq: torch.Tensor
    s_z_sq: torch.Tensor
    c_xz: torch.Tensor
    n_updates: torch.Tensor
    sigma_bin_edges: torch.Tensor
    n_sigma_bins: int


class BmsControlPrecondStatsTracker(nn.Module):
    """EMA tracker for bridge-native BMS control preconditioning.

    ``stat_mode='iid'`` (default) maintains one global EMA over all samples.
    ``stat_mode='binned'`` uses log-spaced sigma bins.

    Running statistics are registered as buffers so they serialize with
    :meth:`torch.nn.Module.state_dict` when attached to a controller.
    """

    def __init__(
        self,
        *,
        config: BmsControlPrecondConfig,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.stat_mode = str(config.stat_mode).lower()
        if self.stat_mode == "iid":
            self.n_sigma_bins = 1
        else:
            self.n_sigma_bins = max(int(config.n_sigma_bins), 1)
        dev = device or torch.device("cpu")
        if self.stat_mode == "iid":
            edges = torch.tensor([config.sigma_min, config.sigma_max], device=dev, dtype=torch.float32)
        else:
            edges = torch.logspace(
                math_log10(max(float(config.sigma_min), 1e-12)),
                math_log10(max(float(config.sigma_max), float(config.sigma_min) + 1e-12)),
                self.n_sigma_bins + 1,
                device=dev,
                dtype=torch.float32,
            )
        n = self.n_sigma_bins
        self.register_buffer("mu_x", torch.zeros(n, device=dev, dtype=torch.float32))
        self.register_buffer("mu_z", torch.zeros(n, device=dev, dtype=torch.float32))
        self.register_buffer("s_x_sq", torch.ones(n, device=dev, dtype=torch.float32))
        self.register_buffer("s_z_sq", torch.ones(n, device=dev, dtype=torch.float32))
        self.register_buffer("c_xz", torch.zeros(n, device=dev, dtype=torch.float32))
        self.register_buffer("n_updates", torch.zeros(n, device=dev, dtype=torch.float32))
        self.register_buffer("sigma_bin_edges", edges)
        self.register_buffer("c_xg_ema", torch.zeros((), device=dev, dtype=torch.float32))
        self.register_buffer(
            "sigma_e_sq_ema",
            torch.zeros((), device=dev, dtype=torch.float32),
        )

    @property
    def stats(self) -> BmsControlPrecondStats:
        """Read-only view of running statistics (backward compatible)."""
        return BmsControlPrecondStats(
            mu_x=self.mu_x,
            mu_z=self.mu_z,
            s_x_sq=self.s_x_sq,
            s_z_sq=self.s_z_sq,
            c_xz=self.c_xz,
            n_updates=self.n_updates,
            sigma_bin_edges=self.sigma_bin_edges,
            n_sigma_bins=self.n_sigma_bins,
        )

    # ------------------------------------------------------------------
    # Bin lookup
    # ------------------------------------------------------------------

    def _bin_indices(self, sigma: torch.Tensor) -> torch.Tensor:
        """Return per-sample bin indices (always 0 in IID mode)."""
        if self.stat_mode == "iid":
            return torch.zeros(sigma.reshape(-1).shape[0], dtype=torch.long, device=sigma.device)
        edges = self.sigma_bin_edges.to(sigma.device)
        sig = sigma.reshape(-1).to(dtype=torch.float32)
        idx = torch.bucketize(sig, edges[1:-1])
        return idx.clamp(min=0, max=self.n_sigma_bins - 1)

    @staticmethod
    def _batch_moments(
        x_flat: torch.Tensor,
        z_flat: torch.Tensor,
        n_real: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu_x_b = (x_flat.sum(dim=1) / n_real).mean()
        mu_z_b = (z_flat.sum(dim=1) / n_real).mean()
        x_c = x_flat - mu_x_b
        z_c = z_flat - mu_z_b
        s_x_sq_b = ((x_c.pow(2).sum(dim=1)) / n_real).mean()
        s_z_sq_b = ((z_c.pow(2).sum(dim=1)) / n_real).mean()
        c_xz_b = ((x_c * z_c).sum(dim=1) / n_real).mean()
        return mu_x_b, mu_z_b, s_x_sq_b, s_z_sq_b, c_xz_b

    def _prepare_batch_tensors(
        self,
        x_t: torch.Tensor,
        z: torch.Tensor,
        sigma: torch.Tensor,
        atom_mask: torch.Tensor | None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        x = x_t.detach().float()
        zt = z.detach().float()
        sig = sigma.reshape(-1).to(dtype=torch.float32, device=x.device)
        if atom_mask is not None:
            mask_3d = atom_mask.unsqueeze(-1).float().to(x.device)
            x = x * mask_3d
            zt = zt * mask_3d
            n_real = atom_mask.float().sum(dim=1).clamp(min=1.0) * 3.0
        else:
            n_real = torch.full(
                (x.shape[0],),
                float(x.shape[1] * x.shape[2]),
                dtype=torch.float32,
                device=x.device,
            )
        x_flat = x.reshape(x.shape[0], -1)
        z_flat = zt.reshape(zt.shape[0], -1)
        return x, zt, sig, x_flat, z_flat, n_real

    def _build_coeff_dict(
        self,
        sigma: torch.Tensor,
        mu_x: torch.Tensor,
        mu_z: torch.Tensor,
        s_x_sq: torch.Tensor,
        s_z_sq: torch.Tensor,
        c_xz: torch.Tensor,
        warm: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        eps = float(self.config.eps_num)
        denom = s_x_sq + eps
        c_in = torch.where(warm, 1.0 / denom.sqrt(), torch.ones_like(denom))
        c_skip = torch.where(warm, c_xz / denom, torch.zeros_like(c_xz))
        residual_var = (s_z_sq - c_xz.pow(2) / denom).clamp(min=eps)
        c_out = torch.where(warm, residual_var.sqrt(), torch.ones_like(residual_var))
        c_noise = bms_control_c_noise(
            sigma.reshape(-1),
            sigma_data=float(self.config.sigma_data),
        )
        return {
            "mu_x": mu_x,
            "mu_z": mu_z,
            "c_in": c_in,
            "c_skip": c_skip,
            "c_out": c_out,
            "c_noise": c_noise,
        }

    def coeffs_from_batch(
        self,
        x_t: torch.Tensor,
        z: torch.Tensor,
        sigma: torch.Tensor,
        atom_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """BatchNorm-style coefficients from the current minibatch only."""
        x, _zt, sig, x_flat, z_flat, n_real = self._prepare_batch_tensors(
            x_t,
            z,
            sigma,
            atom_mask,
        )
        batch_size = int(x.shape[0])
        dev = sig.device

        if self.stat_mode == "iid":
            mu_x_b, mu_z_b, s_x_sq_b, s_z_sq_b, c_xz_b = self._batch_moments(
                x_flat,
                z_flat,
                n_real,
            )
            mu_x = torch.full((batch_size,), float(mu_x_b), device=dev, dtype=torch.float32)
            mu_z = torch.full((batch_size,), float(mu_z_b), device=dev, dtype=torch.float32)
            s_x_sq = torch.full((batch_size,), float(s_x_sq_b), device=dev, dtype=torch.float32)
            s_z_sq = torch.full((batch_size,), float(s_z_sq_b), device=dev, dtype=torch.float32)
            c_xz = torch.full((batch_size,), float(c_xz_b), device=dev, dtype=torch.float32)
            warm = torch.ones(batch_size, device=dev, dtype=torch.bool)
            return self._build_coeff_dict(sig, mu_x, mu_z, s_x_sq, s_z_sq, c_xz, warm)

        idx = self._bin_indices(sig.to(self.sigma_bin_edges.device)).to(dev)
        mu_x = torch.zeros(batch_size, device=dev, dtype=torch.float32)
        mu_z = torch.zeros(batch_size, device=dev, dtype=torch.float32)
        s_x_sq = torch.ones(batch_size, device=dev, dtype=torch.float32)
        s_z_sq = torch.ones(batch_size, device=dev, dtype=torch.float32)
        c_xz = torch.zeros(batch_size, device=dev, dtype=torch.float32)
        warm = torch.zeros(batch_size, device=dev, dtype=torch.bool)
        for b in range(self.n_sigma_bins):
            mask = idx == b
            if not bool(mask.any()):
                continue
            mu_x_b, mu_z_b, s_x_sq_b, s_z_sq_b, c_xz_b = self._batch_moments(
                x_flat[mask],
                z_flat[mask],
                n_real[mask.to(n_real.device)],
            )
            mu_x[mask] = float(mu_x_b)
            mu_z[mask] = float(mu_z_b)
            s_x_sq[mask] = float(s_x_sq_b)
            s_z_sq[mask] = float(s_z_sq_b)
            c_xz[mask] = float(c_xz_b)
            warm[mask] = True
        return self._build_coeff_dict(sig, mu_x, mu_z, s_x_sq, s_z_sq, c_xz, warm)

    def _ema_update_bin(
        self,
        b: int,
        mu_x_b: torch.Tensor,
        mu_z_b: torch.Tensor,
        s_x_sq_b: torch.Tensor,
        s_z_sq_b: torch.Tensor,
        c_xz_b: torch.Tensor,
        count: float,
        *,
        mu_x_table: torch.Tensor,
        mu_z_table: torch.Tensor,
        s_x_sq_table: torch.Tensor,
        s_z_sq_table: torch.Tensor,
        c_xz_table: torch.Tensor,
        n_updates_table: torch.Tensor,
        alpha: float,
    ) -> None:
        mu_x_table[b] = (1.0 - alpha) * mu_x_table[b] + alpha * mu_x_b
        mu_z_table[b] = (1.0 - alpha) * mu_z_table[b] + alpha * mu_z_b
        s_x_sq_table[b] = (1.0 - alpha) * s_x_sq_table[b] + alpha * s_x_sq_b
        s_z_sq_table[b] = (1.0 - alpha) * s_z_sq_table[b] + alpha * s_z_sq_b
        c_xz_table[b] = (1.0 - alpha) * c_xz_table[b] + alpha * c_xz_b
        n_updates_table[b] += count

    # ------------------------------------------------------------------
    # Training update
    # ------------------------------------------------------------------

    def update(
        self,
        x_t: torch.Tensor,
        z: torch.Tensor,
        sigma: torch.Tensor,
        atom_mask: torch.Tensor | None = None,
    ) -> None:
        """Update per-sigma-bin EMA statistics from a training batch.

        Parameters
        ----------
        x_t:
            Bridge states ``(B, N, 3)`` detached from computation graph.
        z:
            Scaled control targets ``(B, N, 3)`` detached.
        sigma:
            Per-sample EDM noise levels, shape ``(B,)``.  Must be in
            ``[sigma_min, sigma_max]``; out-of-range values are clamped to
            the nearest bin.
        atom_mask:
            Real-atom mask ``(B, N)``; ``None`` means all atoms real.
        """
        if not self.config.estimate_stats:
            return

        x, zt, sig, x_flat, z_flat, n_real = self._prepare_batch_tensors(
            x_t,
            z,
            sigma,
            atom_mask,
        )

        alpha = float(self.config.ema_alpha)
        mu_x_table = self.mu_x.to(x.device)
        mu_z_table = self.mu_z.to(x.device)
        s_x_sq_table = self.s_x_sq.to(x.device)
        s_z_sq_table = self.s_z_sq.to(x.device)
        c_xz_table = self.c_xz.to(x.device)
        n_updates_table = self.n_updates.to(x.device)

        if self.stat_mode == "iid":
            moments = self._batch_moments(x_flat, z_flat, n_real)
            self._ema_update_bin(
                0,
                *moments,
                float(x.shape[0]),
                mu_x_table=mu_x_table,
                mu_z_table=mu_z_table,
                s_x_sq_table=s_x_sq_table,
                s_z_sq_table=s_z_sq_table,
                c_xz_table=c_xz_table,
                n_updates_table=n_updates_table,
                alpha=alpha,
            )
        else:
            idx = self._bin_indices(sig.to(self.sigma_bin_edges.device))
            for b in range(self.n_sigma_bins):
                mask = idx == b
                if not bool(mask.any()):
                    continue
                moments = self._batch_moments(
                    x_flat[mask],
                    z_flat[mask],
                    n_real[mask.to(n_real.device)],
                )
                self._ema_update_bin(
                    b,
                    *moments,
                    float(mask.sum()),
                    mu_x_table=mu_x_table,
                    mu_z_table=mu_z_table,
                    s_x_sq_table=s_x_sq_table,
                    s_z_sq_table=s_z_sq_table,
                    c_xz_table=c_xz_table,
                    n_updates_table=n_updates_table,
                    alpha=alpha,
                )

        self.mu_x.copy_(mu_x_table.to(self.mu_x.device))
        self.mu_z.copy_(mu_z_table.to(self.mu_z.device))
        self.s_x_sq.copy_(s_x_sq_table.to(self.s_x_sq.device))
        self.s_z_sq.copy_(s_z_sq_table.to(self.s_z_sq.device))
        self.c_xz.copy_(c_xz_table.to(self.c_xz.device))
        self.n_updates.copy_(n_updates_table.to(self.n_updates.device))

    # ------------------------------------------------------------------
    # Coefficient lookup (frozen; for inference/training assembly)
    # ------------------------------------------------------------------

    def coeffs_for_sigma(
        self,
        sigma: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Return per-sample frozen preconditioning coefficients.

        All lookups use sigma directly — no gamma conversion required.
        ``c_noise`` uses ``log(sigma / sigma_data) / 4`` (Boltz-native).

        Returns a dict with keys ``mu_x``, ``mu_z``, ``c_in``, ``c_skip``,
        ``c_out``, ``c_noise`` — all shape ``(B,)`` float32 tensors on the
        same device as ``sigma``.

        Cold-start bins (``n_updates < cold_start_n_steps``) return identity
        defaults: ``mu_x=0``, ``mu_z=0``, ``c_skip=0``, ``c_out=1``, ``c_in=1``.
        """
        cold = int(self.config.cold_start_n_steps)
        dev = sigma.device
        sig = sigma.reshape(-1).to(dtype=torch.float32)
        idx = self._bin_indices(sig.to(self.sigma_bin_edges.device)).to(dev)

        mu_x_t = self.mu_x.to(dev)
        mu_z_t = self.mu_z.to(dev)
        s_x_sq_t = self.s_x_sq.to(dev)
        s_z_sq_t = self.s_z_sq.to(dev)
        c_xz_t = self.c_xz.to(dev)
        n_up_t = self.n_updates.to(dev)

        mu_x_b = mu_x_t[idx]
        mu_z_b = mu_z_t[idx]
        s_x_sq_b = s_x_sq_t[idx]
        s_z_sq_b = s_z_sq_t[idx]
        c_xz_b = c_xz_t[idx]
        n_up_b = n_up_t[idx]

        warm = n_up_b >= float(cold)
        return self._build_coeff_dict(sig, mu_x_b, mu_z_b, s_x_sq_b, s_z_sq_b, c_xz_b, warm)

    @staticmethod
    def _batch_has_distinct_x1(
        x1: torch.Tensor,
        atom_mask: torch.Tensor | None,
        *,
        tol: float,
    ) -> bool:
        """True when the batch contains at least two non-identical endpoint rows."""
        from tps_cofolding.core.preconditioning import subtract_com

        x = subtract_com(x1.detach(), atom_mask)
        if atom_mask is not None:
            mask = atom_mask.unsqueeze(-1).to(x.dtype)
            x = x * mask
        if x.shape[0] < 2:
            return False
        ref = x[0:1]
        diff_sq = (x - ref).pow(2).sum(dim=(1, 2))
        return bool((diff_sq > tol * tol).any().item())

    @staticmethod
    def _resolve_bms_scalar_estimates(
        x1: torch.Tensor,
        grad_e_over_tau: torch.Tensor,
        atom_mask: torch.Tensor | None,
        *,
        eps_num: float,
    ) -> tuple[float, float]:
        """Batch ensemble moments (Option 2): zero for replicated single X₁."""
        from tps_cofolding.core.preconditioning import (
            estimate_c_xg_batch,
            estimate_sigma_e_sq_batch,
        )

        if not BmsControlPrecondStatsTracker._batch_has_distinct_x1(
            x1,
            atom_mask,
            tol=max(float(eps_num), 1e-12),
        ):
            return 0.0, 0.0

        c_xg = estimate_c_xg_batch(x1, grad_e_over_tau, atom_mask=atom_mask)
        sigma_e_sq = estimate_sigma_e_sq_batch(grad_e_over_tau, atom_mask=atom_mask)
        return c_xg, sigma_e_sq

    def update_bms_data_scalars(
        self,
        x1: torch.Tensor,
        grad_e_over_tau: torch.Tensor,
        atom_mask: torch.Tensor | None = None,
    ) -> None:
        """EMA-update ``C_Xg`` and ``sigma_E^2`` for analytical BMS z-hat coefficients."""
        if not self.config.estimate_stats:
            return

        c_xg_batch, sigma_e_batch = self._resolve_bms_scalar_estimates(
            x1,
            grad_e_over_tau,
            atom_mask,
            eps_num=float(self.config.eps_num),
        )
        alpha = float(self.config.bms_scalar_ema_alpha)
        self.c_xg_ema.mul_(1.0 - alpha).add_(alpha * c_xg_batch)
        self.sigma_e_sq_ema.mul_(1.0 - alpha).add_(alpha * sigma_e_batch)

    def _resolve_bms_scalars(
        self,
        controller: Any,
        *,
        x1: torch.Tensor | None = None,
        grad_e_over_tau: torch.Tensor | None = None,
        atom_mask: torch.Tensor | None = None,
    ) -> tuple[float, float]:
        """BatchNorm-style: batch estimates in training, EMA at eval."""
        use_batch = (
            bool(getattr(controller, "training", False))
            and str(self.config.training_coeff_source).lower() == "batch"
            and x1 is not None
            and grad_e_over_tau is not None
        )
        if use_batch:
            return self._resolve_bms_scalar_estimates(
                x1,
                grad_e_over_tau,
                atom_mask,
                eps_num=float(self.config.eps_num),
            )
        return float(self.c_xg_ema.item()), float(self.sigma_e_sq_ema.item())

    def analytical_coeffs_for_sigma(
        self,
        sigma: torch.Tensor,
        controller: Any,
        *,
        x1: torch.Tensor | None = None,
        grad_e_over_tau: torch.Tensor | None = None,
        atom_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Closed-form z-hat coefficients; optional batch ``C_Xg`` / ``sigma_E^2``."""
        from tps_cofolding.core.preconditioning import (
            karras_coeffs_zhat_bm,
            karras_coeffs_zhat_bms,
        )

        h1 = float(getattr(controller, "h1", 1.0))
        sigma_data = float(getattr(controller, "sigma_data", self.config.sigma_data))
        sig = sigma.reshape(-1).to(dtype=torch.float32)
        variant = str(self.config.precond_variant).lower()
        if variant == "bm":
            coeffs = karras_coeffs_zhat_bm(sig, h1=h1, sigma_data=sigma_data)
        elif variant == "bms":
            c_xg, sigma_e_sq = self._resolve_bms_scalars(
                controller,
                x1=x1,
                grad_e_over_tau=grad_e_over_tau,
                atom_mask=atom_mask,
            )
            coeffs = karras_coeffs_zhat_bms(
                sig,
                h1=h1,
                sigma_data=sigma_data,
                c_xg=c_xg,
                sigma_e_sq=sigma_e_sq,
            )
        else:
            raise ValueError(f"Unknown precond_variant {variant!r}")
        return {
            "mu_x": coeffs.mu_x,
            "mu_z": coeffs.mu_z,
            "c_in": coeffs.c_in,
            "c_skip": coeffs.c_skip,
            "c_out": coeffs.c_out,
            "c_noise": coeffs.c_noise,
        }

    def warm_fraction(self) -> float:
        """Fraction of sigma bins with ``n_updates >= cold_start_n_steps``."""
        cold = int(self.config.cold_start_n_steps)
        n_up = self.n_updates
        if n_up.numel() == 0:
            return 0.0
        return float((n_up >= float(cold)).float().mean().item())

    # ------------------------------------------------------------------
    # Checkpoint serialization
    # ------------------------------------------------------------------

    def state_dict(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        sd = super().state_dict(*args, **kwargs)
        sd["n_sigma_bins"] = self.n_sigma_bins
        sd["config"] = {
            "ema_alpha": self.config.ema_alpha,
            "stat_mode": self.config.stat_mode,
            "n_sigma_bins": self.config.n_sigma_bins,
            "sigma_min": self.config.sigma_min,
            "sigma_max": self.config.sigma_max,
            "eps_num": self.config.eps_num,
            "estimate_stats": self.config.estimate_stats,
            "cold_start_n_steps": self.config.cold_start_n_steps,
            "training_coeff_source": self.config.training_coeff_source,
            "sigma_data": self.config.sigma_data,
            "use_analytical_coeffs": self.config.use_analytical_coeffs,
            "precond_variant": self.config.precond_variant,
            "bms_scalar_ema_alpha": self.config.bms_scalar_ema_alpha,
        }
        return sd

    def load_state_dict(self, state: dict[str, Any], strict: bool = True) -> None:
        cfg_raw = state.get("config")
        if isinstance(cfg_raw, dict):
            self.config = BmsControlPrecondConfig.from_mapping(cfg_raw)
            self.stat_mode = str(self.config.stat_mode).lower()
        if "n_sigma_bins" in state:
            self.n_sigma_bins = int(state["n_sigma_bins"])
        buffer_state = {
            k: v
            for k, v in state.items()
            if k in {
                "mu_x",
                "mu_z",
                "s_x_sq",
                "s_z_sq",
                "c_xz",
                "n_updates",
                "sigma_bin_edges",
                "c_xg_ema",
                "sigma_e_sq_ema",
            }
        }
        if buffer_state:
            super().load_state_dict(buffer_state, strict=False)


__all__ = [
    "BmsCOutMode",
    "BmsCSkipMode",
    "BmsControlPrecondConfig",
    "BmsControlPrecondStats",
    "BmsControlPrecondStatsTracker",
    "BmsControlPrecondVariant",
    "BmsControlTrainingCoeffSource",
    "BmsPrecondConfig",
    "BmsPrecondStats",
    "BmsPrecondStatsTracker",
]
