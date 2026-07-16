"""KPIs for Boltz generative-prior exploration (vs i.i.d., not MD)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

__all__ = [
    "PriorExploreKPIs",
    "SECONDARY_BASIN",
    "bias_v_contrast_kbt",
    "compute_prior_explore_kpis",
    "occupancy_secondary_basin",
    "phi_neg_rate",
    "warn_if_bias_saturated",
]


# Secondary Boltz alanine prior lobe (from ~196k i.i.d. samples).
SECONDARY_BASIN = {
    "phi_min": 1.2,
    "phi_max": 1.7,
    "psi_min": -2.5,
    "psi_max": -1.5,
}


@dataclass(frozen=True)
class PriorExploreKPIs:
    """Snapshot comparing OneOPES replica-0 / bias state to i.i.d. prior."""

    n_replica0: int
    n_iid: int
    completed_round: int
    n_kernels: int
    secondary_frac_replica0: float
    secondary_frac_iid: float
    secondary_ratio_vs_iid: float
    phi_neg_frac_replica0: float
    phi_neg_frac_iid: float
    v_contrast_kbt: float
    v_min_kbt: float
    v_max_kbt: float
    epsilon_saturated: bool
    reshuffle_frac_events: float | None
    deposits_per_round_est: float | None
    biasfactor: float | None
    barrier: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def occupancy_secondary_basin(
    phi: np.ndarray,
    psi: np.ndarray,
    *,
    basin: Mapping[str, float] | None = None,
) -> float:
    """Fraction of samples in the secondary (φ,ψ) prior lobe."""
    b = dict(SECONDARY_BASIN if basin is None else basin)
    phi = np.asarray(phi, dtype=np.float64).ravel()
    psi = np.asarray(psi, dtype=np.float64).ravel()
    if phi.size == 0:
        return 0.0
    mask = (
        (phi >= float(b["phi_min"]))
        & (phi <= float(b["phi_max"]))
        & (psi >= float(b["psi_min"]))
        & (psi <= float(b["psi_max"]))
    )
    return float(mask.mean())


def phi_neg_rate(phi: np.ndarray) -> float:
    phi = np.asarray(phi, dtype=np.float64).ravel()
    if phi.size == 0:
        return 0.0
    return float((phi < 0.0).mean())


def bias_v_contrast_kbt(
    bias: Any,
    *,
    n_bins: int = 36,
) -> tuple[float, float, float]:
    """Return ``(v_min, v_max, contrast)`` in units of kBT on a φ/ψ grid."""
    kbt = float(getattr(bias, "kbt", 1.0) or 1.0)
    axis = np.linspace(-math.pi, math.pi, int(n_bins))
    vals: list[float] = []
    for psi in axis:
        for phi in axis:
            cv = torch.tensor([phi, psi], dtype=torch.float64)
            v = bias.evaluate(cv)
            if isinstance(v, torch.Tensor):
                vals.append(float(v.detach().cpu().reshape(-1)[0].item()) / kbt)
            else:
                vals.append(float(v) / kbt)
    arr = np.asarray(vals, dtype=np.float64)
    v_min = float(np.min(arr))
    v_max = float(np.max(arr))
    return v_min, v_max, float(v_max - v_min)


def warn_if_bias_saturated(
    contrast_kbt: float,
    *,
    threshold_kbt: float = 1.0,
) -> str | None:
    """Return a warning string if explore bias contrast is below ``threshold_kbt``."""
    if contrast_kbt < float(threshold_kbt):
        return (
            f"OPES bias ε-saturation: V contrast={contrast_kbt:.3f} kBT "
            f"< {threshold_kbt:.3f} kBT — explore drive is effectively dead"
        )
    return None


def _cvs_from_replica0_samples(samples: Sequence[Any]) -> np.ndarray:
    rows: list[tuple[float, ...]] = []
    for item in samples:
        if hasattr(item, "cv"):
            cv = tuple(float(v) for v in item.cv)
        elif isinstance(item, dict):
            cv = tuple(float(v) for v in item["cv"])
        else:
            continue
        if len(cv) >= 2:
            rows.append(cv[:2])
    if not rows:
        return np.zeros((0, 2), dtype=np.float64)
    return np.asarray(rows, dtype=np.float64)


def _shared_bias_from_checkpoint(st: Mapping[str, Any]) -> Any | None:
    from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias

    bg = st.get("bias_graph") or {}
    nodes = bg.get("nodes") or {}
    slots = bg.get("replica_slots") or []
    if not slots or not nodes:
        return None
    explore_id = slots[0].get("explore")
    if not explore_id:
        return None
    node = nodes.get(explore_id) or {}
    inner_id = node.get("inner_id")
    state = None
    if inner_id and nodes.get(inner_id, {}).get("state") is not None:
        state = nodes[inner_id]["state"]
    elif node.get("state") is not None:
        state = node["state"]
    if not isinstance(state, dict):
        return None
    return TorchOPESBias.from_state_dict(dict(state), device="cpu", dtype=torch.float64)


def compute_prior_explore_kpis(
    checkpoint_state: Mapping[str, Any],
    *,
    iid_phi: np.ndarray | None = None,
    iid_psi: np.ndarray | None = None,
    iid_dir: Path | str | None = None,
    event_stats: Sequence[Mapping[str, Any]] | None = None,
    v_n_bins: int = 36,
    saturation_threshold_kbt: float = 1.0,
) -> PriorExploreKPIs:
    """Compute prior-exploration KPIs from a OneOPES checkpoint ``state.pt`` dict."""
    if iid_phi is None or iid_psi is None:
        if iid_dir is None:
            raise ValueError("provide iid_phi/iid_psi or iid_dir with *.npy samples")
        root = Path(iid_dir)
        iid_phi = np.load(root / "phi_samples.npy")
        iid_psi = np.load(root / "psi_samples.npy")
    iid_phi = np.asarray(iid_phi, dtype=np.float64).ravel()
    iid_psi = np.asarray(iid_psi, dtype=np.float64).ravel()
    n_iid = int(min(iid_phi.size, iid_psi.size))
    iid_phi = iid_phi[:n_iid]
    iid_psi = iid_psi[:n_iid]

    cvs = _cvs_from_replica0_samples(checkpoint_state.get("replica0_samples") or [])
    sec_r0 = occupancy_secondary_basin(cvs[:, 0], cvs[:, 1]) if len(cvs) else 0.0
    sec_iid = occupancy_secondary_basin(iid_phi, iid_psi)
    ratio = sec_r0 / sec_iid if sec_iid > 0 else float("nan")

    bias = _shared_bias_from_checkpoint(checkpoint_state)
    v_min = v_max = contrast = float("nan")
    n_kernels = 0
    biasfactor = None
    barrier = None
    if bias is not None:
        v_min, v_max, contrast = bias_v_contrast_kbt(bias, n_bins=v_n_bins)
        n_kernels = int(getattr(bias, "n_kernels", 0) or 0)
        biasfactor = float(getattr(bias, "biasfactor", float("nan")))
        barrier = float(getattr(bias, "barrier", float("nan")))

    events = list(event_stats if event_stats is not None else (checkpoint_state.get("event_stats") or []))
    n_move = sum(1 for e in events if e.get("move") in ("shoot", "reshuffle"))
    n_reshuffle = sum(1 for e in events if e.get("move") == "reshuffle")
    reshuffle_frac = (n_reshuffle / n_move) if n_move else None

    completed = int(checkpoint_state.get("completed_round", 0))
    deposits_est = None
    if completed > 0 and n_kernels > 0:
        deposits_est = float(n_kernels) / float(completed)

    saturated = bool(
        np.isfinite(contrast) and contrast < float(saturation_threshold_kbt)
    )

    return PriorExploreKPIs(
        n_replica0=int(len(cvs)),
        n_iid=n_iid,
        completed_round=completed,
        n_kernels=n_kernels,
        secondary_frac_replica0=sec_r0,
        secondary_frac_iid=sec_iid,
        secondary_ratio_vs_iid=float(ratio),
        phi_neg_frac_replica0=phi_neg_rate(cvs[:, 0]) if len(cvs) else 0.0,
        phi_neg_frac_iid=phi_neg_rate(iid_phi),
        v_contrast_kbt=float(contrast),
        v_min_kbt=float(v_min),
        v_max_kbt=float(v_max),
        epsilon_saturated=saturated,
        reshuffle_frac_events=reshuffle_frac,
        deposits_per_round_est=deposits_est,
        biasfactor=biasfactor,
        barrier=barrier,
    )
