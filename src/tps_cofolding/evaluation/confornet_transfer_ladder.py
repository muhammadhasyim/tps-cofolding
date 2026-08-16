"""Homology ladder for ConforNet transfer from TM_0287v2 outward-facing.

Ranks five two-state targets by US-align TM-score against the source
references (4Q4A_B / 6QV1_B). The pretrained ConforNet
``TM_0287v2_6QV1_B.pt`` is a one-state steer; this module scores whether
samples still occupy both reference states as topological distance grows.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml
from scipy.stats import spearmanr

from tps_cofolding.evaluation.suite.recall import both_states_coverage
from tps_cofolding.paths import repo_root

__all__ = [
    "DEFAULT_MANIFEST",
    "SOURCE_ID",
    "LadderScore",
    "RungScore",
    "TransferRung",
    "diversity_index",
    "hypothesis_decay",
    "load_ladder",
    "score_ladder",
    "score_rung",
    "tm_distance",
    "two_state_fractions",
]

SOURCE_ID = "TM_0287v2"
DEFAULT_MANIFEST = Path(
    "data/benchmarks/confornets/transfer_ladder/tm0287v2_of.yaml"
)


def tm_distance(tm_avg: float) -> float:
    """Length-symmetric TM-score converted to a distance in ``[0, 1]``."""
    return float(1.0 - float(tm_avg))


def diversity_index(frac_state_0: float, frac_state_1: float) -> float:
    """Balance of the two reference basins.

    ``1`` when both states are equally occupied, ``0`` when one (or both)
    is empty. Equals ``2 min(f0, f1) / (f0 + f1)``.
    """
    f0 = float(frac_state_0)
    f1 = float(frac_state_1)
    total = f0 + f1
    if total <= 0.0:
        return 0.0
    return float(2.0 * min(f0, f1) / total)


def two_state_fractions(
    rmsd_by_state: np.ndarray,
    taus: tuple[float, float] | Sequence[float],
) -> tuple[float, float]:
    """Fraction of samples within ``taus[s]`` of each reference state."""
    rmsd = np.asarray(rmsd_by_state, dtype=np.float64)
    if rmsd.ndim != 2 or rmsd.shape[1] != 2:
        raise ValueError(f"rmsd_by_state must be (n, 2), got {rmsd.shape}")
    tau0, tau1 = float(taus[0]), float(taus[1])
    n = rmsd.shape[0]
    if n == 0:
        return 0.0, 0.0
    return (
        float(np.mean(rmsd[:, 0] <= tau0)),
        float(np.mean(rmsd[:, 1] <= tau1)),
    )


@dataclass(frozen=True)
class TransferRung:
    """One protein on the TM_0287v2 transfer ladder."""

    target_id: str
    group: str
    tm_avg: float
    tm_distance: float
    usalign_seq_id: float
    tau_a: float
    trained_state_ref: str
    state_refs: tuple[str, ...]
    query_json: str = ""
    pdb_paths: tuple[str, ...] = ()
    rung: int = 0

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> "TransferRung":
        tm_avg = float(raw["tm_avg"])
        return cls(
            target_id=str(raw["target_id"]),
            group=str(raw["group"]),
            tm_avg=tm_avg,
            tm_distance=float(raw.get("tm_distance", tm_distance(tm_avg))),
            usalign_seq_id=float(raw["usalign_seq_id"]),
            tau_a=float(raw["tau_a"]),
            trained_state_ref=str(raw["trained_state_ref"]),
            state_refs=tuple(str(x) for x in raw["state_refs"]),
            query_json=str(raw.get("query_json", "")),
            pdb_paths=tuple(str(x) for x in raw.get("pdb_paths", ())),
            rung=int(raw.get("rung", 0)),
        )


@dataclass(frozen=True)
class RungScore:
    target_id: str
    tm_distance: float
    frac_state_0: float
    frac_state_1: float
    diversity_index: float
    both_states_coverage: float


@dataclass(frozen=True)
class LadderScore:
    rungs: tuple[RungScore, ...]
    spearman_rho: float
    spearman_p: float


def load_ladder(manifest: Path | None = None) -> list[TransferRung]:
    path = Path(manifest) if manifest is not None else repo_root() / DEFAULT_MANIFEST
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    rungs = [TransferRung.from_mapping(row) for row in payload["rungs"]]
    rungs.sort(key=lambda r: (r.tm_distance, r.rung, r.target_id))
    return rungs


def score_rung(
    rmsd_by_state: np.ndarray,
    *,
    tau_a: float,
    budget: int = 20,
    n_boot: int = 100,
    seed: int = 0,
    target_id: str = "",
    tm_dist: float = 0.0,
) -> RungScore:
    rmsd = np.asarray(rmsd_by_state, dtype=np.float64)
    taus = (float(tau_a), float(tau_a))
    f0, f1 = two_state_fractions(rmsd, taus)
    cov = both_states_coverage(
        rmsd, np.asarray(taus, dtype=np.float64), b=budget, n_boot=n_boot, seed=seed
    )
    return RungScore(
        target_id=target_id,
        tm_distance=float(tm_dist),
        frac_state_0=f0,
        frac_state_1=f1,
        diversity_index=diversity_index(f0, f1),
        both_states_coverage=float(cov.mean),
    )


def score_ladder(
    rungs: Sequence[TransferRung],
    rmsds: Sequence[np.ndarray],
    *,
    budget: int = 20,
    n_boot: int = 100,
    seed: int = 0,
) -> LadderScore:
    if len(rungs) != len(rmsds):
        raise ValueError(f"rungs ({len(rungs)}) != rmsds ({len(rmsds)})")
    scored: list[RungScore] = []
    for rung, rmsd in zip(rungs, rmsds):
        scored.append(
            score_rung(
                rmsd,
                tau_a=rung.tau_a,
                budget=budget,
                n_boot=n_boot,
                seed=seed,
                target_id=rung.target_id,
                tm_dist=rung.tm_distance,
            )
        )
    dists = np.array([s.tm_distance for s in scored], dtype=np.float64)
    divs = np.array([s.diversity_index for s in scored], dtype=np.float64)
    if np.unique(dists).size < 2 or np.unique(divs).size < 2:
        rho, pval = float("nan"), float("nan")
    else:
        rho, pval = spearmanr(dists, divs)
        rho = float(rho)
        pval = float(pval)
    return LadderScore(rungs=tuple(scored), spearman_rho=rho, spearman_p=pval)


def hypothesis_decay(result: LadderScore, *, min_abs_rho: float = 0.2) -> bool:
    """True when two-state diversity falls as TM-distance grows."""
    if not np.isfinite(result.spearman_rho):
        return False
    return bool(result.spearman_rho <= -abs(float(min_abs_rho)))
