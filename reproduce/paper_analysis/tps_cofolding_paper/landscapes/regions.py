"""Named regions and state marks of the paper, and the chances it quotes for them.

Every chance in the paper is the probability that one generated structure falls in a region
(:mod:`tps_cofolding.analysis.populations`). Two kinds of region occur:

* the **basin of a state**: the watershed basin on the reading of the independent draws, counted over those draws
  (``iid_count`` of the state; :func:`state_chances` reads it off a merged document). A state that no independent
  draw reaches, and every state of a target without independent draws (the Runs N' Poses complexes), takes the
  mass of its basin on the pooled surface instead (``population_basin``);
* an **explicit cut** on one stored collective variable (:data:`REGIONS`), counted over the independent draws
  (:func:`region_chance`), or, for the Runs N' Poses complexes, summed over the weights of the one cell
  (:func:`weighted_region_chance`).

Chances that are cut on a quantity computed from the structures rather than stored with the samples (the
displacement of the SH2 and SH3 domains of Src beyond 5 angstrom after superposing the kinase core) are not
covered here.

:data:`MARKS` are points of the plane that the paper names without their being states of a reading.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from tps_cofolding.analysis import Chance, Consensus, WeightedChance, count_chance, interval, plain, weighted_chance
from tps_cofolding_paper.landscapes.targets import scale

__all__ = ["MARKS", "REGIONS", "Region", "chance_text", "region_chance", "state_chances", "weighted_region_chance"]


@dataclass(frozen=True)
class Region:
    """An explicit cut: ``low <= cv < high`` in the unit of the analysis (angstrom for lengths).

    Attributes
    ----------
    target :
        The target in the index of all cells.
    name :
        What the paper calls the region.
    cv :
        The stored collective variable that is cut.
    low, high :
        The interval; an open end is infinite.
    unit_scale :
        Factor from the stored unit to the unit of the cut; ``None`` takes the table of the landscape planes
        (:func:`~tps_cofolding_paper.landscapes.targets.scale`).
    last_round :
        Only draws up to this round are counted (``None``: all).
    """

    target: str
    name: str
    cv: str
    low: float = -np.inf
    high: float = np.inf
    unit_scale: float | None = None
    last_round: int | None = None

    def mask(self, values: np.ndarray, round: np.ndarray | None = None) -> np.ndarray:
        """Which samples lie in the region, from the stored values of its collective variable."""
        factor = scale(self.cv) if self.unit_scale is None else self.unit_scale
        inside = interval(np.asarray(values) * factor, self.low, self.high)
        if self.last_round is not None and round is not None:
            inside &= np.asarray(round) <= self.last_round
        return inside


#: The explicit cuts behind chances quoted in the paper.
REGIONS: tuple[Region, ...] = (
    # p38alpha with 4-FPP, alone and with SB203580: a pose counts when the ligand lies within 2 A RMSD of its
    # crystal copy, at the ATP site and at the lipid pocket
    Region("p38a_4fpp", "ATP-site pose", "ligand_rmsd_xtal", high=2.0),
    Region("p38a_4fpp", "lipid-pocket pose", "ligand_rmsd_site2_xtal", high=2.0),
    Region("p38a_sb203580_4fpp", "ATP-site pose", "ligand_rmsd_xtal", high=2.0),
    Region("p38a_sb203580_4fpp", "lipid-pocket pose", "ligand_rmsd_site2_xtal", high=2.0),
    # EF-Tu with GDP, draws up to round 2616: switch I against the GTP form (stored in nm), domain I against the
    # GDP form
    Region("eftu_gdp", "closed switch", "rmsd_to_gtp_switch1", high=4.0, unit_scale=10.0, last_round=2616),
    Region("eftu_gdp", "hairpin state 1", "rmsd_to_gtp_switch1", low=5.0, high=8.5, unit_scale=10.0, last_round=2616),
    Region("eftu_gdp", "hairpin state 2", "rmsd_to_gtp_switch1", low=8.5, high=12.5, unit_scale=10.0, last_round=2616),
    Region("eftu_gdp", "open form", "rmsd_to_gdp_form", high=10.0, unit_scale=10.0, last_round=2616),
    # Runs N' Poses: states told apart by the ligand RMSD to the crystal at the ridges of the landscape
    Region("rnp_8cjg", "state 1", "ligand_rmsd_xtal", high=3.82),
    Region("rnp_8cjg", "state 2", "ligand_rmsd_xtal", low=3.82),
    Region("rnp_8c3u", "state 2", "ligand_rmsd_xtal", high=22.55),
    Region("rnp_8c3u", "state 1", "ligand_rmsd_xtal", low=22.55, high=26.75),
    Region("rnp_8c3u", "state 3", "ligand_rmsd_xtal", low=26.75),
)

#: Named points of a target's plane, in the units of the analysis.
MARKS: dict[str, dict[str, tuple[float, float]]] = {
    # chignolin on (Asp3 N - Gly7 O, Asp3 N - Thr8 O): the frayed minimum and the extended chain
    "chignolin": {"frayed": (4.5, 6.9), "extended": (15.2, 17.6)},
}


def region_chance(region: Region, values: np.ndarray, round: np.ndarray | None = None) -> Chance:
    """The chance of a region as the share of independent draws in it.

    ``values`` are the stored values of the region's collective variable for every draw. With ``last_round`` set
    on the region, ``round`` must be given and the draws after that round are left out of the count and of the
    total.
    """
    inside = region.mask(values, round)
    if region.last_round is not None:
        if round is None:
            raise ValueError(f"region {region.name!r} is limited to round {region.last_round}: pass the rounds")
        n = int((np.asarray(round) <= region.last_round).sum())
    else:
        n = len(inside)
    return count_chance(int(inside.sum()), n)


def weighted_region_chance(region: Region, values: np.ndarray, weights: np.ndarray) -> WeightedChance:
    """The chance of a region as the share of a biased cell's weights in it.

    Samples whose value or weight is not finite, or whose weight is not positive, are left out.
    """
    v, w = np.asarray(values, dtype=float), np.asarray(weights, dtype=float)
    ok = np.isfinite(v) & np.isfinite(w) & (w > 0)
    return weighted_chance(region.mask(v[ok]), w[ok])


def state_chances(document: Consensus | dict[str, Any]) -> dict[int, dict[str, Any]]:
    """The chance of every state of a merged document, with where it comes from.

    Per state id: ``chance``; ``source`` (``"independent draws"`` when the state's basin on the reading of the
    independent draws holds draws, else ``"pooled surface"``); for the former ``n_in``, ``n`` and the counting
    error ``sigma``; and ``population_basin``, the mass of the basin on the pooled surface, for comparison.
    """
    doc = plain(document) if isinstance(document, Consensus) else document
    n = sum(c["n"] for c in doc["cells"] if c["method"] == "iid")
    out: dict[int, dict[str, Any]] = {}
    for s in doc["states"]:
        if s.get("iid_count") and n:
            c = count_chance(s["iid_count"], n)
            out[s["id"]] = {"chance": c.p, "source": "independent draws", "n_in": c.n_in, "n": c.n, "sigma": c.sigma,
                            "population_basin": s.get("population_basin")}
        else:
            out[s["id"]] = {"chance": s["population_pooled"], "source": "pooled surface",
                            "population_basin": s.get("population_basin")}
    return out


def chance_text(n_in: int, n: int) -> str:
    """A chance in percent as the paper prints it: two significant figures, one when fewer than ten draws are
    in the region."""
    return f"{100 * n_in / n:.{2 if n_in >= 10 else 1}g}%"
