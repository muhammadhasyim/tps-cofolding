"""An ensemble of generated structures against reference structures.

A reference structure is a set of coordinates in the atom order of the model with a mask of the atoms it resolves
(a crystal structure, one model of an NMR ensemble). The comparisons here all work in the frame of a rigid core:
every generated structure is superposed on the core atoms of a reference, and what the rest of the molecule does
is measured in that frame.

:class:`MomentAccumulator`
    one pass over an ensemble: weighted first and second moments of every C-alpha position per label (the whole
    ensemble, a basin, a region) and per block of rounds, and weighted histograms of the RMSD of a measured part
    to every reference. Nothing is subsampled, and the pass can be fed in chunks from a file or a stream.
:class:`ResidueMoments`
    what the pass leaves: small arrays from which the mean structure and the root-mean-square fluctuation (RMSF)
    of any label follow for any choice of blocks, which is what a bootstrap over blocks of rounds needs.
:func:`flexibility`
    the RMSF of every residue against its displacement between two references, as rank and linear correlations
    with a block bootstrap, beside two controls: the displacement shuffled over the residues, and the distance of
    the residue from the centroid of the core, which alone makes distant residues move more in this frame.
:func:`residue_profile`
    the same three curves along the sequence, for a figure.
:func:`label_table`
    chance, number of samples and RMSD quantiles of every label against every reference.
:func:`element_rmsds`, :func:`displaced_chances`
    the RMSD of named parts to their reference positions in the frame of the core, and the chance that a part
    lies beyond a threshold: the chance of a region that is defined by a reference structure.
:func:`share_along_change`
    how much of the fluctuation of a part lies along the change between two references.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tps_cofolding.analysis.settings import ReferenceSettings

__all__ = [
    "MomentAccumulator",
    "ReferenceState",
    "ResidueMoments",
    "block_moments",
    "block_of_round",
    "carry",
    "displaced_chances",
    "element_rmsds",
    "flexibility",
    "histogram_quantiles",
    "label_table",
    "reference_displacement",
    "residue_profile",
    "residues_of",
    "share_along_change",
    "superpose_each",
    "superposition",
    "superpositions",
]


def residues_of(spans: Iterable[tuple[int, int]]) -> list[int]:
    """The residue numbers of inclusive spans ``(first, last)``."""
    return [r for a, b in spans for r in range(a, b + 1)]


def superposition(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation ``R`` and translation ``t`` that carry the atoms ``P`` onto ``Q`` in the least-squares sense:
    ``P @ R.T + t`` lies on ``Q``."""
    pc, qc = P.mean(0), Q.mean(0)
    U, _s, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, qc - R @ pc


def superpositions(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotations ``(n, 3, 3)`` and centroids ``(n, 3)``, ``(3,)`` that carry each ``P[i]`` ``(k, 3)`` onto ``Q``
    ``(k, 3)``; :func:`carry` applies them."""
    cp = P.mean(1)
    cq = Q.mean(0)
    H = np.einsum("nki,kj->nij", P - cp[:, None], Q - cq)
    U, _s, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(np.einsum("nij,njk->nik", np.swapaxes(Vt, 1, 2), np.swapaxes(U, 1, 2))))
    D = np.zeros((len(P), 3, 3))
    D[:, 0, 0] = 1
    D[:, 1, 1] = 1
    D[:, 2, 2] = d
    R = np.einsum("nji,njk,nlk->nil", Vt, D, U)
    return R, cp, cq


def carry(X: np.ndarray, R: np.ndarray, cp: np.ndarray, cq: np.ndarray) -> np.ndarray:
    """Atoms ``X`` ``(n, a, 3)`` in the frame that :func:`superpositions` found."""
    return np.einsum("nij,naj->nai", R, X - cp[:, None]) + cq


def superpose_each(C: np.ndarray, core: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Every structure of ``C`` ``(n, r, 3)`` superposed on ``target`` ``(r, 3)`` over the atoms ``core``
    (a mask or indices); a new array."""
    out = np.array(C, dtype=float)
    for k in range(len(out)):
        R, t = superposition(out[k][core], target[core])
        out[k] = out[k] @ R.T + t
    return out


def block_of_round(rounds: np.ndarray, n_blocks: int) -> np.ndarray:
    """Block of every sample: the rounds cut at their quantiles into ``n_blocks`` blocks of equal count."""
    edges = np.quantile(rounds, np.linspace(0, 1, n_blocks + 1))
    return np.clip(np.searchsorted(edges, rounds, side="right") - 1, 0, n_blocks - 1)


@dataclass(frozen=True)
class ReferenceState:
    """A reference structure in the atom order of the model.

    Attributes
    ----------
    name :
        What it is called (a PDB entry).
    xyz :
        Coordinates ``(atoms, 3)`` in angstrom; rows of unresolved atoms hold anything.
    mask :
        Which atoms the reference resolves.
    """

    name: str
    xyz: np.ndarray
    mask: np.ndarray


@dataclass
class ResidueMoments:
    """Weighted C-alpha moments of an ensemble per label and block, and RMSD histograms to the references.

    Attributes
    ----------
    labels :
        Names of the labels; ``"all"`` is the whole ensemble.
    resn :
        Residue number of every C-alpha, in the order of the arrays.
    S0, S1, S2 :
        Per label and block: the sum of weights ``(L, B)``, of weighted positions ``(L, B, r, 3)`` and of weighted
        squared norms ``(L, B, r)``, in the frame of the core of the first reference.
    rmsd_edges :
        Bin edges of the histograms, in angstrom.
    H :
        Per reference, the weighted histogram ``(L, bins)`` of the C-alpha RMSD of the measured part after
        superposing the core on that reference.
    ref, refmask :
        Per reference, its C-alpha positions ``(r, 3)`` and which of them it resolves.
    """

    labels: list[str]
    resn: np.ndarray
    S0: np.ndarray
    S1: np.ndarray
    S2: np.ndarray
    rmsd_edges: np.ndarray
    H: dict[str, np.ndarray]
    ref: dict[str, np.ndarray]
    refmask: dict[str, np.ndarray]

    @property
    def states(self) -> list[str]:
        """Names of the references, in the order they were given."""
        return list(self.ref)

    def label(self, name: str) -> int:
        return self.labels.index(name)

    def chance(self, name: str) -> float:
        """Share of the total weight in a label."""
        return float(self.S0[self.label(name)].sum() / self.S0[self.label("all")].sum())

    def mean(self, name: str) -> np.ndarray:
        """Weighted mean C-alpha positions of a label."""
        i = self.label(name)
        return self.S1[i].sum(0) / self.S0[i].sum()

    def save(self, path: str | Path) -> Path:
        """Write the arrays as one compressed ``.npz``."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, S0=self.S0, S1=self.S1, S2=self.S2, labels=np.array(self.labels), resn=self.resn,
                            rmsd_bins=self.rmsd_edges, **{f"H_{s}": h for s, h in self.H.items()},
                            **{f"ref_{s}": x for s, x in self.ref.items()},
                            **{f"refmask_{s}": m for s, m in self.refmask.items()})
        return path

    @classmethod
    def load(cls, path: str | Path) -> ResidueMoments:
        """Read what :meth:`save` wrote."""
        with np.load(path) as z:
            states = [k[4:] for k in z.files if k.startswith("ref_")]
            return cls(labels=[str(x) for x in z["labels"]], resn=np.asarray(z["resn"]), S0=z["S0"], S1=z["S1"],
                       S2=z["S2"], rmsd_edges=z["rmsd_bins"], H={s: z[f"H_{s}"] for s in states},
                       ref={s: z[f"ref_{s}"] for s in states},
                       refmask={s: z[f"refmask_{s}"].astype(bool) for s in states})


class MomentAccumulator:
    """One pass over an ensemble for :class:`ResidueMoments`.

    Parameters
    ----------
    labels :
        Names of the labels; every chunk comes with one mask per label.
    ca :
        ``residue number -> column`` of the C-alpha atoms in the coordinates of the model.
    core, measured :
        Residue numbers of the rigid core that is superposed and of the part whose RMSD is recorded.
    states :
        The references; the moments are accumulated in the frame of the core of the first.
    settings :
        Number of blocks and the bins of the RMSD histograms.
    """

    def __init__(self, labels: Sequence[str], ca: Mapping[int, int], core: Sequence[int], measured: Sequence[int],
                 states: Sequence[ReferenceState], settings: ReferenceSettings = ReferenceSettings()) -> None:
        self.settings, self.labels, self.states = settings, list(labels), list(states)
        self.resn = sorted(ca)
        self.core = [ca[r] for r in core if r in ca]
        self.measured = [ca[r] for r in measured if r in ca]
        self.columns = np.array([ca[r] for r in self.resn])
        first = self.states[0]
        self.core_first = [c for c in self.core if first.mask[c]]
        self.edges = np.arange(0.0, settings.rmsd_max + 1e-4, settings.rmsd_bin)
        L, B, r = len(self.labels), settings.n_blocks, len(self.resn)
        self.S0, self.S1, self.S2 = np.zeros((L, B)), np.zeros((L, B, r, 3)), np.zeros((L, B, r))
        self.H = {s.name: np.zeros((L, len(self.edges) - 1)) for s in self.states}

    def add(self, X: np.ndarray, weights: np.ndarray, blocks: np.ndarray, masks: Sequence[np.ndarray]) -> None:
        """Add a chunk: coordinates ``(n, atoms, 3)``, the weight and block of every structure, and one mask
        ``(n,)`` per label."""
        first = self.states[0]
        R, cp, cq = superpositions(X[:, self.core_first], first.xyz[self.core_first])
        Xa = carry(X[:, self.columns], R, cp, cq)
        for li, mm in enumerate(masks):
            if not mm.any():
                continue
            wm = weights[mm]
            np.add.at(self.S0[li], blocks[mm], wm)
            np.add.at(self.S1[li], blocks[mm], wm[:, None, None] * Xa[mm])
            np.add.at(self.S2[li], blocks[mm], wm[:, None] * (Xa[mm] ** 2).sum(-1))
        for s in self.states:
            mset = [c for c in self.measured if s.mask[c]]
            cset = [c for c in self.core if s.mask[c]]
            Rs, cps, cqs = superpositions(X[:, cset], s.xyz[cset])
            Y = carry(X[:, mset], Rs, cps, cqs)
            rmsd = np.sqrt(((Y - s.xyz[mset]) ** 2).sum(-1).mean(-1))
            hb = np.clip(np.searchsorted(self.edges, rmsd, side="right") - 1, 0, len(self.edges) - 2)
            for li, mm in enumerate(masks):
                np.add.at(self.H[s.name][li], hb[mm], weights[mm])

    def result(self) -> ResidueMoments:
        return ResidueMoments(labels=list(self.labels), resn=np.array(self.resn), S0=self.S0, S1=self.S1, S2=self.S2,
                              rmsd_edges=self.edges, H=dict(self.H),
                              ref={s.name: s.xyz[self.columns] for s in self.states},
                              refmask={s.name: np.asarray(s.mask)[self.columns] for s in self.states})


def block_moments(S0: np.ndarray, S1: np.ndarray, S2: np.ndarray, multiplicity: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Mean positions ``(r, 3)``, RMSF ``(r,)`` and total weight of one label from its block sums, every block
    counted ``multiplicity`` times."""
    s0 = (S0 * multiplicity).sum()
    s1 = (S1 * multiplicity[:, None, None]).sum(0)
    s2 = (S2 * multiplicity[:, None]).sum(0)
    mean = s1 / s0
    rmsf = np.sqrt(np.maximum(s2 / s0 - (mean ** 2).sum(-1), 0.0))
    return mean, rmsf, s0


def histogram_quantiles(h: np.ndarray, edges: np.ndarray, qs: Sequence[float] = (0.1, 0.5, 0.9)) -> list[float | None]:
    """Quantiles of a weighted histogram, interpolated inside the bin (good to one bin); ``None`` when empty."""
    tot = h.sum()
    if tot <= 0:
        return [None] * len(qs)
    c = np.cumsum(h) / tot
    out: list[float | None] = []
    for q in qs:
        i = min(int(np.searchsorted(c, q)), len(h) - 1)
        lo = c[i - 1] if i > 0 else 0.0
        frac = (q - lo) / (c[i] - lo) if c[i] > lo else 0.5
        out.append(float(edges[i] + frac * (edges[i + 1] - edges[i])))
    return out


def reference_displacement(m: ResidueMoments, core: Sequence[int], excluded: Mapping[str, Sequence[int]] | None = None
                           ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-residue C-alpha displacement between the first two references after superposing the second on the
    first over the core.

    Returns the displacement and the distance of every residue from the centroid of the core (both ``nan`` where
    a reference does not resolve the residue), the mask of residues both resolve, and the mask of the core among
    them. ``excluded`` names residues of a reference that are left out (a reference may hold a misplaced atom).
    """
    a, b = m.states[:2]
    ok = m.refmask[a].astype(bool) & m.refmask[b].astype(bool)
    for s, bad in (excluded or {}).items():
        if s in (a, b):
            ok &= ~np.isin(m.resn, list(bad))
    xa, xb = m.ref[a], m.ref[b]
    in_core = ok & np.isin(m.resn, list(core))
    R, t = superposition(xb[in_core], xa[in_core])
    disp = np.full(len(xa), np.nan)
    disp[ok] = np.linalg.norm(xb[ok] @ R.T + t - xa[ok], axis=1)
    lever = np.full(len(xa), np.nan)
    lever[ok] = np.linalg.norm(xa[ok] - xa[in_core].mean(0), axis=1)
    return disp, lever, ok, in_core


def _correlations(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    from scipy.stats import pearsonr, spearmanr

    ok = np.isfinite(a) & np.isfinite(b)
    return float(pearsonr(a[ok], b[ok])[0]), float(spearmanr(a[ok], b[ok])[0])


def flexibility(m: ResidueMoments, core: Sequence[int], measured: Sequence[int], rng: np.random.Generator, *,
                excluded: Mapping[str, Sequence[int]] | None = None, pair: tuple[str, str] | None = None,
                settings: ReferenceSettings = ReferenceSettings()) -> dict[str, Any]:
    """The flexibility of an ensemble against the displacement between two references.

    The RMSF of every residue over the whole ensemble is correlated (Pearson and Spearman) with its displacement
    between the references. The interval of the rank correlation is a bootstrap over the blocks of rounds
    (multiplicities on blocks, so the correlation between successive rounds is kept). Controls: the displacement
    shuffled over the residues; the distance from the centroid of the core in place of the RMSF; and both
    correlations over the measured residues alone. With ``pair`` (two labels present in ``m``) the displacement
    between the weighted mean structures of the two labels is correlated with the reference displacement in the
    same way.
    """
    disp, lever, ok, _core = reference_displacement(m, core, excluded)
    moving = ok & np.isin(m.resn, list(measured))
    S0, S1, S2 = m.S0, m.S1, m.S2
    nb = S0.shape[1]
    a, b = m.states[:2]
    out: dict[str, Any] = {"states": [a, b], "n_res": int(ok.sum()), "n_res_measured": int(moving.sum()), "labels": {}}
    li = m.label("all")
    _mean, rmsf, _s0 = block_moments(S0[li], S1[li], S2[li], np.ones(nb))
    r_p, r_s = _correlations(rmsf, disp)
    shuffled = disp.copy()
    shuffled[ok] = rng.permutation(disp[ok])
    c_p, c_s = _correlations(rmsf, shuffled)
    l_p, l_s = _correlations(lever, disp)
    mv_p, mv_s = _correlations(np.where(moving, rmsf, np.nan), disp)
    lm_p, lm_s = _correlations(np.where(moving, lever, np.nan), disp)
    boot = []
    for _ in range(settings.n_boot):
        mult = np.bincount(rng.integers(0, nb, nb), minlength=nb).astype(float)
        if (S0[li] * mult).sum() <= 0:
            continue
        boot.append(_correlations(block_moments(S0[li], S1[li], S2[li], mult)[1], disp)[1])
    out["rmsf_vs_crystal_displacement"] = {
        "pearson": r_p, "spearman": r_s,
        "spearman_q2.5_97.5": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "control_shuffled": {"pearson": c_p, "spearman": c_s},
        "control_lever_arm": {"pearson": l_p, "spearman": l_s},
        "measured_region": {"pearson": mv_p, "spearman": mv_s, "lever_arm": {"pearson": lm_p, "spearman": lm_s}}}
    if pair and pair[0] in m.labels and pair[1] in m.labels:
        ia, ib = m.label(pair[0]), m.label(pair[1])
        if S0[ia].sum() > 0 and S0[ib].sum() > 0:
            ma = block_moments(S0[ia], S1[ia], S2[ia], np.ones(nb))[0]
            mb = block_moments(S0[ib], S1[ib], S2[ib], np.ones(nb))[0]
            d_model = np.linalg.norm(mb - ma, axis=1)
            p_, s_ = _correlations(d_model, disp)
            dm_p, dm_s = _correlations(np.where(moving, d_model, np.nan), disp)
            bootd = []
            for _ in range(settings.n_boot):
                mult = np.bincount(rng.integers(0, nb, nb), minlength=nb).astype(float)
                if (S0[ia] * mult).sum() <= 0 or (S0[ib] * mult).sum() <= 0:
                    continue
                da = block_moments(S0[ia], S1[ia], S2[ia], mult)[0]
                db = block_moments(S0[ib], S1[ib], S2[ib], mult)[0]
                bootd.append(_correlations(np.linalg.norm(db - da, axis=1), disp)[1])
            out["state_displacement_vs_crystal"] = {
                "from": pair[0], "to": pair[1], "pearson": p_, "spearman": s_,
                "spearman_q2.5_97.5": [float(np.percentile(bootd, 2.5)), float(np.percentile(bootd, 97.5))] if bootd else None,
                "n_boot_valid": len(bootd),
                "measured_region": {"pearson": dm_p, "spearman": dm_s},
                "model_max_A": float(np.nanmax(d_model)), "crystal_max_A": float(np.nanmax(disp))}
    return out


def residue_profile(m: ResidueMoments, core: Sequence[int], *, excluded: Mapping[str, Sequence[int]] | None = None,
                    pair: tuple[str, str] | None = None, rmsf_of: ResidueMoments | None = None,
                    rmsf_label: str = "all") -> dict[str, Any]:
    """Three curves along the sequence: the displacement between the two references, the RMSF of a label of the
    ensemble (``rmsf_of`` takes it from another ensemble with the same residues), and with ``pair`` the
    displacement between the weighted mean structures of two labels."""
    disp = reference_displacement(m, core, excluded)[0]
    z = rmsf_of or m
    i = z.label(rmsf_label)
    nb = z.S0.shape[1]
    out: dict[str, Any] = {"resn": np.asarray(m.resn), "crystal": disp, "states": m.states,
                           "rmsf": block_moments(z.S0[i], z.S1[i], z.S2[i], np.ones(nb))[1]}
    if pair:
        out["model"] = np.linalg.norm(m.mean(pair[1]) - m.mean(pair[0]), axis=1)
    return out


def label_table(m: ResidueMoments, chance: Mapping[str, float], n_rows: Mapping[str, int]) -> dict[str, Any]:
    """Per label: its chance, its number of samples, minus the logarithm of the chance, and the 10%, 50% and 90%
    quantiles of the RMSD of the measured part to every reference."""
    out: dict[str, Any] = {}
    for i, lab in enumerate(m.labels):
        p = chance[lab]
        rec: dict[str, Any] = {"pop": p, "n_rows": n_rows[lab], "dF_kT": float(-np.log(p)) if p > 0 else None}
        for s in m.states:
            rec[f"rmsd_{s}_q10_50_90_A"] = histogram_quantiles(m.H[s][i], m.rmsd_edges)
        out[lab] = rec
    return out


def element_rmsds(X: np.ndarray, core_columns: np.ndarray, core_reference: np.ndarray,
                  elements: Mapping[str, tuple[np.ndarray, np.ndarray]]) -> dict[str, np.ndarray]:
    """RMSD of named parts to their reference positions after superposing the core: for structures ``X``
    ``(n, atoms, 3)`` and per part ``(columns, reference positions)``, one value per structure."""
    R, cp, cq = superpositions(X[:, core_columns], core_reference)
    return {k: np.sqrt(((carry(X[:, cols], R, cp, cq) - ref) ** 2).sum(-1).mean(-1)) for k, (cols, ref) in elements.items()}


def displaced_chances(rmsd: np.ndarray, thresholds: Sequence[float]) -> dict[str, dict[str, Any]]:
    """The chance that a part lies beyond each threshold (angstrom), from one RMSD per independent structure.

    Per threshold: the count, the chance, ``-ln(p / (1 - p))`` (the penalty of the displaced region against the
    rest), ``-ln p``, and a one-sided 95% lower bound on ``-ln p`` (rule of three) when no structure is displaced.
    """
    n = len(rmsd)
    out: dict[str, dict[str, Any]] = {}
    for thr in thresholds:
        k = int((rmsd > thr).sum())
        p = k / n
        upper = (3.0 / n) if k == 0 else None
        out[f">{thr:g}A"] = {"n": k, "fraction": p, "dF_kT": (-math.log(p / (1 - p)) if 0 < p < 1 else None),
                             "minus_ln_p": (-math.log(p) if p > 0 else None),
                             "dF_kT_lower_bound_95": (-math.log(upper) if upper else None)}
    return out


def share_along_change(C: np.ndarray, xa: np.ndarray, xb: np.ndarray, part: np.ndarray, rng: np.random.Generator,
                       settings: ReferenceSettings = ReferenceSettings()) -> dict[str, Any]:
    """How much of the fluctuation of a part points along the change between two references.

    ``C`` ``(n, r, 3)`` are the structures and ``xa``, ``xb`` ``(r, 3)`` the two references, all in one frame;
    ``part`` is the mask of the atoms compared. With ``D = xb - xa`` over the part as one vector:

    * progress ``c = (x - xa) . D / |D|^2`` of every structure (0 at the first reference, 1 at the second);
    * the share of the variance of the fluctuation that lies along ``D`` (a direction drawn at random carries
      ``1 / (3 * atoms)`` on average);
    * the magnitude of the cosine between ``D`` and each principal component of the fluctuation.
    """
    D = (xb[part] - xa[part]).ravel()
    n = D.size
    d_hat = D / np.linalg.norm(D)
    delta = (C[:, part] - xa[part]).reshape(len(C), -1)
    c = delta @ D / (D @ D)
    F = delta - delta.mean(0)
    var = F.var(0).sum()
    along = float((F @ d_hat).var())
    _u, s, Vt = np.linalg.svd(F, full_matrices=False)
    lam = s ** 2 / len(C)
    ov = np.abs(Vt @ d_hat)
    rand = np.array([float((F @ (v / np.linalg.norm(v))).var()) for v in rng.normal(size=(settings.n_random_directions, n))])
    rmsd_a = np.sqrt((delta.reshape(len(C), -1, 3) ** 2).sum(-1).mean(-1))
    rmsd_b = np.sqrt(((C[:, part] - xb[part]) ** 2).sum(-1).mean(-1))
    n_atoms = int(np.asarray(part).sum()) if np.asarray(part).dtype == bool else len(part)
    return {
        "residues": n_atoms, "crystal_rmsd_A": float(np.sqrt((D.reshape(-1, 3) ** 2).sum(-1).mean())),
        "progress_mean": float(c.mean()), "progress_sd": float(c.std()),
        "progress_percentiles_1_50_99_max": [float(v) for v in (*np.percentile(c, [1, 50, 99]), c.max())],
        "rmsd_to_first_median_A": float(np.median(rmsd_a)), "rmsd_to_second_median_A": float(np.median(rmsd_b)),
        "share_of_variance_along_D": along / var, "isotropic_share": 1.0 / n,
        "share_random_direction_median_99pct": [float(np.median(rand) / var), float(np.percentile(rand, 99) / var)],
        "sd_along_D_A_per_residue": float(np.sqrt(along / n_atoms)),
        "pc_share": [float(v) for v in (lam / lam.sum())[:5]], "pc_overlap_with_D": [float(v) for v in ov[:5]],
        "cumulative_overlap_first_5_pcs": float(np.sqrt((ov[:5] ** 2).sum())),
        "best_pc": int(ov.argmax()) + 1, "best_pc_overlap": float(ov.max()),
        "correlation_progress_vs_rmsd_to_second": float(np.corrcoef(c, rmsd_b)[0, 1]),
    }
