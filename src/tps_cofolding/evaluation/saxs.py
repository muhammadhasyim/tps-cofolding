"""SAXS profiles from heavy-atom coordinates, for comparison with a deposited I(q).

The orientation-averaged scattering of one rigid structure is the Debye sum

    I(q) = sum_i sum_j F_i(q) F_j(q) sinc(q r_ij),      sinc(x) = sin(x)/x,

over every ordered pair of atoms. Evaluating it pair by pair is too slow for an intact antibody (about 10,000
heavy atoms, 10^8 pairs per structure), so the pairs are binned once into distance histograms per *ordered
element pair*, after which any ``q`` grid and any shell or solvent parameter is a cheap matrix product:

    I(q) = sum_{a,b} [ A_a A_b H1_ab(q) + sigma (A_a Hs_ab(q) + A_b Hs_ba(q)) + sigma^2 Hss_ab(q) ].

The binning is exact up to the bin width (:data:`DR`), and the same pass yields P(r) and Rg.

Each atom's form factor has three parts, as in CRYSOL and FoXS:

* ``A_a(q)``: the Cromer-Mann atomic form factor with the hydrogens of each heavy atom folded in
  (:data:`IMPLICIT_H`), since these structures carry no hydrogens, minus the displaced solvent, a Gaussian
  sphere of the atom's volume scaled by ``c1``;
* ``sigma``: the hydration shell, the atom's solvent-accessible area scaled by ``c2``.

``c1``, ``c2`` and an overall scale are fitted to the experimental curve, as CRYSOL and FoXS also do, so a
chi-square from this module is comparable with a deposited one only up to those conventions. This is a
self-contained implementation, not a substitute for either program.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: Cromer-Mann coefficients (a1-a4, b1-b4, c) of the elements a protein or glycan structure holds.
CROMER_MANN: dict[str, tuple[tuple[float, ...], tuple[float, ...], float]] = {
    "H": ((0.493002, 0.322912, 0.140191, 0.040810), (10.5109, 26.1257, 3.14236, 57.7997), 0.003038),
    "C": ((2.31000, 1.02000, 1.58860, 0.865000), (20.8439, 10.2075, 0.568700, 51.6512), 0.215600),
    "N": ((12.2126, 3.13220, 2.01250, 1.16630), (0.005700, 9.89330, 28.9975, 0.582600), -11.529),
    "O": ((3.04850, 2.28680, 1.54630, 0.867000), (13.2771, 5.70110, 0.323900, 32.9089), 0.250800),
    "P": ((6.43450, 4.17910, 1.78000, 1.49080), (1.90670, 27.1570, 0.526000, 68.1645), 1.11490),
    "S": ((6.90530, 5.20340, 1.43790, 1.58630), (1.46790, 22.2151, 0.253600, 56.1720), 0.866900),
}
#: Hydrogens bonded to each heavy atom, averaged over protein residues and sugars, by element.
IMPLICIT_H: dict[str, float] = {"C": 1.3, "N": 1.1, "O": 0.3, "S": 0.6, "P": 0.0}
#: Displaced-solvent volume of a bare atom (A^3), Fraser, MacRae and Suzuki (1978), hydrogen included.
BARE_VOLUME: dict[str, float] = {"H": 5.15, "C": 16.44, "N": 2.49, "O": 9.13, "S": 19.86, "P": 5.73}
#: Volume each heavy atom displaces with its implicit hydrogens. Summed over an intact IgG this gives about
#: 188,000 A^3, next to the 195,312 A^3 CRYSOL fitted to the same model (SASDMX3); the bare volumes alone give
#: 132,000 A^3, which leaves a residual no ``c1`` inside its usual range can absorb.
ATOM_VOLUME: dict[str, float] = {}
#: Electron density of water (e/A^3); the shell term's density per unit area at c2 = 1 (e/A^2, about a 3 A
#: shell of 0.03 e/A^3 contrast). ``c2`` absorbs the scale, so only the ratio matters.
RHO_SOLVENT = 0.334
SHELL_E_PER_A2 = 0.09
#: Volume (A^3) whose Gaussian sets the shell term's q dependence (one water molecule).
SHELL_VOLUME = 30.0
ATOM_VOLUME.update({
    el: BARE_VOLUME[el] + n_h * BARE_VOLUME["H"] for el, n_h in IMPLICIT_H.items()
})

#: Distance-histogram bin width (A); probe radius and van der Waals radii of the surface estimate (A).
DR = 0.5
PROBE_R = 1.8
VDW_R: dict[str, float] = {"C": 1.7, "N": 1.55, "O": 1.52, "S": 1.8, "P": 1.8}


def _cromer_mann(element: str, q: np.ndarray) -> np.ndarray:
    a, b, c = CROMER_MANN[element]
    s2 = (np.asarray(q, dtype=np.float64) / (4.0 * np.pi)) ** 2
    return sum(ai * np.exp(-bi * s2) for ai, bi in zip(a, b)) + c


def atomic_form_factor(element: str, q: np.ndarray, n_h: float | None = None) -> np.ndarray:
    """Form factor of one heavy atom at each ``q`` (1/A), with ``n_h`` implicit hydrogens folded in.

    ``n_h`` defaults to the per-element average in :data:`IMPLICIT_H`; pass the real count per atom (see
    :func:`hydrogen_counts`) to reach the high-q accuracy a shape fit beyond about q = 0.1 1/A needs.
    """
    n = IMPLICIT_H.get(element, 0.0) if n_h is None else float(n_h)
    return _cromer_mann(element, q) + n * _cromer_mann("H", q)


def displaced_volume(element: str, n_h: float) -> float:
    """Solvent volume one heavy atom and its ``n_h`` hydrogens displace (A^3)."""
    return BARE_VOLUME[element] + float(n_h) * BARE_VOLUME["H"]


def _gaussian_sphere(volume: float, q: np.ndarray) -> np.ndarray:
    """Form factor of a Gaussian sphere of the given volume, normalised to 1 at q = 0."""
    return np.exp(-np.pi * volume ** (2.0 / 3.0) * np.asarray(q, dtype=np.float64) ** 2 / (4.0 * np.pi**2))


#: Where the hydrogen-count table is cached once derived from the CCD molecules.
HYDROGEN_TABLE = Path("cache/saxs_hydrogen_counts.json")


def hydrogen_counts(
    residue_names: Sequence[str],
    *,
    mol_dir: Path | str = Path.home() / ".boltz" / "mols",
    cache: Path | None = None,
) -> dict[str, dict[str, float]]:
    """``{residue: {atom: hydrogens}}`` for each residue type, read from the cached CCD molecules.

    The CCD pickles have their hydrogens stripped, so the counts come from RDKit's valence model after
    sanitisation; a residue RDKit cannot sanitise is skipped and its atoms fall back to the per-element average.

    The counts are those of the *free* residue. :func:`polymer_hydrogens` applies the peptide-bond correction.
    """
    import pickle

    from rdkit import Chem, RDLogger

    cache_path = Path(cache) if cache is not None else None
    table: dict[str, dict[str, float]] = {}
    if cache_path is not None and cache_path.is_file():
        table = json.loads(cache_path.read_text())
    want = [str(r).upper() for r in dict.fromkeys(residue_names)]
    missing = [r for r in want if r not in table]
    if missing:
        RDLogger.DisableLog("rdApp.*")
        for res in missing:
            path = Path(mol_dir) / f"{res}.pkl"
            if not path.is_file():
                continue
            with path.open("rb") as fh:
                mol = Chem.Mol(pickle.load(fh))
            try:
                Chem.SanitizeMol(mol)
            except Exception:  # noqa: BLE001 - an unsanitisable residue falls back to the element average
                continue
            table[res] = {
                a.GetProp("name"): float(a.GetTotalNumHs())
                for a in mol.GetAtoms()
                if a.GetAtomicNum() > 1 and a.HasProp("name")
            }
        RDLogger.EnableLog("rdApp.*")
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(table, indent=0, sort_keys=True))
    return table


def polymer_hydrogens(
    residue_names: Sequence[str],
    atom_names: Sequence[str],
    elements: Sequence[str],
    *,
    chain_ids: Sequence[str] | None = None,
    table: dict[str, dict[str, float]] | None = None,
    mol_dir: Path | str = Path.home() / ".boltz" / "mols",
    cache: Path | None = None,
) -> np.ndarray:
    """Hydrogens on each atom of a structure, with the peptide-bond correction applied.

    The backbone amide nitrogen of every residue except the first of its chain carries one hydrogen fewer than
    the free residue does (none at all in proline), because the peptide bond takes its place.
    """
    res = [str(r).upper() for r in residue_names]
    atoms = [str(a).upper() for a in atom_names]
    els = [str(e).upper() for e in elements]
    tab = hydrogen_counts(res, mol_dir=mol_dir, cache=cache) if table is None else table
    chains = ["?"] * len(res) if chain_ids is None else [str(c) for c in chain_ids]
    first_n_seen: set[str] = set()
    out = np.empty(len(res), dtype=np.float64)
    for i, (r, a, e, c) in enumerate(zip(res, atoms, els, chains)):
        n_h = tab.get(r, {}).get(a)
        out[i] = IMPLICIT_H.get(e, 0.0) if n_h is None else n_h
        if a == "N" and n_h is not None:
            if c in first_n_seen:
                out[i] = max(0.0, n_h - 1.0)
            else:
                first_n_seen.add(c)
    return out


def solvent_accessible_area(xyz: np.ndarray, elements: np.ndarray, n_points: int = 92) -> np.ndarray:
    """Per-atom solvent-accessible area (A^2), Shrake-Rupley on a Fibonacci sphere."""
    x = np.asarray(xyz, dtype=np.float64)
    radii = np.array([VDW_R.get(str(e), 1.7) for e in elements], dtype=np.float64) + PROBE_R
    k = np.arange(n_points, dtype=np.float64) + 0.5
    phi, theta = np.arccos(1.0 - 2.0 * k / n_points), np.pi * (1.0 + 5.0**0.5) * k
    unit = np.column_stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)])
    out = np.zeros(len(x))
    reach = radii.max() + radii
    for i in range(len(x)):
        d = np.linalg.norm(x - x[i], axis=1)
        near = np.flatnonzero((d < reach) & (d > 0.0))
        full = 4.0 * np.pi * radii[i] ** 2
        if near.size == 0:
            out[i] = full
            continue
        pts = x[i] + radii[i] * unit
        free = np.ones(n_points, dtype=bool)
        for j in near:
            free &= np.linalg.norm(pts - x[j], axis=1) >= radii[j]
            if not free.any():
                break
        out[i] = full * free.sum() / n_points
    return out


@dataclass(frozen=True)
class PairHistogram:
    """Ordered element-pair distance histograms of one structure, with its hydration-shell weights.

    ``h1[a, b]``, ``hs[a, b]`` and ``hss[a, b]`` are histograms over ordered pairs (atom ``i`` of type ``a``,
    atom ``j`` of type ``b``), weighted by 1, by the area of ``j``, and by the product of the two areas. A type
    is an ``(element, hydrogens)`` pair, so a methyl carbon and a backbone carbonyl carbon scatter and displace
    differently.
    """

    types: tuple[tuple[str, float], ...]
    r: np.ndarray
    h1: np.ndarray
    hs: np.ndarray
    hss: np.ndarray

    def pr(self) -> tuple[np.ndarray, np.ndarray]:
        """Pair-distance distribution ``(r, P(r))``, excluding the zero-distance self pairs, unit area."""
        p = self.h1.sum(axis=(0, 1)).copy()
        p[0] = 0.0
        return self.r, p / max(p.sum() * DR, 1e-300)

    def rg(self) -> float:
        """Radius of gyration (A) from the distance histogram."""
        p = self.h1.sum(axis=(0, 1))
        return float(np.sqrt((p * self.r**2).sum() / (2.0 * max(p.sum(), 1e-300))))


def pair_histogram(
    xyz: np.ndarray,
    elements: np.ndarray,
    *,
    hydrogens: np.ndarray | None = None,
    area: np.ndarray | None = None,
    block: int = 512,
) -> PairHistogram:
    """Ordered type-pair distance histograms of one structure (surface areas computed when not given).

    ``hydrogens`` is the number of hydrogens bonded to each heavy atom (:func:`hydrogen_counts`). Without it
    every atom of an element takes that element's average, which is good to about 1% below q = 0.1 1/A and
    loses roughly a third of the intensity by q = 0.25.
    """
    x = np.asarray(xyz, dtype=np.float64)
    el = np.array([str(e).upper() for e in elements])
    unknown = sorted(set(el) - set(BARE_VOLUME))
    if unknown:
        raise ValueError(f"unsupported element(s) {unknown}; add them to BARE_VOLUME and CROMER_MANN")
    n_h = (np.array([IMPLICIT_H.get(e, 0.0) for e in el]) if hydrogens is None
           else np.asarray(hydrogens, dtype=np.float64))
    if len(n_h) != len(el):
        raise ValueError(f"hydrogens has {len(n_h)} entries for {len(el)} atoms")
    kinds = tuple(sorted({(str(e), float(n)) for e, n in zip(el, n_h)}))
    index = {k: i for i, k in enumerate(kinds)}
    kind_of = np.array([index[(str(e), float(n))] for e, n in zip(el, n_h)])
    sasa = solvent_accessible_area(x, el) if area is None else np.asarray(area, dtype=np.float64)
    n_k = len(kinds)
    n_bins = int(np.ceil(float(np.ptp(x, axis=0).max()) * 1.74 / DR)) + 2
    shape = (n_k, n_k, n_bins)
    h1, hs, hss = (np.zeros(shape) for _ in range(3))
    flat = n_k * n_k * n_bins
    for s in range(0, len(x), block):
        e = min(s + block, len(x))
        d = np.linalg.norm(x[s:e, None, :] - x[None, :, :], axis=-1)
        b = np.minimum((d / DR + 0.5).astype(np.int64), n_bins - 1)
        ka = kind_of[s:e][:, None] * np.ones((1, len(x)), dtype=np.int64)
        kb = np.ones((e - s, 1), dtype=np.int64) * kind_of[None, :]
        idx = ((ka * n_k + kb) * n_bins + b).ravel()
        sj = (np.ones((e - s, 1)) * sasa[None, :]).ravel()
        si = (sasa[s:e][:, None] * np.ones((1, len(x)))).ravel()
        h1 += np.bincount(idx, minlength=flat).reshape(shape)
        hs += np.bincount(idx, weights=sj, minlength=flat).reshape(shape)
        hss += np.bincount(idx, weights=si * sj, minlength=flat).reshape(shape)
    return PairHistogram(kinds, np.arange(n_bins) * DR, h1, hs, hss)


def sinc_sums(h: PairHistogram, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(S1, Ss, Sss)``, each ``[n_types, n_types, n_q]``: the histograms contracted with ``sinc(q r)``.

    These do not depend on ``c1`` or ``c2``, so a fit over those contracts the histograms once.
    """
    q = np.asarray(q, dtype=np.float64)
    qr = np.outer(q, h.r)
    sinc = np.ones_like(qr)
    nz = qr > 1e-12
    sinc[nz] = np.sin(qr[nz]) / qr[nz]
    return tuple(np.einsum("qr,abr->abq", sinc, m) for m in (h.h1, h.hs, h.hss))


def intensity_from_sums(
    types: tuple[tuple[str, float], ...],
    sums: tuple[np.ndarray, np.ndarray, np.ndarray],
    q: np.ndarray,
    *,
    c1: float = 1.0,
    c2: float = 0.0,
) -> np.ndarray:
    """``I(q)`` from precomputed :func:`sinc_sums`."""
    s1, ss, sss = sums
    amp = np.array([
        atomic_form_factor(el, q, n_h) - c1 * RHO_SOLVENT * displaced_volume(el, n_h)
        * _gaussian_sphere(displaced_volume(el, n_h), q)
        for el, n_h in types
    ])
    out = np.einsum("aq,bq,abq->q", amp, amp, s1)
    if c2 != 0.0:
        sigma = c2 * SHELL_E_PER_A2 * _gaussian_sphere(SHELL_VOLUME, q)
        out = out + sigma * (np.einsum("aq,abq->q", amp, ss) + np.einsum("bq,abq->q", amp, ss))
        out = out + sigma**2 * sss.sum(axis=(0, 1))
    return out


def intensity(h: PairHistogram, q: np.ndarray, *, c1: float = 1.0, c2: float = 0.0) -> np.ndarray:
    """``I(q)`` of one structure: atomic form factors, displaced solvent (``c1``) and hydration shell (``c2``)."""
    q = np.asarray(q, dtype=np.float64)
    return intensity_from_sums(h.types, sinc_sums(h, q), q, c1=c1, c2=c2)


@dataclass(frozen=True)
class SaxsFit:
    """Outcome of fitting a computed profile to an experimental curve."""

    chi2: float
    scale: float
    c1: float
    c2: float
    q: np.ndarray
    i_exp: np.ndarray
    sigma: np.ndarray
    i_model: np.ndarray
    rg_model_A: float
    background: float = 0.0

    def summary(self) -> dict[str, float]:
        return {"chi2": round(self.chi2, 4), "scale": float(f"{self.scale:.6g}"), "c1": round(self.c1, 4),
                "c2": round(self.c2, 4), "background": float(f"{self.background:.4g}"),
                "rg_model_A": round(self.rg_model_A, 2), "n_points": int(len(self.q)),
                "q_range": [round(float(self.q.min()), 4), round(float(self.q.max()), 4)]}


def read_dat(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(q, I, sigma)`` of a three-column SASBDB/ATSAS ``.dat`` curve; header and unusable rows are skipped."""
    rows = []
    with Path(path).open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                q, i, s = (float(parts[k]) for k in range(3))
            except ValueError:
                continue
            if s > 0.0 and q > 0.0:
                rows.append((q, i, s))
    a = np.array(rows, dtype=np.float64)
    if a.size == 0:
        raise ValueError(f"no usable data rows in {path}")
    return a[:, 0], a[:, 1], a[:, 2]


def fit_profile(
    h: PairHistogram | list[PairHistogram],
    q: np.ndarray,
    i_exp: np.ndarray,
    sigma: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    c1_grid: np.ndarray | None = None,
    c2_grid: np.ndarray | None = None,
    background: bool = True,
) -> SaxsFit:
    """Fit the scale, ``c1`` and ``c2`` of one structure, or of an ensemble's mean profile, by chi-square.

    An ensemble is a list of histograms with optional ``weights``: the profiles are averaged before fitting,
    which is how a reweighted sample is compared with one measured curve. ``background`` also fits a constant,
    which absorbs an imperfect buffer subtraction.
    """
    hs = [h] if isinstance(h, PairHistogram) else list(h)
    w = np.ones(len(hs)) if weights is None else np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    q = np.asarray(q, dtype=np.float64)
    i_exp = np.asarray(i_exp, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    c1s = np.linspace(0.95, 1.05, 11) if c1_grid is None else np.asarray(c1_grid, dtype=np.float64)
    c2s = np.linspace(0.0, 4.0, 17) if c2_grid is None else np.asarray(c2_grid, dtype=np.float64)
    sums = [sinc_sums(hi, q) for hi in hs]
    inv_var = 1.0 / sigma**2
    rg = float(np.sqrt(sum(wi * hi.rg() ** 2 for wi, hi in zip(w, hs))))
    best: SaxsFit | None = None
    for c1 in c1s:
        for c2 in c2s:
            model = sum(wi * intensity_from_sums(hi.types, si, q, c1=float(c1), c2=float(c2))
                        for wi, hi, si in zip(w, hs, sums))
            if background:
                # least squares in (scale, const) with 1/sigma^2 weights
                a11 = float((model * model * inv_var).sum())
                a12 = float((model * inv_var).sum())
                a22 = float(inv_var.sum())
                b1 = float((model * i_exp * inv_var).sum())
                b2 = float((i_exp * inv_var).sum())
                det = a11 * a22 - a12 * a12
                if abs(det) < 1e-300:
                    continue
                scale, const = (b1 * a22 - b2 * a12) / det, (b2 * a11 - b1 * a12) / det
            else:
                scale = float(b1 := (model * i_exp * inv_var).sum()) / max(float((model * model * inv_var).sum()), 1e-300)
                const = 0.0
            fitted = scale * model + const
            chi2 = float((((fitted - i_exp) / sigma) ** 2).sum() / len(q))
            if best is None or chi2 < best.chi2:
                best = SaxsFit(chi2, float(scale), float(c1), float(c2), q, i_exp, sigma, fitted, rg, float(const))
    assert best is not None
    return best


__all__ = [
    "ATOM_VOLUME",
    "BARE_VOLUME",
    "HYDROGEN_TABLE",
    "CROMER_MANN",
    "DR",
    "IMPLICIT_H",
    "PairHistogram",
    "SaxsFit",
    "atomic_form_factor",
    "displaced_volume",
    "fit_profile",
    "hydrogen_counts",
    "intensity",
    "intensity_from_sums",
    "pair_histogram",
    "polymer_hydrogens",
    "read_dat",
    "sinc_sums",
    "solvent_accessible_area",
]
