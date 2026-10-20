"""SAXS profiles from coordinates: form factors, the binned Debye sum, and the deposited-curve fit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tps_cofolding.evaluation import saxs

REPO = Path(__file__).resolve().parents[1]
MODEL = REPO / "cache/antibody/sasbdb/SASDMX3/fit1_model1.pdb"
CURVE = REPO / "cache/antibody/sasbdb/SASDMX3/SASDMX3.dat"
DEPOSITED_FIT = REPO / "cache/antibody/sasbdb/SASDMX3/fit1.fit"
MOL_DIR = Path.home() / ".boltz" / "mols"


def test_form_factor_at_zero_q_is_the_electron_count() -> None:
    """A Cromer-Mann factor tends to Z at q = 0, and implicit hydrogens add one electron each."""
    q0 = np.array([0.0])
    for element, z in (("C", 6), ("N", 7), ("O", 8), ("S", 16), ("P", 15)):
        assert float(saxs.atomic_form_factor(element, q0, 0.0)[0]) == pytest.approx(z, abs=0.02)
    assert float(saxs.atomic_form_factor("C", q0, 3.0)[0]) == pytest.approx(9.0, abs=0.05)


def test_form_factor_decreases_with_q() -> None:
    q = np.linspace(0.0, 1.0, 20)
    f = saxs.atomic_form_factor("C", q, 1.0)
    assert np.all(np.diff(f) < 0.0)


def test_displaced_volume_includes_the_hydrogens() -> None:
    assert saxs.displaced_volume("C", 0.0) == pytest.approx(saxs.BARE_VOLUME["C"])
    assert saxs.displaced_volume("C", 3.0) == pytest.approx(saxs.BARE_VOLUME["C"] + 3 * saxs.BARE_VOLUME["H"])


def _random_blob(n: int = 150, radius: float = 12.0, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    x *= (radius * rng.random(n) ** (1 / 3) / np.linalg.norm(x, axis=1))[:, None]
    el = np.array(["C", "N", "O"])[rng.integers(0, 3, n)]
    return x, el


def test_binned_debye_matches_the_direct_pair_sum() -> None:
    """The histogram is only a reordering of the Debye sum, so it must reproduce a direct evaluation."""
    x, el = _random_blob()
    q = np.linspace(0.01, 0.2, 12)
    h = saxs.pair_histogram(x, el, area=np.zeros(len(x)))
    got = saxs.intensity(h, q, c1=1.0, c2=0.0)

    f = np.array([saxs.atomic_form_factor(e, q) - saxs.RHO_SOLVENT * saxs.ATOM_VOLUME[e]
                  * np.exp(-np.pi * saxs.ATOM_VOLUME[e] ** (2 / 3) * q**2 / (4 * np.pi**2)) for e in el])
    d = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1)
    want = np.zeros(len(q))
    for k, qk in enumerate(q):
        qr = qk * d
        sinc = np.where(qr > 1e-12, np.sin(np.where(qr > 1e-12, qr, 1.0)) / np.where(qr > 1e-12, qr, 1.0), 1.0)
        want[k] = float(f[:, k] @ sinc @ f[:, k])
    assert got == pytest.approx(want, rel=2e-3)


def test_intensity_from_precomputed_sums_matches_intensity() -> None:
    x, el = _random_blob(n=80)
    q = np.linspace(0.01, 0.3, 9)
    h = saxs.pair_histogram(x, el)
    sums = saxs.sinc_sums(h, q)
    for c1, c2 in ((1.0, 0.0), (1.05, 2.0), (0.96, 4.0)):
        direct = saxs.intensity(h, q, c1=c1, c2=c2)
        cached = saxs.intensity_from_sums(h.types, sums, q, c1=c1, c2=c2)
        assert cached == pytest.approx(direct, rel=1e-12)


def test_rg_and_pr_of_a_uniform_sphere() -> None:
    """A filled sphere of radius R has Rg = sqrt(3/5) R and P(r) vanishing beyond 2R."""
    rng = np.random.default_rng(1)
    n, radius = 6000, 20.0
    x = rng.normal(size=(n, 3))
    x *= (radius * rng.random(n) ** (1 / 3) / np.linalg.norm(x, axis=1))[:, None]
    h = saxs.pair_histogram(x, np.array(["C"] * n), area=np.zeros(n))
    assert h.rg() == pytest.approx(np.sqrt(0.6) * radius, rel=0.02)
    r, pr = h.pr()
    assert float(np.trapezoid(pr, r)) == pytest.approx(1.0, rel=1e-6)
    assert pr[r > 2 * radius + saxs.DR].sum() == 0.0
    assert r[pr.argmax()] == pytest.approx(1.0 * radius, rel=0.2)


def test_hydration_shell_only_adds_intensity_where_there_is_surface() -> None:
    x, el = _random_blob(n=100)
    q = np.linspace(0.01, 0.2, 6)
    bare = saxs.pair_histogram(x, el, area=np.zeros(len(x)))
    assert saxs.intensity(bare, q, c2=3.0) == pytest.approx(saxs.intensity(bare, q, c2=0.0), rel=1e-12)
    real = saxs.pair_histogram(x, el)
    assert not np.allclose(saxs.intensity(real, q, c2=3.0), saxs.intensity(real, q, c2=0.0))


def test_unsupported_element_is_refused() -> None:
    with pytest.raises(ValueError, match="unsupported element"):
        saxs.pair_histogram(np.zeros((3, 3)), np.array(["C", "FE", "C"]), area=np.zeros(3))


@pytest.mark.skipif(not (MOL_DIR / "ALA.pkl").is_file(), reason="Boltz CCD molecules not cached")
def test_hydrogen_counts_from_the_ccd() -> None:
    table = saxs.hydrogen_counts(["ALA", "GLY", "PRO", "NAG"], mol_dir=MOL_DIR)
    assert table["ALA"]["CB"] == 3.0  # methyl
    assert table["ALA"]["CA"] == 1.0
    assert table["ALA"]["C"] == 0.0 and table["ALA"]["O"] == 0.0  # carbonyl
    assert table["GLY"]["CA"] == 2.0
    assert table["NAG"]["C8"] == 3.0  # the acetyl methyl
    assert table["NAG"]["N2"] == 1.0


@pytest.mark.skipif(not (MOL_DIR / "ALA.pkl").is_file(), reason="Boltz CCD molecules not cached")
def test_polymer_correction_removes_one_amide_hydrogen_after_the_first_residue() -> None:
    res = ["ALA", "ALA", "GLY", "ALA"]
    atoms = ["N", "N", "N", "CB"]
    els = ["N", "N", "N", "C"]
    chains = ["A", "A", "A", "A"]
    got = saxs.polymer_hydrogens(res, atoms, els, chain_ids=chains, mol_dir=MOL_DIR)
    assert got[0] == 2.0  # the chain's first N keeps the free-residue count
    assert got[1] == 1.0 and got[2] == 1.0  # peptide-bonded amides
    assert got[3] == 3.0  # a side-chain methyl is untouched
    # each chain gets its own first residue
    two = saxs.polymer_hydrogens(["ALA", "ALA"], ["N", "N"], ["N", "N"], chain_ids=["A", "B"], mol_dir=MOL_DIR)
    assert two.tolist() == [2.0, 2.0]
    # an unknown residue falls back to the element average
    unknown = saxs.polymer_hydrogens(["XYZ"], ["CB"], ["C"], chain_ids=["A"], mol_dir=MOL_DIR)
    assert unknown[0] == pytest.approx(saxs.IMPLICIT_H["C"])


def test_read_dat_skips_headers_and_bad_rows(tmp_path: Path) -> None:
    p = tmp_path / "curve.dat"
    p.write_text("Sample description: junk\nnot numbers here\n"
                 "  1.0e-02  2.0e+00  1.0e-01\n  2.0e-02  1.0e+00  0.0e+00\n  3.0e-02  5.0e-01  5.0e-02\n")
    q, i, s = saxs.read_dat(p)
    assert q.tolist() == pytest.approx([0.01, 0.03])  # the zero-error row is dropped
    assert i.tolist() == pytest.approx([2.0, 0.5])
    assert s.tolist() == pytest.approx([0.1, 0.05])


def test_fit_recovers_a_known_scale_and_background() -> None:
    x, el = _random_blob(n=120)
    q = np.linspace(0.02, 0.2, 40)
    h = saxs.pair_histogram(x, el)
    truth = saxs.intensity(h, q, c1=1.0, c2=0.0)
    i_exp = 3.5 * truth + 0.25
    fit = saxs.fit_profile(h, q, i_exp, np.full_like(q, 1e-3), c1_grid=np.array([1.0]), c2_grid=np.array([0.0]))
    assert fit.scale == pytest.approx(3.5, rel=1e-6)
    assert fit.background == pytest.approx(0.25, rel=1e-5)
    assert fit.chi2 < 1e-12


# ------------------------------------------------- the deposited intact-antibody curve (the plan's SAXS check)
def _model_atoms() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Heavy atoms of the SASDMX3 deposited model: coordinates, elements and hydrogen counts."""
    rows = []
    for line in MODEL.read_text().splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        name = line[12:16].strip()
        element = (line[76:78].strip() or name[0]).upper()
        if element == "H" or name.startswith("H"):
            continue
        rows.append((name.upper(), line[17:21].strip().upper(), line[21],
                     float(line[30:38]), float(line[38:46]), float(line[46:54]), element))
    xyz = np.array([[r[3], r[4], r[5]] for r in rows])
    el = np.array([r[6] for r in rows])
    n_h = saxs.polymer_hydrogens([r[1] for r in rows], [r[0] for r in rows], el,
                                 chain_ids=[r[2] for r in rows], mol_dir=MOL_DIR)
    return xyz, el, n_h


def _deposited_chi2(lo: float, hi: float) -> float:
    rows = np.array([[float(v) for v in line.split()]
                     for line in DEPOSITED_FIT.read_text().splitlines()[1:] if len(line.split()) == 4])
    sel = (rows[:, 0] >= lo) & (rows[:, 0] <= hi) & (rows[:, 2] > 0)
    d = rows[sel]
    return float((((d[:, 3] - d[:, 1]) / d[:, 2]) ** 2).sum() / len(d))


@pytest.mark.skipif(not (MODEL.is_file() and CURVE.is_file() and DEPOSITED_FIT.is_file()),
                    reason="run scripts/fetch_antibody_validation_data.py first")
@pytest.mark.skipif(not (MOL_DIR / "ALA.pkl").is_file(), reason="Boltz CCD molecules not cached")
def test_intact_antibody_profile_matches_the_deposited_crysol_fit() -> None:
    """On the deposited rituximab model this module must reach the chi-square CRYSOL reported for it.

    SASBDB SASDMX3 records a CRYSOL fit of chi-square 0.389 with Rg 52.14 Å for these coordinates. Recomputing
    that fit's chi-square over the q window used here gives 0.345, which is the number to match.
    """
    xyz, el, n_h = _model_atoms()
    assert len(xyz) > 10_000
    h = saxs.pair_histogram(xyz, el, hydrogens=n_h)
    assert h.rg() == pytest.approx(52.1, abs=0.5)  # CRYSOL's RGT for the same model
    q, i_exp, sigma = saxs.read_dat(CURVE)
    lo, hi = 0.01, 0.25
    m = (q >= lo) & (q <= hi)
    fit = saxs.fit_profile(h, q[m], i_exp[m], sigma[m],
                           c1_grid=np.linspace(0.95, 1.20, 26), c2_grid=np.linspace(0.0, 4.0, 9))
    assert fit.chi2 == pytest.approx(_deposited_chi2(lo, hi), rel=0.15)
    assert fit.chi2 < 0.5
    assert fit.rg_model_A == pytest.approx(52.1, abs=0.5)
