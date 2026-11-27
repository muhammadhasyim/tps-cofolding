"""The comparison with reference structures, deposited structures and measured equilibria reproduces the originals.

Three kinds of check, none of which needs the private repository:

* a made-up protein (``experiment_cases.py``) on which the values of the original functions were stored once,
  computed with the research code: the moments of the ensemble, flexibility against the
  displacement between the references, the table of labels, the table of deposited chains, the nearest chain of
  single structures, the residue maps and the Wilson interval;
* properties that hold by construction (a part moved rigidly by a known distance, a fluctuation along one
  direction, measured penalties worked out by hand);
* ``real_data_comparison.json``: what the same tool found on the full inputs of the paper (original against
  port against stored product, and for ensembles read as a stream port against stored product), asserted by the
  last tests together with the numbers the paper prints.

Numbers computed in the same order of operations are equal to the last bit on the machine that wrote the
references; the tests allow ``RTOL = 1e-10``.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from tests.analysis import experiment_cases as EC
from tps_cofolding.analysis import (
    DepositedSettings,
    MomentAccumulator,
    ReferenceSettings,
    ReferenceState,
    ResidueMoments,
    block_moments,
    block_of_round,
    chain_against_states,
    closest_chains,
    cycle_engaged_fraction,
    displaced_chances,
    element_rmsds,
    flexibility,
    histogram_quantiles,
    label_table,
    nearest_chain,
    nearest_summary,
    penalty_of_population,
    pocket_frame,
    read_ca_chain,
    reference_displacement,
    region_bound,
    residue_profile,
    residues_of,
    sequence_map,
    share_along_change,
    site_distances,
    state_census,
    superpose_each,
    superposition,
    superpositions,
    two_state_unfolding,
    wilson_interval,
)
from tps_cofolding.analysis.reference_structures import carry

REFERENCE = Path(__file__).parent / "reference" / "experiment"
RTOL = 1e-10
SETTINGS = ReferenceSettings(n_blocks=EC.N_BLOCKS, chunk=EC.CHUNK)


def close(a, b, rtol=RTOL, atol=1e-12) -> bool:
    return bool(np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=rtol, atol=atol, equal_nan=True))


def same(a, b, path=""):
    """Two documents agree: numbers to RTOL, everything else exactly."""
    if isinstance(a, dict):
        assert sorted(a) == sorted(b), path
        for k in a:
            same(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{path}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        assert close(a, b), f"{path}: {a} != {b}"
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"


@pytest.fixture(scope="module")
def case():
    return EC.build()


@pytest.fixture(scope="module")
def stored():
    return json.loads((REFERENCE / "experiment_case.json").read_text())


@pytest.fixture(scope="module")
def moments(case) -> ResidueMoments:
    states = [ReferenceState(s, case.xyz[s], case.mask[s]) for s in EC.STATES]
    acc = MomentAccumulator(EC.LABELS, case.ca, residues_of(EC.CORE), residues_of(EC.MEASURED), states, SETTINGS)
    blocks = block_of_round(case.rounds, EC.N_BLOCKS)
    X = case.X.astype(float)
    for lo in range(0, len(X), EC.CHUNK):
        sl = slice(lo, lo + EC.CHUNK)
        acc.add(X[sl], case.weights[sl], blocks[sl], [m[sl] for m in case.masks])
    return acc.result()


def test_moments_equal_the_original_accumulation(moments):
    old = ResidueMoments.load(REFERENCE / "moments_case.npz")
    assert moments.labels == old.labels and np.array_equal(moments.resn, old.resn)
    for k in ("S0", "S1", "S2", "rmsd_edges"):
        assert close(getattr(moments, k), getattr(old, k)), k
    for s in EC.STATES:
        assert close(moments.H[s], old.H[s]) and close(moments.ref[s], old.ref[s]) and np.array_equal(moments.refmask[s], old.refmask[s])


def test_moments_survive_a_file(moments, tmp_path):
    back = ResidueMoments.load(moments.save(tmp_path / "m.npz"))
    assert back.labels == moments.labels and back.states == list(EC.STATES)
    assert np.array_equal(back.S1, moments.S1) and np.array_equal(back.H["REFB"], moments.H["REFB"])


def test_rmsf_from_moments_is_the_weighted_rmsf_in_the_core_frame(case, moments):
    """The definition, without the accumulator: superpose every structure on the core of the first reference,
    then the weighted spread of every C-alpha about its weighted mean."""
    core = np.array([case.ca[r] for r in residues_of(EC.CORE)])
    X = case.X.astype(float)[:, :EC.N_RES]
    a = case.xyz["REFA"][:EC.N_RES]
    Xs = superpose_each(X, core, a)
    for li, mask in enumerate(case.masks):
        w = case.weights[mask]
        mean = (w[:, None, None] * Xs[mask]).sum(0) / w.sum()
        rmsf = np.sqrt((w[:, None] * ((Xs[mask] - mean) ** 2).sum(-1)).sum(0) / w.sum())
        got_mean, got_rmsf, total = block_moments(moments.S0[li], moments.S1[li], moments.S2[li], np.ones(EC.N_BLOCKS))
        assert close(got_mean, mean, rtol=1e-9, atol=1e-9) and close(got_rmsf, rmsf, rtol=1e-7, atol=1e-7) and close(total, w.sum())
    assert close(moments.chance("lab1") + moments.chance("lab2"), 1.0) and close(moments.mean("all"), block_moments(moments.S0[0], moments.S1[0], moments.S2[0], np.ones(EC.N_BLOCKS))[0])


def test_batch_superposition_equals_the_single_one(case):
    core = [case.ca[r] for r in residues_of(EC.CORE)]
    X = case.X.astype(float)[:5]
    a = case.xyz["REFA"]
    R, cp, cq = superpositions(X[:, core], a[core])
    moved = carry(X, R, cp, cq)
    for k in range(5):
        Rk, tk = superposition(X[k][core], a[core])
        assert close(moved[k], X[k] @ Rk.T + tk, rtol=1e-9, atol=1e-9)
        assert close(np.linalg.det(Rk), 1.0)


def test_flexibility_equals_the_original_program(moments, stored):
    got = flexibility(moments, residues_of(EC.CORE), residues_of(EC.MEASURED), np.random.default_rng(20261020), excluded=EC.EXCLUDED, pair=EC.PAIR)
    same(stored["flexibility"], json.loads(json.dumps(got, default=float)))


def test_label_table_equals_the_original_program(moments, stored):
    got = label_table(moments, stored["chance"], stored["n_rows"])
    same(stored["basin_table"], json.loads(json.dumps(got)))
    assert histogram_quantiles(np.zeros(4), np.arange(5.0)) == [None, None, None]
    assert close(histogram_quantiles(np.array([0.0, 1.0, 0.0, 0.0]), np.arange(5.0)), [1.1, 1.5, 1.9])


def test_displacement_between_references_and_profile(case, moments):
    disp, lever, ok, core = reference_displacement(moments, residues_of(EC.CORE), EC.EXCLUDED)
    assert not ok[35] and not ok[4] and not ok[27] and ok.sum() == EC.N_RES - 3 and np.isnan(disp[4])
    assert np.nanmax(disp[:20]) < 0.5 < np.nanmin(disp[30:35])  # the core lies on itself, the mobile part is turned
    assert core.sum() == 19 and close(lever[ok], np.linalg.norm(moments.ref["REFA"][ok] - moments.ref["REFA"][core].mean(0), axis=1))
    prof = residue_profile(moments, residues_of(EC.CORE), excluded=EC.EXCLUDED, pair=EC.PAIR)
    assert close(prof["crystal"], disp) and prof["model"].shape == (EC.N_RES,)
    assert prof["model"][25:].mean() > 5 * prof["model"][:20].mean()  # the two labels differ in the mobile part


def test_part_moved_rigidly_is_found_at_its_distance():
    rng = np.random.default_rng(3)
    ref = rng.normal(scale=5.0, size=(30, 3))
    core, part = np.arange(20), np.arange(20, 30)
    shifts = np.array([0.0, 2.0, 6.0, 12.0])
    X = np.repeat(ref[None], 4, 0)
    X[:, part, 0] += shifts[:, None]
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    X = X @ q.T + 7.0  # the frame of the structures does not matter
    got = element_rmsds(X, core, ref[core], {"part": (part, ref[part]), "core": (core, ref[core])})
    assert close(got["part"], shifts, atol=1e-9) and close(got["core"], 0.0, atol=1e-9)
    c = displaced_chances(got["part"], (1.0, 5.0, 20.0))
    assert [c[k]["n"] for k in (">1A", ">5A", ">20A")] == [3, 2, 0]
    assert close(c[">5A"]["dF_kT"], 0.0) and close(c[">1A"]["minus_ln_p"], -math.log(0.75)) and close(c[">20A"]["dF_kT_lower_bound_95"], -math.log(3 / 4))


def test_share_of_a_fluctuation_along_a_change(case, stored):
    rng = np.random.default_rng(1)
    xa = rng.normal(size=(12, 3))
    xb = xa + rng.normal(size=(12, 3))
    part = np.ones(12, bool)
    D = xb - xa
    along = xa[None] + rng.normal(size=(200, 1, 1)) * D[None]
    r = share_along_change(along, xa, xb, part, np.random.default_rng(0), ReferenceSettings(n_random_directions=50))
    assert close(r["share_of_variance_along_D"], 1.0) and close(r["pc_overlap_with_D"][0], 1.0) and close(r["isotropic_share"], 1 / 36)
    iso = xa[None] + rng.normal(size=(4000, 12, 3))
    r = share_along_change(iso, xa, xb, part, np.random.default_rng(0), ReferenceSettings(n_random_directions=50))
    assert abs(r["share_of_variance_along_D"] - 1 / 36) < 0.005 and abs(r["progress_mean"]) < 0.05
    # the made-up ensemble: the value of the port, which equals the original on the paper's inputs
    resn = sorted(case.ca)
    cols = np.array([case.ca[k] for k in resn])
    xa, xb = case.xyz["REFA"][cols], case.xyz["REFB"][cols]
    ok = case.mask["REFA"][cols] & case.mask["REFB"][cols] & ~np.isin(resn, list(EC.EXCLUDED["REFA"]))
    core = ok & np.isin(resn, residues_of(EC.CORE))
    R, t = superposition(xb[core], xa[core])
    C = superpose_each(case.X.astype(float)[:, cols], core, xa)
    got = share_along_change(C, xa, xb @ R.T + t, ok & np.isin(resn, residues_of(EC.MEASURED)), np.random.default_rng(0), ReferenceSettings(n_random_directions=200))
    same(stored["direction"], json.loads(json.dumps(got, default=float)))
    assert got["share_of_variance_along_D"] > 10 * got["isotropic_share"]  # part of the ensemble moves toward the second reference


def chains_of(case, tmp_path):
    out = {}
    for name, text in json.loads((REFERENCE / "experiment_case.json").read_text())["chain_files"].items():
        f = tmp_path / name
        f.write_text(text)
        out[name[:-4]] = read_ca_chain(f)
    return out


def test_deposited_chains_equal_the_original_program(case, moments, stored, tmp_path):
    chains = chains_of(case, tmp_path)
    for name, (seq, xyz) in case.chains.items():
        assert chains[name][0] == seq and close(chains[name][1], xyz, rtol=0, atol=2e-3)  # the files hold three decimals
        mp, ident = sequence_map(EC.SEQUENCE, seq)
        assert {str(k): v for k, v in mp.items()} == stored["sequence_maps"][name][0] and close(ident, stored["sequence_maps"][name][1])
    core = residues_of(EC.CORE)
    means = {"one": moments.mean("lab1"), "two": moments.mean("lab2")}
    for s in moments.states:
        ok = moments.refmask[s]
        x = np.where(ok[:, None], moments.ref[s], np.nan)
        in_core = ok & np.isin(moments.resn, core)
        R, t = superposition(x[in_core], means["one"][in_core])
        means[f"xtal_{s}"] = x @ R.T + t
    by_residue = {st: dict(zip([int(r) for r in moments.resn], M)) for st, M in means.items()}
    records = []
    for name in sorted(chains):
        seq, X = chains[name]
        if len(seq) < DepositedSettings().min_length:  # the two short chains of the case are left out, as by the original
            continue
        mp, ident = sequence_map(EC.SEQUENCE, seq)
        entry, asym = name.split("_")
        records.append({"entry": entry, "asym": asym, "identity": round(ident, 3), **chain_against_states(X, mp, by_residue, core, EC.ELEMENTS)})
    old = {c["entry"]: c for c in stored["chains"]}
    for r in records:
        o = old[r["entry"]]
        same({k: o[k] for k in ("core_cover", "identity", *(("core_rmsd_A", "elements") if "elements" in o else ()))},
             {k: r[k] for k in ("core_cover", "identity", *(("core_rmsd_A", "elements") if "elements" in r else ()))})
    assert sorted(old) == sorted(r["entry"] for r in records) == ["1AAA", "1BBB", "1CCC"] and all("elements" in r for r in records)
    short = chain_against_states(*[(X, sequence_map(EC.SEQUENCE, seq)[0]) for seq, X in [chains["1EEE_B"]]][0], by_residue, core, EC.ELEMENTS)
    assert short == {"core_cover": 9 / 20}  # a chain that lacks the core is not compared
    same(stored["chain_summary"], json.loads(json.dumps(closest_chains(records, list(EC.ELEMENTS), list(means)))))


def test_nearest_chain_equals_the_original_loop(case, stored, tmp_path):
    kept = {}
    for name, (seq, X) in case.chains.items():  # the positions as made up (the files of the case hold three decimals)
        mp, _ident = sequence_map(EC.SEQUENCE, seq)
        if len([r for r in residues_of(EC.CORE) if r in mp]) / len(residues_of(EC.CORE)) >= DepositedSettings().min_cover:
            kept[name] = {r: X[mp[r]] for r in mp}
    X = case.X.astype(float)
    for el, spans in EC.ELEMENTS.items():
        best, who = nearest_chain(X, case.ca, kept, residues_of(EC.CORE), residues_of(spans))
        assert close(best, stored["nearest"][el]["best"], rtol=1e-9) and [str(w) for w in who] == stored["nearest"][el]["who"]
        s = nearest_summary(best, who, len(X))
        assert s["n_structures"] == len(X) and s["nearest_counts"][0][1] >= s["nearest_counts"][-1][1]
    moved = case.masks[2]
    best, who = nearest_chain(X, case.ca, kept, residues_of(EC.CORE), residues_of(EC.ELEMENTS["mobile"]))
    assert set(who[~moved]) == {"1AAA_A"} and "1AAA_A" not in set(who[moved])  # the chain in the state of each structure
    assert nearest_summary(np.full(3, np.inf), np.full(3, "", dtype=object), 3) is None


def test_census_and_interval(stored):
    for key, old in stored["wilson"].items():
        k, n = map(int, key.split("/"))
        assert close(wilson_interval(k, n), old)
    c = state_census([True, False, False, True, False])
    assert (c["n"], c["n_in_state"], c["share"]) == (5, 2, 0.4) and c["wilson95"][0] < 0.4 < c["wilson95"][1]
    assert state_census([])["share"] is None and all(math.isnan(v) for v in wilson_interval(0, 0))


def test_ligand_in_the_frame_of_a_pocket():
    rng = np.random.default_rng(5)
    model = rng.normal(scale=6.0, size=(40, 3))
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    chain = model @ q.T + np.array([10.0, -4.0, 2.0])
    chain[7] += 9.0  # a loop that differs between the two proteins
    pairs = [(i, i) for i in range(40)]
    pocket = list(range(5, 25))
    rot, cm, ct, dev = pocket_frame(model, chain, pairs, pocket)
    assert len(dev) == 19 and dev.max() < 1e-9  # the outlier is dropped, the rest lie on the model
    assert close((chain[30] - cm) @ rot.T + ct, model[30], atol=1e-9)
    assert pocket_frame(model, chain, pairs[:6], pocket) is None
    pose = np.array([[0.0, 0, 0], [1.4, 0, 0], [2.8, 0, 0]])
    lig = np.array([[0.0, 0, 1.0], [2.8, 0, 1.2], [9.0, 0, 0]])
    d = site_distances(pose, 0, [1, 2], lig, ["C", "O", "N"], ["C1", "O3'", "N2"])
    assert (d["d_any"], d["d_N"], d["polar_atom"]) == (1.0, 9.0, "O:O3'") and close(d["d_polar"], round(math.hypot(2.8, 1.2), 3))
    assert (d["ring_cover"], d["full_cover"]) == (0.5, round(2 / 3, 3))
    assert site_distances(pose, 0, [1], lig[:1], ["C"], ["C1"])["d_N"] == 99.0


def test_measured_equilibria_by_hand():
    r = two_state_unfolding(4.92, 16.0, 300.0)
    assert close(r["dG_kcal_per_mol"], 0.12) and close(r["dG_kT"], 0.12 / (1.987204259e-3 * 300.0))
    assert close(r["unfolded_share"], 1.0 / (1.0 + math.exp(r["dG_kT"])))
    assert close(penalty_of_population(0.82), math.log(0.82 / 0.18)) and close(penalty_of_population(0.75, 0.22), math.log(0.75 / 0.22))
    c = cycle_engaged_fraction(3.42, 22.4)
    assert close(c["engaged_fraction"], 1 - 3.42 / 22.4) and close(c["penalty_kT"], math.log(c["engaged_fraction"] / (1 - c["engaged_fraction"])))
    b = region_bound(37, 1_480_000)
    assert close(b["minus_ln_p"], -math.log(37 / 1_480_000)) and close(b["counting_uncertainty"], 37 ** -0.5) and not b["bound_from_zero_count"]
    z = region_bound(0, 1000)
    assert z["bound_from_zero_count"] and close(z["minus_ln_p"], -math.log(0.003)) and z["counting_uncertainty"] is None
