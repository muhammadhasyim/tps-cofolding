"""The paper package of the comparison with experiment and with the training set: its tables, its package data,
its drivers on a made-up run, its command line, and the comparisons recorded on the paper's real inputs."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from tests.analysis import experiment_cases as EC
from tps_cofolding.analysis import ResidueMoments
from tps_cofolding_paper import experiment as X
from tps_cofolding_paper.experiment import ensembles, tables
from tps_cofolding_paper.experiment.driver import main
from tps_cofolding_paper.experiment.pockets import chi1, read_atom_site
from tps_cofolding_paper.landscapes import REGIONS, paper_targets
from tps_cofolding_paper.settings import MissingPaperData, PaperPaths

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = Path(__file__).parent / "reference" / "experiment"


def spans_ok(spans) -> bool:
    return all(a <= b for a, b in spans) and all(spans[i][1] < spans[i + 1][0] for i in range(len(spans) - 1))


def test_tables_name_cells_and_residues_of_the_index():
    targets = paper_targets(ROOT / "reproduce")
    for name, spec in tables.ENSEMBLES.items():
        assert targets[name].cell("iid").independent
        assert spans_ok(spec.core) and len(spec.states) == 2
        core, measured = set(X.ensembles.residues_of(spec.core)), set(X.ensembles.residues_of(spec.measured))
        assert not core & measured
        bm = tables.basin_map(targets[name].stored_name)
        assert bm is not None and np.asarray(bm["labels"]).shape == (bm["nb"], bm["nb"])
        for label in spec.pair or ():
            assert label.startswith("basin") or label[len("region_"):] in spec.regions
    assert tables.basin_map("no such target") is None
    for name, spec in tables.DEPOSITED.items():
        assert spec.core == tables.ENSEMBLES[name].core
    assert tables.CLAMP["target"] in tables.ENSEMBLES and tables.CLAMP["quoted"] in tables.CLAMP["thresholds"]
    regions = {(r.target, r.name) for r in REGIONS}
    for row in tables.EQUILIBRIA:
        for part in (row["region"], row["own"]):
            if "target" in part:
                assert (part["target"], part["name"]) in regions
    assert tables.CUTOFF == "2023-06-01"


def test_package_tables_give_the_census_and_precedents_the_paper_prints():
    c = X.tyr35_census()
    assert (c["all"]["n_in_state"], c["all"]["n"]) == (28, 161) and round(100 * c["all"]["share"], 1) == 17.4
    assert (c["both_pockets_empty"]["n_in_state"], c["both_pockets_empty"]["n"]) == (5, 10)
    p = X.p38_precedents()
    lipid = [r["pdb"] for r in p["p38_gg5"]["lipid_site_4fpp_atp_occupied"]]
    assert lipid[0] == "3HVC" and len(lipid) == 7 and p["p38_gg5"]["lipid_site_4fpp_atp_empty"] == []
    assert [r["pdb"] for r in p["p38_gg5"]["atp_site_4fpp"]] == ["3HVC"]
    assert [r["pdb"] for r in p["p38_sb2_gg5"]["sb_series_atp_and_4fpp_lipid"]] == ["4FA2"]
    assert p["p38_sb2_gg5"]["sb203580_at_lipid_site"] == []


def test_measured_penalties_against_the_printed_values():
    """The penalty each measurement gives by the formulas of the supplement. The two-state fit of chignolin gives
    0.20 where the paper prints 0.21, and the second fit of Hck gives 1.10 from 75% against the remaining 25%
    (1.23 against the 22% the paper names as disassembled); both are recorded as findings, not corrected."""
    by_system = {row["system"]: [X.measured_penalty(m) | {"printed": m["printed"]} for m in row["measurements"]] for row in tables.EQUILIBRIA}
    (chig,) = by_system["chignolin"]
    assert round(chig["penalty_kT"], 2) == 0.20 and chig["printed"] == 0.21 and round(100 * chig["unfolded_share"]) == 45
    yang, huang, cycle = by_system["Src"]
    assert round(yang["penalty_kT"], 1) == 1.5 and round(huang["penalty_kT"], 1) == 1.1 and round(cycle["penalty_kT"], 1) == 1.7
    assert round(100 * cycle["engaged_fraction"]) == 85
    assert by_system["EF-Tu.GDP"][0]["penalty_kT"] == 0.0


# ---------------------------------------------------------------------------- the drivers on a made-up run of Src
N_RES = 452


@pytest.fixture(scope="module")
def mock(tmp_path_factory):
    """A run folder, crystal references and a cell table entry for ``src``: 452 residues with one atom each,
    three rounds of eight walkers, of which two structures have the SH3 domain moved away."""
    import gemmi

    root = tmp_path_factory.mktemp("experiment")
    rng = np.random.default_rng(11)
    t = np.arange(N_RES)
    ref = np.column_stack([8.0 * np.cos(0.35 * t), 8.0 * np.sin(0.35 * t), 0.9 * t]) + rng.normal(scale=0.4, size=(N_RES, 3))
    other = ref.copy()
    other[220:240] += np.array([4.0, 0.0, 1.0])
    other[320:353] += np.array([0.0, 6.0, -2.0])
    n = 24
    Xs = np.repeat(ref[None], n, 0) + rng.normal(scale=0.3, size=(n, N_RES, 3))
    Xs[:, 320:353] += rng.normal(scale=1.0, size=(n, 1, 1)) * np.array([0.0, 6.0, -2.0]) * 0.1
    Xs[[3, 17], 2:64] += np.array([9.0, 0.0, 0.0])
    cell = paper_targets(ROOT / "reproduce")["src"].cell("iid")
    run = root / "runs" / cell.archived_run
    structures = run / "checkpoints" / "step_000000000003" / "structures"
    structures.mkdir(parents=True)
    st = gemmi.Structure()
    st.add_model(gemmi.Model("1"))
    ch = gemmi.Chain("A")
    for k in range(N_RES):
        r = gemmi.Residue()
        r.name, r.seqid = "GLY", gemmi.SeqId(k + 1, " ")
        at = gemmi.Atom()
        at.name, at.element, at.pos = "CA", gemmi.Element("C"), gemmi.Position(*map(float, Xs[0, k]))
        r.add_atom(at)
        ch.add_residue(r)
    st[0].add_chain(ch)
    st.setup_entities()
    st.make_mmcif_document().write_file(str(structures / "r000_w000.cif"))
    np.savez(structures / "all_walkers.npz", coords=Xs.astype(np.float32), replica_idx=np.zeros(n, int))
    bm = tables.basin_map("kinase")
    cv = np.column_stack([np.full(n, 0.5 * (bm["x"][0] + bm["x"][1])), np.full(n, 0.5 * (bm["y"][0] + bm["y"][1]))])
    np.savez(run / "tps_terminal_ensemble.npz", coords=Xs.astype(np.float32), sample_cvs=cv, cv_names=np.array([bm["cv_x"], bm["cv_y"]]),
             sample_times=np.repeat([1, 2, 3], 8))
    data = root / "data"
    (data / "bm_targets" / "pilot").mkdir(parents=True)
    for file, x in (("kinase_dfg_in_native_x1.npz", ref), ("kinase_dfg_out_native_x1.npz", other)):
        np.savez(data / "bm_targets" / "pilot" / file, x1=x[None], atom_mask=np.ones((1, N_RES)))
    return PaperPaths(runs=root / "runs", analysis=root / "analysis", data=data, reproduce=ROOT / "reproduce"), ref, Xs


def test_moments_and_readouts_of_a_made_up_run(mock):
    paths, ref, Xs = mock
    file = X.moments("src", "iid", paths)
    m, summary = X.load_moments("src", "iid", paths)
    assert file.name == "kinase__iid.npz" and summary["n_joined"] == 24 and summary["estimator"] == "uniform"
    assert m.labels[0] == "all" and m.states == ["2SRC", "1Y57"] and close_enough(m.S0[0].sum(), 24.0)
    centre = np.asarray(tables.basin_map("kinase")["labels"])[22, 22]
    assert summary["n_rows"]["all"] == 24 and sum(summary["n_rows"][k] for k in summary["n_rows"] if k != "all") == (24 if centre else 0)
    flex = X.flexibility_of("src", paths)
    r = flex["methods"]["iid"]
    assert list(flex["methods"]) == ["iid"] and r["n_res"] == N_RES - 1 and r["n_res_measured"] == 53  # residue 446 of 2SRC is left out
    assert r["rmsf_vs_crystal_displacement"]["measured_region"]["spearman"] > 0.3  # the moving segment fluctuates along its change
    table = X.basin_table(["src"], paths)["src"]["iid"]["labels"]["all"]
    assert table["pop"] == 1.0 and table["rmsd_2SRC_q10_50_90_A"][1] < table["rmsd_1Y57_q10_50_90_A"][1]
    prof = X.profile("src", paths)
    assert prof["resn"][0] == 1 + tables.ENSEMBLES["src"].offset and np.nanargmax(prof["crystal"]) in range(320, 353)
    with pytest.raises(MissingPaperData):
        X.profile("eftu_cryptic", paths)


def close_enough(a, b) -> bool:
    return bool(np.isclose(a, b, rtol=1e-9))


def test_clamp_and_direction_of_a_made_up_run(mock):
    paths, ref, Xs = mock
    X.moments("src", "iid", paths)
    c = X.src_clamp(paths)
    assert c["n_structures"] == 24 and c["displaced"][">5A"]["n"] == 2 and c["elements"]["SH3"]["displaced"] == {">3A": 2, ">5A": 2, ">10A": 0}
    assert close_enough(c["displaced"][">5A"]["minus_ln_p"], -math.log(2 / 24)) and c["elements"]["SH2"]["displaced"][">3A"] == 0
    d = X.src_direction(paths)
    whole = d["parts"]["alphaC and activation segment"]
    assert d["n_structures"] == 24 and whole["residues"] == 53 and close_enough(whole["isotropic_share"], 1 / 159)
    assert d["parts"]["activation segment (model 321-353)"]["share_of_variance_along_D"] > 0.3


def test_passes_do_not_depend_on_how_the_rows_are_fed(mock):
    """A pass that is fed the ensemble in pieces of any size gives the moments of the pass fed at once."""
    from tps_cofolding.analysis import ReferenceSettings, TerminalEnsemble

    paths, ref, Xs = mock
    ens = TerminalEnsemble(paths.run_dir(ensembles.cell_of("src", "iid", paths).archived_run))
    got = []
    for piece in (24, 5):
        p = X.MomentsPass("src", "iid", paths, round=ens.round, walker=ens.walker, cv=ens.cv, names=ens.names, atom_index=ens.atom_index(),
                          settings=ReferenceSettings(chunk=7))
        for lo in range(0, 24, piece):
            p.add(lo, ens.coords(np.arange(lo, min(lo + piece, 24))))
        got.append(p.finish()[0])
    assert np.array_equal(got[0].S1, got[1].S1) and np.array_equal(got[0].H["1Y57"], got[1].H["1Y57"])
    p = X.MomentsPass("src", "iid", paths, round=ens.round, walker=ens.walker, cv=ens.cv, names=ens.names, atom_index=ens.atom_index())
    p.add(0, ens.coords(np.arange(10)))
    with pytest.raises(RuntimeError):
        p.finish()
    with pytest.raises(ValueError):
        X.MomentsPass("src", "opes_metad", paths, round=ens.round, walker=ens.walker, cv=ens.cv, names=ens.names, atom_index=ens.atom_index())


def test_command_line(mock, capsys):
    paths, _ref, _Xs = mock
    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0 and "moments" in capsys.readouterr().out
    main(["tyr35-census", "--analysis", str(paths.analysis)])
    main(["p38-precedents", "--analysis", str(paths.analysis)])
    assert json.loads((paths.experiment_dir / "training" / "p38_tyr35.json").read_text())["all"]["n"] == 161
    assert (paths.experiment_dir / "training" / "p38.json").is_file()


def test_rotamers_and_structure_reader(tmp_path):
    f = tmp_path / "s.cif"
    f.write_text("data_x\nloop_\n_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n_atom_site.label_seq_id\n"
                 "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
                 "ATOM N TRP 7 0.0 1.0 0.0\nATOM CA TRP 7 0.0 0.0 0.0\nATOM CB TRP 7 1.0 0.0 0.0\nATOM CG TRP 7 1.0 -1.0 0.0\n"
                 "HETATM C1 LIG . 5.0 5.0 5.0\nHETATM C2 LIG . 6.0 5.0 5.0\n")
    prot, res, name, lig = read_atom_site(f)
    assert prot.shape == (4, 3) and list(res) == [7] * 4 and list(name) == ["N", "CA", "CB", "CG"] and lig["LIG"].shape == (2, 3)
    at = {(int(r), str(a)): i for i, (r, a) in enumerate(zip(res, name))}
    assert abs(abs(chi1(prot[None], at, 7)[0]) - 180.0) < 1e-9  # N and CG on opposite sides: trans
    wells = X.rotamer_wells(np.array([60.0, -60.0, 300.0, 180.0, 10.0]), tables.ROTAMERS["Tyr35"]["wells"])
    assert wells == {"g+ (closed)": 0.2, "trans": 0.2, "g- (open)": 0.4}
    s = X.pose_statistics(np.array([0.5, 1.5, 3.0, 30.0]), 2.0)
    assert (s["n_within"], s["chance"], s["median_within_A"]) == (2, 0.5, 1.0)


# ------------------------------------------------------------------ what the transition tool found on real inputs
@pytest.fixture(scope="module")
def recorded():
    return json.loads((REFERENCE / "real_data_comparison.json").read_text())


def test_recorded_readouts_of_the_stored_moments(recorded):
    """Flexibility, basin table and profiles from the moments stored at the time of the paper: the original
    programs and the port give the same numbers, and those are the numbers the paper prints."""
    R = recorded["readouts"]
    for target, r in R["flexibility"].items():
        if target == "p38a_sb203580":  # its two stored OPES cells are not the OPES cells of the table of cells
            assert r["original_against_port"] is None and r["methods_the_port_does_not_find"] == ["opes_explore", "opes_metad"]
        else:
            assert r["original_against_port"] == 0.0, target
        # the stored documents of two targets saw another stream of random numbers; what uses none is equal
        assert r["original_against_stored_without_random_numbers"] == 0.0, target
    src = R["flexibility"]["src"]["iid"]
    assert (round(src["measured_spearman"], 2), round(src["measured_lever_arm_spearman"], 2)) == (0.84, 0.56)  # caption of the Src figure
    assert (round(src["spearman"], 2), round(src["lever_arm_spearman"], 2)) == (0.94, 0.85)  # the same over all residues
    bt = R["basin_table"]
    assert bt["original_against_port"] == bt["original_against_stored"] == 0.0
    assert round(bt["src_basin1_iid"]["rmsd_2SRC_q10_50_90_A"][1], 1) == 0.6 and round(bt["src_basin1_iid"]["rmsd_1Y57_q10_50_90_A"][1], 1) == 7.8
    eftu = bt["eftu_iid"]
    assert round(100 * eftu["region_compact"]["pop"], 2) == 99.98 and f"{eftu['region_half_open']['pop']:.1e}" == "1.8e-04" and f"{eftu['region_open']['pop']:.1e}" == "3.0e-05"
    assert [round(eftu[k][f"rmsd_{s}_q10_50_90_A"][1], 1) for k, s in (("region_compact", "1EXM"), ("region_half_open", "1EXM"), ("region_open", "1TUI"))] == [3.5, 11.9, 2.5]
    for p in R["profile"].values():
        assert p["original_against_port"] == 0.0
    alone, both = R["profile"]["p38a_4fpp"]["helix_240_260"], R["profile"]["p38a_sb203580_4fpp"]["helix_240_260"]
    assert [round(v, 2) for v in both["rmsf_Trp197_Met198"]] == [1.33, 1.69] and [round(v, 1) for v in alone["rmsf_Trp197_Met198"]] == [0.2, 0.2]
    assert round(alone["crystal_A_min_max"][1], 1) == 2.5 and alone["rmsf_A_median"] < 0.3


def test_recorded_direction_states_and_chains(recorded):
    d = recorded["src_direction"]
    assert d["original_against_port"] == d["original_against_stored"] == 0.0 and d["n_structures"] == 1243
    assert round(100 * d["share_along_change"]) == 7 and round(100 * d["isotropic_share"], 1) == 0.6
    # the 0.63 the supplement quotes is the first component of the activation segment against its own change
    assert round(d["first_component_overlap"]["activation segment (model 321-353)"], 2) == 0.63
    assert round(d["first_component_overlap"]["alphaC and activation segment"], 2) == 0.45
    g = recorded["eftu_gdp_states"]
    assert g["original_against_port"] == g["original_against_stored"] == 0.0
    assert (g["n_draws"], g["closed_switch"], g["open_form"]) == (340080, 338, 3) and round(g["closed_vs_hairpin_1"], 1) == 6.4
    for target, n in (("eftu_cryptic", 181), ("src", 435)):
        c = recorded["deposited_chains"][target]
        assert c["original_against_port"] == c["original_against_stored"] == 0.0 and c["n_chains"] == n
        assert c["chains_only_port"] == c["chains_only_stored"] == [] and c["port_against_stored_common_chains"][0] == 0.0


def test_recorded_streams_of_the_archived_ensembles(recorded):
    """The port on terminal ensembles read from the public dataset. The ensemble of p38alpha with 4-FPP is whole,
    and every array of its moments equals the stored one. The ensembles of Src and of nucleotide-free EF-Tu hold
    values that are not finite after their first 99,832 and 126,917 structures; over the blocks of rounds before
    that the moments equal the stored ones."""
    R = recorded["remote"]
    p38 = R["p38a_4fpp"]
    assert p38["rows_read"] == p38["rows_wanted"] == 379522 and p38["first_row_that_is_not_finite"] is None
    m = p38["moments_port_against_stored"]
    assert all(m[k] == 0.0 for k in ("S0", "S1", "S2", "H_1A9U", "H_3HVC", "ref_1A9U", "ref_3HVC", "summary")) and len(m["blocks_compared"]) == 20
    for target, first, blocks in (("src", 99832, 4), ("eftu_cryptic", 126917, 5)):
        r = R[target]
        m = r["moments_port_against_stored"]
        assert r["first_row_that_is_not_finite"] == first and len(m["blocks_compared"]) == blocks and m["structures_in_them"] > 80000
        assert all(m[k] == 0.0 for k in ("S0", "S1", "S2", "labels_and_counts")) and m["labels_equal"]
        assert r["nearest"]["states_and_counts_equal_stored"]
    assert R["src"]["clamp"]["original_arithmetic_against_port"] == 0.0 and R["src"]["clamp"]["rows"] == 99832


def test_recorded_p38_and_mek1(recorded):
    P = recorded["p38"]
    assert P["references_original_against_port"] == 0.0 and P["pockets_equal"]
    for t, v in P["poses"].items():
        assert v["n_structures"] == 2288 and v["original_against_port"] == v["port_against_stored_rmsd"] == v["port_against_stored_coordinates"] == 0.0
    sb = P["poses"]["p38a_sb203580_4fpp"]["dumped"]["SB:SB2"]
    assert (sb["n_within"], round(sb["median_A"], 1)) == (2287, 1.4)  # 99.96% at the ATP site, median 1.4 A
    alone, both = P["samples"]["p38a_4fpp"], P["samples"]["p38a_sb203580_4fpp"]
    assert (round(100 * alone["ATP-site pose"]["chance"], 2), round(alone["ATP-site pose"]["median_within_A"], 2)) == (99.97, 0.61)
    assert (round(100 * alone["lipid-pocket pose"]["chance"], 3), round(alone["lipid-pocket pose"]["median_within_A"], 2)) == (0.016, 1.19)
    assert (round(100 * both["lipid-pocket pose"]["chance"], 2), round(both["lipid-pocket pose"]["median_within_A"], 2)) == (99.99, 0.52)
    assert round(100 * both["ATP-site pose"]["chance"], 4) == 0.0024
    trp = P["trp197"]["targets"]
    assert trp["p38a_4fpp"]["n_flipped"] == 0 and (trp["p38a_sb203580_4fpp"]["n_flipped"], round(100 * trp["p38a_sb203580_4fpp"]["chance_not_flipped"])) == (612, 73)
    assert P["tyr35_wells"]["port_against_stored"] == 0.0 and round(100 * P["tyr35_wells"]["port"]["g+ (closed)"]) == 52
    assert P["precedents"]["original_against_port"] == P["precedents"]["original_against_stored"] == 0.0
    assert P["tyr35_census"]["stored"] == {"all": [28, 161], "both_pockets_empty": [5, 10]}
    M = recorded["mek1"]
    assert M["frame_original_against_port"] == 0.0 and M["scan"]["original_against_port"] == M["scan"]["port_against_stored"] == 0.0 and M["scan"]["ligands"] > 700
    assert M["score"]["port_against_stored"] == 0.0 and M["score"]["kinds_equal"]
    r = M["report_on_stored_scan"]
    assert (r["n_systems"], r["n_entries"], r["pocket_residues"], r["mek1_nucleotide_entries"]) == (4289, 2745, 68, 62)
    top = {x["pdb"]: (round(x["sucos_S2"], 2), round(x["sucos_S1"], 2)) for x in r["sucos_highest"][:3]}
    assert top == {"7XLP": (0.80, 0.89), "7XNC": (0.74, 0.72), "2VTA": (0.61, 0.60)} and round(r["tanimoto_highest_other_protein"], 2) == 0.50
    assert r["ribose_hydroxyl_within"] == {"S1": 0, "S2": 39} and r["other_protein_amine_within"] == {"S1": 123, "S2": 91}
    # the 3 the supplement gives for state 1 are nucleotides with some polar atom there, none of them the ribose hydroxyl
    assert r["nucleotide_polar_atom_within"] == {"S1": 3, "S2": 39}
    sib = r["sibling"]
    assert [round(sib[k], 1) for k in ("amine_S2_to_nearest_N", "amine_S2_to_nearest_O", "amine_S1_to_nearest_N", "amine_S1_to_nearest_O")] == [1.7, 1.8, 3.5, 4.5]


def test_recorded_table_of_measured_equilibria(recorded):
    rows = {r["system"]: r for r in recorded["equilibria"]["rows"]}
    for r in rows.values():
        assert r["region"]["chance_text"] == r["region"]["printed_chance"] and round(r["region"]["minus_ln_p"], 1) == r["region"]["printed"]
        if r["own"].get("value") is not None:
            assert round(r["own"]["value"], 1) == r["own"]["printed"]
    assert [(rows[k]["region"]["n_in"], rows[k]["region"]["n"]) for k in ("chignolin", "Src", "EF-Tu.GDP")] == [(37, 1480000), (333, 409173), (3, 340080)]
    gaps = [g for r in rows.values() for g in r["gap_kT"]]
    assert 5 < min(gaps) < 6 and 11 < max(gaps) < 12  # "too rare by 5 to 12"
    # the counting uncertainty 1/sqrt(n) is below the 0.15 of the supplement for Src only
    assert [round(rows[k]["region"]["counting_uncertainty"], 2) for k in ("chignolin", "Src", "EF-Tu.GDP")] == [0.16, 0.05, 0.58]
