"""Domain-centroid CVs (IgG hinge) and glycan-chain parsing for the antibody studies."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tps_cofolding.backends.boltz.glycans import is_glycan_chain, schema_has_glycan_chain
from tps_cofolding.evaluation.tps.oneopes_cv_dump import validate_dump_cvs_known
from tps_cofolding.evaluation.tps.studies._kernel_build import domain_atom_indices_from_keys
from tps_cofolding.physics.bias.cv_registry import (
    build_cv,
    domain_cv_parts,
    is_domain_cv_name,
    make_gpu_cv_fn_from_specs,
)


def _three_domains() -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Domain a centred at (10, 0, 0), b at the origin, c at (0, 20, 0); two atoms each, plus one stray atom."""
    coords = torch.tensor(
        [
            [9.0, 0.0, 0.0], [11.0, 0.0, 0.0],      # a
            [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0],      # b
            [0.0, 19.0, 0.0], [0.0, 21.0, 0.0],     # c
            [100.0, 100.0, 100.0],                  # in no domain
        ],
        dtype=torch.float64,
    )
    groups = {"a": torch.tensor([0, 1]), "b": torch.tensor([2, 3]), "c": torch.tensor([4, 5])}
    return coords, groups


def test_domain_cv_names_parse() -> None:
    assert domain_cv_parts("domain_distance_fab1_fab2") == ("domain_distance", ("fab1", "fab2"))
    assert domain_cv_parts("domain_angle_fab1_fc_fab2") == ("domain_angle", ("fab1", "fc", "fab2"))
    assert domain_cv_parts("domain_distance_fab1") is None
    assert domain_cv_parts("domain_angle_a_b") is None
    assert domain_cv_parts("domain_distance_a__b") is None
    assert not is_domain_cv_name("rmsd_to_apo_h3")


def test_domain_distance_and_angle_single_and_batch() -> None:
    coords, groups = _three_domains()
    dist = build_cv("domain_distance_a_c", domain_atom_indices=groups)
    angle = build_cv("domain_angle_a_b_c", domain_atom_indices=groups)
    assert float(dist(coords)) == pytest.approx((10.0**2 + 20.0**2) ** 0.5)
    assert float(angle(coords)) == pytest.approx(90.0)
    # rotate domain c onto the far side of a: angle 180, then onto a's direction: angle 0
    batch = coords.unsqueeze(0).repeat(3, 1, 1)
    batch[1, 4:6] = torch.tensor([[-19.0, 0.0, 0.0], [-21.0, 0.0, 0.0]], dtype=torch.float64)
    batch[2, 4:6] = torch.tensor([[29.0, 0.0, 0.0], [31.0, 0.0, 0.0]], dtype=torch.float64)
    got = angle(batch)
    assert got.shape == (3,)
    assert got.tolist() == pytest.approx([90.0, 180.0, 0.0], abs=1e-4)
    assert dist(batch).tolist() == pytest.approx([(500.0) ** 0.5, 30.0, 20.0])


def test_domain_cvs_units_after_nm_scaling() -> None:
    coords, groups = _three_domains()
    fn, names, ndim = make_gpu_cv_fn_from_specs(
        ["domain_distance_a_b", "domain_angle_a_b_c"],
        scale_distance_to_nm=True,
        domain_atom_indices=groups,
    )
    out = fn(coords)
    assert names == ["domain_distance_a_b", "domain_angle_a_b_c"] and ndim == 2
    assert out.tolist() == pytest.approx([1.0, 90.0])  # 10 Å -> 1 nm; degrees untouched


def test_domain_cv_missing_domain_is_an_error() -> None:
    _, groups = _three_domains()
    with pytest.raises(ValueError, match="no domain"):
        build_cv("domain_distance_a_fc", domain_atom_indices=groups)


def test_domain_atom_indices_select_ca_by_chain_and_range() -> None:
    keys = []
    for chain, n_res in (("A", 6), ("B", 6), ("C", 4)):
        for r in range(1, n_res + 1):
            for atom in ("N", "CA", "C"):
                keys.append((chain, r, atom))
    domains = {
        "fab1": [{"chain": "C", "residues": [1, 4]}, {"chain": "A", "residues": [1, 3]}],
        "fc": [{"chain": "A", "residues": [4, 6]}, {"chain": "B", "residues": [4, 6]}],
    }
    idx = domain_atom_indices_from_keys(domains, ["fab1", "fc"], keys)
    ca = {i: k for i, k in enumerate(keys) if k[2] == "CA"}
    assert sorted((ca[i][0], ca[i][1]) for i in idx["fab1"].tolist()) == (
        [("A", 1), ("A", 2), ("A", 3), ("C", 1), ("C", 2), ("C", 3), ("C", 4)]
    )
    assert sorted((ca[i][0], ca[i][1]) for i in idx["fc"].tolist()) == (
        [("A", 4), ("A", 5), ("A", 6), ("B", 4), ("B", 5), ("B", 6)]
    )
    with pytest.raises(ValueError, match="no domain"):
        domain_atom_indices_from_keys(domains, ["fab2"], keys)


def test_dump_validation_accepts_domain_cvs() -> None:
    validate_dump_cvs_known(
        ["domain_distance_fab1_fc", "domain_angle_fab1_fc_fab2", "rmsd_to_apo_h3_a"],
        bias_cvs=["domain_distance_fab1_fab2"],
        aux_names=[],
        benchmark="mdd",
    )
    with pytest.raises(ValueError, match="unknown CV"):
        validate_dump_cvs_known(["domain_angle_a_b"], bias_cvs=[], aux_names=[], benchmark="mdd")


def test_glycan_chain_detection() -> None:
    g0f = ["NAG", "NAG", "BMA", "MAN", "MAN", "NAG", "NAG", "FUC"]
    assert is_glycan_chain(g0f)
    assert not is_glycan_chain("NAG")  # one free sugar
    assert not is_glycan_chain(["NAG"])
    assert not is_glycan_chain(["NAG", "ATP"])
    assert schema_has_glycan_chain({"sequences": [{"protein": {"id": "A", "sequence": "N"}},
                                                  {"ligand": {"id": "E", "ccd": g0f}}]})
    assert not schema_has_glycan_chain({"sequences": [{"ligand": {"id": "E", "ccd": "NAG"}}]})


MOL_DIR = Path.home() / ".boltz" / "mols"


@pytest.mark.skipif(not (MOL_DIR / "NAG.pkl").is_file(), reason="Boltz CCD molecules not cached")
def test_glycan_chain_drops_anomeric_oxygen_free_sugar_keeps_it() -> None:
    from boltz.data.mol import load_canonicals

    from tps_cofolding.backends.boltz.glycans import install_glycan_parsing

    install_glycan_parsing()
    import boltz.data.parse.schema as schema_mod

    ccd = load_canonicals(str(MOL_DIR))

    def ligand_atoms(schema: dict) -> dict[str, list[list[str]]]:
        target = schema_mod.parse_boltz_schema("t", schema, ccd, MOL_DIR, True)
        s = target.structure
        out: dict[str, list[list[str]]] = {}
        for ch in s.chains:
            r0, nr = int(ch["res_idx"]), int(ch["res_num"])
            out[str(ch["name"])] = [
                [str(a["name"]) for a in s.atoms[int(r["atom_idx"]):int(r["atom_idx"]) + int(r["atom_num"])]]
                for r in s.residues[r0:r0 + nr]
            ]
        return out

    glycan = {
        "version": 1,
        "sequences": [{"protein": {"id": "A", "sequence": "GNST", "msa": "empty"}},
                      {"ligand": {"id": "E", "ccd": ["NAG", "NAG"]}}],
        "constraints": [{"bond": {"atom1": ["A", 2, "ND2"], "atom2": ["E", 1, "C1"]}},
                        {"bond": {"atom1": ["E", 2, "C1"], "atom2": ["E", 1, "O4"]}}],
    }
    atoms = ligand_atoms(glycan)
    assert [("O1" in res) for res in atoms["E"]] == [False, False]
    assert [len(res) for res in atoms["E"]] == [14, 14]

    free = {"version": 1, "sequences": [{"protein": {"id": "A", "sequence": "GNST", "msa": "empty"}},
                                         {"ligand": {"id": "E", "ccd": "NAG"}}]}
    assert "O1" in ligand_atoms(free)["E"][0]


# --------------------------------------------------------------- built data: the plan's verification criteria
CACHE = Path(__file__).resolve().parents[1] / "cache/antibody"
REFS = CACHE / "refs/reference_states.json"
PREP = Path(__file__).resolve().parents[1] / "cache/boltz_prep/antibody/systems.json"


@pytest.mark.skipif(not REFS.is_file(), reason="run scripts/prep_antibody.py refs first")
def test_h3_reference_states_reproduce_the_deposited_separations() -> None:
    """The three rituximab CDR-H3 crystal states, measured through the campaign's own masks and references.

    Survey values (RCSB coordinates, VH-framework superposition): apo-pep 2.5-2.6 Å, apo-cd20 1.9 Å,
    pep-cd20 2.4-2.8 Å. The control's one state is trivially 0.
    """
    import json

    report = json.loads(REFS.read_text())
    for system in ("rituximab_fv", "rituximab_igg1"):
        m = report[system]["h3_rmsd_between_states_A"]
        assert m["apo->pep"] == pytest.approx(2.55, abs=0.1)
        assert m["apo->cd20"] == pytest.approx(1.90, abs=0.1)
        assert m["pep->cd20"] == pytest.approx(2.45, abs=0.1)
        assert m["apo->pep"] == pytest.approx(m["pep->apo"], abs=1e-6)  # the fit is on the shared framework
        assert all(v == 12 for v in report[system]["h3_residues_placed"].values())
    assert report["nistmab_fv"]["h3_rmsd_between_states_A"] == {"xtal->xtal": 0.0}


@pytest.mark.skipif(not REFS.is_file(), reason="run scripts/prep_antibody.py refs first")
def test_igg_reference_states_cover_both_arms_and_the_fv_only_one() -> None:
    import json

    report = json.loads(REFS.read_text())
    igg = report["rituximab_igg1"]["reference_states"]
    assert sorted(igg) == ["apo_h3_a", "apo_h3_b", "cd20_h3_a", "cd20_h3_b", "pep_h3_a", "pep_h3_b"]
    assert {s["chain"] for s in igg.values()} == {"A", "B"}
    assert igg["apo_h3_a"]["native_x1_npz"] == igg["apo_h3_b"]["native_x1_npz"]  # one reference, both arms
    fv = report["rituximab_fv"]["reference_states"]
    assert sorted(fv) == ["apo_h3", "cd20_h3", "pep_h3"]
    assert {s["chain"] for s in fv.values()} == {"H"}
    for spec in list(igg.values()) + list(fv.values()):
        assert spec["atoms"] == "CA"
        assert spec["align_residues"] and spec["measure_residues"]


@pytest.mark.skipif(not (CACHE / "crystal_hinge.json").is_file(),
                    reason="run scripts/antibody_validation.py crystal first")
def test_crystal_hinge_values_match_the_survey() -> None:
    """Hinge CVs of the intact IgG crystals: 1HZH 87 Å / 69°, 5DK3 68-69 Å / 60-61° from the planning survey."""
    import json

    got = json.loads((CACHE / "crystal_hinge.json").read_text())
    assert got["1HZH"]["domain_distance_fab1_fab2"] == pytest.approx(87.0, abs=1.0)
    assert got["1HZH"]["domain_angle_fab1_fc_fab2"] == pytest.approx(69.0, abs=1.5)
    assert got["5DK3"]["domain_distance_fab1_fab2"] == pytest.approx(68.5, abs=1.5)
    assert got["5DK3"]["domain_angle_fab1_fc_fab2"] == pytest.approx(60.5, abs=1.5)
    for rec in got.values():
        assert rec["n_ca"]["fab1"] > 300 and rec["n_ca"]["fc"] > 380


@pytest.mark.skipif(not PREP.is_file(), reason="run scripts/prep_antibody.py inputs first")
def test_igg_prep_has_four_protein_chains_two_glycans_and_the_expected_landmarks() -> None:
    import json

    rec = json.loads(PREP.read_text())["rituximab_igg1"]
    chains = rec["chains"]
    assert [c for c, v in chains.items() if v["mol_type"] == 0] == ["A", "B", "C", "D"]
    assert [c for c, v in chains.items() if v["mol_type"] == 3] == ["E", "F"]
    assert chains["A"]["atoms"] == chains["B"]["atoms"] and chains["C"]["atoms"] == chains["D"]["atoms"]
    assert chains["E"]["atoms"] == chains["F"]["atoms"] == 99  # G0F: 14+14+11+11+11+14+14+10
    assert chains["E"]["residues"] == 8
    doms = rec["domains"]
    assert [p["chain"] for p in doms["fab1"]] == ["A", "C"]
    assert [p["chain"] for p in doms["fab2"]] == ["B", "D"]
    assert [p["chain"] for p in doms["fc"]] == ["A", "B"]
    # the Fab part ends before the hinge and the Fc part starts after it
    assert doms["fab1"][0]["residues"][1] < doms["fc"][0]["residues"][0]
    assert rec["cdr_h3"]["sequence"] == "STYYGGDWYFNV"
