"""Validate trypsin-benzamidine benchmark YAML files (no GPU run)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tps_cofolding.cli.suite_run import infer_target_from_case
from tps_cofolding.evaluation.mdd_fes import boltz_yaml_for_mdd_target, boltz_yaml_for_trypsin_target
from tps_cofolding.evaluation.suite.config import load_benchmark_case
from tps_cofolding.paths import repo_root

REPO = repo_root()
BOLTZ_YAML = REPO / "data/boltz_yamls/trypsin/benzamidine.yaml"
BENCHMARK_YAML = REPO / "data/benchmarks/trypsin/benzamidine.yaml"
CAMPAIGN_YAML = REPO / "data/campaigns/eval/trypsin_tps_boltz_eval.yaml"
TRYPSIN_SEQUENCE = (
    "IVGGYTCGANTVPYQVSLNSGYHFCGGSLINSQWVVSAAHCYKSGIQVRLGEDNINVVEGNEQFISASKSIVHPSYNSNTLNNDIMLIKLKSAASLNSRVASISLPTSCASAGTQCLISGWGNTKSSGTSYPDVLKCLKAPILSDSSCKSAYPGQITSNMFCAGYLEGGKDSCQGDSGGPVVCSGKLQGIVSWGSGCAQKNKPGVYTKVCNYVSWIKQTIASN"
)


@pytest.fixture(scope="module")
def boltz_data() -> dict:
    with BOLTZ_YAML.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@pytest.fixture(scope="module")
def campaign_data() -> dict:
    with CAMPAIGN_YAML.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


class TestTrypsinBoltzYaml:
    def test_file_exists(self) -> None:
        assert BOLTZ_YAML.is_file()

    def test_protein_and_ligand_sequences(self, boltz_data: dict) -> None:
        assert boltz_data["version"] == 1
        sequences = boltz_data["sequences"]
        assert len(sequences) == 2

        protein = sequences[0]["protein"]
        assert protein["id"] == "A"
        assert protein["sequence"] == TRYPSIN_SEQUENCE
        assert protein["msa"] == "cache/msa/trypsin/benzamidine/A.a3m"

        ligand = sequences[1]["ligand"]
        assert ligand["id"] == "B"
        assert ligand["ccd"] == "BEN"


class TestTrypsinBenchmarkCase:
    def test_loads_with_expected_keys(self) -> None:
        case = load_benchmark_case(BENCHMARK_YAML)

        assert case.id == "trypsin_benzamidine_pli_leakage"
        assert case.tier == "pli_leakage"
        assert case.cv == ("ligand_rmsd", "ligand_contacts")
        assert case.cv_reference_state == "bound"
        assert case.target_state == "bound"
        assert case.topo_npz == (
            "cache/boltz_prep/trypsin/benzamidine/processed/structures/benzamidine.npz"
        )
        assert case.references["bound"].native_x1_npz == (
            "cache/bm_targets/trypsin/benzamidine_native_x1.npz"
        )
        assert case.basins["bound"]["ligand_rmsd"] == (0.0, 0.25)
        assert case.basins["bound"]["ligand_contacts"] == (8.0, 999.0)
        assert case.thresholds["tau_rmsd_nm"] == 0.25
        assert case.thresholds["lddt_pli_min"] == 0.8
        assert case.thresholds["experimental_dg_kcal_mol"] == pytest.approx(-5.2)
        assert "Morton" in case.thresholds["experimental_dg_note"]
        assert case.md_reference_fes == (
            "outputs/trypsin_fes/benzamidine/fes_ligand_rmsd_ligand_contacts.npz"
        )
        assert infer_target_from_case(case) == "benzamidine"


class TestTrypsinCampaignYaml:
    def test_ligand_cvs_and_paths(self, campaign_data: dict) -> None:
        system = campaign_data["system"]
        assert system["boltz_yaml"] == "data/boltz_yamls/trypsin/benzamidine.yaml"
        assert system["boltz_prep_dir"] == "cache/boltz_prep/trypsin"
        assert system["name"] == "trypsin_tps_boltz_eval"

        assert campaign_data["bias"]["cvs"] == ["ligand_rmsd", "ligand_contacts"]
        assert campaign_data["opes"]["bias_cv"] == ["ligand_rmsd", "ligand_contacts"]


class TestTrypsinPathResolution:
    def test_boltz_yaml_resolvers(self) -> None:
        path = boltz_yaml_for_trypsin_target("benzamidine", repo_root=REPO)
        assert path == BOLTZ_YAML.resolve()
        assert boltz_yaml_for_mdd_target("benzamidine", repo_root=REPO) == path
