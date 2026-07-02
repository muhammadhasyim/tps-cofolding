"""Tests for benchmark-case manifest loading (Section 4)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tps_cofolding.evaluation.suite.config import BenchmarkCase, ReferenceSpec, load_benchmark_case

EXAMPLE_YAML = """\
id: mdd_1a9u_pli_leakage
tier: pli_leakage
references:
  bound:
    native_x1_npz: cache/bm_targets/mdd/1a9u_native_x1.npz
cv: [ligand_rmsd, ligand_contacts]
cv_reference_state: bound
topo_npz: cache/boltz_prep/mdd/1a9u/processed/structures/1a9u.npz
basins:
  bound:
    ligand_rmsd: [0.0, 0.25]
target_state: bound
thresholds:
  tau_rmsd_nm: 0.25
  lddt_pli_min: 0.8
budget:
  b: 10
  b_precision: 25
  n_boot: 1000
"""


def _write_yaml(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "case.yaml"
    path.write_text(content, encoding="utf-8")
    return path


class TestLoadBenchmarkCase:
    def test_example_yaml_round_trip(self, tmp_path: Path) -> None:
        path = _write_yaml(tmp_path, EXAMPLE_YAML)
        case = load_benchmark_case(path)

        assert case.id == "mdd_1a9u_pli_leakage"
        assert case.tier == "pli_leakage"
        assert case.manifest_path == str(path.resolve())
        assert "bound" in case.references
        assert case.references["bound"] == ReferenceSpec(
            native_x1_npz="cache/bm_targets/mdd/1a9u_native_x1.npz",
            region_atom_indices=None,
        )
        assert case.cv == ("ligand_rmsd", "ligand_contacts")
        assert case.cv_reference_state == "bound"
        assert case.topo_npz == "cache/boltz_prep/mdd/1a9u/processed/structures/1a9u.npz"
        assert case.basins == {"bound": {"ligand_rmsd": (0.0, 0.25)}}
        assert case.target_state == "bound"
        assert case.thresholds["tau_rmsd_nm"] == 0.25
        assert case.thresholds["lddt_pli_min"] == 0.8
        assert case.budget == {"b": 10, "b_precision": 25, "n_boot": 1000}
        assert isinstance(case, BenchmarkCase)

    def test_missing_id_raises(self, tmp_path: Path) -> None:
        data = yaml.safe_load(EXAMPLE_YAML)
        del data["id"]
        path = _write_yaml(tmp_path, yaml.dump(data))
        with pytest.raises(ValueError, match="id"):
            load_benchmark_case(path)

    def test_bad_tier_raises(self, tmp_path: Path) -> None:
        data = yaml.safe_load(EXAMPLE_YAML)
        data["tier"] = "invalid_tier"
        path = _write_yaml(tmp_path, yaml.dump(data))
        with pytest.raises(ValueError, match="tier"):
            load_benchmark_case(path)

    def test_missing_tier_raises(self, tmp_path: Path) -> None:
        data = yaml.safe_load(EXAMPLE_YAML)
        del data["tier"]
        path = _write_yaml(tmp_path, yaml.dump(data))
        with pytest.raises(ValueError, match="tier"):
            load_benchmark_case(path)

    def test_empty_tier_raises(self, tmp_path: Path) -> None:
        data = yaml.safe_load(EXAMPLE_YAML)
        data["tier"] = ""
        path = _write_yaml(tmp_path, yaml.dump(data))
        with pytest.raises(ValueError, match="tier"):
            load_benchmark_case(path)

    def test_empty_references_raises(self, tmp_path: Path) -> None:
        data = yaml.safe_load(EXAMPLE_YAML)
        data["references"] = {}
        path = _write_yaml(tmp_path, yaml.dump(data))
        with pytest.raises(ValueError, match="references"):
            load_benchmark_case(path)

    def test_missing_native_x1_npz_raises(self, tmp_path: Path) -> None:
        data = yaml.safe_load(EXAMPLE_YAML)
        del data["references"]["bound"]["native_x1_npz"]
        path = _write_yaml(tmp_path, yaml.dump(data))
        with pytest.raises(ValueError, match="native_x1_npz"):
            load_benchmark_case(path)

    def test_malformed_basin_range_raises(self, tmp_path: Path) -> None:
        data = yaml.safe_load(EXAMPLE_YAML)
        data["basins"]["bound"]["ligand_rmsd"] = [0.5, 0.1]
        path = _write_yaml(tmp_path, yaml.dump(data))
        with pytest.raises(ValueError, match="ligand_rmsd"):
            load_benchmark_case(path)
