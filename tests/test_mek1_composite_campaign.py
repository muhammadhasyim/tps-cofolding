"""Guardrails on generated MEK1 composite campaign YAMLs."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
GENERATOR = ROOT / "scripts" / "generate_opes_composite_score_pt_yamls.py"
EXPLORE_YAML = ROOT / "data" / "campaigns" / "studies" / "oneopes_mek1_fzc_opes_composite_pt_explore.yaml"
METAD_YAML = ROOT / "data" / "campaigns" / "studies" / "oneopes_mek1_fzc_opes_composite_pt_metad.yaml"
METAD_STEER_YAML = ROOT / "data" / "campaigns" / "studies" / "oneopes_mek1_fzc_opes_composite_pt_metad_steer.yaml"
EXPLORE_STEER_YAML = ROOT / "data" / "campaigns" / "studies" / "oneopes_mek1_fzc_opes_composite_pt_explore_steer.yaml"
METAD_PG_YAML = ROOT / "data" / "campaigns" / "studies" / "oneopes_mek1_fzc_opes_composite_pt_metad_steer_pg.yaml"
EXPLORE_PG_YAML = ROOT / "data" / "campaigns" / "studies" / "oneopes_mek1_fzc_opes_composite_pt_explore_steer_pg.yaml"
MULTICV_METAD = ROOT / "data" / "campaigns" / "studies" / "oneopes_mek1_fzc_opes_composite_pt_metad_steer_pg_multicv.yaml"
MULTICV_EXPLORE = ROOT / "data" / "campaigns" / "studies" / "oneopes_mek1_fzc_opes_composite_pt_explore_steer_pg_multicv.yaml"


def _generate_mek1_yamls() -> None:
    subprocess.run(
        [sys.executable, str(GENERATOR), "--systems", "mek1"],
        check=True,
        cwd=ROOT,
    )


def test_mek1_composite_yaml_structure() -> None:
    _generate_mek1_yamls()
    for path, kernel_method in (
        (EXPLORE_YAML, "opes_explore"),
        (METAD_YAML, "opes_metad"),
    ):
        assert path.is_file(), f"missing {path}"
        with path.open() as fh:
            doc = yaml.safe_load(fh)
        bias = doc["bias"]
        assert bias["method"] == "opes_composite"
        assert bias["params"]["kernel_method"] == kernel_method
        assert bias["cvs"]
        replicas = doc["replicas"]
        assert replicas["preset"] == "score"
        assert replicas["mode"] == "mw"
        assert replicas["bias_sharing"] == "per_group"
        assert doc["study"]["fes"]["model_fes"]["tempering_mode"] == "score"
        assert doc["study"]["fes"]["estimators"] == ["per_replica", "opes", "mbar"]
        configs = replicas["configs"]
        assert len(configs) >= 100
        assert int(configs[0]["n_walkers"]) == 10
        assert "observation_steps" in bias["params"]
        start = int(bias["params"]["multithermal_start_replica"])
        assert start == 4
        assert configs[start - 1].get("multithermal_temp_max") is None
        assert float(configs[start]["multithermal_temp_max"]) > 0.0
        assert float(configs[-1]["multithermal_temp_max"]) >= float(configs[start]["multithermal_temp_max"])


def test_mek1_composite_metad_steer_yaml() -> None:
    assert METAD_STEER_YAML.is_file()
    with METAD_STEER_YAML.open() as fh:
        doc = yaml.safe_load(fh)
    assert doc["name"] == "oneopes_mek1_fzc_opes_composite_pt_metad_steer"
    assert doc["bias"]["method"] == "opes_composite"
    study = doc["study"]
    assert float(study["opes_steer_lambda"]) == 0.1
    assert study["tube_prob"] == 0.0
    assert list(study["steer_cv_names"]) == ["ligand_rmsd", "ligand_pocket_dist"]
    assert doc["rollout"]["integrator"] == "stochastic_heun"


def test_mek1_composite_explore_steer_yaml() -> None:
    assert EXPLORE_STEER_YAML.is_file()
    with EXPLORE_STEER_YAML.open() as fh:
        doc = yaml.safe_load(fh)
    assert doc["name"] == "oneopes_mek1_fzc_opes_composite_pt_explore_steer"
    assert doc["bias"]["method"] == "opes_composite"
    assert doc["bias"]["params"]["kernel_method"] == "opes_explore"
    study = doc["study"]
    assert float(study["opes_steer_lambda"]) == 0.1
    assert study["tube_prob"] == 0.0
    assert list(study["steer_cv_names"]) == ["ligand_rmsd", "ligand_pocket_dist"]
    assert doc["rollout"]["integrator"] == "stochastic_heun"


def test_mek1_composite_metad_steer_pg_yaml() -> None:
    assert METAD_PG_YAML.is_file()
    with METAD_PG_YAML.open() as fh:
        doc = yaml.safe_load(fh)
    assert doc["name"] == "oneopes_mek1_fzc_opes_composite_pt_metad_steer_pg"
    assert doc["bias"]["method"] == "opes_composite"
    study = doc["study"]
    assert float(study["opes_steer_lambda"]) == 1.0
    assert int(study["particle_gibbs_n"]) == 8
    assert int(study["particle_gibbs_n_r0"]) == 8
    assert int(study["particle_gibbs_n_hot"]) == 2
    assert float(study["reshuffle_prob"]) == 0.0
    assert study.get("particle_gibbs_resample", "systematic") == "systematic"
    assert study["tube_prob"] == 0.0
    assert list(study["steer_cv_names"]) == ["ligand_rmsd", "ligand_pocket_dist"]
    assert doc["rollout"]["integrator"] == "stochastic_heun"


def test_mek1_composite_explore_steer_pg_yaml() -> None:
    assert EXPLORE_PG_YAML.is_file()
    with EXPLORE_PG_YAML.open() as fh:
        doc = yaml.safe_load(fh)
    assert doc["name"] == "oneopes_mek1_fzc_opes_composite_pt_explore_steer_pg"
    assert doc["bias"]["method"] == "opes_composite"
    assert doc["bias"]["params"]["kernel_method"] == "opes_explore"
    study = doc["study"]
    assert float(study["opes_steer_lambda"]) == 1.0
    assert int(study["particle_gibbs_n"]) == 8
    assert int(study["particle_gibbs_n_r0"]) == 8
    assert int(study["particle_gibbs_n_hot"]) == 2
    assert float(study["reshuffle_prob"]) == 0.0
    assert study.get("particle_gibbs_resample", "systematic") == "systematic"
    assert study["tube_prob"] == 0.0
    assert list(study["steer_cv_names"]) == ["ligand_rmsd", "ligand_pocket_dist"]
    assert doc["rollout"]["integrator"] == "stochastic_heun"


def test_shoot_batch_env_documented_in_launcher() -> None:
    launcher = ROOT / "scripts" / "run_mek1_opes_composite_local.sh"
    text = launcher.read_text()
    assert "TPS_CROSS_REPLICA_SHOOT_BATCH" in text
    assert "SHOOT_BATCH=148" in text or 'SHOOT_BATCH="${SHOOT_BATCH:-148}"' in text
    assert 'GPU_METAD="${GPU_METAD:-0}"' in text
    assert 'GPU_EXPLORE="${GPU_EXPLORE:-1}"' in text
    assert "_kill_gpu_burn" in text
    assert "stopping gpu_burn.py + monitor_gpu_burn.sh so util is OPES-only" in text
    assert 'STEER="${STEER:-0}"' in text
    assert "oneopes_mek1_fzc_opes_composite_pt_metad_steer.yaml" in text
    assert "oneopes_mek1_fzc_opes_composite_pt_explore_steer.yaml" in text
    assert 'GIBBS="${GIBBS:-0}"' in text
    assert "oneopes_mek1_fzc_opes_composite_pt_metad_steer_pg.yaml" in text
    assert "oneopes_mek1_fzc_opes_composite_pt_explore_steer_pg.yaml" in text
    assert "monitor_gpu_burn.sh" in text
    assert "mek1_opes_composite_pt_pg_split_v1" in text
    assert 'RESHUFFLE_PROB="${RESHUFFLE_PROB:-0}"' in text
    assert 'MULTICV="${MULTICV:-0}"' in text
    assert "oneopes_mek1_fzc_opes_composite_pt_metad_steer_pg_multicv.yaml" in text
    assert "oneopes_mek1_fzc_opes_composite_pt_explore_steer_pg_multicv.yaml" in text
    assert "mek1_opes_composite_pt_pg_multicv_v1" in text


def test_mek1_composite_multicv_yaml() -> None:
    for path, kernel in (
        (MULTICV_METAD, "opes_metad"),
        (MULTICV_EXPLORE, "opes_explore"),
    ):
        with path.open() as fh:
            doc = yaml.safe_load(fh)
        params = doc["bias"]["params"]
        assert params["aux_cvs"] == [
            "ligand_theta",
            "ligand_phi",
            "ligand_contacts",
        ]
        assert float(params["aux_barrier"]) == 3.0
        assert list(params["aux_sigma"]) == [0.08, 0.25, 0.10]
        assert params["kernel_method"] == kernel
        assert doc["replicas"]["mode"] == "mw"
        assert doc["study"]["opes_steer_lambda"] > 0.0
        assert "ligand_theta" in doc["study"]["fes"]["dump_cvs"]
