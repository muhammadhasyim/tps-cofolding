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
        assert bias["method"] == "opes_composite_score_pt"
        assert bias["params"]["kernel_method"] == kernel_method
        assert bias["cvs"]
        replicas = doc["replicas"]
        assert replicas["mode"] == "mw"
        assert replicas["bias_sharing"] == "global"
        configs = replicas["configs"]
        assert len(configs) >= 100
        assert int(configs[0]["n_walkers"]) == 10
        assert "observation_steps" in bias["params"]


def test_shoot_batch_env_documented_in_launcher() -> None:
    launcher = ROOT / "scripts" / "run_mek1_opes_composite_local.sh"
    text = launcher.read_text()
    assert "TPS_CROSS_REPLICA_SHOOT_BATCH" in text
    assert "SHOOT_BATCH=148" in text or 'SHOOT_BATCH="${SHOOT_BATCH:-148}"' in text
