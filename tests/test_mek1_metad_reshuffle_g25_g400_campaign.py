"""Guardrails for MEK1 METAD + unguided shoot/reshuffle cells (γ=25 / γ=400)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "data/campaigns/studies"
LAUNCH = ROOT / "scripts/run_mek1_metad_reshuffle_g25_g400_local.sh"
GEOM = STUDIES / "oneopes_mek1_fzc_shoot_edm_mw_geom.yaml"
RESHUFFLE = STUDIES / "oneopes_mek1_fzc_metad_rmsd_reshuffle.yaml"

G25 = "oneopes_mek1_fzc_metad_reshuffle_g25_r0x10.yaml"
G400 = "oneopes_mek1_fzc_metad_reshuffle_g400_r0x10.yaml"
BLOG_CVS = ("ligand_rmsd", "ligand_pocket_dist")
KBT = 2.4943398
BARRIER_KBT = 500.0
BARRIER_ENERGY = BARRIER_KBT * KBT


def _load(name: str) -> dict:
    path = STUDIES / name
    assert path.is_file(), f"missing campaign YAML {path}"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("name", "gamma"),
    [(G25, 25.0), (G400, 400.0)],
)
def test_reshuffle_metad_keeps_new_barrier_and_gamma(name: str, gamma: float) -> None:
    campaign = _load(name)
    params = campaign["bias"]["params"]
    assert campaign["bias"]["method"] == "opes_metad"
    assert campaign["bias"]["engine"] == "torch"
    assert float(campaign["bias"]["kbt"]) == pytest.approx(KBT)
    assert float(params["barrier"]) == pytest.approx(BARRIER_ENERGY)
    assert float(params["biasfactor"]) == pytest.approx(gamma)
    assert tuple(campaign["bias"]["cvs"]) == BLOG_CVS
    assert params.get("deposit_weight_mode") == "vanilla"


@pytest.mark.parametrize("name", [G25, G400])
def test_reshuffle_metad_is_unguided_shoot_plus_reshuffle(name: str) -> None:
    campaign = _load(name)
    study = campaign["study"]
    replicas = campaign["replicas"]
    geom = yaml.safe_load(GEOM.read_text(encoding="utf-8"))
    old = yaml.safe_load(RESHUFFLE.read_text(encoding="utf-8"))
    assert campaign["bias"]["method"] != "opes_composite"
    assert replicas["bias_sharing"] == "per_group"
    assert int(replicas["configs"][0]["n_walkers"]) == 10
    assert replicas["configs"] == geom["replicas"]["configs"]
    assert float(study["reshuffle_prob"]) == pytest.approx(
        float(old["study"]["reshuffle_prob"])
    )
    assert float(study.get("cv_be_prob", 0.0)) == 0.0
    assert float(study["tube_prob"]) == 0.0
    assert float(study.get("opes_steer_lambda", 0.0)) == 0.0
    assert "particle_gibbs_n" not in study
    assert campaign["rollout"]["integrator"] == "stochastic_heun"
    assert str(study.get("shoot_index_mode", "edm")) == "edm"


def test_reshuffle_metad_launcher_never_resumes_and_defaults_reshuffle() -> None:
    assert LAUNCH.is_file(), f"missing {LAUNCH}"
    text = LAUNCH.read_text(encoding="utf-8")
    assert G25 in text
    assert G400 in text
    assert "outputs/mek1_metad_reshuffle_g25_g400_r0x10" in text
    assert 'RESUME="${RESUME:-never}"' in text
    assert 'RESHUFFLE_PROB="${RESHUFFLE_PROB:-0.5}"' in text
    assert "scancel" not in text
    assert "gpu_burn.py" in text
