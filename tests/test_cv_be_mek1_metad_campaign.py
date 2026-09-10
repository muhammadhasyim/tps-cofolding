"""Guardrails for MEK1 METAD + terminal-BE / local-feedback suffix cells."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "data/campaigns/studies"
LAUNCH = ROOT / "scripts/run_mek1_cv_be_metad_local.sh"
GEOM = STUDIES / "oneopes_mek1_fzc_shoot_edm_mw_geom.yaml"

G25 = "oneopes_mek1_fzc_cv_be_metad_g25_r0x10.yaml"
G400 = "oneopes_mek1_fzc_cv_be_metad_g400_r0x10.yaml"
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
def test_cv_be_metad_barrier_is_500_kbt(name: str, gamma: float) -> None:
    campaign = _load(name)
    params = campaign["bias"]["params"]
    assert campaign["bias"]["method"] == "opes_metad"
    assert campaign["bias"]["engine"] == "torch"
    assert float(campaign["bias"]["kbt"]) == pytest.approx(KBT)
    assert float(params["barrier"]) == pytest.approx(BARRIER_ENERGY)
    assert float(params["barrier"]) / float(campaign["bias"]["kbt"]) == pytest.approx(
        BARRIER_KBT
    )
    assert float(params["biasfactor"]) == pytest.approx(gamma)
    assert tuple(campaign["bias"]["cvs"]) == BLOG_CVS
    assert params.get("deposit_weight_mode") == "vanilla"
    assert "aux_cvs" not in params
    assert "aux_barrier" not in params


def test_cv_be_metad_cells_share_the_same_barrier() -> None:
    barriers = [
        float(_load(name)["bias"]["params"]["barrier"]) for name in (G25, G400)
    ]
    assert barriers[0] == pytest.approx(barriers[1])
    assert barriers[0] == pytest.approx(BARRIER_ENERGY)


@pytest.mark.parametrize("name", [G25, G400])
def test_cv_be_metad_is_local_r0_shared_bank_without_composite(name: str) -> None:
    campaign = _load(name)
    study = campaign["study"]
    replicas = campaign["replicas"]
    geom = yaml.safe_load(GEOM.read_text(encoding="utf-8"))
    assert campaign["bias"]["method"] != "opes_composite"
    assert replicas["bias_sharing"] == "per_group"
    assert replicas["mode"] == "mw"
    assert int(replicas["configs"][0]["n_walkers"]) == 10
    assert replicas["configs"] == geom["replicas"]["configs"]
    assert float(study["cv_be_prob"]) > 0.0
    assert float(study["reshuffle_prob"]) + float(study["tube_prob"]) + float(
        study["cv_be_prob"]
    ) <= 1.0 + 1e-12
    assert float(study.get("opes_steer_lambda", 0.0)) == 0.0
    assert "particle_gibbs_n" not in study
    assert campaign["rollout"]["integrator"] == "stochastic_heun"


def test_cv_be_metad_launcher_refuses_live_multicv_and_never_resumes() -> None:
    assert LAUNCH.is_file(), f"missing {LAUNCH}"
    text = LAUNCH.read_text(encoding="utf-8")
    assert G25 in text
    assert G400 in text
    assert "outputs/mek1_cv_be_metad_g25_g400_r0x10" in text
    assert 'RESUME="${RESUME:-never}"' in text
    assert "--resume" in text
    assert "multicv" in text
    assert "scancel" not in text
    assert "gpu_burn.py" in text
