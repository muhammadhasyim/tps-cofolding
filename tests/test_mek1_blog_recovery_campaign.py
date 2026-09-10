"""Guardrails for MEK1 blog-basin recovery cells (settings only).

OneOPES studies scale ``ligand_rmsd`` and ``ligand_pocket_dist`` Å → nm
(``scale_distance_to_nm=True``). Blog basins are quoted in Å; σ and grids
here must be the nm equivalents. Do not change shoot / OPES / EDM-k code.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from tps_cofolding.physics.bias.cv_registry import _ANGSTROM_TO_NM, _NM_DISTANCE_CV_TYPES

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "data/campaigns/studies"
SUBMIT = ROOT / "scripts/slurm/submit_mek1_blog_recovery.sh"
LOCAL = ROOT / "scripts/run_mek1_blog_recovery_local.sh"
GEOM = STUDIES / "oneopes_mek1_fzc_shoot_edm_mw_geom.yaml"

REPLAY = "oneopes_mek1_fzc_blog_replay.yaml"
METAD = "oneopes_mek1_fzc_metad_rmsd_reshuffle.yaml"

BLOG_CVS = ("ligand_rmsd", "ligand_pocket_dist")
# 0.03 Å kernel width on pose CVs after the study-path 0.1 Å→nm scale.
POSE_SIGMA_NM = 0.03 * _ANGSTROM_TO_NM
POSE_SIGMA_MIN_NM = 0.01 * _ANGSTROM_TO_NM


def _load(name: str) -> dict:
    path = STUDIES / name
    assert path.is_file(), f"missing campaign YAML {path}"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_ligand_pose_cvs_are_nm_on_the_oneopes_study_path() -> None:
    assert _ANGSTROM_TO_NM == 0.1
    assert "ligand_rmsd" in _NM_DISTANCE_CV_TYPES
    assert "ligand_pocket_dist" in _NM_DISTANCE_CV_TYPES
    assert POSE_SIGMA_NM == 0.003
    assert POSE_SIGMA_MIN_NM == 0.001


def test_recovery_yamls_exist() -> None:
    missing = [name for name in (REPLAY, METAD) if not (STUDIES / name).is_file()]
    assert missing == [], missing


def test_replay_is_explore_with_hero_reshuffle_and_blog_cvs() -> None:
    campaign = _load(REPLAY)
    assert campaign["name"] == "oneopes_mek1_fzc_blog_replay"
    assert campaign["bias"]["method"] == "opes_explore"
    assert campaign["bias"]["engine"] == "torch"
    assert tuple(campaign["bias"]["cvs"]) == BLOG_CVS
    assert "ligand_contacts" not in campaign["bias"]["cvs"]
    assert float(campaign["study"]["reshuffle_prob"]) == 0.5
    assert float(campaign["study"]["tube_prob"]) == 0.0
    assert float(campaign["bias"]["params"]["barrier"]) == 120.0
    assert float(campaign["bias"]["params"]["biasfactor"]) == 50.0


def test_metad_recovery_uses_metad_reshuffle_and_blog_cvs() -> None:
    campaign = _load(METAD)
    assert campaign["name"] == "oneopes_mek1_fzc_metad_rmsd_reshuffle"
    assert campaign["bias"]["method"] == "opes_metad"
    assert campaign["bias"]["engine"] == "torch"
    assert tuple(campaign["bias"]["cvs"]) == BLOG_CVS
    assert "ligand_contacts" not in campaign["bias"]["cvs"]
    assert float(campaign["study"]["reshuffle_prob"]) == 0.5
    assert float(campaign["study"]["tube_prob"]) == 0.0
    assert 10.0 <= float(campaign["bias"]["params"]["biasfactor"]) <= 15.0
    assert 40.0 <= float(campaign["bias"]["params"]["barrier"]) <= 80.0


def test_recovery_yamls_use_nm_pose_sigma_not_contact_sigma() -> None:
    for name in (REPLAY, METAD):
        params = _load(name)["bias"]["params"]
        assert params["sigma"] == [POSE_SIGMA_NM, POSE_SIGMA_NM], name
        assert params["sigma_min"] == [POSE_SIGMA_MIN_NM, POSE_SIGMA_MIN_NM], name


def test_recovery_yamls_dump_rmsd_times_pocket_first() -> None:
    for name in (REPLAY, METAD):
        fes = _load(name)["study"]["fes"]
        assert fes["dump_cvs"][:2] == list(BLOG_CVS), name
        assert fes["cv_names"][:2] == list(BLOG_CVS), name
        assert fes["reweight_cv"] == "ligand_rmsd", name
        assert fes["dump_sigma"] == [POSE_SIGMA_NM, POSE_SIGMA_NM], name
        profiles = fes["model_fes"]["profiles_2d"]
        assert profiles[0]["cvs"] == list(BLOG_CVS), name


def test_recovery_yamls_keep_shoot_edm_mw_stack() -> None:
    geom = _load(GEOM.name)
    for name in (REPLAY, METAD):
        campaign = _load(name)
        assert campaign["study"]["shoot_index_mode"] == "edm", name
        assert campaign["replicas"]["bias_sharing"] == "per_group", name
        assert campaign["replicas"]["mode"] == "mw", name
        assert int(campaign["replicas"]["configs"][0]["n_walkers"]) == 10, name
        assert campaign["replicas"]["configs"] == geom["replicas"]["configs"], name
        assert campaign["rollout"]["integrator"] == "stochastic_heun", name
        assert int(campaign["rollout"]["recycling_steps"]) == 1, name
        assert campaign["system"]["boltz_yaml"] == geom["system"]["boltz_yaml"], name
        assert campaign["bias"]["params"]["deposit_weight_mode"] == "vanilla", name


def test_submit_script_launches_slurm_with_matching_reshuffle() -> None:
    text = SUBMIT.read_text(encoding="utf-8")
    assert "run_oneopes_score_tempering.slurm" in text
    assert "outputs/mek1_blog_recovery" in text
    assert "mek1rec_replay" in text
    assert "mek1rec_metad" in text
    assert REPLAY in text
    assert METAD in text
    assert "RESUME:-never" in text or 'RESUME="${RESUME:-never}"' in text
    assert "RESHUFFLE_PROB=" in text
    assert "gpu168" in text
    assert "6-00:00:00" in text
    assert "shoot_batch" in text.lower() or "SHOOT_BATCH" in text
    assert "DRY_RUN" in text
    assert "shed_" not in text
    assert "shedm" not in text


def test_local_launcher_pins_both_cells_to_two_gpus_without_killing_burn() -> None:
    text = LOCAL.read_text(encoding="utf-8")
    assert REPLAY in text
    assert METAD in text
    assert 'RESHUFFLE_PROB="${RESHUFFLE_PROB:-0.5}"' in text
    assert "--reshuffle-prob" in text
    assert 'RESUME="${RESUME:-never}"' in text
    assert "--resume" in text
    assert "TPS_CROSS_REPLICA_SHOOT_BATCH" in text
    assert "TPS_COMPILE_BATCH_PAD" in text
    assert "148" in text
    assert "outputs/mek1_blog_recovery" in text
    assert "CUDA_VISIBLE_DEVICES" in text
    assert "gpu_burn.py" in text
    assert "do not kill" in text.lower() or "Do not kill" in text
    assert "stochastic_heun" in text
