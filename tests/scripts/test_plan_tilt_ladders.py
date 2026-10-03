"""Tilt ladders for the targets without a pilot cell, from Q ~ q_per_dof x dof (no GPU, no Slurm)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

_REPO = Path(__file__).resolve().parents[2]
_SCRIPTS = _REPO / "scripts"
sys.path.insert(0, str(_SCRIPTS))


def _load():
    spec = importlib.util.spec_from_file_location("plan_tilt_ladders", _SCRIPTS / "plan_tilt_ladders.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["plan_tilt_ladders"] = mod
    spec.loader.exec_module(mod)
    return mod


mod = _load()

PLAN = {
    "shift_max": -0.2,
    "target_kl": 1.0,
    "targets": {
        "chignolin": {"quadratic": 16576.65, "shift_max": -0.2},
        "mek1_fzc": {"quadratic": 612116.69, "shift_max": -0.2},
    },
}


def test_q_per_dof_is_the_mean_over_the_pilot_targets():
    q = mod.fit_q_per_dof(PLAN, {"chignolin": 228.0, "mek1_fzc": 8277.0})
    assert q == pytest.approx(0.5 * (16576.65 / 228.0 + 612116.69 / 8277.0), rel=1e-9)
    assert 70.0 < q < 76.0


def test_ladder_rung_count_follows_the_kl_rule_and_grows_with_dof():
    from tps_cofolding.evaluation.tps.thermometry import rungs_for_shift

    small = mod.ladder_shifts(q_per_dof=73.3, dof=228.0, shift_max=-0.2, target_kl=1.0)
    large = mod.ladder_shifts(q_per_dof=73.3, dof=8277.0, shift_max=-0.2, target_kl=1.0)
    assert small[0] == 0.0 and large[0] == 0.0
    assert small[-1] == pytest.approx(-0.2) and large[-1] == pytest.approx(-0.2)
    assert len(small) == rungs_for_shift(73.3 * 228.0, shift=-0.2, target_kl=1.0)
    assert len(large) == rungs_for_shift(73.3 * 8277.0, shift=-0.2, target_kl=1.0)
    assert 15 <= len(small) <= 25 and 100 <= len(large) <= 125


def test_every_planned_target_has_a_real_atom_count_and_a_composite_source():
    for target in mod.PLANNED_TARGETS:
        assert mod.REAL_ATOMS[target] > 0
        for kernel in ("metad", "explore"):
            assert mod.composite_source(target, kernel).is_file(), (target, kernel)


@pytest.mark.skipif(
    not (_REPO / "data/campaigns/studies/thermal_ladder_tilt/ladder_plan.json").is_file(),
    reason="pilot ladder plan missing",
)
def test_plan_and_compose_writes_every_cell(tmp_path):
    out = mod.run(
        plan_path=_REPO / "data/campaigns/studies/thermal_ladder_tilt/ladder_plan.json",
        out_dir=tmp_path / "ablation_5x11_tilt",
        rnp_out_dir=tmp_path / "rnp_duality_tilt",
        plan_out=tmp_path / "ladder_plan_by_dof.json",
    )
    plan = json.loads((tmp_path / "ladder_plan_by_dof.json").read_text())
    assert set(plan["targets"]) >= set(mod.PLANNED_TARGETS) | set(mod.RNP_SYSTEMS)
    import compose_tilt_composites as ctc

    # Boltz and ConforNet composites: the ladder, the direction, 148 walkers, per-group bias.
    for target in ("1a9u", "kinase", "cryptic", "PF0708", "mdfA"):
        for kernel in ("metad", "explore"):
            path = tmp_path / "ablation_5x11_tilt" / mod.composite_name(target, kernel)
            doc = yaml.safe_load(path.read_text())
            assert ctc.check(doc) == [], (target, kernel)
            assert len(doc["replicas"]["configs"]) == plan["targets"][target]["n_rungs"]
            assert doc["replicas"]["configs"][-1]["score_scale"] == pytest.approx(0.8)
    # Runs N' Poses: its own ladder, its own CVs and crystal reference.
    for name in ("rnp_8a3a_kyr", "rnp_8c3u_t9c"):
        doc = yaml.safe_load((tmp_path / "rnp_duality_tilt" / f"oneopes_{name}_composite_metad.yaml").read_text())
        assert doc["bias"]["cvs"] == ["sucos_pocket_protein", "ligand_rmsd_xtal"]
        assert doc["study"]["xtal"]["reference"] == f"cache/xtal_refs/{name}/reference.npz"
        assert len(doc["replicas"]["configs"]) == plan["targets"][name]["n_rungs"]
        assert sum(int(c.get("n_walkers", 1)) for c in doc["replicas"]["configs"]) == 148
        assert doc["adjoint_sde"]["tempering_direction"] == "prefix_velocity"
        assert doc["rollout"]["integrator"] == "af3"
    assert len(out) == 2 * len(mod.PLANNED_TARGETS) + len(mod.RNP_SYSTEMS)


def test_runs_n_poses_cells_carry_the_expanded_term_the_launcher_requires(tmp_path):
    """opes_composite refuses a ladder whose rungs >= multithermal_start_replica lack multithermal_temp_max (job 19079943)."""
    mod.run(
        plan_path=_REPO / "data/campaigns/studies/thermal_ladder_tilt/ladder_plan.json",
        out_dir=tmp_path / "ablation_5x11_tilt",
        rnp_out_dir=tmp_path / "rnp_duality_tilt",
        plan_out=tmp_path / "ladder_plan_by_dof.json",
    )
    reference = yaml.safe_load(
        (tmp_path / "ablation_5x11_tilt" / mod.composite_name("1a9u", "metad")).read_text()
    )
    for name in mod.RNP_SYSTEMS:
        doc = yaml.safe_load((tmp_path / "rnp_duality_tilt" / f"oneopes_{name}_composite_metad.yaml").read_text())
        start = int(doc["bias"]["params"]["multithermal_start_replica"])
        configs = doc["replicas"]["configs"]
        missing = [i for i, c in enumerate(configs) if i >= start and "multithermal_temp_max" not in c]
        assert missing == [], (name, missing[:5])
        # same per-rung keys as an ablation composite of the same generator
        assert set(configs[-1]) == set(reference["replicas"]["configs"][-1])
