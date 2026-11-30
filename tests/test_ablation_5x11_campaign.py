"""Generated 5-method × 11-target ablation campaign YAMLs.

The Slurm array reads paths from ``scripts/ablation_matrix.py``. The two
existing generators must keep writing their historical files byte-identically
and also emit the 55 ablation cells under ``data/campaigns/studies/ablation_5x11/``.

The generators write into the repository they stand in, and committed cells carry
hand-set keys that a re-run drops, so the tests run them in a temporary mirror of
the repository (``generator_root``) and never in the checkout.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from ablation_5x11_campaigns import OF3P_RECYCLING_STEPS, PF0708_PATH_QUADRATIC, ablation_slot_count
from ablation_matrix import METHOD_YAML_SUFFIX, TARGET_SLUGS, all_cells, OF3P_TARGETS, BOLTZ_TARGETS
from generate_transfer_ladder_campaigns import (
    ABLATION_AF3_SCHEDULE_POWER,
    ABLATION_SCHEDULE_POWER_DEFAULT,
    ABLATION_TEMPERING_SIGMA_MIN_DEFAULT,
    _ablation_adjoint_sde,
)
from tps_cofolding.evaluation.tps.oneopes_cv_dump import validate_dump_cvs_known
from tps_cofolding.evaluation.tps.replica_config import (
    replica_configs_from_campaign,
    validate_mw_config,
)
from tps_cofolding.evaluation.tps.tempering_ladder import adjacent_score_rung_kl
from tps_cofolding.evaluation.tps.tempering_ramp import (
    USABLE_ACCEPTANCE_BAND,
    swap_acceptance_from_kl,
)
from tps_cofolding.evaluation.tps.studies.oneopes import (
    main as oneopes_main,
    validate_no_bias_campaign,
    validate_round_schedule,
)
from tps_cofolding.physics.bias.factory import NO_BIAS_METHOD, bias_config_from_campaign

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "data" / "campaigns" / "studies"
ABLATION_DIR = STUDIES / "ablation_5x11"
COMPOSITE_GENERATOR = Path("scripts") / "generate_opes_composite_score_pt_yamls.py"
TRANSFER_GENERATOR = Path("scripts") / "generate_transfer_ladder_campaigns.py"
#: What the mirror copies: the code that locates the repository by its own path, and the folder the generators write.
#: Every other entry is a link to the checkout and is only read.
MIRROR_COPIES = (Path("src"), Path("scripts"), Path("data") / "campaigns")

ABLATION_N_WALKERS = 148
ABLATION_COMPOSITE_RUNGS = 139
ABLATION_COMPOSITE_HOT_RUNGS = ABLATION_COMPOSITE_RUNGS - 1
# Inverse-atom W = round(148 * N_mek1 / N_i). Composite floor is 148 slots;
# single-rung arms may go below. Family VRAM ceilings clip the high side
# (chignolin) without densifying the 139-rung gamma grid.
EXPECTED_N_ATOMS = {
    "chignolin": 96,
    "mek1": 2784,
    "1a9u": 2880,
    "kinase": 3648,
    "cryptic": 3136,
    "PF0708": 3460,
    "OCC_13226": 3453,
    "TSIB_1728": 3451,
    "TM_1701": 3520,
    "mdfA": 2947,
    "ptsG": 3402,
}
# Largest confirmed L40S shoot-all batch: OF3p PF0708 ran at 32 and OOM'd at 74
# (outputs/profile/of3p_pf0708/shoot_batch_sweep.json). Boltz ceiling is the
# unclamped chignolin inverse-atom count until the live sweep reports a tighter
# OOM; clip still has to exist so a later measured max can lower W without a
# formula change.
EXPECTED_VRAM_MAX = {"boltz": 4292, "of3p": 148}
# Run set 3 caps every cell at 148 walkers regardless of VRAM; only chignolin
# (inverse-atom count 4292) is above it. See ablation_5x11_campaigns.ABLATION_MAX_WALKERS.
EXPECTED_MAX_WALKERS = 148
BOLTZ_LIGAND_TARGETS = frozenset({"mek1", "1a9u"})
# Every RMSD against the deposited structure: the crystal pose CV leads, the
# MDD-convention ligand_rmsd stays as a dump column, lab-frame angles are gone.
BOLTZ_LIGAND_DUMP_CVS = (
    "ligand_rmsd_xtal",
    "ligand_pocket_dist",
    "lddt_pli_xtal",
    "ligand_contacts",
    "ligand_rmsd",
    "rmsd_to_bound",
)
CONFORNET_DUMP_CVS = ("rmsd_to_state1", "rmsd_to_state2")
MEK1_OCCUPANCY_FREEZE = {
    "enabled": True,
    "n_bins": 80,
    "r0_threshold": 0.75,
    "all_rung_threshold": 0.15,
    "check_interval": 1,
}
COMPOSITE_ONLY_PARAMS = (
    "score_scales",
    "noise_scales",
    "kernel_method",
    "multithermal_temp_max",
    "multithermal_start_replica",
)
EXISTING_COMPOSITE_STEMS = (
    "oneopes_chignolin_opes_composite_pt_explore.yaml",
    "oneopes_chignolin_opes_composite_pt_metad.yaml",
    "oneopes_cryptic_opes_composite_pt_explore.yaml",
    "oneopes_cryptic_opes_composite_pt_metad.yaml",
    "oneopes_kinase_dfg_opes_composite_pt_explore.yaml",
    "oneopes_kinase_dfg_opes_composite_pt_metad.yaml",
    "oneopes_mdd_1a9u_opes_composite_pt_explore.yaml",
    "oneopes_mdd_1a9u_opes_composite_pt_metad.yaml",
    "oneopes_mek1_fzc_opes_composite_pt_explore.yaml",
    "oneopes_mek1_fzc_opes_composite_pt_metad.yaml",
)
EXISTING_TRANSFER_CAMPAIGNS = (
    "oneopes_confornets_TM_0287v2_score_tempering.yaml",
    "oneopes_confornets_TT_C0976_score_tempering.yaml",
    "oneopes_confornets_CYME_CMD148C_out_score_tempering.yaml",
    "oneopes_confornets_wlaB_out_score_tempering.yaml",
    "oneopes_confornets_P60338_score_tempering.yaml",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _snapshot(paths: list[Path]) -> dict[str, str]:
    return {str(path): _sha256(path) for path in paths if path.is_file()}


def _mirror(source: Path, target: Path, inside: Path = Path()) -> None:
    """``source/inside`` rebuilt under ``target``: copies for ``MIRROR_COPIES``, links for everything beside them."""
    (target / inside).mkdir(parents=True, exist_ok=True)
    for entry in (source / inside).iterdir():
        rel = inside / entry.name
        if entry.name in (".git", "__pycache__"):
            continue
        if rel in MIRROR_COPIES:
            shutil.copytree(entry, target / rel, ignore=shutil.ignore_patterns("__pycache__"))
        elif any(rel in copied.parents for copied in MIRROR_COPIES):
            _mirror(source, target, rel)
        else:
            (target / rel).symlink_to(entry, target_is_directory=entry.is_dir())


def _run_generator(root: Path, script: Path, extra: list[str] | None = None) -> None:
    cmd = [sys.executable, str(root / script), *(extra or [])]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(root / "src"), str(root / "scripts")])}
    subprocess.run(cmd, check=True, cwd=root, env=env, capture_output=True, text=True)


def _existing_composite_paths(root: Path) -> list[Path]:
    return [root / "data" / "campaigns" / "studies" / name for name in EXISTING_COMPOSITE_STEMS]


def _existing_transfer_paths() -> list[Path]:
    return [STUDIES / name for name in EXISTING_TRANSFER_CAMPAIGNS]


def _load_cell(cell) -> dict:
    path = ROOT / cell.yaml_path
    assert path.is_file(), f"missing ablation YAML {path}"
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(doc, dict), path
    return doc


def _native_boltz_dump_cvs(target: str) -> list[str]:
    """Dump CVs the existing composite campaign actually evaluates."""
    slug = TARGET_SLUGS[target]
    suffix = METHOD_YAML_SUFFIX["composite_metad"]
    src = STUDIES / f"oneopes_{slug}_{suffix}.yaml"
    doc = yaml.safe_load(src.read_text(encoding="utf-8"))
    return [str(name) for name in doc["study"]["fes"]["dump_cvs"]]


def _expected_slots(target: str, *, composite: bool) -> int:
    family = "of3p" if target in OF3P_TARGETS else "boltz"
    raw = round(ABLATION_N_WALKERS * EXPECTED_N_ATOMS["mek1"] / EXPECTED_N_ATOMS[target])
    slots = min(raw, EXPECTED_VRAM_MAX[family], EXPECTED_MAX_WALKERS)
    if composite:
        slots = max(slots, ABLATION_N_WALKERS)
    return int(slots)


def test_expand_score_ladder_reaches_148_walkers_and_keeps_endpoints() -> None:
    """Shorter Boltz ladders are interpolated, not hand-edited, onto 148 slots."""
    from ablation_5x11_campaigns import expand_mw_ladder_to_n_walkers

    src = [
        {"kbt": 2.49434, "score_scale": 1.0, "bias_scale": 1.0, "n_walkers": 10},
        {"kbt": 2.49434, "score_scale": 0.925, "bias_scale": 1.0},
        {"kbt": 2.49434, "score_scale": 0.85, "bias_scale": 1.0},
    ]
    out = expand_mw_ladder_to_n_walkers(src, n_walkers=148, r0_walkers=10)
    assert len(out) == 139
    assert int(out[0]["n_walkers"]) == 10
    assert sum(int(row.get("n_walkers", 1)) for row in out) == 148
    assert float(out[0]["score_scale"]) == pytest.approx(1.0)
    assert float(out[-1]["score_scale"]) == pytest.approx(0.85)
    assert expand_mw_ladder_to_n_walkers(out, n_walkers=148, r0_walkers=10) == out


def test_ablation_slot_count_scales_inversely_with_atoms() -> None:
    from ablation_5x11_campaigns import (
        ABLATION_N_ATOMS,
        ABLATION_VRAM_MAX_WALKERS,
        ablation_slot_count,
    )

    assert ABLATION_N_ATOMS == EXPECTED_N_ATOMS
    assert ABLATION_VRAM_MAX_WALKERS == EXPECTED_VRAM_MAX
    assert ablation_slot_count("mek1") == ABLATION_N_WALKERS
    # Inverse-atom count 4292, capped at ABLATION_MAX_WALKERS (148); the GPU is
    # filled by packing chignolin cells instead (run_oneopes_packed.slurm).
    assert ablation_slot_count("chignolin") == 148
    assert ablation_slot_count("1a9u") == 143
    assert ablation_slot_count("kinase") == 113
    assert ablation_slot_count("cryptic") == 131
    assert ablation_slot_count("PF0708") == 119
    assert ablation_slot_count("mdfA") == 140
    assert ablation_slot_count("TM_1701") == 117
    assert ablation_slot_count("chignolin", composite=True) == 148
    assert ablation_slot_count("1a9u", composite=True) == ABLATION_N_WALKERS
    assert ablation_slot_count("PF0708", composite=True) == ABLATION_N_WALKERS
    for target in (*BOLTZ_TARGETS, *OF3P_TARGETS):
        assert ablation_slot_count(target) == _expected_slots(target, composite=False)
        assert ablation_slot_count(target, composite=True) == _expected_slots(
            target, composite=True,
        )


def test_expand_mw_ladder_to_slot_budget_keeps_139_rungs() -> None:
    """Extra GPU slots land on r0. The 139-rung gamma grid does not densify."""
    from ablation_5x11_campaigns import (
        expand_mw_ladder_to_n_walkers,
        expand_mw_ladder_to_slot_budget,
    )

    src = [
        {"kbt": 2.49434, "score_scale": 1.0, "bias_scale": 1.0, "n_walkers": 10},
        {"kbt": 2.49434, "score_scale": 0.6, "bias_scale": 1.0},
    ]
    base = expand_mw_ladder_to_n_walkers(src, n_walkers=148, r0_walkers=10)
    assert len(base) == ABLATION_COMPOSITE_RUNGS
    scales = [float(row["score_scale"]) for row in base]

    fat = expand_mw_ladder_to_slot_budget(base, n_walkers=400)
    assert len(fat) == ABLATION_COMPOSITE_RUNGS
    assert int(fat[0]["n_walkers"]) == 400 - ABLATION_COMPOSITE_HOT_RUNGS
    assert sum(int(row.get("n_walkers", 1)) for row in fat) == 400
    assert [float(row["score_scale"]) for row in fat] == scales

    same = expand_mw_ladder_to_slot_budget(base, n_walkers=148)
    assert int(same[0]["n_walkers"]) == 10
    assert sum(int(row.get("n_walkers", 1)) for row in same) == 148
    assert [float(row["score_scale"]) for row in same] == scales


def test_single_rung_and_iid_builders_match_the_factory_schema() -> None:
    from ablation_5x11_campaigns import (
        COMPOSITE_ONLY_PARAM_KEYS,
        apply_iid_arm,
        apply_single_rung_opes,
    )

    src = {
        "bias": {
            "engine": "torch",
            "method": "opes_composite",
            "kbt": 2.4943398,
            "pace": 1,
            "cvs": ["ligand_rmsd", "ligand_pocket_dist"],
            "params": {
                "barrier": 250.0,
                "kernel_method": "opes_metad",
                "multithermal_start_replica": 4,
                "sigma": [0.05, 0.02],
            },
            "walls": [{"cv": "rg", "at": 2.0, "kappa": 500.0, "kind": "upper"}],
        },
        "study": {
            "reshuffle_prob": 0.5,
            "move_schedule": "mixture",
            "pcn_prob": 0.1,
        },
        "replicas": {
            "mode": "mw",
            "bias_sharing": "per_group",
            "exchange_interval": 1,
            "configs": [{"kbt": 2.4943398, "score_scale": 1.0, "n_walkers": 10}],
        },
    }
    opes = apply_single_rung_opes(copy.deepcopy(src), method="opes_explore")
    assert opes["bias"]["method"] == "opes_explore"
    assert opes["bias"].get("walls") in (None, [])
    assert "kernel_method" not in opes["bias"]["params"]
    assert opes["replicas"]["bias_sharing"] == "global"
    assert int(opes["replicas"]["exchange_interval"]) == 0
    assert int(opes["replicas"]["configs"][0]["n_walkers"]) == 148
    assert float(opes["replicas"]["configs"][0]["score_scale"]) == pytest.approx(1.0)
    assert len(opes["replicas"]["configs"]) == 1
    fat = apply_single_rung_opes(copy.deepcopy(src), method="opes_metad", n_walkers=400)
    assert int(fat["replicas"]["configs"][0]["n_walkers"]) == 400
    assert len(fat["replicas"]["configs"]) == 1
    assert float(opes["study"]["pcn_prob"]) == pytest.approx(1.0)
    assert float(opes["study"]["reshuffle_prob"]) == pytest.approx(0.0)
    # The removed coordinate-steering knob is no longer stamped.
    assert "opes_steer_lambda" not in opes["study"]
    assert float(opes["study"]["pcn"]["rho"]) == pytest.approx(0.8)
    assert opes["study"]["pcn"]["full_seed"] is False

    iid = apply_iid_arm(copy.deepcopy(src))
    assert iid["bias"]["method"] == NO_BIAS_METHOD
    assert iid["bias"].get("walls") in (None, [])
    assert iid["bias"].get("params") in (None, {})
    for key in COMPOSITE_ONLY_PARAM_KEYS:
        assert key not in (iid["bias"].get("params") or {})
    assert float(iid["study"]["reshuffle_prob"]) == pytest.approx(1.0)
    assert iid["study"]["move_schedule"] == "composed"
    assert float(iid["study"].get("pcn_prob", 0.0)) == pytest.approx(0.0)
    assert int(iid["replicas"]["configs"][0]["n_walkers"]) == 148
    fat_iid = apply_iid_arm(copy.deepcopy(src), n_walkers=400)
    assert int(fat_iid["replicas"]["configs"][0]["n_walkers"]) == 400


def test_the_ramp_stays_a_generator_parameter() -> None:
    """Re-measuring the ramp must not mean editing 30 YAMLs by hand."""
    omitted = _ablation_adjoint_sde(schedule_power=2.0, tempering_sigma_min=None)
    assert omitted["schedule_power"] == pytest.approx(2.0)
    assert "tempering_sigma_min" not in omitted
    assert "sigma_max" not in omitted
    filled = _ablation_adjoint_sde(schedule_power=0.5, tempering_sigma_min=4.0)
    assert filled["tempering_sigma_min"] == pytest.approx(4.0)


def test_the_shipped_ramp_is_the_measured_one() -> None:
    """Pins the P3 outcome so a regenerate cannot quietly revert the floor.

    Measured on PF0708 against the 139-rung production ladder: at the native
    floor the ramp leaves ``c`` under 0.1 until step 104 of 200, which is the
    coverage failure the gate exists to catch. See
    ``docs/score_tempering_reweighting.md``.
    """
    assert ABLATION_SCHEDULE_POWER_DEFAULT == pytest.approx(2.0)
    assert ABLATION_TEMPERING_SIGMA_MIN_DEFAULT == pytest.approx(160.0)


def test_ablation_cells_use_the_af3_schedule_power() -> None:
    """Run set 3 ablation cells run Algorithm 18, which has no reverse-SDE ramp."""
    assert ABLATION_AF3_SCHEDULE_POWER == 0.0


def test_generators_are_idempotent_on_existing_and_ablation_yamls(generator_root: Path) -> None:
    """A re-run must not rewrite historical composites or already-emitted cells.

    The transfer-ladder generator is invoked with ``--ablation-only`` so the
    committed TM_0287v2 campaigns stay untouched; those files predate two
    keys ``_write_campaign`` already emits (``move_schedule``,
    ``deposit_timing``). Idempotency of that writer is checked in temp.
    """
    existing_composite = _existing_composite_paths(generator_root)
    committed = _snapshot(_existing_composite_paths(ROOT))
    assert len(committed) == len(EXISTING_COMPOSITE_STEMS)
    before_composite = _snapshot(existing_composite)
    assert sorted(before_composite.values()) == sorted(committed.values())
    _run_generator(generator_root, COMPOSITE_GENERATOR)
    _run_generator(generator_root, TRANSFER_GENERATOR, ["--ablation-only"])
    assert _snapshot(existing_composite) == before_composite
    ablation_paths = [generator_root / cell.yaml_path for cell in all_cells()]
    assert all(path.is_file() for path in ablation_paths)
    after_first_ablation = _snapshot(ablation_paths)
    _run_generator(generator_root, COMPOSITE_GENERATOR)
    _run_generator(generator_root, TRANSFER_GENERATOR, ["--ablation-only"])
    assert _snapshot(existing_composite) == before_composite
    assert _snapshot(ablation_paths) == after_first_ablation


def test_transfer_ladder_writer_is_byte_identical_across_two_writes(tmp_path: Path) -> None:
    from generate_transfer_ladder_campaigns import _write_campaign

    out = tmp_path / "campaign.yaml"
    _write_campaign(out, tid="slc39", group="membrane", grid_max=2.5, sigma=0.12)
    first = out.read_bytes()
    _write_campaign(out, tid="slc39", group="membrane", grid_max=2.5, sigma=0.12)
    assert out.read_bytes() == first


@pytest.fixture(scope="module")
def generator_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A mirror of the repository for the generators to write into."""
    root = tmp_path_factory.mktemp("generator_repo")
    _mirror(ROOT, root)
    return root


@pytest.fixture(scope="module")
def generated_ablation_cells(generator_root: Path):
    """The 55 cells as the generators write them now, each ``yaml_path`` pointing into the mirror."""
    _run_generator(generator_root, COMPOSITE_GENERATOR)
    _run_generator(generator_root, TRANSFER_GENERATOR, ["--ablation-only"])
    return [replace(cell, yaml_path=generator_root / cell.yaml_path) for cell in all_cells()]


def _without_terminal_export(root: Path) -> set[Path]:
    """The campaign files under ``root`` that switch the per-checkpoint terminal ensemble off."""
    found = set()
    for path in (root / "data" / "campaigns" / "studies").rglob("*.yaml"):
        doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if ((doc.get("study") or {}).get("checkpoint") or {}).get("terminal_export") is False:
            found.add(path.relative_to(root))
    return found


def test_rewriting_campaigns_keeps_terminal_export_off(tmp_path: Path) -> None:
    """``terminal_export: false`` is set on written cells (their ensembles are archived); a rewrite must keep it."""
    root = tmp_path / "repo"
    _mirror(ROOT, root)
    before = _without_terminal_export(root)
    folders = {path.parent.name for path in before}
    assert {"ablation_5x11", "ablation_5x11_tilt", "confornet_pair1"} <= folders
    pair = Path("scripts") / "generate_confornet_pair1_campaigns.py"
    _run_generator(root, pair, ["--check"])  # the committed second-network cells are up to date
    for script, extra in (
        (COMPOSITE_GENERATOR, []),
        (TRANSFER_GENERATOR, ["--ablation-only"]),
        (Path("scripts") / "plan_tilt_ladders.py", []),
        (pair, []),
    ):
        _run_generator(root, script, extra)
    assert before - _without_terminal_export(root) == set()


def test_all_55_launcher_paths_exist_with_per_target_walker_counts(
    generated_ablation_cells,
) -> None:
    cells = generated_ablation_cells
    assert len(cells) == 55
    walkers_by_target: dict[str, set[int]] = {}
    for cell in cells:
        path = ROOT / cell.yaml_path
        assert path.is_file(), f"launcher expects {path}"
        assert path.name == f"oneopes_{TARGET_SLUGS[cell.target]}_{METHOD_YAML_SUFFIX[cell.method]}.yaml"
        doc = _load_cell(cell)
        replica_cfg = replica_configs_from_campaign(doc)
        n_walkers = int(replica_cfg.n_slots)
        expected = ablation_slot_count(
            cell.target, composite=cell.method.startswith("composite_"),
        )
        assert n_walkers == expected, f"{cell.label} has {n_walkers} walkers, want {expected}"
        walkers_by_target.setdefault(cell.target, set()).add(n_walkers)
        study = doc["study"]
        fes = study["fes"]
        assert fes["estimators"] == ["per_replica", "opes", "mbar"]
        ckpt = study["checkpoint"]
        assert int(ckpt["interval_rounds"]) == 250
        assert int(ckpt["keep_last"]) == 1
        assert ckpt["resume"] == "auto"
        assert ckpt["exact"] is True
        assert int(study["structure_dump"]["interval_rounds"]) == 250
        assert study["structure_dump"]["scope"] == "all_walkers"
        assert list(study["structure_dump"]["formats"]) == ["npz", "mmcif"]
        freeze = study["occupancy_freeze"]
        for key, value in MEK1_OCCUPANCY_FREEZE.items():
            assert freeze[key] == value, f"{cell.label} occupancy_freeze.{key}"
        if cell.family == "boltz":
            assert doc["rollout"]["integrator"] == "af3"
            assert int(doc["rollout"]["n_sde_steps"]) == 200
            assert int(doc["rollout"]["recycling_steps"]) == 3
            assert int(doc["system"]["diffusion_steps"]) == 200
            assert int(doc["system"]["recycling_steps"]) == 3
            if cell.target in BOLTZ_LIGAND_TARGETS:
                # The first two dump CVs are the plotted, boxed ones: the bias CVs, in order.
                assert list(fes["dump_cvs"][:2]) == list(doc["bias"]["cvs"]), cell.yaml_path
                assert set(fes["dump_cvs"]) == set(BOLTZ_LIGAND_DUMP_CVS)
            else:
                assert list(fes["dump_cvs"]) == _native_boltz_dump_cvs(cell.target)
        else:
            assert doc["rollout"]["integrator"] == "af3"
            assert int(doc["rollout"]["n_sde_steps"]) == 200
            # the PF0708 ConforNet pair is sampled without trunk recycling, as it was trained
            assert int(doc["rollout"]["recycling_steps"]) == OF3P_RECYCLING_STEPS
            assert int(doc["system"]["diffusion_steps"]) == 200
            assert int(doc["system"]["recycling_steps"]) == OF3P_RECYCLING_STEPS
            assert list(fes["dump_cvs"]) == list(CONFORNET_DUMP_CVS)
            adjoint = doc["adjoint_sde"]
            # Algorithm 18 has no reverse-SDE ramp: power 0 means no ramp and
            # the sampler's own deterministic tail is the noise floor.
            assert float(adjoint["schedule_power"]) == pytest.approx(0.0)
            assert "tempering_sigma_min" not in adjoint
            assert "sigma_max" not in adjoint
        bias_cfg = bias_config_from_campaign(doc)
        validate_dump_cvs_known(
            [str(name) for name in fes["dump_cvs"]],
            bias_cvs=bias_cfg.cvs,
            aux_names=(),
            benchmark=str((doc.get("system") or {}).get("benchmark") or ""),
        )
        validate_round_schedule(study, replica_cfg, n_walkers=1)
        if cell.method == "iid":
            assert float(study["reshuffle_prob"]) == pytest.approx(1.0)
            assert float(study.get("pcn_prob", 0.0)) == pytest.approx(0.0)
        else:
            assert float(study["pcn_prob"]) == pytest.approx(1.0)
            assert float(study["reshuffle_prob"]) == pytest.approx(0.0)
            assert float(study.get("opes_steer_lambda", 0.0)) == pytest.approx(0.0)
            assert float(study["pcn"]["rho"]) == pytest.approx(0.8)
            assert study["pcn"]["full_seed"] is False
    assert walkers_by_target
    for target, values in walkers_by_target.items():
        allowed = {
            ablation_slot_count(target, composite=False),
            ablation_slot_count(target, composite=True),
        }
        assert values <= allowed, f"{target}: {values} not in {allowed}"


@pytest.mark.parametrize("method", ["opes_metad", "opes_explore", "iid"])
def test_single_rung_arms_are_legal_mw_ladders(method: str, generated_ablation_cells) -> None:
    for cell in generated_ablation_cells:
        if cell.method != method:
            continue
        doc = _load_cell(cell)
        replica_cfg = replica_configs_from_campaign(doc)
        validate_mw_config(replica_cfg)
        assert len(replica_cfg.replicas) == 1
        assert replica_cfg.bias_sharing == "global"
        assert int(replica_cfg.exchange_interval) == 0
        assert int(replica_cfg.replicas[0].n_walkers) == ablation_slot_count(cell.target)
        if method == "iid":
            bias = doc["bias"]
            assert bias["method"] == NO_BIAS_METHOD
            assert not bias.get("walls")
            params = dict(bias.get("params") or {})
            for key in COMPOSITE_ONLY_PARAMS:
                assert key not in params
            validate_no_bias_campaign(
                replica_cfg, bias_method=NO_BIAS_METHOD, bias_params=params,
            )
        else:
            assert doc["bias"]["method"] == method
            params = dict(doc["bias"].get("params") or {})
            for key in COMPOSITE_ONLY_PARAMS:
                assert key not in params
            assert params["sigma"] == "ADAPTIVE"
            assert "sigma_max" not in params
            sigma_min = [float(v) for v in params["sigma_min"]]
            dump_sigma = [float(v) for v in doc["study"]["fes"]["dump_sigma"][:2]]
            assert all(mn < ds + 1e-12 for mn, ds in zip(sigma_min, dump_sigma))


def test_composite_ablation_cells_keep_a_generated_139_rung_ladder(
    generated_ablation_cells,
) -> None:
    for cell in generated_ablation_cells:
        if not cell.method.startswith("composite_"):
            continue
        doc = _load_cell(cell)
        replica_cfg = replica_configs_from_campaign(doc)
        validate_mw_config(replica_cfg)
        assert replica_cfg.bias_sharing == "per_group"
        assert doc["bias"]["method"] == "opes_composite"
        kernel = "opes_metad" if cell.method.endswith("metad") else "opes_explore"
        assert doc["bias"]["params"]["kernel_method"] == kernel
        slots = ablation_slot_count(cell.target, composite=True)
        assert len(replica_cfg.replicas) == ABLATION_COMPOSITE_RUNGS
        assert int(replica_cfg.replicas[0].n_walkers) == slots - ABLATION_COMPOSITE_HOT_RUNGS
        assert replica_cfg.n_slots == slots
        if slots > ABLATION_N_WALKERS:
            assert int(replica_cfg.replicas[0].n_walkers) == slots - ABLATION_COMPOSITE_HOT_RUNGS


def test_every_confornet_composite_rung_pair_clears_the_acceptance_gate(
    generated_ablation_cells,
) -> None:
    """P3 gate criterion 2: a usable band across the WHOLE ladder, not on average.

    A ladder resampled on source index inherits the spacing of its source knots,
    and ``SCORE_LADDER``'s final gap (0.70 -> 0.60) is twice the rest. Densifying
    through that gap leaves rung pairs four times as expensive as their
    neighbours, and at the measured PF0708 quadratic those pairs exchange at
    ~0.09 -- the ``~0`` end of the band the gate forbids.
    """
    lo, hi = USABLE_ACCEPTANCE_BAND
    for cell in generated_ablation_cells:
        if cell.family != "of3p" or not cell.method.startswith("composite_"):
            continue
        scales = [
            float(row["score_scale"])
            for row in _load_cell(cell)["replicas"]["configs"]
        ]
        for i in range(len(scales) - 1):
            kl = adjacent_score_rung_kl(scales[i + 1], scales[i], PF0708_PATH_QUADRATIC)
            acceptance = swap_acceptance_from_kl(kl)
            assert lo <= acceptance <= hi, (
                f"{cell.label} rungs {i}/{i + 1}: gamma {scales[i]} -> "
                f"{scales[i + 1]}, KL {kl:.4f}, acceptance {acceptance:.4f}"
            )


def test_the_confornet_ladder_is_uniform_in_gamma(generated_ablation_cells) -> None:
    """Uniform spacing is what makes the acceptance above uniform.

    Asserted separately from the band check because a ladder can sit inside the
    band while still wasting rungs on a lumpy profile.
    """
    for cell in generated_ablation_cells:
        if cell.family != "of3p" or not cell.method.startswith("composite_"):
            continue
        scales = [
            float(row["score_scale"])
            for row in _load_cell(cell)["replicas"]["configs"]
        ]
        gaps = [scales[i] - scales[i + 1] for i in range(len(scales) - 1)]
        expected = (scales[0] - scales[-1]) / (len(scales) - 1)
        # 1e-6 is the rounding the generator writes score_scale at.
        assert max(gaps) - min(gaps) <= 2.0e-6, f"{cell.label}: {sorted(set(gaps))[:5]}"
        assert min(gaps) == pytest.approx(expected, abs=2.0e-6), cell.label


def test_dry_run_prints_per_target_walker_counts(
    generated_ablation_cells,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``oneopes --dry-run`` is the Slurm entry point's validate-and-exit path."""
    for cell in generated_ablation_cells:
        rc = oneopes_main(["--yaml", str(ROOT / cell.yaml_path), "--dry-run"])
        assert rc == 0, cell.label
        captured = capsys.readouterr().out
        layout = json.loads(captured[captured.find("{") :])
        expected = ablation_slot_count(
            cell.target, composite=cell.method.startswith("composite_"),
        )
        assert int(layout["n_slots"]) == expected, cell.label
        assert sum(int(row["n_walkers"]) for row in layout["replicas"]) == expected


def test_apply_opes_bandwidth_overlay_unpins_and_decouples() -> None:
    from ablation_5x11_campaigns import apply_opes_bandwidth_overlay

    doc = {
        "study": {
            "fes": {
                "dump_cvs": ["rmsd_to_dfg_in", "rmsd_to_dfg_out"],
                "dump_grid_min": [0.0, 0.0],
                "dump_grid_max": [4.0, 4.0],
                "dump_n_bins": [80, 80],
                "dump_sigma": [0.12, 0.12],
            },
        },
        "bias": {
            "method": "opes_metad",
            "pace": 1,
            "params": {
                "sigma": [0.12, 0.12],
                "sigma_min": [0.12, 0.12],
                "sigma_max": [0.12, 0.12],
            },
        },
    }
    measured = {
        "sigma0": [0.008, 0.013],
        "grid_min": [0.4, 0.7],
        "grid_max": [0.5, 0.85],
        "n_bins": [64, 64],
    }
    apply_opes_bandwidth_overlay(doc, measured=measured)
    params = doc["bias"]["params"]
    assert params["sigma"] == "ADAPTIVE"
    assert "sigma_max" not in params
    assert params["sigma_min"] == pytest.approx([0.0016, 0.0026])
    assert params["adaptive_sigma_stride"] == 10
    fes = doc["study"]["fes"]
    assert fes["dump_sigma"] == pytest.approx([0.008, 0.013])
    assert fes["dump_grid_min"] == pytest.approx([0.4, 0.7])
    assert fes["dump_n_bins"] == [64, 64]


def test_every_method_of_a_target_shares_one_system_block(
    generated_ablation_cells,
) -> None:
    """iid and TPS arms must run the same model numerics (dtype, TF32, cache)."""
    by_target: dict[str, dict] = {}
    for cell in generated_ablation_cells:
        system = _load_cell(cell)["system"]
        first = by_target.setdefault(cell.target, system)
        assert system == first, f"{cell.label}: system block differs within target"
    for target in OF3P_TARGETS:
        assert by_target[target]["of3p_matmul_precision"] == "high", target


def test_confornet_tps_cells_use_pcn_with_edm_shooting(generated_ablation_cells) -> None:
    """OF3p used to fall back to uniform shooting points while Boltz had EDM."""
    seen = 0
    for cell in generated_ablation_cells:
        study = _load_cell(cell)["study"]
        if cell.method == "iid":
            assert float(study["reshuffle_prob"]) == 1.0, cell.label
            assert float(study["pcn_prob"]) == 0.0, cell.label
            continue
        assert float(study["pcn_prob"]) == 1.0, cell.label
        assert float(study["reshuffle_prob"]) == 0.0, cell.label
        assert study["shoot_index_mode"] == "edm", cell.label
        assert study["pcn"] == {"rho": 0.8, "full_seed": False}, cell.label
        seen += int(cell.target in OF3P_TARGETS)
    assert seen == 4 * len(OF3P_TARGETS)


def test_boltz_opes_cells_share_one_biasfactor() -> None:
    from ablation_5x11_campaigns import BOLTZ_OPES_BIASFACTOR

    root = Path("data/campaigns/studies/ablation_5x11")
    boltz = ("chignolin", "cryptic", "kinase_dfg", "mdd_1a9u", "mek1_fzc")
    seen = 0
    for path in sorted(root.glob("oneopes_*_opes_*.yaml")):
        if not any(f"oneopes_{t}_" in path.name for t in boltz):
            continue
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert float(doc["bias"]["params"]["biasfactor"]) == BOLTZ_OPES_BIASFACTOR, path.name
        seen += 1
    assert seen == 20


def test_every_generated_ablation_yaml_carries_the_af3_integrator(
    generated_ablation_cells,
) -> None:
    """Run set 3: one sampler (AF3 Algorithm 18) on every arm and both backends."""
    cells = generated_ablation_cells
    assert len(cells) == 55
    for cell in cells:
        doc = _load_cell(cell)
        assert doc["rollout"]["integrator"] == "af3", cell.label
        power = (doc.get("adjoint_sde") or {}).get("schedule_power")
        if power is not None:
            assert float(power) == 0.0, cell.label
        assert "tempering_sigma_min" not in (doc.get("adjoint_sde") or {}), cell.label


def test_apply_ablation_overlays_stamps_af3_for_both_families() -> None:
    from ablation_5x11_campaigns import apply_ablation_overlays

    for family in ("boltz", "of3p"):
        doc = apply_ablation_overlays(
            {"rollout": {"integrator": "stochastic_heun"}}, family=family,
        )
        assert doc["rollout"]["integrator"] == "af3"
        assert doc["rollout"]["n_sde_steps"] == 200
        assert doc["rollout"]["recycling_steps"] == (3 if family == "boltz" else 0)


def test_of3p_overlay_samples_without_recycling_as_the_confornets_were_trained() -> None:
    """The PF0708 ConforNet pair was trained at 0 recycles; at 3 its affine is washed out."""
    from ablation_5x11_campaigns import apply_ablation_overlays

    doc = apply_ablation_overlays({"study": {"num_recycles": 3}, "system": {"recycling_steps": 3}}, family="of3p")
    assert doc["study"]["num_recycles"] == 0
    assert doc["system"]["recycling_steps"] == 0
    assert doc["rollout"]["recycling_steps"] == 0
    boltz = apply_ablation_overlays({"study": {}}, family="boltz")
    assert "num_recycles" not in boltz["study"]


def test_every_written_confornet_cell_samples_without_recycling() -> None:
    """Read-only check of the committed ConforNet campaigns, both networks of the pair."""
    paths = sorted(Path("data/campaigns/studies/ablation_5x11").glob("oneopes_confornets_*.yaml"))
    paths += sorted(Path("data/campaigns/studies/ablation_5x11_tilt").glob("oneopes_confornets_*_tilt.yaml"))
    paths += sorted(Path("data/campaigns/studies/confornet_pair1").glob("oneopes_confornet1_*.yaml"))
    assert len(paths) == 72  # 30 matrix cells, their 12 composite bases, 30 cells of the second network
    for path in paths:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert int(doc["study"]["num_recycles"]) == 0, path.name
        assert int(doc["system"]["recycling_steps"]) == 0, path.name
        assert int(doc["rollout"]["recycling_steps"]) == 0, path.name


def test_ground_truth_cv_overlay_rewrites_the_ligand_targets_to_the_crystal_cvs() -> None:
    """mek1 / 1a9u bias, reweight and dump on ``ligand_rmsd_xtal`` from a crystal reference."""
    from ablation_5x11_campaigns import GROUND_TRUTH_CVS, apply_ground_truth_cvs

    doc = {
        "bias": {"cvs": ["ligand_rmsd", "ligand_pocket_dist"], "params": {"sigma": [0.03, 0.003]}},
        "study": {
            "fes": {
                "reweight_cv": "ligand_rmsd",
                "cv_names": ["ligand_rmsd", "ligand_pocket_dist"],
                "dump_cvs": ["ligand_rmsd", "ligand_pocket_dist", "ligand_theta"],
                "model_fes": {
                    "profiles_1d": [{"cv": "ligand_rmsd"}, {"cv": "ligand_theta"}],
                    "profiles_2d": [{"cvs": ["ligand_rmsd", "ligand_pocket_dist"], "label": "rmsd_pocket"}],
                },
            },
        },
    }
    out = apply_ground_truth_cvs(doc, target="mek1")
    assert out["bias"]["cvs"] == ["ligand_rmsd_xtal", "ligand_pocket_dist"]
    fes = out["study"]["fes"]
    assert fes["reweight_cv"] == "ligand_rmsd_xtal"
    assert fes["cv_names"] == ["ligand_rmsd_xtal", "ligand_pocket_dist"]
    assert fes["dump_cvs"] == list(GROUND_TRUTH_CVS["mek1"]["dump_cvs"])
    assert "ligand_theta" not in fes["dump_cvs"]
    assert [p["cv"] for p in fes["model_fes"]["profiles_1d"]] == ["ligand_rmsd_xtal"]
    assert fes["model_fes"]["profiles_2d"][0]["cvs"] == ["ligand_rmsd_xtal", "ligand_pocket_dist"]
    assert out["study"]["xtal"]["reference"] == "cache/xtal_refs/hero_mek1_fzc_7xlp/reference.npz"


def test_ground_truth_cv_overlay_gives_state_targets_align_and_measure_regions() -> None:
    from ablation_5x11_campaigns import apply_ground_truth_cvs

    doc = {
        "bias": {"cvs": ["rmsd_to_dfg_in", "rmsd_to_dfg_out"]},
        "study": {"reference_states": {"dfg_in": "kinase_dfg_in", "dfg_out": "kinase_dfg_out"}, "fes": {"dump_cvs": ["rmsd_to_dfg_in", "rmsd_to_dfg_out"]}},
    }
    out = apply_ground_truth_cvs(doc, target="kinase")
    for state in ("dfg_in", "dfg_out"):
        spec = out["study"]["reference_states"][state]
        assert spec["native_x1_npz"] == f"cache/bm_targets/pilot/kinase_{state}_native_x1.npz"
        assert spec["atoms"] == "CA"
        # the DFG..APE activation segment (live 321-353) is read, not superposed on
        assert [321, 353] in spec["measure_residues"]
        assert all(not (lo <= 323 <= hi) for lo, hi in spec["align_residues"])
    assert out["bias"]["cvs"] == ["rmsd_to_dfg_in", "rmsd_to_dfg_out"]

    doc = {"bias": {"cvs": ["rmsd_to_apo", "rg"]}, "study": {"reference_states": {"apo": "cryptic_apo", "holo": "cryptic_holo"}, "fes": {"dump_cvs": ["rmsd_to_apo", "rg", "rmsd_to_holo"]}}}
    out = apply_ground_truth_cvs(doc, target="cryptic")
    holo = out["study"]["reference_states"]["holo"]
    assert holo["align_residues"] == [[6, 198]]
    assert [91, 91] in holo["measure_residues"] and [396, 396] in holo["measure_residues"]


def test_ground_truth_cv_overlay_leaves_chignolin_alone() -> None:
    from ablation_5x11_campaigns import apply_ground_truth_cvs

    doc = {"bias": {"cvs": ["d_asp3n_gly7o", "d_asp3n_thr8o"]}, "study": {"fes": {"dump_cvs": ["rg"]}}}
    assert apply_ground_truth_cvs(copy.deepcopy(doc), target="chignolin") == doc


def test_every_generated_boltz_cell_carries_the_ground_truth_cvs(generated_ablation_cells) -> None:
    from ablation_5x11_campaigns import GROUND_TRUTH_CVS

    for cell in generated_ablation_cells:
        if cell.target not in GROUND_TRUTH_CVS:
            continue
        doc = yaml.safe_load(cell.yaml_path.read_text())
        spec = GROUND_TRUTH_CVS[cell.target]
        if "bias_cvs" in spec:
            assert doc["bias"]["cvs"] == list(spec["bias_cvs"]), cell.yaml_path
            assert doc["study"]["xtal"]["reference"] == spec["xtal_reference"], cell.yaml_path
        for state, ref in (spec.get("reference_states") or {}).items():
            assert doc["study"]["reference_states"][state]["measure_residues"] == [list(r) for r in ref["measure_residues"]], cell.yaml_path


def test_chignolin_explore_cells_get_a_barrier_the_peptide_can_afford() -> None:
    """OPES Explore at the MEK1 recipe's 250 kBT barrier unfolds chignolin (ESS/N 0.0008 in every set)."""
    from ablation_5x11_campaigns import OPES_EXPLORE_BARRIER, apply_ablation_overlays

    assert OPES_EXPLORE_BARRIER["chignolin"] == 30.0
    explore = apply_ablation_overlays(
        {"bias": {"method": "opes_explore", "params": {"barrier": 250.0}}}, family="boltz", target="chignolin",
    )
    assert explore["bias"]["params"]["barrier"] == 30.0
    composite = apply_ablation_overlays(
        {"bias": {"method": "opes_composite", "params": {"barrier": 250.0, "kernel_method": "opes_explore"}}},
        family="boltz", target="chignolin",
    )
    assert composite["bias"]["params"]["barrier"] == 30.0
    metad = apply_ablation_overlays(
        {"bias": {"method": "opes_metad", "params": {"barrier": 250.0}}}, family="boltz", target="chignolin",
    )
    assert metad["bias"]["params"]["barrier"] == 250.0
    other = apply_ablation_overlays(
        {"bias": {"method": "opes_explore", "params": {"barrier": 250.0}}}, family="of3p", target="PF0708",
    )
    assert other["bias"]["params"]["barrier"] == 250.0


def test_1a9u_runs_every_opes_kernel_at_the_confornet_barrier() -> None:
    """At 250 kBT the 1a9u bias reaches -100 kBT and the reweighting collapses (ESS/N 0.002 MetaD, 0.0007 Explore)."""
    from ablation_5x11_campaigns import OPES_BARRIER, apply_ablation_overlays

    assert OPES_BARRIER["1a9u"] == 40.0
    for method, params in (
        ("opes_metad", {"barrier": 250.0}),
        ("opes_explore", {"barrier": 250.0}),
        ("opes_composite", {"barrier": 250.0, "kernel_method": "opes_metad"}),
        ("opes_composite", {"barrier": 250.0, "kernel_method": "opes_explore"}),
    ):
        doc = apply_ablation_overlays({"bias": {"method": method, "params": dict(params)}}, family="boltz", target="1a9u")
        assert doc["bias"]["params"]["barrier"] == 40.0, (method, params)
    # chignolin keeps its MetaD barrier and the explore override; mek1 is untouched
    assert apply_ablation_overlays({"bias": {"method": "opes_metad", "params": {"barrier": 250.0}}}, family="boltz", target="chignolin")["bias"]["params"]["barrier"] == 250.0
    assert apply_ablation_overlays({"bias": {"method": "opes_metad", "params": {"barrier": 250.0}}}, family="boltz", target="mek1")["bias"]["params"]["barrier"] == 250.0


def test_mek1_kinase_and_cryptic_explore_cells_run_at_the_confornet_barrier() -> None:
    """At 250 kBT the Explore reweighting of these targets rests on ESS/N 0.06-0.14 (MetaD: 0.46-0.67)."""
    from ablation_5x11_campaigns import OPES_BARRIER, OPES_EXPLORE_BARRIER, apply_ablation_overlays

    for target in ("mek1", "kinase", "cryptic"):
        assert OPES_EXPLORE_BARRIER[target] == 40.0
        for method, params in (
            ("opes_explore", {"barrier": 250.0}),
            ("opes_composite", {"barrier": 250.0, "kernel_method": "opes_explore"}),
        ):
            doc = apply_ablation_overlays({"bias": {"method": method, "params": dict(params)}}, family="boltz", target=target)
            assert doc["bias"]["params"]["barrier"] == 40.0, (target, method)
        for method, params in (
            ("opes_metad", {"barrier": 250.0}),
            ("opes_composite", {"barrier": 250.0, "kernel_method": "opes_metad"}),
        ):
            doc = apply_ablation_overlays({"bias": {"method": method, "params": dict(params)}}, family="boltz", target=target)
            # kinase and cryptic MetaD moved to 40 kBT on 5 Oct 2026 (OPES_BARRIER); mek1 keeps the 250 recipe
            assert doc["bias"]["params"]["barrier"] == OPES_BARRIER.get(target, 250.0), (target, method)
