"""Shared builders for the 5-method × 11-target ablation campaign YAMLs.

The historical composite / transfer-ladder generators keep writing their
original files. This module only builds the 55 cells under
``data/campaigns/studies/ablation_5x11/``. Ladders are interpolated, never
hand-edited.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from ablation_matrix import METHOD_YAML_SUFFIX, OF3P_TARGETS, TARGET_SLUGS, decode_pair
from tps_cofolding.physics.bias.factory import NO_BIAS_METHOD

ABLATION_N_WALKERS = 148
ABLATION_R0_WALKERS = 10
# 139 rungs is a physics choice (PF0708 adjacent-rung acceptance), not a
# function of the slot budget. Extra GPU slots go on r0.
ABLATION_COMPOSITE_RUNGS = 139
ABLATION_COMPOSITE_HOT_RUNGS = ABLATION_COMPOSITE_RUNGS - 1
# Session coordinate width (atoms). Boltz: live dumps for chignolin (96) and
# MEK1 (2784); remaining Boltz targets are pad32(topo atoms) from
# cache/boltz_prep processed structures. OF3p: ``save_batches`` atom_mask
# width, 2026-09-18, no trunk load. Ligands are inside MEK1 / 1a9u.
ABLATION_N_ATOMS: dict[str, int] = {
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
MEK1_N_ATOMS = ABLATION_N_ATOMS["mek1"]
# Largest confirmed L40S shoot-all batch. OF3p: 32 before the per-trunk
# diffusion cache (PF0708 OOM'd at 74, outputs/profile/of3p_pf0708); with the
# cache a 148-walker PF0708 pCN round peaks at 24.2 GiB allocated / 30.9 GiB
# reserved on a 46 GiB L40S (outputs/profile/of3p_pf0708_cached_tf32_pcn), so
# every OF3p cell (<= 148 slots) shoots in one call. Boltz: unclamped chignolin
# inverse-atom count until the live chignolin sweep reports a tighter OOM.
ABLATION_VRAM_MAX_WALKERS: dict[str, int] = {
    "boltz": 4292,
    "of3p": 148,
}
# Walker ceiling independent of VRAM; only chignolin (inverse-atom 4292) is
# above it. At 4292 walkers a chignolin round took ~2000 s, so in 47 h no cell
# reached its first 250-round checkpoint and each chain had ~80 steps. The GPU
# is instead filled by packing several 148-walker chignolin cells into one job
# (scripts/slurm/run_oneopes_packed.slurm).
ABLATION_MAX_WALKERS = 148
ABLATION_PCN_RHO = 0.8
OPES_BIAS_METHODS = frozenset({"opes_metad", "opes_explore", "opes_composite"})
#: The Boltz-2 single-rung OPES recipe, also applied to the ConforNet single-rung OPES arms (7 Oct 2026). Those
#: arms used to inherit the transfer-ladder campaign's pace 50 and bias factor 8: with the adaptive-width window of
#: 10 x pace that is 500 rounds before the first deposit and one deposit per 50 rounds after it, so they sampled
#: unbiased for their first ~20 GPU-hours (ptsG's MetaD and Explore cells were bit-identical through round 500).
#: Pace 1 gives a 10-round window. The composite kernels had the same settings and take the recipe too. The
#: pace-50 runs are kept under outputs/ablation_5x11_af3_confornet_pace50.
BOLTZ_OPES_RECIPE: dict[str, Any] = {
    "biasfactor": 10.0,
    "update_until": None,
    "max_bias_height_kbt": 1.0,
    "compression_threshold": 1.0,
    "recursive_merge_off": True,
    "deposit_weight_mode": "path_weight",
}
# Run set 3: every arm and both backends use AF3 Algorithm 18. This is also the
# default when a campaign names no integrator; it is stamped so the manifest and
# ``cell_meta.json`` state it.
ABLATION_INTEGRATOR = "af3"
# ``adjoint_sde.schedule_power`` for run set 3. Algorithm 18 has no reverse-SDE
# tempering ramp, so 0.0 means "no ramp"; the sampler's deterministic tail below
# 1 A is its noise floor, and a ``tempering_sigma_min`` would have no meaning.
ABLATION_AF3_SCHEDULE_POWER = 0.0
BOLTZ_SDE_STEPS = 200
# One γ for Metad and Explore; Explore at γ=50 over-repelled r0 from its basin.
BOLTZ_OPES_BIASFACTOR = 10.0
#: OPES Explore barrier (kBT) per target where the MEK1 recipe's 250 is too much:
#: at 250 the chignolin hairpin is driven open (Asp3N-Gly7O up to 17 A) and the
#: reweighted surface rests on ~0.1% of the samples (ESS/N 0.0008; 0.0003 in set 1).
#: Applies to the explore kernel only (opes_explore cells and composite_explore).
#: mek1, kinase and cryptic Explore at 250 reweight on ESS/N 0.06-0.14 where their
#: MetaD cells read 0.46-0.67; they take the ConforNet value of 40 (3 Oct 2026).
OPES_EXPLORE_BARRIER: dict[str, float] = {"chignolin": 30.0, "mek1": 40.0, "kinase": 40.0, "cryptic": 40.0}
#: OPES barrier (kBT) per target for every kernel. 1a9u at the MEK1 recipe's
#: 250 drove the bias to -100 kBT and the reweighting to ESS/N 0.002 (MetaD) /
#: 0.0007 (Explore), where mek1, kinase and cryptic MetaD read 0.46-0.67; it
#: runs at the ConforNet value instead.
#: cryptic and kinase (5 Oct 2026): at 250 the MetaD bias in a newly reached basin sat 13 kBT below the main
#: basin while walkers were still flowing in (10 to 52 of 131 over 2,500 rounds on cryptic), so the reweighted
#: weight of that basin read 6 kBT too low against the unbiased cell. The 250 runs are kept under
#: outputs/ablation_5x11_af3_barrier250.
OPES_BARRIER: dict[str, float] = {"1a9u": 40.0, "cryptic": 40.0, "kinase": 40.0}
OF3P_SDE_STEPS = 200
BOLTZ_RECYCLING_STEPS = 3
#: The PF0708 ConforNet pair was trained, and its transfer runs sampled, with no trunk recycling
#: (scripts/submit_membrane_official.sh, NUM_RECYCLES=0). With 3 recycles the affine is washed out: the
#: inward-facing network (confornet_1) put 238 of 238 PF0708 samples 0.8-1.1 A from the outward-facing state,
#: and at 0 recycles 119 of 119 1.6-1.7 A from the inward-facing state, as in its own training (9 Oct 2026).
OF3P_RECYCLING_STEPS = 0
# TF32 float32 matmuls inside the OF3p denoiser only (Boltz already runs TF32).
# Set in the shared system block so the iid and TPS arms run the same numerics;
# parity in outputs/profile/of3p_accel/*_cache_tf32.json.
OF3P_MATMUL_PRECISION = "high"
# Shooting-point law for the pCN suffix moves: the EDM training-noise law on
# the path's own sigma ladder, the same for both model families.
ABLATION_SHOOT_INDEX_MODE = "edm"
CHECKPOINT_INTERVAL_ROUNDS = 250
CHECKPOINT_KEEP_LAST = 1
STRUCTURE_DUMP_INTERVAL_ROUNDS = 250
FES_ESTIMATORS = ["per_replica", "opes", "mbar"]
BOLTZ_LIGAND_TARGETS = frozenset({"mek1", "1a9u"})
#: The study plots and boxes the first two dump CVs (``oneopes_cv_dump``), so a
#: target's dump list starts with its two bias CVs, in bias order.
BOLTZ_LIGAND_DUMP_CVS = (
    "ligand_rmsd_xtal",
    "ligand_pocket_dist",
    "lddt_pli_xtal",
    "ligand_contacts",
    "ligand_rmsd",
    "rmsd_to_bound",
)
BOLTZ_1A9U_DUMP_CVS = (
    "ligand_rmsd_xtal",
    "ligand_contacts",
    "ligand_pocket_dist",
    "lddt_pli_xtal",
    "ligand_rmsd",
    "rmsd_to_bound",
)
#: Every RMSD the study biases or reports is against the deposited structure,
#: superposed on the part that does not move. Ligand targets bias
#: ``ligand_rmsd_xtal`` (binding-site backbone superposition, symmetry
#: corrected, crystal ligand by CCD atom name; ``scripts/build_xtal_reference.py``).
#: State targets superpose ``rmsd_to_*`` on a rigid core and read the moving
#: element, on Cα, with the reference's unresolved atoms out of both sets.
#: Residue numbers are the live (sampled construct) numbering.
#:
#: kinase (Src, 2SRC "dfg_in" / 1Y57 "dfg_out"): core = kinase domain without
#: αC (221-240), the DFG..APE activation segment (321-353) and the C-tail;
#: read αC + activation segment. cryptic (EF-Tu, 1EXM apo / 1HA3 holo): core =
#: the G domain; read the Cα of the residues within 5 Å of aurodox (MAU) in
#: 1HA3 chain B.
_KINASE_CORE = [[186, 220], [241, 320], [354, 440]]
_KINASE_MOVING = [[221, 240], [321, 353]]
_CRYPTIC_CORE = [[6, 198]]
_CRYPTIC_POCKET = [
    [r, r]
    for r in (
        91, 95, 115, 116, 119, 120, 122, 123, 124, 125, 158, 159, 160,
        319, 321, 323, 324, 325, 326, 341, 342, 343, 383, 384, 385, 387, 392, 394, 395, 396,
    )
]


def _state_spec(npz: str, align: list[list[int]], measure: list[list[int]]) -> dict[str, Any]:
    return {
        "native_x1_npz": npz,
        "align_residues": [list(r) for r in align],
        "measure_residues": [list(r) for r in measure],
        "atoms": "CA",
    }


GROUND_TRUTH_CVS: dict[str, dict[str, Any]] = {
    "mek1": {
        "bias_cvs": ("ligand_rmsd_xtal", "ligand_pocket_dist"),
        "dump_cvs": BOLTZ_LIGAND_DUMP_CVS,
        "rename": {"ligand_rmsd": "ligand_rmsd_xtal"},
        "xtal_reference": "cache/xtal_refs/hero_mek1_fzc_7xlp/reference.npz",
    },
    "1a9u": {
        "bias_cvs": ("ligand_rmsd_xtal", "ligand_contacts"),
        "dump_cvs": BOLTZ_1A9U_DUMP_CVS,
        "rename": {"ligand_rmsd": "ligand_rmsd_xtal"},
        "xtal_reference": "cache/xtal_refs/mdd_1a9u_sb2/reference.npz",
    },
    "kinase": {
        "reference_states": {
            "dfg_in": _state_spec("cache/bm_targets/pilot/kinase_dfg_in_native_x1.npz", _KINASE_CORE, _KINASE_MOVING),
            "dfg_out": _state_spec("cache/bm_targets/pilot/kinase_dfg_out_native_x1.npz", _KINASE_CORE, _KINASE_MOVING),
        },
    },
    "cryptic": {
        "reference_states": {
            "apo": _state_spec("cache/bm_targets/pilot/cryptic_apo_native_x1.npz", _CRYPTIC_CORE, _CRYPTIC_POCKET),
            "holo": _state_spec("cache/bm_targets/pilot/cryptic_holo_native_x1.npz", _CRYPTIC_CORE, _CRYPTIC_POCKET),
        },
    },
}


def apply_ground_truth_cvs(doc: dict[str, Any], *, target: str) -> dict[str, Any]:
    """Point a Boltz target's RMSD CVs at the deposited structure (:data:`GROUND_TRUTH_CVS`).

    Ligand targets: ``bias.cvs``, ``study.fes`` names and the model-FES
    profiles are renamed to the crystal CV and ``study.xtal.reference`` set.
    State targets: ``study.reference_states`` become align/measure specs.
    Targets without an entry are returned unchanged.
    """
    spec = GROUND_TRUTH_CVS.get(target)
    if spec is None:
        return doc
    study = doc.setdefault("study", {})
    fes = study.setdefault("fes", {})
    if "bias_cvs" in spec:
        rename = dict(spec["rename"])

        def _name(cv: Any) -> str:
            return rename.get(str(cv), str(cv))

        bias = doc.setdefault("bias", {})
        bias["cvs"] = list(spec["bias_cvs"])
        fes["reweight_cv"] = spec["bias_cvs"][0]
        fes["cv_names"] = list(spec["bias_cvs"])
        fes["dump_cvs"] = list(spec["dump_cvs"])
        model_fes = fes.get("model_fes") or {}
        keep = set(spec["dump_cvs"])
        if model_fes.get("profiles_1d"):
            model_fes["profiles_1d"] = [
                {**p, "cv": _name(p["cv"])} for p in model_fes["profiles_1d"] if _name(p["cv"]) in keep
            ]
        for prof in model_fes.get("profiles_2d") or []:
            prof["cvs"] = [_name(c) for c in prof["cvs"]]
        study["xtal"] = {"reference": spec["xtal_reference"]}
    if "reference_states" in spec:
        study["reference_states"] = {
            state: dict(ref) for state, ref in spec["reference_states"].items()
        }
    return doc
CONFORNET_DUMP_CVS = ("rmsd_to_state1", "rmsd_to_state2")
MEK1_OCCUPANCY_FREEZE = {
    "enabled": True,
    "n_bins": 80,
    "r0_threshold": 0.75,
    "all_rung_threshold": 0.15,
    "check_interval": 1,
}
COMPOSITE_ONLY_PARAM_KEYS = frozenset(
    {
        "score_scales",
        "noise_scales",
        "kernel_method",
        "multithermal_temp_max",
        "multithermal_start_replica",
    }
)
#: Path quadratic ``Q = sum_k c_k^2 G_k`` measured on PF0708 under the adopted
#: ramp (power 2, ``tempering_sigma_min`` 160) by
#: ``scripts/measure_of3p_tempering_ramp.py``. Rung cost is
#: ``KL = 0.5 (d_gamma)^2 Q``, so this is the number that decides whether a
#: given gamma spacing exchanges at all; see
#: ``docs/score_tempering_reweighting.md``. Recorded here so the ladder builder
#: can be held to the P3 gate instead of trusting a rung count.
PF0708_PATH_QUADRATIC = 2.1866e5
OBS_STEPS_BASE = 100
OBS_STEPS_BASE_RUNGS = 11
MULTITHERMAL_START = 4
TEMP_MAX_LO = 350.0
TEMP_MAX_HI = 400.0
DEFAULT_KBT = 2.4943398


def ablation_yaml_path(target: str, method: str, *, repo_root: Path) -> Path:
    """Return the launcher path for one ablation cell.

    Parameters
    ----------
    target
        Matrix target id (``chignolin``, ``PF0708``, ...).
    method
        Matrix method id (``iid``, ``opes_metad``, ...).
    repo_root
        Repository root. The matrix stores paths relative to this root.

    Returns
    -------
    Path
        Absolute YAML path under ``data/campaigns/studies/ablation_5x11/``.
    """
    return repo_root / decode_pair(target, method).yaml_path


def ablation_cell_name(target: str, method: str) -> str:
    """Campaign ``name:`` stem matching the launcher YAML filename."""
    return f"oneopes_{TARGET_SLUGS[target]}_{METHOD_YAML_SUFFIX[method]}"


def total_walkers(configs: Sequence[Mapping[str, Any]]) -> int:
    """Sum ``n_walkers`` across a replica ladder (default 1 per omitted key)."""
    return sum(int(row.get("n_walkers", 1)) for row in configs)


def ablation_family(target: str) -> str:
    """Return ``of3p`` or ``boltz`` for a matrix target id."""
    return "of3p" if target in OF3P_TARGETS else "boltz"


def ablation_slot_count(
    target: str,
    n_atoms: int | None = None,
    family: str | None = None,
    *,
    composite: bool = False,
) -> int:
    """Return the per-target walker budget for one ablation cell.

    ``W = clip(round(148 * N_mek1 / N_target), W_min, W_max)``. Larger
    proteins than MEK1 get fewer walkers. The high side is clipped by the
    family VRAM ceiling and by :data:`ABLATION_MAX_WALKERS`, so smaller
    proteins stay at 148. Composite cells cannot drop below 148 slots (the
    139-rung score ladder).

    Parameters
    ----------
    target
        Matrix target id (``chignolin``, ``PF0708``, ...).
    n_atoms
        Session coordinate width. Defaults to :data:`ABLATION_N_ATOMS`.
    family
        ``boltz`` or ``of3p``. Defaults to the matrix family for ``target``.
    composite
        If true, apply the 148-slot composite floor after the VRAM clip.

    Returns
    -------
    int
        Walker / slot count (dimensionless).
    """
    atoms = int(n_atoms if n_atoms is not None else ABLATION_N_ATOMS[target])
    if atoms <= 0:
        raise ValueError(f"{target}: n_atoms must be positive, got {atoms}")
    fam = str(family or ablation_family(target))
    raw = int(round(ABLATION_N_WALKERS * MEK1_N_ATOMS / atoms))
    slots = min(raw, int(ABLATION_VRAM_MAX_WALKERS[fam]), ABLATION_MAX_WALKERS)
    if composite:
        slots = max(slots, ABLATION_N_WALKERS)
    if slots < 1:
        raise ValueError(f"{target}: slot count {slots} is not positive")
    return int(slots)


def ablation_shoot_batch(target: str, n_walkers: int | None = None) -> int:
    """Largest shoot-all batch that fits the family L40S VRAM ceiling."""
    family = ablation_family(target)
    walkers = int(n_walkers if n_walkers is not None else ablation_slot_count(target))
    return max(1, min(walkers, int(ABLATION_VRAM_MAX_WALKERS[family])))


def interpolate_score_ladder(
    configs: Sequence[Mapping[str, Any]],
    n_rungs: int,
) -> list[dict[str, Any]]:
    """Resample a monotone score ladder onto ``n_rungs`` points, uniform in gamma.

    ``score_scale`` is the abscissa, not the source row index. Rung cost is
    ``KL = 0.5 (d_gamma)^2 Q``, so equal gamma spacing is what makes neighbour
    exchange acceptance equal along the ladder. Resampling on index instead would
    inherit whatever spacing the source knots happened to have: the ConforNet
    source ladder ends on a 0.70 -> 0.60 step twice the width of the others,
    which densifies into rung pairs four times as costly as their neighbours and
    drops them below the usable acceptance band. Every other numeric knob is
    interpolated as a piecewise-linear function of ``score_scale``.

    Endpoints are reproduced exactly. ``kbt`` is held constant. ``n_walkers``
    and ``multithermal_temp_max`` are not interpolated: walker counts are
    stamped after resampling, and TEMP_MAX is a function of the new index.

    Parameters
    ----------
    configs
        Source ``replicas.configs`` rows, strictly decreasing in ``score_scale``.
    n_rungs
        Desired rung count (dimensionless).

    Returns
    -------
    list of dict
        New configs with interpolated numeric knobs.

    Raises
    ------
    ValueError
        Fewer than two source rungs or a target count below two, or a source
        ladder that is not strictly decreasing in ``score_scale``.
    """
    n0 = len(configs)
    if n0 < 2:
        raise ValueError(f"need >= 2 source rungs to interpolate; got {n0}")
    if n_rungs < 2:
        raise ValueError(f"n_rungs must be >= 2; got {n_rungs}")
    scales = [float(row["score_scale"]) for row in configs]
    if any(hi <= lo for hi, lo in zip(scales, scales[1:])):
        raise ValueError(
            "score ladder must be strictly decreasing in score_scale to "
            f"interpolate against it; got {scales}",
        )
    kbt = float(configs[0]["kbt"])
    keys: list[str] = []
    for row in configs:
        for key, val in row.items():
            if key in {"kbt", "n_walkers", "multithermal_temp_max", "score_scale"}:
                continue
            if isinstance(val, (int, float)) and key not in keys:
                keys.append(key)

    out: list[dict[str, Any]] = []
    step = (scales[0] - scales[-1]) / (n_rungs - 1)
    for j in range(n_rungs):
        gamma = scales[0] - j * step if j < n_rungs - 1 else scales[-1]
        # Rightmost source interval containing gamma; scales descends.
        lo = 0
        while lo < n0 - 2 and scales[lo + 1] > gamma:
            lo += 1
        hi = lo + 1
        span = scales[lo] - scales[hi]
        t = (scales[lo] - gamma) / span if span else 0.0
        row: dict[str, Any] = {"kbt": kbt, "score_scale": round(gamma, 6)}
        for key in keys:
            v_lo = float(configs[lo].get(key, 1.0))
            v_hi = float(configs[hi].get(key, 1.0))
            row[key] = round(v_lo + (v_hi - v_lo) * t, 6)
        out.append(row)
    return out


def expand_mw_ladder_to_n_walkers(
    configs: Sequence[Mapping[str, Any]],
    n_walkers: int = ABLATION_N_WALKERS,
    r0_walkers: int = ABLATION_R0_WALKERS,
) -> list[dict[str, Any]]:
    """Expand a group ladder so ``r0_walkers + (n_rungs - 1) == n_walkers``.

    A ladder that already totals ``n_walkers`` is returned unchanged (copied).
    Shorter ladders are interpolated onto ``n_walkers - r0_walkers + 1`` rungs
    with ``n_walkers`` on group 0. That is how chignolin's 11-rung survey and
    MEK1's 139-rung survey both become 148-slot cells.

    Parameters
    ----------
    configs
        Source ``replicas.configs``.
    n_walkers
        Target slot count (dimensionless). Default 148.
    r0_walkers
        Walkers on the untempered group (dimensionless). Default 10.

    Returns
    -------
    list of dict
        Ladder with the requested slot count.
    """
    copied = [dict(row) for row in configs]
    if total_walkers(copied) == int(n_walkers):
        return copied
    n_rungs = int(n_walkers) - int(r0_walkers) + 1
    out = interpolate_score_ladder(copied, n_rungs)
    out[0]["n_walkers"] = int(r0_walkers)
    for row in out[1:]:
        row.pop("n_walkers", None)
    return out


def expand_mw_ladder_to_slot_budget(
    configs: Sequence[Mapping[str, Any]],
    n_walkers: int,
) -> list[dict[str, Any]]:
    """Keep a 139-rung gamma grid and put leftover slots on r0.

    A source that is not already 139 rungs is interpolated onto that grid
    once. The slot budget then changes only ``replicas[0].n_walkers``.
    Densifying the gamma ladder to add walkers would change adjacent-rung
    acceptance (``PF0708_PATH_QUADRATIC``).

    Parameters
    ----------
    configs
        Source ``replicas.configs``.
    n_walkers
        Total MW slots (dimensionless). Must be at least the 139-rung
        composite floor (1 walker on every hot rung plus at least one on r0).

    Returns
    -------
    list of dict
        139-rung ladder whose slot sum is ``n_walkers``.
    """
    copied = [dict(row) for row in configs]
    budget = int(n_walkers)
    if budget < ABLATION_COMPOSITE_RUNGS:
        raise ValueError(
            f"composite slot budget {budget} cannot be below the "
            f"{ABLATION_COMPOSITE_RUNGS}-rung ladder",
        )
    if len(copied) != ABLATION_COMPOSITE_RUNGS:
        copied = interpolate_score_ladder(copied, ABLATION_COMPOSITE_RUNGS)
    copied[0]["n_walkers"] = budget - ABLATION_COMPOSITE_HOT_RUNGS
    for row in copied[1:]:
        row.pop("n_walkers", None)
    return copied


def observation_steps_for_ladder(n_rungs: int) -> int:
    """Scale the composite observation window ~linearly with ladder length."""
    return max(OBS_STEPS_BASE, int(round(OBS_STEPS_BASE * n_rungs / OBS_STEPS_BASE_RUNGS)))


def temp_max_for_rung(idx: int, n_rungs: int) -> float:
    """Linear TEMP_MAX (K) from 350 K at the first multithermal rung to 400 K."""
    span = max(1, n_rungs - 1 - MULTITHERMAL_START)
    frac = (idx - MULTITHERMAL_START) / span
    return round(TEMP_MAX_LO + frac * (TEMP_MAX_HI - TEMP_MAX_LO), 2)


def strip_composite_params(params: Mapping[str, Any]) -> dict[str, Any]:
    """Drop knobs that only a composite / expanded bias consumes."""
    return {key: value for key, value in params.items() if key not in COMPOSITE_ONLY_PARAM_KEYS}


def dump_cvs_for_boltz_target(target: str, source_doc: Mapping[str, Any]) -> list[str]:
    """Choose dump CVs the study can actually evaluate.

    Ligand systems (MEK1, 1a9u) use the six ligand CVs. Chignolin, kinase, and
    cryptic have no ligand; their existing composite dump lists are kept.
    """
    if target in BOLTZ_LIGAND_TARGETS:
        return list(GROUND_TRUTH_CVS[target]["dump_cvs"])
    fes = (source_doc.get("study") or {}).get("fes") or {}
    return [str(name) for name in fes["dump_cvs"]]


SIGMA_MIN_FRAC_OF_SIGMA0 = 0.2
ADAPTIVE_SIGMA_STRIDE_PACE_MULT = 10
DEFAULT_MEASURED_SIGMA_JSON = Path("data/campaigns/studies/ablation_5x11/derived_sigma0.json")


def load_measured_sigma_table(path: Path | None = None) -> dict[str, Any]:
    """Load per-target ``sigma0`` records written by the derive script."""
    candidates = [
        path,
        DEFAULT_MEASURED_SIGMA_JSON,
        Path("outputs/ablation_5x11/derived_sigma0.json"),
    ]
    for cand in candidates:
        if cand is None:
            continue
        resolved = cand if cand.is_absolute() else Path.cwd() / cand
        if not resolved.is_file():
            resolved = Path(__file__).resolve().parents[1] / cand
        if resolved.is_file():
            payload = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
            targets = payload.get("targets") if isinstance(payload, dict) else None
            return dict(targets or payload)
    return {}


def measured_for_target(
    table: Mapping[str, Any],
    target: str,
) -> dict[str, Any] | None:
    rec = table.get(target)
    return dict(rec) if isinstance(rec, Mapping) else None


def _as_float_list(value: Any, *, n: int) -> list[float]:
    if isinstance(value, (list, tuple)):
        out = [float(v) for v in value]
    else:
        out = [float(value)]
    if not out:
        out = [0.12]
    while len(out) < n:
        out.append(out[-1])
    return out[:n]


def apply_opes_bandwidth_overlay(
    doc: dict[str, Any],
    *,
    measured: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Unpin OPES bandwidth and decouple dump_sigma from the kernel.

    OPES/PLUMED treat ``sigma_min`` as a safety floor below ``sigma^(0)``.
    Pinning ``sigma_min == sigma == sigma_max`` cancels Silverman shrinkage.
    When ``measured`` is provided (from the i.i.d. arm) the dump grid is
    cropped to the sampled box and ``dump_n_bins`` resolves ``sigma0/3``.

    Parameters
    ----------
    doc
        Campaign mapping, mutated in place.
    measured
        Optional record with ``sigma0``, ``grid_min``, ``grid_max``, ``n_bins``.

    Returns
    -------
    dict
        The same ``doc`` mapping.
    """
    study = doc.setdefault("study", {})
    fes = study.setdefault("fes", {})
    dump_sigma = fes.get("dump_sigma")
    n_dump = max(len(list(fes.get("dump_cvs") or [])), 2)
    sigma0: list[float] | None = None
    if measured is not None and measured.get("sigma0"):
        sigma0 = _as_float_list(measured["sigma0"], n=n_dump)
        fes["dump_sigma"] = list(sigma0)
        if measured.get("grid_min") is not None:
            fes["dump_grid_min"] = _as_float_list(measured["grid_min"], n=n_dump)
        if measured.get("grid_max") is not None:
            fes["dump_grid_max"] = _as_float_list(measured["grid_max"], n=n_dump)
        if measured.get("n_bins") is not None:
            fes["dump_n_bins"] = [int(v) for v in _as_float_list(measured["n_bins"], n=n_dump)]
        _retune_model_fes_profiles(fes, measured)
    elif dump_sigma is not None:
        sigma0 = _as_float_list(dump_sigma, n=n_dump)

    bias = dict(doc.get("bias") or {})
    method = str(bias.get("method") or "")
    if method in OPES_BIAS_METHODS:
        params = dict(bias.get("params") or {})
        numeric = sigma0
        raw = params.get("sigma")
        if numeric is None and raw not in (None, "ADAPTIVE"):
            numeric = _as_float_list(raw, n=2)
        params["sigma"] = "ADAPTIVE"
        pace = int(bias.get("pace") or params.get("pace") or 1)
        params["adaptive_sigma_stride"] = max(
            1, int(ADAPTIVE_SIGMA_STRIDE_PACE_MULT * pace),
        )
        if numeric is not None:
            params["sigma_min"] = [SIGMA_MIN_FRAC_OF_SIGMA0 * s for s in numeric[:2]]
        params.pop("sigma_max", None)
        bias["params"] = params
        doc["bias"] = bias
    return doc


def _retune_model_fes_profiles(fes: dict[str, Any], measured: Mapping[str, Any]) -> None:
    g_min = measured.get("grid_min")
    g_max = measured.get("grid_max")
    n_bins = measured.get("n_bins")
    sigma0 = measured.get("sigma0")
    if g_min is None or g_max is None or n_bins is None or sigma0 is None:
        return
    gmin = _as_float_list(g_min, n=2)
    gmax = _as_float_list(g_max, n=2)
    nb = [int(v) for v in _as_float_list(n_bins, n=2)]
    sig = _as_float_list(sigma0, n=2)
    dump_cvs = [str(v) for v in fes.get("dump_cvs") or []]
    for prof in fes.get("model_fes", {}).get("profiles_1d") or []:
        cv = str(prof.get("cv") or "")
        idx = dump_cvs.index(cv) if cv in dump_cvs else 0
        idx = min(idx, 1)
        prof["grid_min"] = gmin[idx]
        prof["grid_max"] = gmax[idx]
        prof["n_bins"] = nb[idx]
        prof["sigma"] = sig[idx]
    for prof in fes.get("model_fes", {}).get("profiles_2d") or []:
        prof["grid_min"] = list(gmin)
        prof["grid_max"] = list(gmax)
        prof["n_bins"] = list(nb)
        prof["sigma"] = list(sig)


def apply_ablation_overlays(
    doc: dict[str, Any],
    *,
    family: str,
    dump_cvs: Sequence[str] | None = None,
    measured: Mapping[str, Any] | None = None,
    target: str | None = None,
) -> dict[str, Any]:
    """Stamp the campaign-wide ablation knobs onto an in-memory YAML mapping.

    Parameters
    ----------
    doc
        Campaign mapping, mutated in place and returned.
    family
        ``"boltz"`` or ``"of3p"``. Both run AF3 Algorithm 18
        (``rollout.integrator: af3``), 200 steps; Boltz-2 with 3 recycles, OpenFold3p with
        :data:`OF3P_RECYCLING_STEPS` (0, as the ConforNets were trained).
    dump_cvs
        Optional replacement for ``study.fes.dump_cvs``.
    target
        Ablation target key; a Boltz target listed in :data:`GROUND_TRUTH_CVS`
        gets its RMSD CVs pointed at the deposited structure.

    Returns
    -------
    dict
        The same ``doc`` mapping.

    Side effects
    ------------
    Mutates ``doc``.
    """
    rollout = doc.setdefault("rollout", {})
    system = doc.setdefault("system", {})
    if family == "boltz":
        rollout["integrator"] = ABLATION_INTEGRATOR
        rollout["n_sde_steps"] = BOLTZ_SDE_STEPS
        rollout["recycling_steps"] = BOLTZ_RECYCLING_STEPS
        system["diffusion_steps"] = BOLTZ_SDE_STEPS
        system["recycling_steps"] = BOLTZ_RECYCLING_STEPS
    elif family == "of3p":
        rollout["integrator"] = ABLATION_INTEGRATOR
        rollout["n_sde_steps"] = OF3P_SDE_STEPS
        rollout["recycling_steps"] = OF3P_RECYCLING_STEPS
        system["diffusion_steps"] = OF3P_SDE_STEPS
        system["recycling_steps"] = OF3P_RECYCLING_STEPS
        system["of3p_matmul_precision"] = OF3P_MATMUL_PRECISION
        doc.setdefault("study", {})["num_recycles"] = OF3P_RECYCLING_STEPS  # what the OF3p trunk reads
    else:
        raise ValueError(f"unknown ablation family {family!r}")
    adjoint = doc.get("adjoint_sde")
    if isinstance(adjoint, dict):
        # Boltz parents carry an ``adjoint_sde`` block that af3 ignores; keep it
        # (harmless) but pin the ramp exponent to "no ramp".
        adjoint["schedule_power"] = ABLATION_AF3_SCHEDULE_POWER
    study = doc.setdefault("study", {})
    study["checkpoint"] = {
        "enabled": True,
        "interval_rounds": CHECKPOINT_INTERVAL_ROUNDS,
        "keep_last": CHECKPOINT_KEEP_LAST,
        "resume": "auto",
        "exact": True,
    }
    study["structure_dump"] = {
        "interval_rounds": STRUCTURE_DUMP_INTERVAL_ROUNDS,
        "scope": "all_walkers",
        "formats": ["npz", "mmcif"],
    }
    study["occupancy_freeze"] = dict(MEK1_OCCUPANCY_FREEZE)
    fes = study.setdefault("fes", {})
    fes["estimators"] = list(FES_ESTIMATORS)
    if dump_cvs is not None:
        fes["dump_cvs"] = list(dump_cvs)
    if target is not None and family == "boltz":
        apply_ground_truth_cvs(doc, target=target)
    bias_method = str((doc.get("bias") or {}).get("method") or "")
    if bias_method in OPES_BIAS_METHODS:
        apply_pure_pcn_moves(doc)
        if family == "boltz":
            doc["bias"].setdefault("params", {})["biasfactor"] = BOLTZ_OPES_BIASFACTOR
        else:  # ConforNet: single-rung arms and composite kernels alike
            doc["bias"]["pace"] = 1
            doc["bias"].setdefault("params", {}).update(BOLTZ_OPES_RECIPE)
        params = doc["bias"].setdefault("params", {})
        kernel = str(params.get("kernel_method") or bias_method)
        if target in OPES_BARRIER:
            params["barrier"] = OPES_BARRIER[target]
        if target in OPES_EXPLORE_BARRIER and kernel == "opes_explore":
            params["barrier"] = OPES_EXPLORE_BARRIER[target]
    apply_opes_bandwidth_overlay(doc, measured=measured)
    return doc


def apply_pure_pcn_moves(doc: dict[str, Any]) -> dict[str, Any]:
    """Force local moves to suffix pCN only (no reshuffle).

    Matches the local MEK1 composite pCN pair: ``pcn_prob=1``,
    ``reshuffle_prob=0``, ``rho=0.8``, ``full_seed=false``, with EDM shooting
    points. Boltz cells used to get ``shoot_index_mode`` only by inheriting it
    from the fes_survey parents, which left the OF3p cells on the uniform
    default; it is stamped here so both families shoot from the same law.
    """
    study = doc.setdefault("study", {})
    study["reshuffle_prob"] = 0.0
    study["pcn_prob"] = 1.0
    study["move_schedule"] = "composed"
    study["shoot_index_mode"] = ABLATION_SHOOT_INDEX_MODE
    study["pcn"] = {"rho": ABLATION_PCN_RHO, "full_seed": False}
    return doc


def _single_rung_replicas(kbt: float, n_walkers: int = ABLATION_N_WALKERS) -> dict[str, Any]:
    return {
        "mode": "mw",
        "bias_sharing": "global",
        "exchange_interval": 0,
        "configs": [
            {"kbt": float(kbt), "score_scale": 1.0, "n_walkers": int(n_walkers)},
        ],
    }


def apply_single_rung_opes(
    doc: dict[str, Any],
    *,
    method: str,
    n_walkers: int = ABLATION_N_WALKERS,
) -> dict[str, Any]:
    """Rewrite ``doc`` as one untempered MW group of ``n_walkers`` walkers.

    Parameters
    ----------
    doc
        Campaign mapping, mutated in place.
    method
        ``opes_metad`` or ``opes_explore``.

    Returns
    -------
    dict
        The same ``doc`` mapping.

    Side effects
    ------------
    Replaces ``bias.method``, drops walls and composite-only params, and
    replaces ``replicas`` with a single global-shared group.
    """
    bias = dict(doc.get("bias") or {})
    params = strip_composite_params(dict(bias.get("params") or {}))
    bias["method"] = str(method)
    bias["params"] = params
    bias.pop("walls", None)
    doc["bias"] = bias
    kbt = float(bias.get("kbt", DEFAULT_KBT))
    configs = (doc.get("replicas") or {}).get("configs") or []
    if configs:
        kbt = float(configs[0].get("kbt", kbt))
    doc["replicas"] = _single_rung_replicas(kbt, n_walkers)
    apply_pure_pcn_moves(doc)
    return doc


def apply_iid_arm(doc: dict[str, Any], *, n_walkers: int = ABLATION_N_WALKERS) -> dict[str, Any]:
    """Rewrite ``doc`` as the unbiased ``n_walkers``-walker reference arm.

    ``bias.method: none`` cannot carry walls or composite-only params; the
    factory and ``validate_no_bias_campaign`` both reject those leftovers.
    The round loop also requires a full-path regeneration every round
    (``reshuffle_prob: 1.0``, ``move_schedule: composed``).

    Parameters
    ----------
    doc
        Campaign mapping, mutated in place.

    Returns
    -------
    dict
        The same ``doc`` mapping.

    Side effects
    ------------
    Replaces the bias block, replica ladder, and the move knobs that would
    keep the arm from being independent.
    """
    apply_single_rung_opes(doc, method=NO_BIAS_METHOD, n_walkers=n_walkers)
    bias = dict(doc["bias"])
    bias["method"] = NO_BIAS_METHOD
    bias["params"] = {}
    bias.pop("walls", None)
    doc["bias"] = bias
    study = doc.setdefault("study", {})
    study["reshuffle_prob"] = 1.0
    study["move_schedule"] = "composed"
    study["pcn_prob"] = 0.0
    study["cv_be_prob"] = 0.0
    study["particle_gibbs_n"] = 0
    return doc


def stamp_composite_ladder(doc: dict[str, Any], *, kernel_method: str) -> dict[str, Any]:
    """Attach a local-kernel composite bias to an already-expanded MW ladder.

    Same physics as ``generate_opes_composite_score_pt_yamls.convert``, but
    without the Boltz-only output-name table so ConforNet cells can use it.

    Parameters
    ----------
    doc
        Campaign mapping whose ``replicas.configs`` already has the desired
        rung count. Mutated in place.
    kernel_method
        ``opes_metad`` or ``opes_explore``.

    Returns
    -------
    dict
        The same ``doc`` mapping.

    Side effects
    ------------
    Sets ``bias.method: opes_composite``, ``replicas.bias_sharing: per_group``,
    and ``multithermal_temp_max`` (K) on rungs ``>= 4``.
    """
    replicas = doc.setdefault("replicas", {})
    configs = [dict(row) for row in (replicas.get("configs") or [])]
    n_rungs = len(configs)
    if n_rungs < 2:
        raise ValueError(f"composite ladder needs at least 2 rungs, got {n_rungs}")
    bias = dict(doc.get("bias") or {})
    params = strip_composite_params(dict(bias.get("params") or {}))
    params["kernel_method"] = str(kernel_method)
    params["observation_steps"] = observation_steps_for_ladder(n_rungs)
    params["multithermal_start_replica"] = MULTITHERMAL_START
    doc["bias"] = {
        "engine": bias.get("engine", "torch"),
        "method": "opes_composite",
        "kbt": bias.get("kbt", DEFAULT_KBT),
        "pace": bias.get("pace", 1),
        "cvs": list(bias.get("cvs") or []),
        "params": params,
    }
    for idx, row in enumerate(configs):
        row.setdefault("bias_scale", 1.0)
        if idx >= MULTITHERMAL_START:
            row["multithermal_temp_max"] = float(temp_max_for_rung(idx, n_rungs))
        else:
            row.pop("multithermal_temp_max", None)
    kept = {
        key: value
        for key, value in replicas.items()
        if key not in {"preset", "mode", "bias_sharing", "configs"}
    }
    doc["replicas"] = {
        "preset": "score",
        "mode": "mw",
        "bias_sharing": "per_group",
        **kept,
        "configs": configs,
    }
    study = doc.setdefault("study", {})
    fes = study.setdefault("fes", {})
    model_fes = fes.setdefault("model_fes", {})
    model_fes["tempering_mode"] = "score"
    apply_pure_pcn_moves(doc)
    return doc


#: Settings that are set on written campaign files after generation, as paths into the document. No generator derives
#: them, so a rewrite takes them from the file it replaces. ``study.checkpoint.terminal_export: false`` marks the
#: ConforNet cells whose per-checkpoint terminal ensembles are archived (28 Nov 2026), to keep them off the disk.
OPERATOR_SETTINGS: tuple[tuple[str, ...], ...] = (("study", "checkpoint", "terminal_export"),)

_ABSENT = object()


def _setting(doc: Any, keys: Sequence[str]) -> Any:
    for key in keys:
        if not isinstance(doc, Mapping) or key not in doc:
            return _ABSENT
        doc = doc[key]
    return doc


def operator_settings(path: Path) -> dict[tuple[str, ...], Any]:
    """The ``OPERATOR_SETTINGS`` that the campaign file at ``path`` sets; none where there is no file."""
    if not path.is_file():
        return {}
    old = yaml.safe_load(path.read_text(encoding="utf-8"))
    found = {keys: _setting(old, keys) for keys in OPERATOR_SETTINGS}
    return {keys: value for keys, value in found.items() if value is not _ABSENT}


def write_campaign_yaml(path: Path, header: str, doc: Mapping[str, Any]) -> None:
    """Write ``header`` plus a deterministic YAML dump.

    ``OPERATOR_SETTINGS`` of the file being replaced carry over, and win over the values in ``doc``.

    Side effects
    ------------
    Creates parent directories and overwrites ``path``.
    """
    out = copy.deepcopy(dict(doc))
    for keys, value in operator_settings(path).items():
        block = out
        for key in keys[:-1]:
            block = block.setdefault(key, {})
        block[keys[-1]] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        fh.write(header)
        yaml.safe_dump(out, fh, sort_keys=False, default_flow_style=False)


def ablation_header(generator: str, target: str, method: str, extra: str = "") -> str:
    """Comment block identifying a generated ablation cell."""
    lines = [
        f"# Auto-generated by {generator}\n",
        f"# Ablation 5x11 cell {target}/{method}. Regenerated; do not hand-edit.\n",
    ]
    if extra:
        lines.append(f"# {extra}\n")
    return "".join(lines)

