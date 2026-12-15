"""Shared pieces of the campaign generators: the matrix's settings, replica ladders and the YAML writer.

Ported from ``scripts/ablation_5x11_campaigns.py``, ``scripts/ablation_matrix.py``,
``scripts/compose_tilt_composites.py`` and ``scripts/plan_tilt_ladders.py`` of the working repository (commit
2250fa4), keeping only what the Boltz-2 campaigns of the paper use. Every path a generator writes into a campaign
is in the layout of this repository (``reproduce/inputs/boltz``, ``reproduce/data/<kind>``), so a regenerated file
equals the released one under ``reproduce/campaigns`` byte for byte.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

#: The repository root (three levels above this file); defaults of the command lines are relative to it.
ROOT = Path(__file__).resolve().parents[2]
CAMPAIGNS = ROOT / "reproduce" / "campaigns"
TABLES = ROOT / "reproduce" / "inputs" / "tables"
TEMPLATES = Path(__file__).resolve().parent / "templates"

#: ``bias.method`` of the unbiased arm (independent generation); ``NO_BIAS_METHOD`` of
#: ``tps_cofolding.enhanced.from_campaign``, kept here so the generators do not import the model stack.
NO_BIAS_METHOD = "none"

# --------------------------------------------------------------------------------------------- the matrix
#: Matrix target -> file-name slug.
TARGET_SLUGS: dict[str, str] = {
    "chignolin": "chignolin",
    "mek1": "mek1_fzc",
    "1a9u": "mdd_1a9u",
    "kinase": "kinase_dfg",
    "cryptic": "cryptic",
}
#: Matrix method -> file-name suffix.
METHOD_YAML_SUFFIX: dict[str, str] = {
    "iid": "iid",
    "opes_metad": "opes_metad",
    "opes_explore": "opes_explore",
    "composite_metad": "opes_composite_pt_metad",
    "composite_explore": "opes_composite_pt_explore",
}

ABLATION_N_WALKERS = 148
ABLATION_R0_WALKERS = 10
#: Replicas of the intermediate composite ladder (one walker on each tempered replica, the rest on replica 0).
ABLATION_COMPOSITE_REPLICAS = 139
ABLATION_COMPOSITE_HOT_REPLICAS = ABLATION_COMPOSITE_REPLICAS - 1
#: Coordinate width (atoms, padded to 32) of each target's session; the walker budget scales as its inverse.
ABLATION_N_ATOMS: dict[str, int] = {"chignolin": 96, "mek1": 2784, "1a9u": 2880, "kinase": 3648, "cryptic": 3136}
MEK1_N_ATOMS = ABLATION_N_ATOMS["mek1"]
ABLATION_VRAM_MAX_WALKERS = 4292
ABLATION_MAX_WALKERS = 148
ABLATION_PCN_RHO = 0.8
OPES_BIAS_METHODS = frozenset({"opes_metad", "opes_explore", "opes_composite"})
ABLATION_INTEGRATOR = "af3"
ABLATION_AF3_SCHEDULE_POWER = 0.0
BOLTZ_SDE_STEPS = 200
BOLTZ_OPES_BIASFACTOR = 10.0
BOLTZ_RECYCLING_STEPS = 3
#: OPES Explore barrier (kBT) by target, explore kernel only.
OPES_EXPLORE_BARRIER: dict[str, float] = {"chignolin": 30.0, "mek1": 40.0, "kinase": 40.0, "cryptic": 40.0}
#: OPES barrier (kBT) by target, every kernel.
OPES_BARRIER: dict[str, float] = {"1a9u": 40.0, "cryptic": 40.0, "kinase": 40.0}
ABLATION_SHOOT_INDEX_MODE = "edm"
CHECKPOINT_INTERVAL_ROUNDS = 250
CHECKPOINT_KEEP_LAST = 1
STRUCTURE_DUMP_INTERVAL_ROUNDS = 250
FES_ESTIMATORS = ["per_replica", "opes", "mbar"]
BOLTZ_LIGAND_TARGETS = frozenset({"mek1", "1a9u"})
#: The first two recorded CVs of a target are its two bias CVs, in bias order.
BOLTZ_LIGAND_DUMP_CVS = (
    "ligand_rmsd_xtal", "ligand_pocket_dist", "lddt_pli_xtal", "ligand_contacts", "ligand_rmsd", "rmsd_to_bound",
)
BOLTZ_1A9U_DUMP_CVS = (
    "ligand_rmsd_xtal", "ligand_contacts", "ligand_pocket_dist", "lddt_pli_xtal", "ligand_rmsd", "rmsd_to_bound",
)
#: Src (2SRC "dfg_in", 1Y57 "dfg_out"): the kinase domain without alphaC (221-240), the activation segment (321-353)
#: and the C-tail is superposed; alphaC and the activation segment are read. EF-Tu (1EXM apo, 1HA3 holo): the G
#: domain is superposed; the C-alpha atoms within 5 A of aurodox in 1HA3 chain B are read. Live numbering.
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
BM_TARGETS = "reproduce/data/bm_targets"
XTAL_REFS = "reproduce/data/xtal_refs"


def _state_spec(npz: str, align: list[list[int]], measure: list[list[int]]) -> dict[str, Any]:
    return {
        "native_x1_npz": npz,
        "align_residues": [list(r) for r in align],
        "measure_residues": [list(r) for r in measure],
        "atoms": "CA",
    }


#: Every RMSD the study biases or records is against the deposited structure.
GROUND_TRUTH_CVS: dict[str, dict[str, Any]] = {
    "mek1": {
        "bias_cvs": ("ligand_rmsd_xtal", "ligand_pocket_dist"),
        "dump_cvs": BOLTZ_LIGAND_DUMP_CVS,
        "rename": {"ligand_rmsd": "ligand_rmsd_xtal"},
        "xtal_reference": f"{XTAL_REFS}/hero_mek1_fzc_7xlp/reference.npz",
    },
    "1a9u": {
        "bias_cvs": ("ligand_rmsd_xtal", "ligand_contacts"),
        "dump_cvs": BOLTZ_1A9U_DUMP_CVS,
        "rename": {"ligand_rmsd": "ligand_rmsd_xtal"},
        "xtal_reference": f"{XTAL_REFS}/mdd_1a9u_sb2/reference.npz",
    },
    "kinase": {
        "reference_states": {
            "dfg_in": _state_spec(f"{BM_TARGETS}/pilot/kinase_dfg_in_native_x1.npz", _KINASE_CORE, _KINASE_MOVING),
            "dfg_out": _state_spec(f"{BM_TARGETS}/pilot/kinase_dfg_out_native_x1.npz", _KINASE_CORE, _KINASE_MOVING),
        },
    },
    "cryptic": {
        "reference_states": {
            "apo": _state_spec(f"{BM_TARGETS}/pilot/cryptic_apo_native_x1.npz", _CRYPTIC_CORE, _CRYPTIC_POCKET),
            "holo": _state_spec(f"{BM_TARGETS}/pilot/cryptic_holo_native_x1.npz", _CRYPTIC_CORE, _CRYPTIC_POCKET),
        },
    },
}
MEK1_OCCUPANCY_FREEZE = {
    "enabled": True, "n_bins": 80, "r0_threshold": 0.75, "all_rung_threshold": 0.15, "check_interval": 1,
}
COMPOSITE_ONLY_PARAM_KEYS = frozenset(
    {"score_scales", "noise_scales", "kernel_method", "multithermal_temp_max", "multithermal_start_replica"}
)
OBS_STEPS_BASE = 100
OBS_STEPS_BASE_REPLICAS = 11
MULTITHERMAL_START = 4
TEMP_MAX_LO = 350.0
TEMP_MAX_HI = 400.0
DEFAULT_KBT = 2.4943398
SIGMA_MIN_FRAC_OF_SIGMA0 = 0.2
ADAPTIVE_SIGMA_STRIDE_PACE_MULT = 10


def ablation_cell_name(target: str, method: str) -> str:
    """The ``name:`` of a matrix cell, equal to its file stem."""
    return f"oneopes_{TARGET_SLUGS[target]}_{METHOD_YAML_SUFFIX[method]}"


def total_walkers(configs: Sequence[Mapping[str, Any]]) -> int:
    """Walkers of a replica ladder (one per entry that names none)."""
    return sum(int(row.get("n_walkers", 1)) for row in configs)


def ablation_slot_count(target: str, n_atoms: int | None = None, *, composite: bool = False) -> int:
    """Walkers of a cell: ``round(148 x N_mek1 / N_target)``, at most 148; composite cells at least 148."""
    atoms = int(n_atoms if n_atoms is not None else ABLATION_N_ATOMS[target])
    if atoms <= 0:
        raise ValueError(f"{target}: n_atoms must be positive, got {atoms}")
    raw = int(round(ABLATION_N_WALKERS * MEK1_N_ATOMS / atoms))
    slots = min(raw, ABLATION_VRAM_MAX_WALKERS, ABLATION_MAX_WALKERS)
    if composite:
        slots = max(slots, ABLATION_N_WALKERS)
    if slots < 1:
        raise ValueError(f"{target}: slot count {slots} is not positive")
    return int(slots)


def interpolate_score_ladder(configs: Sequence[Mapping[str, Any]], n_replicas: int) -> list[dict[str, Any]]:
    """Resample a ladder strictly decreasing in ``score_scale`` onto ``n_replicas`` points, uniform in it.

    Endpoints are kept; ``kbt`` is held; every other numeric knob is linear in ``score_scale``; ``n_walkers`` and
    ``multithermal_temp_max`` are set afterwards.
    """
    n0 = len(configs)
    if n0 < 2:
        raise ValueError(f"need >= 2 source replicas to interpolate; got {n0}")
    if n_replicas < 2:
        raise ValueError(f"n_replicas must be >= 2; got {n_replicas}")
    scales = [float(row["score_scale"]) for row in configs]
    if any(hi <= lo for hi, lo in zip(scales, scales[1:])):
        raise ValueError(f"the ladder must be strictly decreasing in score_scale; got {scales}")
    kbt = float(configs[0]["kbt"])
    keys: list[str] = []
    for row in configs:
        for key, val in row.items():
            if key in {"kbt", "n_walkers", "multithermal_temp_max", "score_scale"}:
                continue
            if isinstance(val, (int, float)) and key not in keys:
                keys.append(key)
    out: list[dict[str, Any]] = []
    step = (scales[0] - scales[-1]) / (n_replicas - 1)
    for j in range(n_replicas):
        gamma = scales[0] - j * step if j < n_replicas - 1 else scales[-1]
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
    configs: Sequence[Mapping[str, Any]], n_walkers: int = ABLATION_N_WALKERS, r0_walkers: int = ABLATION_R0_WALKERS,
) -> list[dict[str, Any]]:
    """A ladder of ``n_walkers`` walkers: ``r0_walkers`` on replica 0 and one on each of the others."""
    copied = [dict(row) for row in configs]
    if total_walkers(copied) == int(n_walkers):
        return copied
    out = interpolate_score_ladder(copied, int(n_walkers) - int(r0_walkers) + 1)
    out[0]["n_walkers"] = int(r0_walkers)
    for row in out[1:]:
        row.pop("n_walkers", None)
    return out


def expand_mw_ladder_to_slot_budget(configs: Sequence[Mapping[str, Any]], n_walkers: int) -> list[dict[str, Any]]:
    """The 139-replica ladder with every walker the tempered replicas do not take on replica 0."""
    copied = [dict(row) for row in configs]
    budget = int(n_walkers)
    if budget < ABLATION_COMPOSITE_REPLICAS:
        raise ValueError(f"composite slot budget {budget} is below the {ABLATION_COMPOSITE_REPLICAS}-replica ladder")
    if len(copied) != ABLATION_COMPOSITE_REPLICAS:
        copied = interpolate_score_ladder(copied, ABLATION_COMPOSITE_REPLICAS)
    copied[0]["n_walkers"] = budget - ABLATION_COMPOSITE_HOT_REPLICAS
    for row in copied[1:]:
        row.pop("n_walkers", None)
    return copied


def observation_steps_for_ladder(n_replicas: int) -> int:
    """Composite observation window, about linear in the number of replicas."""
    return max(OBS_STEPS_BASE, int(round(OBS_STEPS_BASE * n_replicas / OBS_STEPS_BASE_REPLICAS)))


def temp_max_for_replica(idx: int, n_replicas: int) -> float:
    """Linear TEMP_MAX (K), 350 K on the first multithermal replica to 400 K on the last."""
    span = max(1, n_replicas - 1 - MULTITHERMAL_START)
    frac = (idx - MULTITHERMAL_START) / span
    return round(TEMP_MAX_LO + frac * (TEMP_MAX_HI - TEMP_MAX_LO), 2)


def strip_composite_params(params: Mapping[str, Any]) -> dict[str, Any]:
    """Drop the settings only a composite bias reads."""
    return {key: value for key, value in params.items() if key not in COMPOSITE_ONLY_PARAM_KEYS}


def dump_cvs_for_boltz_target(target: str, source_doc: Mapping[str, Any]) -> list[str]:
    """Recorded CVs: the six ligand CVs on MAP2K1 and p38alpha, the template's list elsewhere."""
    if target in BOLTZ_LIGAND_TARGETS:
        return list(GROUND_TRUTH_CVS[target]["dump_cvs"])
    fes = (source_doc.get("study") or {}).get("fes") or {}
    return [str(name) for name in fes["dump_cvs"]]


def apply_ground_truth_cvs(doc: dict[str, Any], *, target: str) -> dict[str, Any]:
    """Point a target's RMSD CVs at the deposited structure (:data:`GROUND_TRUTH_CVS`)."""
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
        study["reference_states"] = {state: dict(ref) for state, ref in spec["reference_states"].items()}
    return doc


def load_measured_sigma_table(path: Path) -> dict[str, Any]:
    """Per-target kernel widths and boxes of the independent-generation cells (``derived_sigma0.json``)."""
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    targets = payload.get("targets") if isinstance(payload, dict) else None
    return dict(targets or payload)


def _as_float_list(value: Any, *, n: int) -> list[float]:
    out = [float(v) for v in value] if isinstance(value, (list, tuple)) else [float(value)]
    if not out:
        out = [0.12]
    while len(out) < n:
        out.append(out[-1])
    return out[:n]


def apply_opes_bandwidth_overlay(doc: dict[str, Any], *, measured: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Adaptive OPES kernel widths with ``sigma_min`` at a fifth of the measured width; recorded grids from it."""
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
        params["adaptive_sigma_stride"] = max(1, int(ADAPTIVE_SIGMA_STRIDE_PACE_MULT * pace))
        if numeric is not None:
            params["sigma_min"] = [SIGMA_MIN_FRAC_OF_SIGMA0 * s for s in numeric[:2]]
        params.pop("sigma_max", None)
        bias["params"] = params
        doc["bias"] = bias
    return doc


def _retune_model_fes_profiles(fes: dict[str, Any], measured: Mapping[str, Any]) -> None:
    g_min, g_max, n_bins, sigma0 = (measured.get(k) for k in ("grid_min", "grid_max", "n_bins", "sigma0"))
    if g_min is None or g_max is None or n_bins is None or sigma0 is None:
        return
    gmin = _as_float_list(g_min, n=2)
    gmax = _as_float_list(g_max, n=2)
    nb = [int(v) for v in _as_float_list(n_bins, n=2)]
    sig = _as_float_list(sigma0, n=2)
    dump_cvs = [str(v) for v in fes.get("dump_cvs") or []]
    for prof in fes.get("model_fes", {}).get("profiles_1d") or []:
        cv = str(prof.get("cv") or "")
        idx = min(dump_cvs.index(cv) if cv in dump_cvs else 0, 1)
        prof["grid_min"] = gmin[idx]
        prof["grid_max"] = gmax[idx]
        prof["n_bins"] = nb[idx]
        prof["sigma"] = sig[idx]
    for prof in fes.get("model_fes", {}).get("profiles_2d") or []:
        prof["grid_min"] = list(gmin)
        prof["grid_max"] = list(gmax)
        prof["n_bins"] = list(nb)
        prof["sigma"] = list(sig)


def apply_pure_pcn_moves(doc: dict[str, Any]) -> dict[str, Any]:
    """Shooting moves of the paper: pCN suffix moves (rho 0.8, fixed frames, shared k) from EDM shooting points."""
    study = doc.setdefault("study", {})
    study["reshuffle_prob"] = 0.0
    study["pcn_prob"] = 1.0
    study["move_schedule"] = "composed"
    study["shoot_index_mode"] = ABLATION_SHOOT_INDEX_MODE
    study["shoot_p_zero"] = 0.0
    study["independent_shoot_index"] = False
    study["pcn"] = {"rho": ABLATION_PCN_RHO, "full_seed": False, "augmentation": "keep"}
    return doc


def apply_ablation_overlays(
    doc: dict[str, Any], *, dump_cvs: Sequence[str] | None = None, measured: Mapping[str, Any] | None = None,
    target: str | None = None,
) -> dict[str, Any]:
    """The settings every Boltz-2 cell of the matrix shares (Algorithm 18, 200 steps, 3 recycles, checkpoints)."""
    rollout = doc.setdefault("rollout", {})
    system = doc.setdefault("system", {})
    rollout["integrator"] = ABLATION_INTEGRATOR
    rollout["n_sde_steps"] = BOLTZ_SDE_STEPS
    rollout["recycling_steps"] = BOLTZ_RECYCLING_STEPS
    system["diffusion_steps"] = BOLTZ_SDE_STEPS
    system["recycling_steps"] = BOLTZ_RECYCLING_STEPS
    adjoint = doc.get("adjoint_sde")
    if isinstance(adjoint, dict):
        adjoint["schedule_power"] = ABLATION_AF3_SCHEDULE_POWER
    study = doc.setdefault("study", {})
    study["checkpoint"] = {
        "enabled": True, "interval_rounds": CHECKPOINT_INTERVAL_ROUNDS, "keep_last": CHECKPOINT_KEEP_LAST,
        "resume": "auto", "exact": True,
    }
    study["structure_dump"] = {
        "interval_rounds": STRUCTURE_DUMP_INTERVAL_ROUNDS, "scope": "all_walkers", "formats": ["npz", "mmcif"],
    }
    study["occupancy_freeze"] = dict(MEK1_OCCUPANCY_FREEZE)
    fes = study.setdefault("fes", {})
    fes["estimators"] = list(FES_ESTIMATORS)
    if dump_cvs is not None:
        fes["dump_cvs"] = list(dump_cvs)
    if target is not None:
        apply_ground_truth_cvs(doc, target=target)
    bias_method = str((doc.get("bias") or {}).get("method") or "")
    if bias_method in OPES_BIAS_METHODS:
        apply_pure_pcn_moves(doc)
        doc["bias"].setdefault("params", {})["biasfactor"] = BOLTZ_OPES_BIASFACTOR
        params = doc["bias"].setdefault("params", {})
        kernel = str(params.get("kernel_method") or bias_method)
        if target in OPES_BARRIER:
            params["barrier"] = OPES_BARRIER[target]
        if target in OPES_EXPLORE_BARRIER and kernel == "opes_explore":
            params["barrier"] = OPES_EXPLORE_BARRIER[target]
    apply_opes_bandwidth_overlay(doc, measured=measured)
    return doc


def apply_single_replica_opes(doc: dict[str, Any], *, method: str, n_walkers: int = ABLATION_N_WALKERS) -> dict[str, Any]:
    """One untempered group of ``n_walkers`` walkers sharing one bias."""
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
    doc["replicas"] = {
        "mode": "mw", "bias_sharing": "global", "exchange_interval": 0,
        "configs": [{"kbt": float(kbt), "score_scale": 1.0, "n_walkers": int(n_walkers)}],
    }
    apply_pure_pcn_moves(doc)
    return doc


def apply_iid_arm(doc: dict[str, Any], *, n_walkers: int = ABLATION_N_WALKERS) -> dict[str, Any]:
    """Independent generation: no bias, every path drawn anew in every round."""
    apply_single_replica_opes(doc, method=NO_BIAS_METHOD, n_walkers=n_walkers)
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
    """Composite bias on an expanded ladder: local kernels per replica, multithermal from replica 4 on."""
    replicas = doc.setdefault("replicas", {})
    configs = [dict(row) for row in (replicas.get("configs") or [])]
    n_replicas = len(configs)
    if n_replicas < 2:
        raise ValueError(f"a composite ladder needs at least 2 replicas, got {n_replicas}")
    bias = dict(doc.get("bias") or {})
    params = strip_composite_params(dict(bias.get("params") or {}))
    params["kernel_method"] = str(kernel_method)
    params["observation_steps"] = observation_steps_for_ladder(n_replicas)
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
            row["multithermal_temp_max"] = float(temp_max_for_replica(idx, n_replicas))
        else:
            row.pop("multithermal_temp_max", None)
    kept = {key: value for key, value in replicas.items() if key not in {"preset", "mode", "bias_sharing", "configs"}}
    doc["replicas"] = {"preset": "score", "mode": "mw", "bias_sharing": "per_group", **kept, "configs": configs}
    study = doc.setdefault("study", {})
    fes = study.setdefault("fes", {})
    fes.setdefault("model_fes", {})["tempering_mode"] = "score"
    apply_pure_pcn_moves(doc)
    return doc


# ------------------------------------------------------------------------------------------- tilt ladders
#: Walkers of a composite cell with a tilt ladder.
TILT_TOTAL_WALKERS = 148


def replicas_for_shift(quadratic: float, *, shift: float, target_kl: float = 1.0) -> int:
    """Replicas needed to reach the drift shift ``shift`` at ``target_kl`` nats between neighbours.

    Neighbours whose shifts differ by ``ds`` differ in KL by ``0.5 ds^2 Q``, with ``Q`` the path quadratic of the
    tilt direction. ``rungs_for_shift`` of the working repository's thermometry module.
    """
    if quadratic <= 0.0:
        raise ValueError(f"quadratic must be positive; got {quadratic}")
    if target_kl <= 0.0:
        raise ValueError(f"target_kl must be positive; got {target_kl}")
    span = abs(float(shift))
    if span <= 0.0:
        return 1
    spacing = math.sqrt(2.0 * float(target_kl) / float(quadratic))
    return 1 + math.ceil(span / spacing - 1e-12)


def fit_q_per_dof(plan: Mapping[str, Any], dof_by_target: Mapping[str, float]) -> float:
    """Mean of ``Q / dof`` over the pilot targets of ``ladder_plan.json``."""
    ratios = [
        float(rec["quadratic"]) / float(dof_by_target[target])
        for target, rec in plan["targets"].items()
        if target in dof_by_target and rec.get("quadratic")
    ]
    if not ratios:
        raise ValueError("the ladder plan holds no pilot target with a path quadratic")
    return sum(ratios) / len(ratios)


def ladder_shifts(*, q_per_dof: float, dof: float, shift_max: float, target_kl: float) -> list[float]:
    """Evenly spaced shifts from 0 to ``shift_max``, as many as :func:`replicas_for_shift` asks."""
    n = replicas_for_shift(q_per_dof * dof, shift=shift_max, target_kl=target_kl)
    return [float(shift_max) * i / max(n - 1, 1) for i in range(n)]


def compose_tilt(
    source: Mapping[str, Any], shifts: list[float], *, kernel: str, total_walkers: int = TILT_TOTAL_WALKERS,
    name_suffix: str = "tilt",
) -> dict[str, Any]:
    """A composite cell on a tilt ladder: shifts as ``score_scale = 1 + s``, one walker per tempered replica."""
    n = len(shifts)
    base_walkers = total_walkers - (n - 1)
    if base_walkers < 1:
        raise ValueError(f"{n} replicas leave no walkers for the base group of {total_walkers}")
    doc = copy.deepcopy(dict(source))
    src_configs = (doc.get("replicas") or {}).get("configs") or []
    kbt = float(src_configs[0].get("kbt")) if src_configs else float(doc["bias"]["kbt"])
    configs: list[dict[str, Any]] = []
    for i, s in enumerate(shifts):
        row: dict[str, Any] = {"kbt": kbt, "score_scale": round(1.0 + s, 8), "bias_scale": 1.0}
        if i == 0:
            row["n_walkers"] = int(base_walkers)
        configs.append(row)
    doc.setdefault("replicas", {})["configs"] = configs
    doc.setdefault("adjoint_sde", {})["tempering_direction"] = "prefix_velocity"
    doc["name"] = f"{doc.get('name', 'composite')}_{name_suffix}"
    return stamp_composite_ladder(doc, kernel_method=f"opes_{kernel}")


def check_tilt(doc: Mapping[str, Any], total: int = TILT_TOTAL_WALKERS) -> list[str]:
    """Structural problems of a composed tilt cell (empty when it is as intended)."""
    problems: list[str] = []
    walkers = total_walkers(doc["replicas"]["configs"])
    if walkers != total:
        problems.append(f"{walkers} walkers, expected {total}")
    if doc["bias"]["method"] != "opes_composite":
        problems.append(f"bias.method is {doc['bias']['method']}")
    if doc["replicas"].get("bias_sharing") != "per_group":
        problems.append("bias_sharing is not per_group")
    if doc["adjoint_sde"].get("tempering_direction") != "prefix_velocity":
        problems.append("tempering_direction is not prefix_velocity")
    if doc["rollout"].get("integrator") != "af3":
        problems.append("integrator is not af3")
    return problems


# ------------------------------------------------------------------------------------------------ writing
def write_campaign_yaml(path: Path, header: str, doc: Mapping[str, Any]) -> Path:
    """``header`` and a block-style YAML dump in insertion order (the writer of the matrix files)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        fh.write(header)
        yaml.safe_dump(dict(doc), fh, sort_keys=False, default_flow_style=False)
    return path


def write_plain_yaml(path: Path, header: str, doc: Mapping[str, Any]) -> Path:
    """``header`` and ``yaml.safe_dump(doc, sort_keys=False)`` (the writer of the later studies)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header + yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return path


def read_yaml(path: Path) -> dict[str, Any]:
    doc = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"{path} did not parse to a mapping")
    return doc
