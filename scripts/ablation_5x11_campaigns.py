"""Shared builders for the 5-method × 11-target ablation campaign YAMLs.

The historical composite / transfer-ladder generators keep writing their
original files. This module only builds the 55 cells under
``data/campaigns/studies/ablation_5x11/``. Ladders are interpolated, never
hand-edited.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from ablation_matrix import METHOD_YAML_SUFFIX, TARGET_SLUGS, decode_pair
from tps_cofolding.physics.bias.factory import NO_BIAS_METHOD

ABLATION_N_WALKERS = 148
ABLATION_R0_WALKERS = 10
ABLATION_COMPOSITE_RUNGS = ABLATION_N_WALKERS - ABLATION_R0_WALKERS + 1
BOLTZ_SDE_STEPS = 64
OF3P_SDE_STEPS = 200
CHECKPOINT_INTERVAL_ROUNDS = 250
CHECKPOINT_KEEP_LAST = 12
STRUCTURE_DUMP_INTERVAL_ROUNDS = 250
FES_ESTIMATORS = ["per_replica", "opes", "mbar"]
BOLTZ_LIGAND_TARGETS = frozenset({"mek1", "1a9u"})
BOLTZ_LIGAND_DUMP_CVS = (
    "ligand_rmsd",
    "ligand_pocket_dist",
    "ligand_contacts",
    "rmsd_to_bound",
    "ligand_theta",
    "ligand_phi",
)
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
        return list(BOLTZ_LIGAND_DUMP_CVS)
    fes = (source_doc.get("study") or {}).get("fes") or {}
    return [str(name) for name in fes["dump_cvs"]]


def apply_ablation_overlays(
    doc: dict[str, Any],
    *,
    family: str,
    dump_cvs: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Stamp the campaign-wide ablation knobs onto an in-memory YAML mapping.

    Parameters
    ----------
    doc
        Campaign mapping, mutated in place and returned.
    family
        ``"boltz"`` (stochastic Heun, 64 steps) or ``"of3p"`` (reverse-SDE
        Euler, 200 steps).
    dump_cvs
        Optional replacement for ``study.fes.dump_cvs``.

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
        rollout["integrator"] = "stochastic_heun"
        rollout["n_sde_steps"] = BOLTZ_SDE_STEPS
        system["diffusion_steps"] = BOLTZ_SDE_STEPS
    elif family == "of3p":
        rollout["integrator"] = "reverse_sde_euler"
        rollout["n_sde_steps"] = OF3P_SDE_STEPS
        system["diffusion_steps"] = OF3P_SDE_STEPS
    else:
        raise ValueError(f"unknown ablation family {family!r}")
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
    return doc


def _single_rung_replicas(kbt: float) -> dict[str, Any]:
    return {
        "mode": "mw",
        "bias_sharing": "global",
        "exchange_interval": 0,
        "configs": [
            {"kbt": float(kbt), "score_scale": 1.0, "n_walkers": ABLATION_N_WALKERS},
        ],
    }


def apply_single_rung_opes(doc: dict[str, Any], *, method: str) -> dict[str, Any]:
    """Rewrite ``doc`` as one untempered MW group of 148 walkers.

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
    doc["replicas"] = _single_rung_replicas(kbt)
    study = doc.setdefault("study", {})
    study["move_schedule"] = "composed"
    return doc


def apply_iid_arm(doc: dict[str, Any]) -> dict[str, Any]:
    """Rewrite ``doc`` as the unbiased 148-walker reference arm.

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
    apply_single_rung_opes(doc, method=NO_BIAS_METHOD)
    bias = dict(doc["bias"])
    bias["method"] = NO_BIAS_METHOD
    bias["params"] = {}
    bias.pop("walls", None)
    doc["bias"] = bias
    study = doc.setdefault("study", {})
    study["reshuffle_prob"] = 1.0
    study["move_schedule"] = "composed"
    study["tube_prob"] = 0.0
    study["opes_steer_lambda"] = 0.0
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
    return doc


def write_campaign_yaml(path: Path, header: str, doc: Mapping[str, Any]) -> None:
    """Write ``header`` plus a deterministic YAML dump.

    Side effects
    ------------
    Creates parent directories and overwrites ``path``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        fh.write(header)
        yaml.safe_dump(dict(doc), fh, sort_keys=False, default_flow_style=False)


def ablation_header(generator: str, target: str, method: str, extra: str = "") -> str:
    """Comment block identifying a generated ablation cell."""
    lines = [
        f"# Auto-generated by {generator}\n",
        f"# Ablation 5x11 cell {target}/{method}. Regenerated; do not hand-edit.\n",
    ]
    if extra:
        lines.append(f"# {extra}\n")
    return "".join(lines)

