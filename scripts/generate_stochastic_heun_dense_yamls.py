#!/usr/bin/env python3
"""Build KL-spaced stochastic-Heun score ladders per Boltz-2 system class.

Score-tempering neighbour KL is ``0.5 (Δγ)^2 Q``. Q is class-dependent
(and ~1e5 under stochastic Heun, not the ~20 of the Heun PT24 jobs), so
each class gets its own ``γ_hot`` and rung count. Probe cells use a
fixed 5-rung sparse ladder; production cells use ``plan_score_ladder``.

Regenerate::

    pixi run python scripts/generate_stochastic_heun_dense_yamls.py
    pixi run python scripts/generate_stochastic_heun_dense_yamls.py --system chignolin
    pixi run python scripts/generate_stochastic_heun_dense_yamls.py --all
    pixi run python scripts/generate_stochastic_heun_dense_yamls.py --system cryptic --probe
    pixi run python scripts/generate_stochastic_heun_dense_yamls.py --system chignolin --oneopes-like
    pixi run python scripts/generate_stochastic_heun_dense_yamls.py --system cryptic --mw
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import yaml

from tps_cofolding.evaluation.tps.stochastic_heun_ladder import (
    kl_score_ladder_replica_block,
)
from tps_cofolding.evaluation.tps.tempering_ladder import (
    adjacent_score_rung_kl,
    plan_score_ladder,
)
from tps_cofolding.paths import repo_root

# Hot-end Q from outputs/local_mek1_route_a_hot48 step-50 CV dump.
DEFAULT_QUADRATIC = 3.0e5
DEFAULT_TARGET_KL = 1.0
DEFAULT_GAMMA_HOT = 0.45
KBT = 2.4943398
# OneOPES biomolecule recipe: slower Explore PACE than MetaD-style dumps so
# the system can relax between deposits. 100 MC rounds is 10x the old dense
# default and matches the stage-B kinase / MEK1 cells.
DEFAULT_EXPLORE_PACE = 100
PROBE_GAMMAS: tuple[float, ...] = (1.00, 0.85, 0.70, 0.55, 0.45)
DEFAULT_ONEOPES_LIKE_N_AUX = 1
DEFAULT_ONEOPES_LIKE_N_HOT = 8
DEFAULT_TERMINAL_RESHOOT_DGAMMA = 0.05
# MW cells: rung 0 carries this many walkers on one shared kernel; the hot rungs
# stay at one walker each with a kernel per rung.
DEFAULT_MW_BASE_WALKERS = 10
DEFAULT_MW_BIAS_SHARING = "per_group"
# Aux Explore layers (r1..rA) use dump CVs already computed on each class.
ONEOPES_LIKE_AUX_CVS: dict[str, tuple[str, ...]] = {
    "chignolin": ("rg",),
    "mek1": ("ligand_rmsd",),
    "cryptic": ("rg",),
    "1a9u": ("ligand_rmsd",),
    "kinase": ("rg",),
}
# Spectator dump CVs (not OPES bias). Spherical ligand COM orientation
# relative to the protein Cα COM; Nature Protocols distance×torsion analogue.
LIGAND_ORIENTATION_DUMP_CVS: tuple[str, ...] = ("ligand_theta", "ligand_phi")
LIGAND_ORIENTATION_SYSTEMS: frozenset[str] = frozenset({"mek1", "1a9u"})


@dataclass(frozen=True)
class SystemSpec:
    """One Boltz-2 prod campaign and the class-specific hotness prior."""

    key: str
    prod_yaml: str
    dense_yaml: str
    probe_yaml: str
    campaign_name: str
    probe_name: str
    explode_max: float
    default_gamma_hot: float
    default_quadratic: float


SYSTEM_SPECS: dict[str, SystemSpec] = {
    "chignolin": SystemSpec(
        key="chignolin",
        prod_yaml="oneopes_chignolin_score_tempering_prod.yaml",
        dense_yaml="oneopes_chignolin_stochastic_heun_dense.yaml",
        probe_yaml="oneopes_chignolin_stochastic_heun_probe.yaml",
        campaign_name="oneopes_chignolin_stochastic_heun_dense",
        probe_name="oneopes_chignolin_stochastic_heun_probe",
        explode_max=20.0,
        default_gamma_hot=0.85,
        default_quadratic=8.026e3,
    ),
    "mek1": SystemSpec(
        key="mek1",
        prod_yaml="oneopes_mek1_fzc_score_tempering_prod.yaml",
        dense_yaml="oneopes_mek1_fzc_stochastic_heun_dense.yaml",
        probe_yaml="oneopes_mek1_fzc_stochastic_heun_probe.yaml",
        campaign_name="oneopes_mek1_fzc_stochastic_heun_dense",
        probe_name="oneopes_mek1_fzc_stochastic_heun_probe",
        explode_max=5.0,
        default_gamma_hot=0.70,
        default_quadratic=4.171e5,
    ),
    "cryptic": SystemSpec(
        key="cryptic",
        prod_yaml="oneopes_cryptic_score_tempering_prod.yaml",
        dense_yaml="oneopes_cryptic_stochastic_heun_dense.yaml",
        probe_yaml="oneopes_cryptic_stochastic_heun_probe.yaml",
        campaign_name="oneopes_cryptic_stochastic_heun_dense",
        probe_name="oneopes_cryptic_stochastic_heun_probe",
        explode_max=2.5,
        default_gamma_hot=0.85,
        default_quadratic=2.811e5,
    ),
    "1a9u": SystemSpec(
        key="1a9u",
        prod_yaml="oneopes_mdd_1a9u_score_tempering_prod.yaml",
        dense_yaml="oneopes_mdd_1a9u_stochastic_heun_dense.yaml",
        probe_yaml="oneopes_mdd_1a9u_stochastic_heun_probe.yaml",
        campaign_name="oneopes_mdd_1a9u_stochastic_heun_dense",
        probe_name="oneopes_mdd_1a9u_stochastic_heun_probe",
        explode_max=2.5,
        default_gamma_hot=0.70,
        default_quadratic=4.171e5,
    ),
    "kinase": SystemSpec(
        key="kinase",
        prod_yaml="oneopes_kinase_dfg_score_tempering_prod.yaml",
        dense_yaml="oneopes_kinase_dfg_stochastic_heun_dense.yaml",
        probe_yaml="oneopes_kinase_dfg_stochastic_heun_probe.yaml",
        campaign_name="oneopes_kinase_dfg_stochastic_heun_dense",
        probe_name="oneopes_kinase_dfg_stochastic_heun_probe",
        explode_max=4.0,
        default_gamma_hot=0.85,
        default_quadratic=2.811e5,
    ),
}

# Backward-compatible aliases used by the original MEK1-only generator.
PROD_SCORE_YAML = SYSTEM_SPECS["mek1"].prod_yaml
DENSE_YAML_NAME = SYSTEM_SPECS["mek1"].dense_yaml

# Dense cryptic only: bias compactness, not a phantom holo RMSD basin.
# Live ``rg`` matches Boltz token coords (nm): native apo/holo are 2.155 / 2.264,
# not the 21.55 / 22.64 Å figures. Shared-V n200 dumps sat at 2.07–3.77.
# The old (12, 32) box was Å-scaled and produced 0% dump coverage.
# Prod templates keep (rmsd_to_apo, rmsd_to_holo); dump still records holo.
CRYPTIC_BIAS_CVS: tuple[str, ...] = ("rmsd_to_apo", "rg")
CRYPTIC_DUMP_CVS: tuple[str, ...] = ("rmsd_to_apo", "rg", "rmsd_to_holo")
CRYPTIC_RMSD_MAX = 2.5
CRYPTIC_RG_GRID: tuple[float, float] = (1.5, 5.0)
# Explore multiplies fixed SIGMA by sqrt(biasfactor). YAML widths are chosen
# so sigma_0 stays a small fraction of the occupied box (cryptic rg live
# span is ~1.4 nm; 0.50 * sqrt(10) covered the well and recursive merge
# left two fat Gaussians). Keep recursive_merge on.
CRYPTIC_RMSD_SIGMA = 0.15
CRYPTIC_RG_SIGMA = 0.08
CRYPTIC_RMSD_SIGMA_MIN = 0.05
CRYPTIC_RG_SIGMA_MIN = 0.04

# Ligand-contact CVs: same rule on the declared box after sqrt(biasfactor=8).
MEK1_CONTACT_SIGMA = 18.0
MEK1_CONTACT_SIGMA_MIN = 5.0
A9U_CONTACT_SIGMA = 5.0
A9U_CONTACT_SIGMA_MIN = 1.5
POCKET_PLDDT_BIAS_CVS = ("ligand_pocket_dist", "ligand_contacts", "pocket_plddt")
POCKET_PLDDT_SIGMA = 4.0
POCKET_PLDDT_SIGMA_MIN = 1.5
POCKET_PLDDT_GRID = (0.0, 100.0)
POCKET_DIST_SIGMA = 0.15
POCKET_DIST_SIGMA_MIN = 0.05
# Full late-path refresh (alpha 0). The 2D control uses 0.8; 0.7 was still
# too local on r0 (occupancy stuck at 0.10/0.15 through ~60 tube-only rounds).
POCKET_PLDDT_TUBE_ALPHA = 0.0
POCKET_PLDDT_PACE = 10
# ITRE / epoch-MBAR archive; matches the local launcher checkpoint interval.
POCKET_PLDDT_BIAS_EPOCH_STRIDE = 50


def _spec(system: str) -> SystemSpec:
    try:
        return SYSTEM_SPECS[system]
    except KeyError as exc:
        known = ", ".join(sorted(SYSTEM_SPECS))
        raise ValueError(f"unknown system {system!r}; expected one of: {known}") from exc


def dense_yaml_path(*, root: Path | None = None, system: str = "mek1") -> Path:
    base = root if root is not None else repo_root()
    return base / "data" / "campaigns" / "studies" / _spec(system).dense_yaml


def probe_yaml_path(*, root: Path | None = None, system: str = "mek1") -> Path:
    base = root if root is not None else repo_root()
    return base / "data" / "campaigns" / "studies" / _spec(system).probe_yaml


def oneopes_like_yaml_path(*, root: Path | None = None, system: str = "mek1") -> Path:
    base = root if root is not None else repo_root()
    name = _spec(system).dense_yaml.replace("_dense.yaml", "_oneopes_like.yaml")
    return base / "data" / "campaigns" / "studies" / name


def mw_yaml_path(
    *,
    root: Path | None = None,
    system: str = "cryptic",
    base_walkers: int = DEFAULT_MW_BASE_WALKERS,
) -> Path:
    base = root if root is not None else repo_root()
    name = _spec(system).dense_yaml.replace(
        "_stochastic_heun_dense.yaml", f"_mw_r0x{int(base_walkers)}.yaml",
    )
    return base / "data" / "campaigns" / "studies" / name


DEFAULT_REGROW = {
    "mode": "guided",
    "interval": 1,
    "pair_schedule": "staggered_neighbor",
    "regrow_pair_batch": 12,
    "guide_lambda_cold": 0.05,
    "guide_lambda_hot": 0.0,
    "guide_sigma_window": [0.25, 0.85],
    "import_cv_tol": 0.25,
}

DEFAULT_TUBE_REGROW_TEST = {
    # One chunk for MEK1 staggered regrow (~69 pairs → 138 rows under pad=148).
    "regrow_pair_batch": 70,
    "tube": {
        "schedule": "sigma_aware",
        "alpha": 0.8,
        "K": 0.5,
        "sigma_max": 1.0,
        "sigma_min": 0.032,
        "schedule_power": 2.0,
    },
}


def tube_regrow_test_yaml_path(*, root: Path | None = None, system: str = "mek1") -> Path:
    base = root if root is not None else repo_root()
    name = _spec(system).campaign_name.replace(
        "_stochastic_heun_dense", "_tube_regrow_test",
    )
    return base / "data" / "campaigns" / "studies" / f"{name}.yaml"


def tube_mw_exchange_test_yaml_path(*, root: Path | None = None, system: str = "mek1") -> Path:
    base = root if root is not None else repo_root()
    name = _spec(system).campaign_name.replace(
        "_stochastic_heun_dense", "_tube_mw_exchange_test",
    )
    return base / "data" / "campaigns" / "studies" / f"{name}.yaml"


def tube_mw_pocket_plddt_yaml_path(*, root: Path | None = None, system: str = "mek1") -> Path:
    base = root if root is not None else repo_root()
    name = _spec(system).campaign_name.replace(
        "_stochastic_heun_dense", "_tube_mw_pocket_plddt",
    )
    return base / "data" / "campaigns" / "studies" / f"{name}.yaml"


def _derive_tube_local_test_common(
    dense: dict[str, Any],
    *,
    system: str,
    campaign_suffix: str,
    base_walkers: int,
) -> dict[str, Any]:
    n_base = int(base_walkers)
    if n_base < 1:
        raise ValueError(f"base_walkers must be >= 1; got {base_walkers}")
    spec = _spec(system)
    out = copy.deepcopy(dense)
    out["name"] = spec.campaign_name.replace("_stochastic_heun_dense", campaign_suffix)

    system_cfg = dict(out.get("system") or {})
    system_cfg["boltz_inference_dtype"] = "bfloat16"
    out["system"] = system_cfg

    study = dict(out.get("study") or {})
    study["reshuffle_prob"] = 0.0
    study["tube_prob"] = 1.0
    study["shoot_min_frac"] = 0.0
    # Unsteered default. Opt-in FKC cells set study.opes_steer_lambda > 0
    # in dedicated YAMLs (e.g. *_tube_mw_opes_steer, *_metad_steer).
    study["opes_steer_lambda"] = 0.0
    study["tube"] = dict(DEFAULT_TUBE_REGROW_TEST["tube"])
    checkpoint = dict(study.get("checkpoint") or {})
    checkpoint.setdefault("interval_rounds", 100)
    checkpoint.setdefault("keep_last", 8)
    study["checkpoint"] = checkpoint
    fes = dict(study.get("fes") or {})
    model_fes = dict(fes.get("model_fes") or {})
    model_fes["tempering_mode"] = "mw"
    fes["model_fes"] = model_fes
    fes.setdefault("estimators", ["per_replica", "mbar"])
    study["fes"] = fes
    out["study"] = study

    replicas = dict(out.get("replicas") or {})
    replicas["mode"] = "mw"
    configs = [dict(cfg) for cfg in replicas.get("configs") or []]
    if not configs:
        raise ValueError("dense campaign has no replicas.configs to convert")
    configs[0]["n_walkers"] = n_base
    replicas["configs"] = configs
    out["replicas"] = replicas

    bias = dict(out.get("bias") or {})
    params = dict(bias.get("params") or {})
    params.pop("local_explore", None)
    params["deposit_weight_mode"] = "vanilla"
    bias["params"] = params
    bias["pace"] = 50
    out["bias"] = bias
    return out


def derive_tube_regrow_test_campaign(
    dense: dict[str, Any],
    *,
    system: str,
    regrow_pair_batch: int = DEFAULT_TUBE_REGROW_TEST["regrow_pair_batch"],
    base_walkers: int = DEFAULT_MW_BASE_WALKERS,
) -> dict[str, Any]:
    """MW r0×N + tube-only local moves + staggered guided regrow; no PT or shoot."""
    out = _derive_tube_local_test_common(
        dense,
        system=system,
        campaign_suffix="_tube_regrow_test",
        base_walkers=base_walkers,
    )
    replicas = dict(out.get("replicas") or {})
    replicas["bias_sharing"] = "per_group"
    replicas["exchange_interval"] = 0
    block = dict(DEFAULT_REGROW)
    block["regrow_pair_batch"] = int(regrow_pair_batch)
    block.setdefault("pair_schedule", "staggered_neighbor")
    replicas["regrow_exchange"] = block
    out["replicas"] = replicas
    return out


def derive_tube_mw_exchange_test_campaign(
    dense: dict[str, Any],
    *,
    system: str,
    base_walkers: int = DEFAULT_MW_BASE_WALKERS,
    bias_sharing: str = DEFAULT_MW_BIAS_SHARING,
) -> dict[str, Any]:
    """MW r0×N + tube-only local moves + production MW exchange; no regrow or shoot."""
    if bias_sharing not in ("per_group", "global"):
        raise ValueError(
            f"bias_sharing must be 'per_group' or 'global'; got {bias_sharing!r}",
        )
    out = _derive_tube_local_test_common(
        dense,
        system=system,
        campaign_suffix="_tube_mw_exchange_test",
        base_walkers=base_walkers,
    )
    replicas = dict(out.get("replicas") or {})
    replicas["bias_sharing"] = str(bias_sharing)
    replicas["exchange_interval"] = 1
    replicas.pop("regrow_exchange", None)
    out["replicas"] = replicas
    return out


def derive_tube_mw_pocket_plddt_campaign(
    dense: dict[str, Any],
    *,
    system: str,
    base_walkers: int = DEFAULT_MW_BASE_WALKERS,
    bias_sharing: str = DEFAULT_MW_BIAS_SHARING,
) -> dict[str, Any]:
    """Tube MW + exchange with 3D bias: pocket dist, contacts, pocket pLDDT."""
    out = derive_tube_mw_exchange_test_campaign(
        dense,
        system=system,
        base_walkers=base_walkers,
        bias_sharing=bias_sharing,
    )
    spec = _spec(system)
    out["name"] = spec.campaign_name.replace(
        "_stochastic_heun_dense",
        "_tube_mw_pocket_plddt",
    )
    contact_sigma = MEK1_CONTACT_SIGMA if spec.key == "mek1" else A9U_CONTACT_SIGMA
    contact_sigma_min = (
        MEK1_CONTACT_SIGMA_MIN if spec.key == "mek1" else A9U_CONTACT_SIGMA_MIN
    )
    contact_max = 650.0 if spec.key == "mek1" else 160.0
    dist_max = float(spec.explode_max)
    plddt_lo, plddt_hi = POCKET_PLDDT_GRID

    bias = dict(out.get("bias") or {})
    params = dict(bias.get("params") or {})
    bias["cvs"] = list(POCKET_PLDDT_BIAS_CVS)
    params["sigma"] = [POCKET_DIST_SIGMA, float(contact_sigma), POCKET_PLDDT_SIGMA]
    params["sigma_min"] = [
        POCKET_DIST_SIGMA_MIN,
        float(contact_sigma_min),
        POCKET_PLDDT_SIGMA_MIN,
    ]
    bias["params"] = params
    out["bias"] = bias

    study = dict(out.get("study") or {})
    fes = dict(study.get("fes") or {})
    dump = list(fes.get("dump_cvs") or [])
    leading = list(POCKET_PLDDT_BIAS_CVS)
    extras = [c for c in dump if c not in leading]
    for extra in ("ligand_rmsd", "rmsd_to_bound", *LIGAND_ORIENTATION_DUMP_CVS):
        if extra not in extras and extra not in leading:
            extras.append(extra)
    if spec.key != "mek1":
        extras = [c for c in extras if c != "rmsd_to_bound"]
    fes["reweight_cv"] = "ligand_pocket_dist"
    fes["cv_names"] = list(leading)
    fes["dump_cvs"] = leading + extras
    fes["dump_grid_min"] = [0.0, 0.0]
    fes["dump_grid_max"] = [dist_max, contact_max]
    fes["dump_n_bins"] = [80, 80]
    fes["dump_sigma"] = [POCKET_DIST_SIGMA, float(contact_sigma)]
    fes["grid_min"] = 0.0
    fes["grid_max"] = dist_max
    model_fes = dict(fes.get("model_fes") or {})
    model_fes["tempering_mode"] = "mw"
    model_fes["profiles_1d"] = [
        {
            "cv": "ligand_pocket_dist",
            "grid_min": 0.0,
            "grid_max": dist_max,
            "n_bins": 100,
            "sigma": POCKET_DIST_SIGMA,
        },
        {
            "cv": "ligand_contacts",
            "grid_min": 0.0,
            "grid_max": contact_max,
            "n_bins": 80,
            "sigma": float(contact_sigma),
        },
        {
            "cv": "pocket_plddt",
            "grid_min": plddt_lo,
            "grid_max": plddt_hi,
            "n_bins": 80,
            "sigma": POCKET_PLDDT_SIGMA,
        },
    ]
    model_fes["profiles_2d"] = [
        {
            "cvs": ["ligand_pocket_dist", "ligand_contacts"],
            "grid_min": [0.0, 0.0],
            "grid_max": [dist_max, contact_max],
            "n_bins": [80, 80],
            "sigma": [POCKET_DIST_SIGMA, float(contact_sigma)],
            "label": "distance_contacts",
        },
        {
            "cvs": ["ligand_pocket_dist", "pocket_plddt"],
            "grid_min": [0.0, plddt_lo],
            "grid_max": [dist_max, plddt_hi],
            "n_bins": [80, 80],
            "sigma": [POCKET_DIST_SIGMA, POCKET_PLDDT_SIGMA],
            "label": "distance_plddt",
        },
        {
            "cvs": ["ligand_contacts", "pocket_plddt"],
            "grid_min": [0.0, plddt_lo],
            "grid_max": [contact_max, plddt_hi],
            "n_bins": [80, 80],
            "sigma": [float(contact_sigma), POCKET_PLDDT_SIGMA],
            "label": "contacts_plddt",
        },
    ]
    fes["model_fes"] = model_fes
    fes["bias_epoch_stride"] = int(POCKET_PLDDT_BIAS_EPOCH_STRIDE)
    study["fes"] = fes
    tube = dict(study.get("tube") or DEFAULT_TUBE_REGROW_TEST["tube"])
    tube["alpha"] = float(POCKET_PLDDT_TUBE_ALPHA)
    study["tube"] = tube
    out["study"] = study
    bias = dict(out.get("bias") or {})
    bias["pace"] = int(POCKET_PLDDT_PACE)
    out["bias"] = bias
    if spec.key in LIGAND_ORIENTATION_SYSTEMS:
        out = _ensure_ligand_orientation_dump_cvs(out)
    return out


def apply_regrow_exchange(
    campaign: dict[str, Any],
    *,
    mode: str = "guided",
    guide_lambda_cold: float = 0.05,
    guide_lambda_hot: float = 0.0,
) -> dict[str, Any]:
    """Attach a ``replicas.regrow_exchange`` block; neighbour swap is unchanged."""
    replicas = dict(campaign.get("replicas") or {})
    block = dict(DEFAULT_REGROW)
    block["mode"] = str(mode)
    block["guide_lambda_cold"] = float(guide_lambda_cold)
    block["guide_lambda_hot"] = float(guide_lambda_hot)
    replicas["regrow_exchange"] = block
    campaign["replicas"] = replicas
    return campaign


def apply_deposit_weight_mode(campaign: dict[str, Any], mode: str) -> dict[str, Any]:
    """Set ``bias.params.deposit_weight_mode``; weighted cells also dual FES estimators."""
    out = copy.deepcopy(campaign)
    bias = dict(out.get("bias") or {})
    params = dict(bias.get("params") or {})
    params["deposit_weight_mode"] = str(mode)
    bias["params"] = params
    out["bias"] = bias
    if str(mode) in ("mbar_live", "path_weight"):
        study = dict(out.get("study") or {})
        fes = dict(study.get("fes") or {})
        if "estimators" not in fes:
            fes["estimators"] = ["per_replica", "mbar"]
        study["fes"] = fes
        out["study"] = study
        suffix = f"_{mode}"
        name = str(out.get("name") or "")
        if name and not name.endswith(suffix):
            out["name"] = f"{name}{suffix}"
    return out


def _deposit_mode_suffix(mode: str) -> str:
    return "" if mode == "vanilla" else f"_{mode}"


def write_deposit_weight_siblings(
    base_campaign: dict[str, Any],
    dest: Path,
    spec: SystemSpec,
    *,
    deposit_weight_modes: Sequence[str],
    quadratic: float,
    target_kl: float,
    probe: bool,
    extra_note: str = "",
) -> None:
    """Emit regrow (or dense) variants differing only in deposit_weight_mode."""
    for mode in deposit_weight_modes:
        mode = str(mode).strip().lower()
        if mode not in ("vanilla", "path_weight", "mbar_live"):
            raise ValueError(f"unsupported deposit_weight_mode {mode!r}")
        if mode == "vanilla":
            continue
        variant = apply_deposit_weight_mode(base_campaign, mode)
        out_path = dest.with_name(
            f"{dest.stem}{_deposit_mode_suffix(mode)}{dest.suffix}",
        )
        note = extra_note + f"# deposit_weight_mode: {mode}\n"
        _write(
            out_path,
            variant,
            spec,
            quadratic=quadratic,
            target_kl=target_kl,
            probe=probe,
            extra_note=note,
        )


def apply_uncapped_explore(campaign: dict[str, Any]) -> dict[str, Any]:
    """Shared-V sibling with ``max_bias_height_kbt`` removed."""
    out = copy.deepcopy(campaign)
    name = str(out.get("name") or "")
    if name.endswith("_explore"):
        pass
    elif name.endswith("_local_explore"):
        out["name"] = name[: -len("_local_explore")] + "_explore"
    else:
        out["name"] = f"{name}_explore"
    bias = dict(out.get("bias") or {})
    params = dict(bias.get("params") or {})
    params.pop("max_bias_height_kbt", None)
    bias["params"] = params
    out["bias"] = bias
    return out


def apply_local_explore(campaign: dict[str, Any]) -> dict[str, Any]:
    """Per-replica Explore sibling. Hill cap retained; no aux CV; no terminal-reshoot."""
    out = copy.deepcopy(campaign)
    name = str(out.get("name") or "")
    if name.endswith("_explore") and not name.endswith("_local_explore"):
        name = name[: -len("_explore")]
    if not name.endswith("_local_explore"):
        out["name"] = f"{name}_local_explore"
    bias = dict(out.get("bias") or {})
    params = dict(bias.get("params") or {})
    params["local_explore"] = True
    bias["params"] = params
    out["bias"] = bias
    replicas = dict(out.get("replicas") or {})
    replicas.pop("regrow_exchange", None)
    out["replicas"] = replicas
    return out


def _replica_block_from_gammas(gammas: Sequence[float]) -> dict[str, Any]:
    return {
        "mode": "score_tempering",
        "exchange_interval": 1,
        "configs": [
            {
                "kbt": KBT,
                "score_scale": round(float(g), 6),
                "bias_scale": 1.0,
            }
            for g in gammas
        ],
    }


def _apply_stochastic_heun_study(
    campaign: dict[str, Any],
    *,
    name: str,
) -> dict[str, Any]:
    campaign["name"] = name
    rollout = dict(campaign.get("rollout") or {})
    rollout["integrator"] = "stochastic_heun"
    campaign["rollout"] = rollout

    adjoint = dict(campaign.get("adjoint_sde") or {})
    adjoint["schedule_power"] = 0.0
    campaign["adjoint_sde"] = adjoint

    study = dict(campaign.get("study") or {})
    study.setdefault("move_schedule", "mixture")
    study.setdefault("deposit_timing", "end_of_round")
    checkpoint = dict(study.get("checkpoint") or {})
    checkpoint.setdefault("enabled", True)
    checkpoint.setdefault("interval_rounds", 200)
    checkpoint.setdefault("keep_last", 8)
    checkpoint.setdefault("resume", "auto")
    checkpoint.setdefault("exact", True)
    study["checkpoint"] = checkpoint
    study.setdefault("collect_replica0_interval", 1)
    fes = dict(study.get("fes") or {})
    model_fes = dict(fes.get("model_fes") or {})
    model_fes["tempering_mode"] = "score_tempering"
    fes["model_fes"] = model_fes
    study["fes"] = fes
    campaign["study"] = study
    return campaign


def _ensure_ligand_orientation_dump_cvs(campaign: dict[str, Any]) -> dict[str, Any]:
    """Append ligand θ/φ dump CVs and 1D model-FES profiles when missing."""
    study = dict(campaign.get("study") or {})
    fes = dict(study.get("fes") or {})
    dump = list(fes.get("dump_cvs") or [])
    for cv in LIGAND_ORIENTATION_DUMP_CVS:
        if cv not in dump:
            dump.append(cv)
    fes["dump_cvs"] = dump
    model_fes = dict(fes.get("model_fes") or {})
    profiles_1d = [dict(p) for p in (model_fes.get("profiles_1d") or [])]
    have = {str(p.get("cv")) for p in profiles_1d}
    extras = (
        {
            "cv": "ligand_theta",
            "grid_min": 0.0,
            "grid_max": 3.1416,
            "n_bins": 72,
            "sigma": 0.08,
        },
        {
            "cv": "ligand_phi",
            "grid_min": -3.1416,
            "grid_max": 3.1416,
            "n_bins": 72,
            "sigma": 0.25,
            "period": 6.2832,
        },
    )
    for prof in extras:
        if str(prof["cv"]) not in have:
            profiles_1d.append(dict(prof))
    if profiles_1d:
        model_fes["profiles_1d"] = profiles_1d
    fes["model_fes"] = model_fes
    study["fes"] = fes
    campaign["study"] = study
    return campaign


def _apply_cryptic_rmsd_rg_bias(campaign: dict[str, Any]) -> dict[str, Any]:
    """Bias ``(rmsd_to_apo, rg)``; keep ``rmsd_to_holo`` as a spectator dump CV.

    A true holo cryptic-pocket state needs a retrained sampler (ConforNet).
    The dense cell therefore explores compactness on the apo-RMSD corridor
    and only records holo RMSD for diagnostics.
    """
    bias = dict(campaign.get("bias") or {})
    params = dict(bias.get("params") or {})
    bias["cvs"] = list(CRYPTIC_BIAS_CVS)
    params["sigma"] = [CRYPTIC_RMSD_SIGMA, CRYPTIC_RG_SIGMA]
    params["sigma_min"] = [CRYPTIC_RMSD_SIGMA_MIN, CRYPTIC_RG_SIGMA_MIN]
    bias["params"] = params
    campaign["bias"] = bias

    study = dict(campaign.get("study") or {})
    fes = dict(study.get("fes") or {})
    fes["reweight_cv"] = "rmsd_to_apo"
    fes["cv_names"] = list(CRYPTIC_BIAS_CVS)
    fes["dump_cvs"] = list(CRYPTIC_DUMP_CVS)
    fes["dump_grid_min"] = [0.0, CRYPTIC_RG_GRID[0]]
    fes["dump_grid_max"] = [CRYPTIC_RMSD_MAX, CRYPTIC_RG_GRID[1]]
    fes["dump_n_bins"] = [80, 80]
    fes["dump_sigma"] = [CRYPTIC_RMSD_SIGMA, CRYPTIC_RG_SIGMA]
    fes["grid_min"] = 0.0
    fes["grid_max"] = CRYPTIC_RMSD_MAX
    model_fes = dict(fes.get("model_fes") or {})
    model_fes["profiles_1d"] = [
        {
            "cv": "rmsd_to_apo",
            "grid_min": 0.0,
            "grid_max": CRYPTIC_RMSD_MAX,
            "n_bins": 100,
            "sigma": CRYPTIC_RMSD_SIGMA,
        },
        {
            "cv": "rg",
            "grid_min": CRYPTIC_RG_GRID[0],
            "grid_max": CRYPTIC_RG_GRID[1],
            "n_bins": 100,
            "sigma": CRYPTIC_RG_SIGMA,
        },
        {
            "cv": "rmsd_to_holo",
            "grid_min": 0.0,
            "grid_max": CRYPTIC_RMSD_MAX,
            "n_bins": 100,
            "sigma": CRYPTIC_RMSD_SIGMA,
        },
    ]
    model_fes["profiles_2d"] = [
        {
            "cvs": ["rmsd_to_apo", "rg"],
            "grid_min": [0.0, CRYPTIC_RG_GRID[0]],
            "grid_max": [CRYPTIC_RMSD_MAX, CRYPTIC_RG_GRID[1]],
            "n_bins": [80, 80],
            "sigma": [CRYPTIC_RMSD_SIGMA, CRYPTIC_RG_SIGMA],
            "label": "apo_rg_plane",
        },
        {
            "cvs": ["rmsd_to_apo", "rmsd_to_holo"],
            "grid_min": [0.0, 0.0],
            "grid_max": [CRYPTIC_RMSD_MAX, CRYPTIC_RMSD_MAX],
            "n_bins": [80, 80],
            "sigma": [CRYPTIC_RMSD_SIGMA, CRYPTIC_RMSD_SIGMA],
            "label": "apo_holo_spectator",
        },
    ]
    fes["model_fes"] = model_fes
    study["fes"] = fes
    campaign["study"] = study
    return campaign


def _apply_fixed_kernel_sigma(
    campaign: dict[str, Any],
    *,
    sigma: Sequence[float],
    sigma_min: Sequence[float],
) -> dict[str, Any]:
    """Set OPES SIGMA / SIGMA_MIN and keep dump-grid bandwidths aligned."""
    widths = [float(x) for x in sigma]
    floors = [float(x) for x in sigma_min]
    bias = dict(campaign.get("bias") or {})
    params = dict(bias.get("params") or {})
    params["sigma"] = list(widths)
    params["sigma_min"] = list(floors)
    bias["params"] = params
    campaign["bias"] = bias

    study = dict(campaign.get("study") or {})
    fes = dict(study.get("fes") or {})
    dump = list(fes.get("dump_sigma") or widths)
    fes["dump_sigma"] = widths + dump[len(widths) :]
    model_fes = dict(fes.get("model_fes") or {})
    profiles_1d = []
    for i, prof in enumerate(model_fes.get("profiles_1d") or []):
        item = dict(prof)
        if i < len(widths):
            item["sigma"] = widths[i]
        profiles_1d.append(item)
    if profiles_1d:
        model_fes["profiles_1d"] = profiles_1d
    profiles_2d = []
    for prof in model_fes.get("profiles_2d") or []:
        item = dict(prof)
        cvs = list(item.get("cvs") or [])
        if len(cvs) == len(widths):
            item["sigma"] = list(widths)
        profiles_2d.append(item)
    if profiles_2d:
        model_fes["profiles_2d"] = profiles_2d
    fes["model_fes"] = model_fes
    study["fes"] = fes
    campaign["study"] = study
    return campaign


def derive_dense_campaign(
    score_campaign: dict[str, Any],
    *,
    system: str = "mek1",
    quadratic: float | None = None,
    target_kl: float = DEFAULT_TARGET_KL,
    gamma_hot: float | None = None,
) -> dict[str, Any]:
    """Copy a prod score campaign onto a dense stochastic-Heun ladder."""
    spec = _spec(system)
    campaign = _apply_stochastic_heun_study(
        copy.deepcopy(score_campaign),
        name=spec.campaign_name,
    )
    campaign["replicas"] = kl_score_ladder_replica_block(
        quadratic=float(spec.default_quadratic if quadratic is None else quadratic),
        target_kl=float(target_kl),
        gamma_hot=float(spec.default_gamma_hot if gamma_hot is None else gamma_hot),
        kbt=KBT,
    )
    study = dict(campaign.get("study") or {})
    study["occupancy_freeze"] = {
        "enabled": True,
        "n_bins": 20,
        "r0_threshold": 0.75,
        "all_rung_threshold": 0.15,
        "check_interval": 1,
    }
    study["opes_convergence_freeze"] = {
        "enabled": False,
    }
    campaign["study"] = study
    bias = dict(campaign.get("bias") or {})
    bias["pace"] = int(DEFAULT_EXPLORE_PACE)
    params = dict(bias.get("params") or {})
    # Less kernel merging so Explore keeps reshaping the bank while occupancy climbs.
    params["compression_threshold"] = 0.5
    params["recursive_merge_off"] = True
    bias["params"] = params
    campaign["bias"] = bias
    if spec.key == "cryptic":
        campaign = _apply_cryptic_rmsd_rg_bias(campaign)
    elif spec.key == "mek1":
        campaign = _apply_fixed_kernel_sigma(
            campaign,
            sigma=(0.15, MEK1_CONTACT_SIGMA),
            sigma_min=(0.05, MEK1_CONTACT_SIGMA_MIN),
        )
    elif spec.key == "1a9u":
        campaign = _apply_fixed_kernel_sigma(
            campaign,
            sigma=(0.15, A9U_CONTACT_SIGMA),
            sigma_min=(0.05, A9U_CONTACT_SIGMA_MIN),
        )
    if spec.key in LIGAND_ORIENTATION_SYSTEMS:
        campaign = _ensure_ligand_orientation_dump_cvs(campaign)
    return campaign


def derive_probe_campaign(
    score_campaign: dict[str, Any],
    *,
    system: str,
    gammas: Sequence[float] = PROBE_GAMMAS,
) -> dict[str, Any]:
    """Sparse 5-rung cell used to measure Q and the explosion cliff."""
    spec = _spec(system)
    campaign = _apply_stochastic_heun_study(
        copy.deepcopy(score_campaign),
        name=spec.probe_name,
    )
    study = dict(campaign["study"])
    checkpoint = dict(study.get("checkpoint") or {})
    checkpoint["interval_rounds"] = 20
    checkpoint["keep_last"] = 4
    study["checkpoint"] = checkpoint
    campaign["study"] = study
    campaign["replicas"] = _replica_block_from_gammas(gammas)
    return campaign


def derive_window_campaign(
    score_campaign: dict[str, Any],
    *,
    system: str,
    quadratic: float,
    gamma_hot: float,
    target_kl: float = DEFAULT_TARGET_KL,
    n_window: int = 12,
) -> dict[str, Any]:
    """Hot-end window of a KL-spaced ladder, for local swap checks."""
    spec = _spec(system)
    campaign = _apply_stochastic_heun_study(
        copy.deepcopy(score_campaign),
        name=f"{spec.campaign_name}_window",
    )
    full = plan_score_ladder(
        quadratic=float(quadratic),
        target_kl=float(target_kl),
        gamma_hot=float(gamma_hot),
    )
    hot = full[-int(n_window):] if len(full) > int(n_window) else full
    # score_tempering validation requires a γ=1.0 replica. Keep it as an
    # isolated cold rung; neighbour KL is judged on the contiguous hot window.
    if abs(float(hot[0]) - 1.0) > 1e-12:
        window = (1.0, *hot)
    else:
        window = hot
    campaign["replicas"] = _replica_block_from_gammas(window)
    return campaign


def derive_oneopes_like_campaign(
    score_campaign: dict[str, Any],
    *,
    system: str = "mek1",
    n_aux: int = DEFAULT_ONEOPES_LIKE_N_AUX,
    n_hot: int = DEFAULT_ONEOPES_LIKE_N_HOT,
    quadratic: float | None = None,
    target_kl: float = DEFAULT_TARGET_KL,
    gamma_hot: float | None = None,
    aux_cvs: Sequence[str] | None = None,
    terminal_reshoot_dgamma: float = DEFAULT_TERMINAL_RESHOOT_DGAMMA,
) -> dict[str, Any]:
    """Short OneOPES-style stack: local Explore, aux layers, then a hot γ ladder.

    ``N = 1 + n_aux + n_hot``. r0 and the aux slots stay at ``γ=1``; the
    remaining ``n_hot`` rungs are a KL-spaced score ladder to ``γ_hot``.
    Occupancy-freeze and reweight stay on r0. Dense shared-V cells are
    left unchanged.
    """
    spec = _spec(system)
    n_aux_i = int(n_aux)
    n_hot_i = int(n_hot)
    if n_aux_i < 0:
        raise ValueError(f"n_aux must be >= 0; got {n_aux}")
    if n_hot_i < 2:
        raise ValueError(f"n_hot must be >= 2; got {n_hot}")
    campaign = _apply_stochastic_heun_study(
        copy.deepcopy(score_campaign),
        name=spec.campaign_name.replace("_dense", "_oneopes_like"),
    )
    if spec.key == "cryptic":
        campaign = _apply_cryptic_rmsd_rg_bias(campaign)
    q = float(spec.default_quadratic if quadratic is None else quadratic)
    hot = float(spec.default_gamma_hot if gamma_hot is None else gamma_hot)
    # n_hot + 1 points from 1 → γ_hot, then drop the leading 1 already in the
    # cold block so N = 1 + n_aux + n_hot.
    ladder = plan_score_ladder(
        quadratic=q,
        target_kl=float(target_kl),
        n_rungs=n_hot_i + 1,
        gamma_hot=hot,
    )
    gammas = [1.0] * (1 + n_aux_i) + [float(g) for g in ladder[1:]]
    campaign["replicas"] = _replica_block_from_gammas(gammas)

    cvs = (
        tuple(str(c) for c in aux_cvs)
        if aux_cvs is not None
        else ONEOPES_LIKE_AUX_CVS.get(spec.key, ())
    )
    bias = dict(campaign.get("bias") or {})
    params = dict(bias.get("params") or {})
    params["local_explore"] = True
    params["aux_cvs"] = list(cvs)
    params["update_until"] = None
    bias["params"] = params
    campaign["bias"] = bias

    study = dict(campaign.get("study") or {})
    study["occupancy_freeze"] = {
        "enabled": True,
        "n_bins": 20,
        "r0_threshold": 0.50,
        "check_interval": 10,
    }
    study["terminal_reshoot_dgamma"] = float(terminal_reshoot_dgamma)
    study["allow_biased_terminal_reshoot"] = True
    # end_of_round cannot express per-replica composite / aux deposits under oneopes_multicv
    study["deposit_timing"] = "inline"
    fes = dict(study.get("fes") or {})
    fes["estimator"] = "mbar"
    dump = list(fes.get("dump_cvs") or [])
    for cv in cvs:
        if cv not in dump:
            dump.append(cv)
    fes["dump_cvs"] = dump
    study["fes"] = fes
    campaign["study"] = study
    return campaign


def derive_mw_campaign(
    dense_campaign: dict[str, Any],
    *,
    system: str = "cryptic",
    base_walkers: int = DEFAULT_MW_BASE_WALKERS,
    bias_sharing: str = DEFAULT_MW_BIAS_SHARING,
    deposit_weight_mode: str = "path_weight",
) -> dict[str, Any]:
    """Reinterpret a score-tempering ladder as an MW ladder of walker groups.

    The γ ladder is untouched; what changes is that rung 0 becomes a *group* of
    ``base_walkers`` walkers sharing one OPES kernel, while each hot rung stays
    a one-walker group owning its own kernel. Group 0's walkers therefore stop
    duplicating each other's exploration, and every walker still exchanges with
    the ladder.
    """
    spec = _spec(system)
    n_base = int(base_walkers)
    if n_base < 1:
        raise ValueError(f"base_walkers must be >= 1; got {base_walkers}")
    if bias_sharing not in ("per_group", "global"):
        raise ValueError(
            f"bias_sharing must be 'per_group' or 'global'; got {bias_sharing!r}",
        )
    out = copy.deepcopy(dense_campaign)
    if deposit_weight_mode != "vanilla":
        out = apply_deposit_weight_mode(out, deposit_weight_mode)
    out["name"] = spec.campaign_name.replace(
        "_stochastic_heun_dense", f"_mw_r0x{n_base}",
    )

    replicas = dict(out.get("replicas") or {})
    replicas["mode"] = "mw"
    replicas["bias_sharing"] = str(bias_sharing)
    configs = [dict(cfg) for cfg in replicas.get("configs") or []]
    if not configs:
        raise ValueError("dense campaign has no replicas.configs to convert")
    configs[0]["n_walkers"] = n_base
    replicas["configs"] = configs
    regrow = replicas.get("regrow_exchange")
    if isinstance(regrow, dict) and str(regrow.get("pair_schedule", "staggered_neighbor")) == "fixed":
        # Fixed pairs index flat slots and assume one walker per rung.
        replicas.pop("regrow_exchange", None)
    elif isinstance(regrow, dict):
        regrow = dict(regrow)
        regrow.setdefault("pair_schedule", "staggered_neighbor")
        replicas["regrow_exchange"] = regrow
    out["replicas"] = replicas

    bias = dict(out.get("bias") or {})
    params = dict(bias.get("params") or {})
    # MW expresses bias sharing through replicas.bias_sharing.
    params.pop("local_explore", None)
    bias["params"] = params
    out["bias"] = bias

    study = dict(out.get("study") or {})
    fes = dict(study.get("fes") or {})
    model_fes = dict(fes.get("model_fes") or {})
    model_fes["tempering_mode"] = "mw"
    fes["model_fes"] = model_fes
    fes.setdefault("estimators", ["per_replica", "mbar"])
    study["fes"] = fes
    out["study"] = study
    system = dict(out.get("system") or {})
    system["boltz_inference_dtype"] = "bfloat16"
    out["system"] = system
    return out


def load_dense_campaign(*, root: Path | None = None, system: str = "mek1") -> dict[str, Any]:
    path = dense_yaml_path(root=root, system=system)
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _header(
    spec: SystemSpec,
    *,
    quadratic: float,
    target_kl: float,
    gamma_hot: float,
    n_rungs: int,
    probe: bool,
    oneopes_like: bool = False,
    mw: bool = False,
    extra_note: str = "",
) -> str:
    if mw:
        kind = "mw"
        extra = (
            f"# Ladder: {n_rungs} groups, γ=1.0 -> {gamma_hot}, target adjacent "
            f"KL={target_kl} nat at Q={quadratic:.1e}.\n"
            f"# explode_max={spec.explode_max} (class CV box / corridor).\n"
        )
    elif oneopes_like:
        kind = "oneopes-like"
        extra = (
            f"# Short local-Explore stack: {n_rungs} rungs, γ=1.0 -> {gamma_hot}, "
            f"target adjacent KL={target_kl} nat at Q={quadratic:.1e}.\n"
            "# Per-replica Explore (not shared V). Occupancy freeze latches r0.\n"
            f"# terminal_reshoot_dgamma={DEFAULT_TERMINAL_RESHOOT_DGAMMA} "
            "(omit path Δlog W on large-Δγ pairs).\n"
        )
    else:
        kind = "probe" if probe else "dense"
        extra = (
            f"# Sparse probe ladder γ={list(PROBE_GAMMAS)}; ignore swap rate.\n"
            if probe
            else (
                f"# Ladder: {n_rungs} rungs, γ=1.0 -> {gamma_hot}, target adjacent "
                f"KL={target_kl} nat at Q={quadratic:.1e}.\n"
                f"# explode_max={spec.explode_max} (class CV box / corridor).\n"
            )
        )
    cv_note = (
        "# Bias CVs: rmsd_to_apo, rg. Spectator dump: rmsd_to_holo.\n"
        if spec.key == "cryptic" and not probe
        else ""
    )
    return (
        f"# Stochastic-Heun {kind} score ladder for {spec.key}.\n"
        "#\n"
        "# integrator=stochastic_heun (prefix-measurable γ tilt on h v0).\n"
        f"{extra}"
        f"{cv_note}"
        f"{extra_note}"
        "# Regenerated by:\n"
        f"#   pixi run python scripts/generate_stochastic_heun_dense_yamls.py --system {spec.key}"
        f"{' --mw' if mw else ' --oneopes-like' if oneopes_like else ' --probe' if probe else ''}\n"
    )


def _write(
    path: Path,
    campaign: dict[str, Any],
    spec: SystemSpec,
    *,
    quadratic: float,
    target_kl: float,
    probe: bool,
    oneopes_like: bool = False,
    mw: bool = False,
    extra_note: str = "",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    configs = campaign["replicas"]["configs"]
    n_rungs = len(configs)
    gamma_hot = float(configs[-1]["score_scale"])
    header = _header(
        spec,
        quadratic=quadratic,
        target_kl=target_kl,
        gamma_hot=gamma_hot,
        n_rungs=n_rungs,
        probe=probe,
        oneopes_like=oneopes_like,
        mw=mw,
        extra_note=extra_note,
    )
    body = yaml.safe_dump(campaign, sort_keys=False, default_flow_style=False)
    path.write_text(header + body, encoding="utf-8")
    if n_rungs >= 2 and not probe:
        kl = adjacent_score_rung_kl(
            float(configs[0]["score_scale"]),
            float(configs[1]["score_scale"]),
            quadratic,
        )
        n_slots = sum(int(cfg.get("n_walkers", 1)) for cfg in configs)
        unit = f"{n_rungs} groups / {n_slots} walkers" if mw else f"{n_rungs} rungs"
        print(
            f"wrote {path}  ({unit}, gamma_hot={gamma_hot}, "
            f"adjacent_kl={kl:.3f} nat at Q={quadratic:.1e})"
        )
    else:
        print(f"wrote {path}  ({n_rungs} rungs, probe={probe})")


def _load_prod(root: Path, spec: SystemSpec) -> dict[str, Any]:
    prod_path = root / "data" / "campaigns" / "studies" / spec.prod_yaml
    if not prod_path.is_file():
        raise SystemExit(f"missing prod template: {prod_path}")
    return yaml.safe_load(prod_path.read_text(encoding="utf-8"))


def generate_system(
    system: str,
    *,
    root: Path,
    quadratic: float | None = None,
    target_kl: float = DEFAULT_TARGET_KL,
    gamma_hot: float | None = None,
    probe: bool = False,
    oneopes_like: bool = False,
    n_aux: int = DEFAULT_ONEOPES_LIKE_N_AUX,
    n_hot: int = DEFAULT_ONEOPES_LIKE_N_HOT,
) -> Path:
    spec = _spec(system)
    score_campaign = _load_prod(root, spec)
    q = float(spec.default_quadratic if quadratic is None else quadratic)
    hot = float(spec.default_gamma_hot if gamma_hot is None else gamma_hot)
    if oneopes_like:
        campaign = derive_oneopes_like_campaign(
            score_campaign,
            system=system,
            n_aux=n_aux,
            n_hot=n_hot,
            quadratic=q,
            target_kl=target_kl,
            gamma_hot=hot,
        )
        path = oneopes_like_yaml_path(root=root, system=system)
    elif probe:
        campaign = derive_probe_campaign(score_campaign, system=system)
        path = probe_yaml_path(root=root, system=system)
    else:
        campaign = derive_dense_campaign(
            score_campaign,
            system=system,
            quadratic=q,
            target_kl=target_kl,
            gamma_hot=hot,
        )
        path = dense_yaml_path(root=root, system=system)
    _write(
        path,
        campaign,
        spec,
        quadratic=q,
        target_kl=target_kl,
        probe=probe or oneopes_like,
        oneopes_like=oneopes_like,
    )
    if not probe and not oneopes_like:
        write_dense_siblings(
            campaign,
            spec,
            root=root,
            quadratic=q,
            target_kl=target_kl,
        )
    return path


def write_dense_siblings(
    dense: dict[str, Any],
    spec: SystemSpec,
    *,
    root: Path,
    quadratic: float,
    target_kl: float,
) -> None:
    """Refresh explore / local-explore / regrow siblings so dump grids stay aligned."""
    src = dense_yaml_path(root=root, system=spec.key)
    explore = apply_uncapped_explore(dense)
    _write(
        src.with_name(f"{src.stem}_explore.yaml"),
        explore,
        spec,
        quadratic=quadratic,
        target_kl=target_kl,
        probe=False,
        extra_note="# Shared V, hill cap removed. Same even/odd PT, no regrow.\n",
    )
    local = apply_local_explore(dense)
    _write(
        src.with_name(f"{src.stem}_local_explore.yaml"),
        local,
        spec,
        quadratic=quadratic,
        target_kl=target_kl,
        probe=False,
        extra_note=(
            "# Per-replica Explore (unshared V). Hill cap retained. "
            "No regrow, no terminal-reshoot.\n"
        ),
    )
    guided = apply_regrow_exchange(copy.deepcopy(dense), mode="guided")
    regrow_path = src.with_name(f"{src.stem}_regrow.yaml")
    _write(
        regrow_path,
        guided,
        spec,
        quadratic=quadratic,
        target_kl=target_kl,
        probe=False,
        extra_note="# Shared V + guided (Mode G) regrow on pairs (0, -1). Neighbour PT unchanged.\n",
    )
    write_deposit_weight_siblings(
        guided,
        regrow_path,
        spec,
        deposit_weight_modes=("path_weight",),
        quadratic=quadratic,
        target_kl=target_kl,
        probe=False,
        extra_note="# Shared V + guided regrow; path_weight deposits (pace=100, occupancy-only freeze).\n",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument(
        "--system",
        default="mek1",
        choices=sorted(SYSTEM_SPECS),
        help="Boltz-2 target (default mek1, the original dense cell)",
    )
    parser.add_argument("--all", action="store_true", help="write every system")
    parser.add_argument("--probe", action="store_true", help="write the 5-rung probe YAML")
    parser.add_argument(
        "--oneopes-like",
        action="store_true",
        help="write the short local-Explore OneOPES-like stack",
    )
    parser.add_argument("--window", action="store_true", help="write a hot-end swap-check window YAML")
    parser.add_argument("--n-window", type=int, default=12)
    parser.add_argument(
        "--mw",
        action="store_true",
        help="write the multiple-walker cell: rung 0 as a walker group, hot rungs 1 walker each",
    )
    parser.add_argument("--mw-base-walkers", type=int, default=DEFAULT_MW_BASE_WALKERS)
    parser.add_argument(
        "--mw-bias-sharing",
        default=DEFAULT_MW_BIAS_SHARING,
        choices=("per_group", "global"),
    )
    parser.add_argument("--n-aux", type=int, default=DEFAULT_ONEOPES_LIKE_N_AUX)
    parser.add_argument("--n-hot", type=int, default=DEFAULT_ONEOPES_LIKE_N_HOT)
    parser.add_argument("--quadratic", type=float, default=None)
    parser.add_argument("--target-kl", type=float, default=DEFAULT_TARGET_KL)
    parser.add_argument("--gamma-hot", type=float, default=None)
    parser.add_argument(
        "--regrow-exchange",
        action="store_true",
        help="write a sibling *_regrow.yaml with replicas.regrow_exchange",
    )
    parser.add_argument(
        "--regrow-mode",
        default="guided",
        choices=("guided",),
    )
    parser.add_argument("--guide-lambda-cold", type=float, default=0.05)
    parser.add_argument("--guide-lambda-hot", type=float, default=0.0)
    parser.add_argument(
        "--tube-regrow-test",
        action="store_true",
        help=(
            "write a tube+staggered-regrow local test YAML "
            "(tube_prob=1, exchange_interval=0, bf16, no PT/shoot)"
        ),
    )
    parser.add_argument(
        "--tube-mw-exchange-test",
        action="store_true",
        help=(
            "write a tube+MW-exchange local test YAML "
            "(tube_prob=1, exchange_interval=1, bias_sharing=per_group, no regrow/shoot)"
        ),
    )
    parser.add_argument(
        "--tube-mw-pocket-plddt",
        action="store_true",
        help=(
            "write a 3D tube+MW-exchange YAML "
            "(ligand_pocket_dist, ligand_contacts, pocket_plddt)"
        ),
    )
    parser.add_argument(
        "--tube-regrow-pair-batch",
        type=int,
        default=DEFAULT_TUBE_REGROW_TEST["regrow_pair_batch"],
        help="regrow_pair_batch for --tube-regrow-test (default 70)",
    )
    parser.add_argument(
        "--tube-regrow-base-walkers",
        type=int,
        default=DEFAULT_MW_BASE_WALKERS,
        help=(
            "γ=1 group size for --tube-regrow-test "
            f"(default {DEFAULT_MW_BASE_WALKERS}; CLI still uses --n-walkers 1)"
        ),
    )
    parser.add_argument(
        "--deposit-weight-modes",
        default="",
        help=(
            "comma-separated deposit_weight_mode variants to emit as siblings "
            "(e.g. vanilla,mbar_live writes *_regrow_mbar_live.yaml beside *_regrow.yaml)"
        ),
    )
    args = parser.parse_args(argv)
    deposit_weight_modes = tuple(
        m.strip().lower()
        for m in str(args.deposit_weight_modes).split(",")
        if m.strip()
    )
    root = args.root or repo_root()
    systems = list(SYSTEM_SPECS) if args.all else [args.system]
    for system in systems:
        spec = _spec(system)
        if args.tube_regrow_test:
            src = dense_yaml_path(root=root, system=system)
            if not src.is_file():
                raise SystemExit(f"missing dense template: {src}")
            dense = yaml.safe_load(src.read_text(encoding="utf-8"))
            n_base = int(args.tube_regrow_base_walkers)
            campaign = derive_tube_regrow_test_campaign(
                dense,
                system=system,
                regrow_pair_batch=args.tube_regrow_pair_batch,
                base_walkers=n_base,
            )
            q = float(spec.default_quadratic if args.quadratic is None else args.quadratic)
            _write(
                tube_regrow_test_yaml_path(root=root, system=system),
                campaign,
                spec,
                quadratic=q,
                target_kl=args.target_kl,
                probe=False,
                mw=True,
                extra_note=(
                    f"# Local test: MW r0×{n_base} + Brownian tube local moves + "
                    "staggered guided regrow (no PT, no shoot).\n"
                    "# Tube-only local proposals (tube_prob=1); staggered-neighbor "
                    "regrow each round.\n"
                    f"# Group 0 pools {n_base} γ=1 walkers; hot groups stay 1 walker "
                    "each (bias_sharing=per_group).\n"
                ),
            )
            continue
        if args.tube_mw_exchange_test:
            src = dense_yaml_path(root=root, system=system)
            if not src.is_file():
                raise SystemExit(f"missing dense template: {src}")
            dense = yaml.safe_load(src.read_text(encoding="utf-8"))
            n_base = int(args.tube_regrow_base_walkers)
            campaign = derive_tube_mw_exchange_test_campaign(
                dense,
                system=system,
                base_walkers=n_base,
                bias_sharing=args.mw_bias_sharing,
            )
            q = float(spec.default_quadratic if args.quadratic is None else args.quadratic)
            _write(
                tube_mw_exchange_test_yaml_path(root=root, system=system),
                campaign,
                spec,
                quadratic=q,
                target_kl=args.target_kl,
                probe=False,
                mw=True,
                extra_note=(
                    f"# Local test: MW r0×{n_base} + Brownian tube local moves + "
                    "production MW exchange (same as shmw).\n"
                    "# Tube-only local proposals (tube_prob=1); exchange_interval=1; "
                    "no regrow, no shoot.\n"
                    f"# Group 0 pools {n_base} γ=1 walkers; hot groups stay 1 walker "
                    f"each (bias_sharing={args.mw_bias_sharing}).\n"
                ),
            )
            continue
        if args.tube_mw_pocket_plddt:
            src = dense_yaml_path(root=root, system=system)
            if not src.is_file():
                raise SystemExit(f"missing dense template: {src}")
            dense = yaml.safe_load(src.read_text(encoding="utf-8"))
            n_base = int(args.tube_regrow_base_walkers)
            campaign = derive_tube_mw_pocket_plddt_campaign(
                dense,
                system=system,
                base_walkers=n_base,
                bias_sharing=args.mw_bias_sharing,
            )
            q = float(spec.default_quadratic if args.quadratic is None else args.quadratic)
            _write(
                tube_mw_pocket_plddt_yaml_path(root=root, system=system),
                campaign,
                spec,
                quadratic=q,
                target_kl=args.target_kl,
                probe=False,
                mw=True,
                extra_note=(
                    f"# Local test: MW r0×{n_base} + tube + MW exchange.\n"
                    "# Bias CVs: ligand_pocket_dist, ligand_contacts, pocket_plddt.\n"
                    "# Tube-only local proposals (tube_prob=1); exchange_interval=1; "
                    "no regrow, no shoot.\n"
                    "# Tube alpha_min=0.0 (sigma_aware; full late-path refresh).\n"
                    f"# Group 0 pools {n_base} γ=1 walkers; hot groups stay 1 walker "
                    f"each (bias_sharing={args.mw_bias_sharing}).\n"
                ),
            )
            continue
        if args.mw:
            src = dense_yaml_path(root=root, system=system)
            if not src.is_file():
                raise SystemExit(f"missing dense template: {src}")
            dense = yaml.safe_load(src.read_text(encoding="utf-8"))
            n_base = int(args.mw_base_walkers)
            campaign = derive_mw_campaign(
                dense,
                system=system,
                base_walkers=n_base,
                bias_sharing=args.mw_bias_sharing,
            )
            q = float(spec.default_quadratic if args.quadratic is None else args.quadratic)
            _write(
                mw_yaml_path(root=root, system=system, base_walkers=n_base),
                campaign,
                spec,
                quadratic=q,
                target_kl=args.target_kl,
                probe=False,
                mw=True,
                extra_note=(
                    f"# replicas.mode=mw: group 0 is γ=1.0 x{n_base} walkers on one shared\n"
                    f"# kernel; groups 1.. are 1 walker each with their own kernel "
                    f"(bias_sharing={args.mw_bias_sharing}).\n"
                    "# Swaps stagger even/odd over group index and propose disjoint\n"
                    "# cross-group walker pairs, so every base walker reaches the interface.\n"
                    "# path_weight deposits, occupancy-only freeze, no regrow (its pairs\n"
                    "# index slots, not groups).\n"
                    f"# The r0 stream pools all {n_base} base walkers, so occupancy climbs "
                    f"{n_base}x\n# faster per round at the same samples-to-freeze.\n"
                ),
            )
            continue
        if args.window:
            score_campaign = _load_prod(root, spec)
            q = float(spec.default_quadratic if args.quadratic is None else args.quadratic)
            hot = float(spec.default_gamma_hot if args.gamma_hot is None else args.gamma_hot)
            campaign = derive_window_campaign(
                score_campaign,
                system=system,
                quadratic=q,
                gamma_hot=hot,
                target_kl=args.target_kl,
                n_window=args.n_window,
            )
            path = root / "data" / "campaigns" / "studies" / f"{spec.campaign_name}_window.yaml"
            _write(path, campaign, spec, quadratic=q, target_kl=args.target_kl, probe=True)
            continue
        src = probe_yaml_path(root=root, system=system) if args.probe else dense_yaml_path(
            root=root, system=system,
        )
        if not (args.regrow_exchange and src.is_file()):
            generate_system(
                system,
                root=root,
                quadratic=args.quadratic,
                target_kl=args.target_kl,
                gamma_hot=args.gamma_hot,
                probe=args.probe,
                oneopes_like=args.oneopes_like,
                n_aux=args.n_aux,
                n_hot=args.n_hot,
            )
        if args.regrow_exchange:
            spec = _spec(system)
            src = probe_yaml_path(root=root, system=system) if args.probe else dense_yaml_path(
                root=root, system=system,
            )
            campaign = yaml.safe_load(src.read_text(encoding="utf-8"))
            campaign = apply_regrow_exchange(
                campaign,
                mode=args.regrow_mode,
                guide_lambda_cold=args.guide_lambda_cold,
                guide_lambda_hot=args.guide_lambda_hot,
            )
            tag = "regrow" if args.regrow_mode == "guided" else f"regrow_{args.regrow_mode}"
            dest = src.with_name(f"{src.stem}_{tag}.yaml")
            q = float(spec.default_quadratic if args.quadratic is None else args.quadratic)
            _write(
                dest,
                campaign,
                spec,
                quadratic=q,
                target_kl=args.target_kl,
                probe=args.probe,
            )
            if deposit_weight_modes:
                write_deposit_weight_siblings(
                    campaign,
                    dest,
                    spec,
                    deposit_weight_modes=deposit_weight_modes,
                    quadratic=q,
                    target_kl=args.target_kl,
                    probe=args.probe,
                    extra_note="# Paired deposit-weight comparison cell.\n",
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
