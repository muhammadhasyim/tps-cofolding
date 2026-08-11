#!/usr/bin/env python3
"""Derive showcase FDT (variance) prod YAMLs from score-tempering prod templates.

Each output file keeps the OPES / study / rollout blocks of the score prod
campaign and replaces ``replicas`` with a KL-spaced ``fdt_tempering`` ladder
from :func:`tps_cofolding.evaluation.tps.tempering_ladder.plan_tempering_ladder`.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml

from tps_cofolding.config.target_registry import require_target
from tps_cofolding.evaluation.tps.tempering_ladder import (
    adjacent_rung_kl,
    plan_tempering_ladder,
)
from tps_cofolding.paths import repo_root

SHOWCASE_TARGETS: tuple[str, ...] = (
    "chignolin",
    "cryptic",
    "1a9u",
    "kinase",
    "mek1",
)

PROD_SCORE_YAML: dict[str, str] = {
    "chignolin": "oneopes_chignolin_score_tempering_prod.yaml",
    "cryptic": "oneopes_cryptic_score_tempering_prod.yaml",
    "1a9u": "oneopes_mdd_1a9u_score_tempering_prod.yaml",
    "kinase": "oneopes_kinase_dfg_score_tempering_prod.yaml",
    "mek1": "oneopes_mek1_fzc_score_tempering_prod.yaml",
}

KBT = 2.4943398
DEFAULT_TARGET_KL = 1.0
DEFAULT_N_RUNGS = 7
TAU_ROUND_DIGITS = 6


def quantize_ladder_taus(
    taus: tuple[float, ...],
    *,
    n_churn: int,
    dof: float,
    max_kl: float,
    ndigits: int = TAU_ROUND_DIGITS,
) -> tuple[float, ...]:
    """Round ladder ``tau`` values without breaking the adjacent-rung KL budget."""
    if not taus:
        return ()
    step = 10.0 ** (-ndigits)
    out = [round(float(taus[0]), ndigits)]
    for tau in taus[1:]:
        hi = round(float(tau), ndigits)
        lo = out[-1]
        while hi > lo and adjacent_rung_kl(lo, hi, n_churn=n_churn, dof=dof) > max_kl:
            hi = round(hi - step, ndigits)
        if hi <= lo:
            raise ValueError(
                f"cannot quantize ladder rung {tau} under max_kl={max_kl} "
                f"at n_churn={n_churn}, dof={dof}",
            )
        out.append(hi)
    return tuple(out)


def fdt_prod_yaml_path(target_id: str, *, root: Path | None = None) -> Path:
    """Path to ``oneopes_*_fdt_tempering_prod.yaml`` for a showcase target."""
    base = root if root is not None else repo_root()
    score_name = PROD_SCORE_YAML[target_id]
    fdt_name = score_name.replace("_score_tempering_prod.yaml", "_fdt_tempering_prod.yaml")
    return base / "data" / "campaigns" / "studies" / fdt_name


def resolve_n_real(target_id: str, *, root: Path | None = None) -> int:
    """Real-atom count from the target native cache (``3 * n_real`` churn DOF)."""
    spec = require_target(target_id, root=root)
    marker = spec.native_marker
    if not marker.is_file():
        raise FileNotFoundError(
            f"native marker missing for {target_id}: {marker}; run prep first",
        )
    from tps_cofolding.data.native_targets.bm_target_pdb import load_x1_cache

    _, mask, _, _ = load_x1_cache(marker)
    return int(mask.reshape(-1).sum().item())


def build_fdt_replicas_block(
    *,
    n_churn: int,
    n_real: int,
    target_kl: float = DEFAULT_TARGET_KL,
    n_rungs: int = DEFAULT_N_RUNGS,
) -> dict:
    """``replicas:`` block with a geometric ``temperature_scale`` ladder."""
    dof = 3.0 * float(n_real)
    planned = plan_tempering_ladder(
        n_churn=int(n_churn),
        dof=dof,
        target_kl=float(target_kl),
        n_rungs=int(n_rungs),
    )
    taus = quantize_ladder_taus(
        planned,
        n_churn=int(n_churn),
        dof=dof,
        max_kl=float(target_kl),
    )
    return {
        "mode": "fdt_tempering",
        "exchange_interval": 1,
        "configs": [
            {"kbt": KBT, "temperature_scale": float(tau)} for tau in taus
        ],
    }


def derive_fdt_prod_campaign(
    score_campaign: dict,
    *,
    target_id: str,
    root: Path | None = None,
    target_kl: float = DEFAULT_TARGET_KL,
    n_rungs: int = DEFAULT_N_RUNGS,
) -> dict:
    """Copy a score prod campaign and swap in an FDT replica ladder."""
    campaign = copy.deepcopy(score_campaign)
    score_name = str(campaign.get("name", PROD_SCORE_YAML[target_id]))
    campaign["name"] = score_name.replace(
        "_score_tempering_prod",
        "_fdt_tempering_prod",
    ).replace("_score_tempering", "_fdt_tempering_prod")

    n_churn = int((campaign.get("rollout") or {}).get("n_sde_steps", 32))
    rollout = dict(campaign.get("rollout") or {})
    rollout["integrator"] = "heun"
    campaign["rollout"] = rollout

    n_real = resolve_n_real(target_id, root=root)
    campaign["replicas"] = build_fdt_replicas_block(
        n_churn=n_churn,
        n_real=n_real,
        target_kl=target_kl,
        n_rungs=n_rungs,
    )

    fes = dict((campaign.get("study") or {}).get("fes") or {})
    model_fes = dict(fes.get("model_fes") or {})
    model_fes["tempering_mode"] = "fdt_tempering"
    fes["model_fes"] = model_fes
    study = dict(campaign.get("study") or {})
    study["fes"] = fes
    campaign["study"] = study
    return campaign


def load_fdt_prod_campaign(target_id: str, *, root: Path | None = None) -> dict:
    path = fdt_prod_yaml_path(target_id, root=root)
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _write(path: Path, campaign: dict, *, target_id: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"# Derived from {PROD_SCORE_YAML[target_id]} by "
        "scripts/generate_fdt_tempering_prod_yamls.py\n"
        f"# FDT ladder: target_kl={DEFAULT_TARGET_KL} nat, n_rungs={DEFAULT_N_RUNGS}\n"
    )
    path.write_text(header + yaml.safe_dump(campaign, sort_keys=False), encoding="utf-8")
    print(f"wrote {path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--target-kl", type=float, default=DEFAULT_TARGET_KL)
    parser.add_argument("--n-rungs", type=int, default=DEFAULT_N_RUNGS)
    args = parser.parse_args(argv)
    root = args.root or repo_root()
    studies = root / "data" / "campaigns" / "studies"

    for target_id in SHOWCASE_TARGETS:
        score_path = studies / PROD_SCORE_YAML[target_id]
        if not score_path.is_file():
            raise FileNotFoundError(f"missing score prod template: {score_path}")
        score_campaign = yaml.safe_load(score_path.read_text(encoding="utf-8"))
        fdt_campaign = derive_fdt_prod_campaign(
            score_campaign,
            target_id=target_id,
            root=root,
            target_kl=args.target_kl,
            n_rungs=args.n_rungs,
        )
        _write(fdt_prod_yaml_path(target_id, root=root), fdt_campaign, target_id=target_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
