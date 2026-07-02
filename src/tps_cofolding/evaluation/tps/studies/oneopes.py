"""OneOPES study driver (shared explore bias + replica exchange)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import yaml

from tps_cofolding.evaluation.tps.replica_config import (
    ReplicaExchangeConfig,
    replica_configs_from_campaign,
)
from tps_cofolding.evaluation.tps.replica_exchange import run_oneopes
from tps_cofolding.evaluation.tps.studies._kernel_build import (
    build_live_boltz_kernel,
    build_study_cv_fn_with_context,
    build_study_energy_fn,
)
from tps_cofolding.physics.bias.factory import build_bias_from_config, resolve_bias_config_from_campaign

logger = logging.getLogger(__name__)

__all__ = ["load_campaign_yaml", "run_oneopes_study", "main"]


def load_campaign_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"campaign YAML root must be a mapping: {path}")
    return data


def _resolve_yaml_path(campaign: dict[str, Any], yaml_path: Path | None) -> Path:
    if yaml_path is not None:
        return yaml_path
    system = campaign.get("system") or {}
    boltz_yaml = system.get("boltz_yaml")
    if boltz_yaml is None:
        raise ValueError("campaign requires system.boltz_yaml or an explicit --yaml path")
    return Path(str(boltz_yaml))


def _build_multithermal_biases(
    replica_cfg: ReplicaExchangeConfig,
    *,
    device: str,
    work_dir: Path,
) -> list[Any]:
    biases: list[Any] = []
    for idx, rep in enumerate(replica_cfg.replicas):
        if rep.multithermal_temp_max is None:
            biases.append(None)
            continue
        rep_dir = work_dir / f"replica_{idx}_multithermal"
        rep_dir.mkdir(parents=True, exist_ok=True)
        biases.append(
            build_bias_from_config(
                {
                    "engine": "plumed",
                    "method": "opes_multithermal",
                    "kbt": rep.kbt,
                    "pace": 1000,
                    "cvs": [],
                    "params": {
                        "temp_max": rep.multithermal_temp_max,
                        "energy_cv": "ene",
                        "ecv_label": "ecv",
                    },
                },
                device=device,
                work_dir=rep_dir,
                label="opesX",
            ),
        )
    return biases


def run_oneopes_study(
    campaign: dict[str, Any],
    *,
    kernel: Any | None = None,
    cv_fn: Any | None = None,
    energy_fn: Any | None = None,
    n_rounds: int = 10,
    output_dir: str | Path | None = None,
    device: str = "cpu",
    yaml_path: Path | str | None = None,
    n_sde_steps: int | None = None,
    integrator: str = "heun",
) -> dict[str, Any]:
    """Execute OneOPES replica exchange from a parsed campaign YAML."""
    replica_cfg = replica_configs_from_campaign(campaign)
    bias_cfg = resolve_bias_config_from_campaign(campaign)
    explore_cfg = {
        "engine": bias_cfg.engine,
        "method": "opes_explore",
        "cvs": list(bias_cfg.cvs),
        "kbt": bias_cfg.kbt,
        "pace": bias_cfg.pace,
        "params": dict(bias_cfg.params),
        "walls": [
            {"cv": w.cv, "at": w.at, "kappa": w.kappa, "kind": w.kind}
            for w in bias_cfg.walls
        ],
    }
    out = Path(output_dir) if output_dir is not None else Path("outputs/oneopes")
    out.mkdir(parents=True, exist_ok=True)

    kernel_context: dict[str, Any] | None = None
    if kernel is None or cv_fn is None:
        resolved_yaml = _resolve_yaml_path(campaign, Path(yaml_path) if yaml_path else None)
        kernel, kernel_context = build_live_boltz_kernel(
            campaign,
            yaml_path=resolved_yaml,
            device=device,
            n_sde_steps=n_sde_steps,
            integrator=integrator,
        )
        if cv_fn is None:
            cv_fn = build_study_cv_fn_with_context(
                campaign,
                bias_cfg,
                kernel_context=kernel_context,
            )

    if energy_fn is None:
        energy_fn = build_study_energy_fn(campaign, replica_cfg)

    explore_bias = build_bias_from_config(
        explore_cfg,
        device=device,
        work_dir=out / "explore",
    )
    multithermal_biases = _build_multithermal_biases(replica_cfg, device=device, work_dir=out)

    result = run_oneopes(
        kernel,
        cv_fn,
        replica_cfg.replicas,
        n_rounds,
        replica_cfg.exchange_interval,
        explore_bias=explore_bias,
        multithermal_biases=multithermal_biases,
        energy_fn=energy_fn,
    )

    summary = {
        "n_replicas": len(replica_cfg.replicas),
        "n_rounds": n_rounds,
        "exchange_interval": replica_cfg.exchange_interval,
        "n_replica0_terminals": len(result.replica0_terminals),
        "n_stats": len(result.stats),
        "n_exchanges": sum(1 for s in result.stats if s.get("move") == "exchange"),
        "n_exchange_accepted": sum(
            1 for s in result.stats if s.get("move") == "exchange" and s.get("accepted")
        ),
    }
    summary_path = out / "oneopes_summary.json"
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    logger.info("OneOPES study complete: %s", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run OneOPES replica-exchange TPS study")
    parser.add_argument("--yaml", required=True, type=Path, help="Campaign YAML path")
    parser.add_argument("--output", "-o", type=Path, default=Path("outputs/oneopes"))
    parser.add_argument("--n-rounds", type=int, default=10)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--n-sde-steps", type=int, default=None)
    parser.add_argument("--integrator", default="heun")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate campaign YAML and print replica layout without running TPS",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO)
    campaign = load_campaign_yaml(args.yaml)
    replica_cfg = replica_configs_from_campaign(campaign)
    bias_cfg = resolve_bias_config_from_campaign(campaign)

    layout = {
        "n_replicas": len(replica_cfg.replicas),
        "exchange_interval": replica_cfg.exchange_interval,
        "explore_cvs": list(bias_cfg.cvs),
        "replicas": [
            {
                "kbt": r.kbt,
                "multithermal_temp_max": r.multithermal_temp_max,
            }
            for r in replica_cfg.replicas
        ],
    }
    print(json.dumps(layout, indent=2))

    if args.dry_run:
        return 0

    run_oneopes_study(
        campaign,
        n_rounds=args.n_rounds,
        output_dir=args.output,
        device=args.device,
        yaml_path=args.yaml,
        n_sde_steps=args.n_sde_steps,
        integrator=args.integrator,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
