"""OneOPES study driver (per-replica local bias stacks + replica exchange)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import yaml

from tps_cofolding.evaluation.tps.oneopes_cadence import (
    expected_exchange_interval,
    expected_multithermal_pace,
    validate_oneopes_cadence,
)
from tps_cofolding.evaluation.tps.oneopes_fes import compute_replica0_reweight_fes
from tps_cofolding.evaluation.tps.replica_config import (
    ReplicaExchangeConfig,
    replica_configs_from_campaign,
)
from tps_cofolding.evaluation.tps.replica_exchange import run_oneopes, run_oneopes_batched
from tps_cofolding.evaluation.tps.studies._kernel_build import (
    build_live_boltz_kernel,
    build_oneopes_study_cv_fn,
    build_study_cv_fn_with_context,
    build_study_energy_fn,
)
from tps_cofolding.physics.bias.factory import build_bias_from_config, resolve_bias_config_from_campaign
from tps_cofolding.physics.bias.plumed_composite import multicv_aux_count_for_replica
from tps_cofolding.physics.bias.slice_cv_bias import SliceCVBias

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
    explore_pace: int,
    device: str,
    work_dir: Path,
    mpi_comm: Any | None = None,
    walkers_mpi: bool = False,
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
                    "pace": max(1, int(explore_pace // 100)),
                    "cvs": [],
                    "params": {
                        "temp_max": rep.multithermal_temp_max,
                        "energy_cv": "ene",
                        "ecv_label": "ecv",
                        **({"walkers_mpi": True} if walkers_mpi else {}),
                    },
                },
                device=device,
                work_dir=rep_dir,
                label="opesX",
                mpi_comm=mpi_comm,
            ),
        )
    return biases


def _build_torch_per_replica_stacks(
    replica_cfg: ReplicaExchangeConfig,
    *,
    explore_cfg: dict[str, Any],
    explore_params: dict[str, Any],
    aux_cvs: tuple[str, ...],
    explore_mode: str,
    device: str,
    work_dir: Path,
    mpi_comm: Any | None,
    walkers_mpi: bool,
) -> tuple[list[Any], list[Any | None], list[tuple[Any, ...]]]:
    """Build per-replica leading explore, multithermal, and aux bias stacks."""
    use_multicv = explore_mode == "oneopes_multicv" and len(aux_cvs) > 0
    aux_barrier = float(explore_params.get("aux_barrier", 3.0))
    aux_pace = max(1, 2 * int(explore_cfg["pace"]))
    leading_ndim = len(explore_cfg["cvs"])

    explore_biases: list[Any] = []
    multithermal_biases: list[Any | None] = []
    auxiliary_lists: list[tuple[Any, ...]] = []

    for idx, rep in enumerate(replica_cfg.replicas):
        rep_dir = work_dir / f"replica_{idx}"
        rep_dir.mkdir(parents=True, exist_ok=True)
        explore_biases.append(
            build_bias_from_config(
                explore_cfg,
                device=device,
                work_dir=rep_dir / "explore",
                mpi_comm=mpi_comm,
            ),
        )

        mt_bias = None
        if rep.multithermal_temp_max is not None:
            mt_bias = build_bias_from_config(
                {
                    "engine": explore_cfg["engine"],
                    "method": "opes_multithermal",
                    "kbt": rep.kbt,
                    "pace": max(1, int(explore_cfg["pace"] // 100)),
                    "cvs": [],
                    "params": {
                        "temp_max": rep.multithermal_temp_max,
                        **({"walkers_mpi": True} if walkers_mpi else {}),
                    },
                },
                device=device,
                work_dir=rep_dir / "multithermal",
                mpi_comm=mpi_comm,
            )
        multithermal_biases.append(mt_bias)

        aux_biases: list[Any] = []
        if use_multicv:
            n_aux = multicv_aux_count_for_replica(idx, len(aux_cvs))
            for aux_idx in range(n_aux):
                aux_cv = aux_cvs[aux_idx]
                aux_sigma = explore_params.get("aux_sigma", 0.1)
                inner = build_bias_from_config(
                    {
                        "engine": explore_cfg["engine"],
                        "method": "opes_explore",
                        "cvs": [aux_cv],
                        "kbt": rep.kbt,
                        "pace": aux_pace,
                        "params": {"barrier": aux_barrier, "sigma": aux_sigma},
                    },
                    device=device,
                    work_dir=rep_dir / f"aux_opesE{aux_idx + 1}",
                    mpi_comm=mpi_comm,
                )
                aux_biases.append(
                    SliceCVBias(inner=inner, cv_index=leading_ndim + aux_idx),
                )
        auxiliary_lists.append(tuple(aux_biases))

    return explore_biases, multithermal_biases, auxiliary_lists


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
    n_walkers: int = 1,
    mpi_comm: Any | None = None,
    walkers_mpi: bool = False,
) -> dict[str, Any]:
    """Execute OneOPES replica exchange from a parsed campaign YAML."""
    replica_cfg = replica_configs_from_campaign(campaign)
    bias_cfg = resolve_bias_config_from_campaign(campaign)

    has_multithermal = any(
        rep.multithermal_temp_max is not None for rep in replica_cfg.replicas
    )
    explore_params = dict(bias_cfg.params)
    if walkers_mpi:
        explore_params["walkers_mpi"] = True
    explore_mode = str(explore_params.pop("oneopes_mode", "oneopes"))
    aux_cvs_raw = explore_params.pop("aux_cvs", None)
    aux_cvs = tuple(str(c) for c in (aux_cvs_raw or ()))
    shared_explore = explore_mode == "multiple_walkers"
    if shared_explore and bias_cfg.engine == "torch":
        raise ValueError(
            "oneopes_mode: multiple_walkers is not supported with engine=torch; "
            "each replica must maintain its own explore bias. "
            "Use engine=plumed for PLUMED WALKERS_MPI.",
        )
    if shared_explore:
        explore_mode = "oneopes"
    if int(n_walkers) > 1 and has_multithermal:
        raise ValueError(
            "n_walkers>1 with multithermal OneOPES replicas is not supported: "
            "batched shooting does not deposit auxiliary or multithermal biases. "
            "Use n_walkers=1 for multithermal campaigns.",
        )
    explore_cfg = {
        "engine": bias_cfg.engine,
        "method": "opes_explore",
        "cvs": list(bias_cfg.cvs),
        "kbt": bias_cfg.kbt,
        "pace": bias_cfg.pace,
        "params": explore_params,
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
            if aux_cvs and bias_cfg.engine == "torch":
                cv_fn, leading_ndim, aux_names = build_oneopes_study_cv_fn(
                    campaign,
                    bias_cfg,
                    aux_cvs=aux_cvs,
                    kernel_context=kernel_context,
                )
            else:
                cv_fn = build_study_cv_fn_with_context(
                    campaign,
                    bias_cfg,
                    kernel_context=kernel_context,
                )
                leading_ndim = len(bias_cfg.cvs)
                aux_names = aux_cvs
    else:
        leading_ndim = len(bias_cfg.cvs)
        aux_names = aux_cvs

    if energy_fn is None:
        energy_fn = build_study_energy_fn(campaign, replica_cfg)
    if has_multithermal and energy_fn is None:
        raise ValueError(
            "OneOPES multithermal replicas require a physical energy backend; "
            "none could be resolved from the campaign configuration",
        )

    if bias_cfg.engine == "plumed":
        from tps_cofolding.physics.bias.plumed_composite import build_oneopes_plumed_bias

        per_replica_biases = []
        for idx, rep in enumerate(replica_cfg.replicas):
            per_replica_biases.append(
                build_oneopes_plumed_bias(
                    idx,
                    explore_cvs=bias_cfg.cvs,
                    explore_params=dict(explore_params),
                    explore_pace=bias_cfg.pace,
                    walls=bias_cfg.walls,
                    multithermal_temp_max=rep.multithermal_temp_max,
                    multithermal_pace=max(1, bias_cfg.pace // 100),
                    aux_cvs=aux_cvs,
                    mode=explore_mode,
                    kbt=bias_cfg.kbt,
                    work_dir=out / f"replica_{idx}",
                    walkers_mpi=walkers_mpi,
                ),
            )
        explore_bias = None
        explore_biases = per_replica_biases
        multithermal_biases = [None] * len(replica_cfg.replicas)
        auxiliary_biases_list = None
    else:
        explore_bias = None
        explore_biases, multithermal_biases, auxiliary_biases_list = (
            _build_torch_per_replica_stacks(
                replica_cfg,
                explore_cfg=explore_cfg,
                explore_params=explore_params,
                aux_cvs=aux_cvs,
                explore_mode=explore_mode if aux_cvs else "oneopes",
                device=device,
                work_dir=out,
                mpi_comm=mpi_comm,
                walkers_mpi=walkers_mpi,
            )
        )
        if shared_explore and explore_biases:
            explore_bias = explore_biases[0]

    expected_exchange = expected_exchange_interval(bias_cfg.pace)
    try:
        validate_oneopes_cadence(
            leading_pace=bias_cfg.pace,
            exchange_interval=replica_cfg.exchange_interval,
            multithermal_pace=expected_multithermal_pace(bias_cfg.pace)
            if has_multithermal
            else None,
        )
    except ValueError as exc:
        logger.warning("%s", exc)
    logger.info(
        "OneOPES cadence: leading_pace=%s exchange_interval=%s (expected %s) multithermal_pace=%s",
        bias_cfg.pace,
        replica_cfg.exchange_interval,
        expected_exchange,
        expected_multithermal_pace(bias_cfg.pace) if has_multithermal else "n/a",
    )

    runner = run_oneopes_batched if int(n_walkers) > 1 else run_oneopes
    runner_kwargs: dict[str, Any] = dict(
        kernel=kernel,
        cv_fn=cv_fn,
        replica_configs=replica_cfg.replicas,
        n_rounds=n_rounds,
        exchange_interval=replica_cfg.exchange_interval,
        explore_bias=explore_bias,
        multithermal_biases=multithermal_biases,
        energy_fn=energy_fn,
        leading_ndim=leading_ndim,
        aux_cv_names=tuple(aux_names),
    )
    if explore_biases is not None:
        runner_kwargs["explore_biases"] = explore_biases
        runner_kwargs["shared_explore"] = shared_explore
    if auxiliary_biases_list is not None:
        runner_kwargs["auxiliary_biases_list"] = auxiliary_biases_list
    if int(n_walkers) > 1:
        runner_kwargs["n_walkers_per_replica"] = int(n_walkers)
    result = runner(**runner_kwargs)

    fes_summary: dict[str, Any] | None = None
    if result.replica0_samples:
        study = campaign.get("study") or {}
        fes_cfg = study.get("fes") or {}
        reweight_cv = str(fes_cfg.get("reweight_cv", "phi"))
        cv_names_for_fes = list(bias_cfg.cvs)
        for name in aux_names:
            if name not in cv_names_for_fes:
                cv_names_for_fes.append(str(name))
        sample_cv_len = len(result.replica0_samples[0].cv)
        study_cv_names = (study.get("fes") or {}).get("cv_names")
        if isinstance(study_cv_names, list):
            cv_names_for_fes = [str(n) for n in study_cv_names]
        elif sample_cv_len > len(cv_names_for_fes):
            if reweight_cv == "phi" and "phi" not in cv_names_for_fes:
                cv_names_for_fes = ["phi", *cv_names_for_fes]
        cv_index = 0
        if reweight_cv in cv_names_for_fes:
            cv_index = cv_names_for_fes.index(reweight_cv)
        elif len(result.replica0_samples[0].cv) > len(bias_cfg.cvs):
            cv_index = len(bias_cfg.cvs)
        sigma_param = explore_params.get("sigma", 0.2)
        if isinstance(sigma_param, (list, tuple)):
            sigma = float(sigma_param[0]) if cv_index == 0 else float(sigma_param[min(cv_index, len(sigma_param) - 1)])
        else:
            sigma = float(sigma_param)
        grid_min = float(fes_cfg.get("grid_min", -3.14))
        grid_max = float(fes_cfg.get("grid_max", 3.14))
        try:
            fes_summary = compute_replica0_reweight_fes(
                result.replica0_samples,
                cv_index=cv_index,
                kbt=float(bias_cfg.kbt),
                sigma=sigma,
                grid_min=grid_min,
                grid_max=grid_max,
                n_bins=int(fes_cfg.get("n_bins", 100)),
                burnin_fraction=float(fes_cfg.get("burnin_fraction", 0.1)),
                period=float(fes_cfg["period"]) if fes_cfg.get("period") is not None else None,
            )
            fes_path = out / "replica0_reweight_fes.json"
            with fes_path.open("w", encoding="utf-8") as fh:
                json.dump(
                    {
                        k: v.tolist() if hasattr(v, "tolist") else v
                        for k, v in fes_summary.items()
                    },
                    fh,
                    indent=2,
                )
            logger.info(
                "Replica-0 reweighted FES: n_samples=%s ess=%.2f cv_index=%s",
                fes_summary.get("n_samples"),
                fes_summary.get("effective_sample_size", 0.0),
                cv_index,
            )
        except Exception as exc:
            logger.warning("Replica-0 FES reweighting failed: %s", exc)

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
        "n_replica0_samples": len(result.replica0_samples),
    }
    if fes_summary is not None:
        summary["replica0_fes"] = {
            "n_samples": fes_summary.get("n_samples"),
            "effective_sample_size": fes_summary.get("effective_sample_size"),
            "cv_index": fes_summary.get("cv_index"),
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
    parser.add_argument("--n-walkers", type=int, default=1)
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
        n_walkers=args.n_walkers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
