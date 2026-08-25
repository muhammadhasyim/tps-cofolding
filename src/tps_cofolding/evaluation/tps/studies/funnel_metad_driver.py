"""End-to-end funnel MetaD TPS+OPES driver from campaign YAML."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from tps_cofolding._deprecation import warn_deprecated
from tps_cofolding.evaluation.tps.studies._kernel_build import build_live_boltz_kernel
from tps_cofolding.evaluation.tps.studies.funnel_metad import (
    FunnelMetadStudyResult,
    load_funnel_metad_study_config,
    run_funnel_metad_study,
)
from tps_cofolding.physics.bias.factory import BiasConfig, build_bias_from_config, bias_config_from_campaign

warn_deprecated(
    "tps_cofolding.evaluation.tps.studies.funnel_metad_driver",
    replacement="tps_cofolding.evaluation.tps.studies.oneopes",
)

logger = logging.getLogger(__name__)

__all__ = ["run_funnel_metad_from_campaign"]


def _resolve_target_name(campaign_cfg: dict[str, Any], target: str | None) -> str:
    if target is not None:
        return target.strip().lower()
    system = campaign_cfg.get("system") or {}
    boltz_yaml = system.get("boltz_yaml")
    if boltz_yaml:
        return Path(str(boltz_yaml)).stem
    return str(campaign_cfg.get("name", "target"))


def _resolve_native_ang(campaign_cfg: dict[str, Any], target_name: str) -> Any:
    from tps_cofolding.evaluation.mdd_fes import load_native_coords_angstrom
    from tps_cofolding.evaluation.tps.studies._kernel_build import _resolve_benchmark, _resolve_native_cache_dir

    benchmark = _resolve_benchmark(campaign_cfg)
    cache_dir = _resolve_native_cache_dir(campaign_cfg, benchmark)
    return load_native_coords_angstrom(target_name, cache_dir=cache_dir)


def run_funnel_metad_from_campaign(
    campaign_cfg: dict[str, Any],
    *,
    yaml_path: Path | str,
    output_dir: Path | str,
    target: str | None = None,
    device: str = "cuda:0",
    n_mc_steps: int = 200,
    n_sde_steps: int | None = None,
    integrator: str = "heun",
    seed: int | None = None,
) -> FunnelMetadStudyResult:
    """Run funnel MetaD TPS+OPES from a loaded campaign dict (trypsin/benzamidine F4)."""
    from tps_cofolding.evaluation.tps.studies._kernel_build import _resolve_topo_npz
    from tps_cofolding.utils.random_seeds import seed_all

    if seed is not None:
        seed_all(int(seed))

    target_name = _resolve_target_name(campaign_cfg, target)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    study_config = load_funnel_metad_study_config(campaign_cfg)
    bias_cfg: BiasConfig = bias_config_from_campaign(campaign_cfg)
    kernel, context = build_live_boltz_kernel(
        campaign_cfg,
        yaml_path=Path(yaml_path),
        device=device,
        n_sde_steps=n_sde_steps,
        integrator=integrator,
    )
    session = context["session"]
    native_ang = _resolve_native_ang(campaign_cfg, target_name)
    topo_npz = _resolve_topo_npz(campaign_cfg)
    opes_bias = build_bias_from_config(bias_cfg, device=session.device)

    result = run_funnel_metad_study(
        kernel,
        native_ang,
        target_name,
        topo_npz=topo_npz,
        bias_cfg=bias_cfg,
        opes_bias=opes_bias,
        study_config=study_config,
        n_mc_steps=n_mc_steps,
        output_dir=out,
        device=session.device,
        checkpoint_root=out,
        log_path=out / "tps_mc.jsonl",
    )

    summary = {
        "target_name": target_name,
        "n_terminal_samples": int(result.collection.terminal_coords_ang.shape[0]),
        "dg_metad_kj_mol": result.dg_metad_kj_mol,
        "dg_standard_kj_mol": result.dg_standard_kj_mol,
        "experimental_dg_bind_kcal_mol": -5.2,
        "ensemble_npz": str(out / "tps_terminal_ensemble.npz"),
    }
    (out / "funnel_metad_run_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    logger.info(
        "Funnel MetaD complete for %s: dG_std=%s kJ/mol",
        target_name,
        result.dg_standard_kj_mol,
    )
    return result
