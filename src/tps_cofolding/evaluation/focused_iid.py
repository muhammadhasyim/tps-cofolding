"""Focused-paper i.i.d. baseline across cofolding backends."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tps_cofolding.config.model_registry import ModelSpec
from tps_cofolding.config.target_registry import TargetSpec
from tps_cofolding.config.yaml_config import load_yaml
from tps_cofolding.evaluation.nfe_accounting import (
    iid_nfe_from_config,
    reset_nfe_counter,
    snapshot_nfe,
    write_compute_cost_json,
)
from tps_cofolding.evaluation.tps.kernel import TPSForwardKernel
from tps_cofolding.paths import repo_root as default_repo_root
from tps_cofolding.paths import resolve_repo_path
from tps_cofolding.utils.random_seeds import seed_all

__all__ = [
    "FocusedIidResult",
    "resolve_iid_n_samples",
    "run_focused_iid_cell",
]


class FocusedIidResult:
    """Outcome of one focused iid cell."""

    __slots__ = ("n_samples", "output_dir", "compute_cost")

    def __init__(
        self,
        *,
        output_dir: Path,
        n_samples: int,
        compute_cost: dict[str, Any],
    ) -> None:
        self.output_dir = output_dir
        self.n_samples = int(n_samples)
        self.compute_cost = compute_cost


def _boltz_yaml_from_eval_cfg(
    campaign_cfg: dict[str, Any],
    *,
    root: Path,
    target_id: str | None = None,
) -> Path:
    system = campaign_cfg.get("system") or {}
    raw = system.get("boltz_yaml")
    if target_id in {"1a9u", "1qy1"}:
        override = root / f"data/boltz_yamls/mdd/tps_panel/{target_id}.yaml"
        if override.is_file():
            return override
    if raw is None:
        raise ValueError("eval campaign missing system.boltz_yaml")
    path = resolve_repo_path(str(raw), root=root)
    if not path.is_file():
        raise FileNotFoundError(f"boltz_yaml not found: {path}")
    return path


def _campaign_cfg_for_target(
    campaign_cfg: dict[str, Any],
    *,
    target: TargetSpec,
    root: Path,
) -> dict[str, Any]:
    """Merge per-target study fields needed by non-Boltz iid backends."""
    import copy

    out = copy.deepcopy(campaign_cfg)
    study = dict(out.get("study") or {})
    if target.target_id == "slc39":
        study.setdefault(
            "topo_npz",
            "cache/boltz_prep/confornets/boltz_prep_slc39/processed/structures/slc39.npz",
        )
        study.setdefault(
            "reference_states",
            {"state1": "slc39_state1", "state2": "slc39_state2"},
        )
    elif target.target_id == "chignolin":
        study.setdefault(
            "topo_npz",
            "cache/boltz_prep/torchmd/boltz_prep_chignolin/processed/structures/chignolin.npz",
        )
    elif target.target_id in {"1a9u", "1qy1"}:
        study.setdefault(
            "topo_npz",
            f"cache/boltz_prep/mdd/boltz_prep_{target.target_id}/processed/structures/{target.target_id}.npz",
        )
    # Non-Boltz backends need explicit input JSON paths (eval YAMLs are Boltz-centric).
    of3p_query = root / "data" / "of3p_queries" / target.group / f"{target.target_id}.json"
    if of3p_query.is_file():
        study.setdefault("query_json", str(of3p_query))
        study.setdefault("of3p_query_json", str(of3p_query))
    protenix_json = (
        root / "data" / "protenix_inputs" / target.group / f"{target.target_id}.json"
    )
    if protenix_json.is_file():
        study.setdefault("protenix_json", str(protenix_json))
    system = dict(out.get("system") or {})
    # DeCAF Boltz-1 prep needs MSA unless explicitly disabled.
    system.setdefault("use_msa_server", True)
    out["system"] = system
    if study:
        out["study"] = study
    return out


def _diffusion_params(campaign_cfg: dict[str, Any]) -> tuple[int, int]:
    system = campaign_cfg.get("system") or {}
    rollout = campaign_cfg.get("rollout") or {}
    n_steps = int(
        rollout.get("n_sde_steps")
        or system.get("diffusion_steps")
        or 32
    )
    recycling = int(system.get("recycling_steps", 0) or 0)
    return n_steps, recycling


def resolve_iid_n_samples(
    *,
    out_root: Path | str,
    model_id: str,
    target_id: str,
    campaign_cfg: dict[str, Any],
    n_rounds: int = 500_000,
    n_replicas: int = 8,
    forwards_per_shoot: float = 2.5,
) -> int:
    """Match i.i.d. sample count to sibling OPES-PT NFE when available."""
    root = Path(out_root)
    sibling = root / model_id / target_id / "opes_pt" / "compute_cost.json"
    n_steps, recycling = _diffusion_params(campaign_cfg)
    per_sample = iid_nfe_from_config(
        n_samples=1,
        n_diffusion_steps=n_steps,
        recycling_steps=recycling,
    )
    target_nfe = 0
    if sibling.is_file():
        try:
            payload = json.loads(sibling.read_text(encoding="utf-8"))
            target_nfe = int(payload.get("n_model_forwards", 0) or 0)
        except (json.JSONDecodeError, TypeError, ValueError):
            target_nfe = 0
    if target_nfe <= 0:
        target_nfe = int(
            n_rounds * n_replicas * n_steps * float(forwards_per_shoot),
        )
    return max(1, target_nfe // max(1, per_sample))


def _parse_n_samples(raw: str | int, **kwargs: Any) -> int:
    if isinstance(raw, int):
        return max(1, raw)
    text = str(raw).strip().lower()
    if text in {"auto", ""}:
        return resolve_iid_n_samples(**kwargs)
    return max(1, int(text))


def _sample_kernel_iid(
    kernel: TPSForwardKernel,
    *,
    n_samples: int,
    device: torch.device | str,
    score_scale: float = 1.0,
    seed_base: int = 42,
    progress_every: int = 50,
) -> np.ndarray:
    """Independent full-path draws via ``kernel.generate_path``."""
    del device
    stacked: list[np.ndarray] = []
    for i in range(n_samples):
        seed_all(int(seed_base) + int(i))
        path = kernel.generate_path(batch_size=1, score_scale=float(score_scale))
        terminal = path.terminal
        if terminal.ndim == 3:
            coord = terminal[0]
        else:
            coord = terminal.reshape(-1, 3)
        stacked.append(coord.detach().float().cpu().numpy())
        if progress_every and (i + 1) % progress_every == 0:
            print(f"  Generated {i + 1}/{n_samples}", flush=True)
    return np.stack(stacked, axis=0).astype(np.float32)


def _build_boltz_chassis_kernel(
    campaign_cfg: dict[str, Any],
    *,
    yaml_path: Path,
    device: str,
    model: ModelSpec,
    n_sde_steps: int | None,
) -> tuple[TPSForwardKernel, dict[str, Any]]:
    from tps_cofolding.evaluation.tps.studies._kernel_build import (
        build_live_boltz_kernel,
        build_live_boltz_score_tempering_kernel,
    )

    if model.model_id == "boltz2":
        return build_live_boltz_kernel(
            campaign_cfg,
            yaml_path=yaml_path,
            device=device,
            n_sde_steps=n_sde_steps,
        )
    return build_live_boltz_score_tempering_kernel(
        campaign_cfg,
        yaml_path=yaml_path,
        device=device,
        n_sde_steps=n_sde_steps,
        model_id=model.model_id,
    )


def _build_non_boltz_kernel(
    campaign_cfg: dict[str, Any],
    *,
    yaml_path: Path,
    device: str,
    model: ModelSpec,
    n_sde_steps: int | None,
) -> tuple[TPSForwardKernel, dict[str, Any]]:
    from tps_cofolding.evaluation.tps.studies._kernel_build import (
        build_live_kernel_for_backend,
    )

    return build_live_kernel_for_backend(
        campaign_cfg,
        yaml_path=yaml_path,
        device=device,
        backend=model.backend,
        n_sde_steps=n_sde_steps,
        score_tempering=True,
        model_id=model.model_id,
    )


def run_focused_iid_cell(
    *,
    target: TargetSpec,
    model: ModelSpec,
    eval_yaml: Path,
    output: Path,
    device: str,
    n_samples: str | int = "auto",
    out_root: Path | str | None = None,
    n_rounds: int = 500_000,
    score: bool = True,
    repo_root: Path | None = None,
) -> FocusedIidResult:
    """Run one focused-paper i.i.d. cell for any ready backend."""
    from tps_cofolding.evaluation.suite.baseline_runner import (
        BaselineMode,
        TERMINAL_ENSEMBLE_FILENAME,
        run_iid_baseline,
        score_baseline_run,
        write_terminal_ensemble_npz,
    )

    root = repo_root if repo_root is not None else default_repo_root()
    out = output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    campaign_cfg = _campaign_cfg_for_target(
        load_yaml(eval_yaml.resolve()),
        target=target,
        root=root,
    )
    boltz_yaml = _boltz_yaml_from_eval_cfg(
        campaign_cfg,
        root=root,
        target_id=target.target_id,
    )
    n_steps, recycling = _diffusion_params(campaign_cfg)
    budget_root = Path(out_root) if out_root is not None else out.parent.parent.parent
    resolved_n = _parse_n_samples(
        n_samples,
        out_root=budget_root,
        model_id=model.model_id,
        target_id=target.target_id,
        campaign_cfg=campaign_cfg,
        n_rounds=n_rounds,
    )

    reset_nfe_counter()
    sampling_mode = BaselineMode.IID if resolved_n > 1 else BaselineMode.SINGLE_SHOT

    if model.backend == "boltz2":
        if model.model_id == "boltz2":
            from tps_cofolding.cli.suite_baseline import _build_eval_context

            ctx = _build_eval_context(
                manifest=target.manifest,
                yaml=eval_yaml.resolve(),
                output=out,
                target=target.target_id,
                device=str(device),
                repo_root=root,
                boltz_yaml=boltz_yaml,
                cache=None,
                n_sde_steps=n_steps,
                integrator="heun",
                compile_denoiser=False,
                compile_mode="default",
            )
            run_iid_baseline(
                ctx["session"].bundle.core,
                ctx["session"].device,
                n_samples=resolved_n,
                output_dir=out,
                sampling_mode=sampling_mode,
            )
            if score:
                score_baseline_run(ctx["case"], out, repo_root=root)
        else:
            kernel, _context = _build_boltz_chassis_kernel(
                campaign_cfg,
                yaml_path=boltz_yaml,
                device=str(device),
                model=model,
                n_sde_steps=n_steps,
            )
            coords = _sample_kernel_iid(
                kernel,
                n_samples=resolved_n,
                device=device,
            )
            write_terminal_ensemble_npz(
                out / TERMINAL_ENSEMBLE_FILENAME,
                coords=coords,
                weights=np.ones(coords.shape[0], dtype=np.float32) / coords.shape[0],
                sampling_mode=str(sampling_mode.value),
            )
            if score:
                from tps_cofolding.evaluation.suite.config import load_benchmark_case

                case = load_benchmark_case(target.manifest)
                score_baseline_run(case, out, repo_root=root)
    else:
        kernel, _context = _build_non_boltz_kernel(
            campaign_cfg,
            yaml_path=boltz_yaml,
            device=str(device),
            model=model,
            n_sde_steps=n_steps,
        )
        coords = _sample_kernel_iid(
            kernel,
            n_samples=resolved_n,
            device=device,
        )
        write_terminal_ensemble_npz(
            out / TERMINAL_ENSEMBLE_FILENAME,
            coords=coords,
            weights=np.ones(coords.shape[0], dtype=np.float32) / coords.shape[0],
            sampling_mode=str(sampling_mode.value),
        )
        if score:
            from tps_cofolding.evaluation.suite.config import load_benchmark_case

            case = load_benchmark_case(target.manifest)
            score_baseline_run(case, out, repo_root=root)

    cost = snapshot_nfe(method="iid", n_samples=resolved_n)
    record = cost.to_dict()
    if int(record["n_model_forwards"]) == 0:
        record["n_model_forwards"] = iid_nfe_from_config(
            n_samples=resolved_n,
            n_diffusion_steps=n_steps,
            recycling_steps=recycling,
        )
    write_compute_cost_json(out / "compute_cost.json", cost)
    (out / "compute_cost.json").write_text(json.dumps(record, indent=2) + "\n")
    meta = {
        "target": target.target_id,
        "model": model.model_id,
        "sampler": "iid",
        "n_samples": resolved_n,
        "status": "done",
        "compute_cost": record,
    }
    (out / "cell_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return FocusedIidResult(
        output_dir=out,
        n_samples=resolved_n,
        compute_cost=record,
    )
