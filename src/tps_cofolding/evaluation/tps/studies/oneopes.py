"""OneOPES study driver (per-replica local bias stacks + replica exchange)."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import yaml

from tps_cofolding.evaluation.tps.oneopes_cadence import (
    expected_exchange_interval,
    expected_multithermal_pace,
    validate_oneopes_cadence,
)
from tps_cofolding.evaluation.tps.oneopes_checkpoint import (
    CheckpointError,
    CheckpointRoundHooks,
    CheckpointRuntime,
    CompatibilitySpec,
    OneOPESCheckpointManager,
    restore_or_replay_plumed,
    restore_run_state_from_checkpoint,
    validate_resume_target,
)
from tps_cofolding.physics.bias.plumed_restart import attach_plumed_to_replicas
from tps_cofolding.evaluation.tps.oneopes_fes import (
    compute_replica0_reweight_fes,
    filter_replica_samples,
    reweight_log_weights_for_samples,
    thermal_tempering_log_weights,
)
from tps_cofolding.evaluation.tps.oneopes_cv_dump import (
    parse_dump_cvs,
    stored_replica0_cv_names,
    try_write_all_replicas_cv_dump,
    try_write_replica0_cv_dump,
    validate_dump_cvs_known,
)
from tps_cofolding.evaluation.tps.replica_config import (
    ReplicaExchangeConfig,
    expand_thermal_tempering_config,
    replica_configs_from_campaign,
    validate_cv_umbrella_config,
    validate_noise_tempering_config,
    validate_score_tempering_config,
)
from tps_cofolding.evaluation.tps.replica_exchange import (
    ScaledExploreBias,
    init_oneopes_state,
    run_oneopes,
    run_oneopes_batched,
)
from tps_cofolding.evaluation.tps.studies._kernel_build import (
    build_live_boltz_kernel,
    build_live_boltz_score_tempering_kernel,
    build_oneopes_boltzmann_energy_fn,
    build_oneopes_study_cv_fn,
    build_study_cv_fn_with_context,
    build_study_energy_fn,
)
from tps_cofolding.evaluation.tps_runner import atomic_write_json
from tps_cofolding.physics.bias.factory import build_bias_from_config, resolve_bias_config_from_campaign
from tps_cofolding.physics.bias.plumed_composite import multicv_aux_count_for_replica
from tps_cofolding.physics.bias.slice_cv_bias import SliceCVBias
from tps_cofolding.physics.bias.umbrella import HarmonicUmbrellaBias
from tps_cofolding.utils.random_seeds import seed_rank
from tps_cofolding.utils.rng_state import configure_exact_runtime, restore_rng

logger = logging.getLogger(__name__)

__all__ = ["load_campaign_yaml", "run_oneopes_study", "main"]


@dataclass(frozen=True)
class _CheckpointSettings:
    enabled: bool = True
    interval_rounds: int = 0
    keep_last: int = 3
    resume: str = "auto"
    exact: bool = True


def _parse_checkpoint_settings(campaign: dict[str, Any]) -> _CheckpointSettings:
    study = campaign.get("study") or {}
    raw = study.get("checkpoint") or {}
    if not isinstance(raw, dict):
        raw = {}
    return _CheckpointSettings(
        enabled=bool(raw.get("enabled", True)),
        interval_rounds=int(raw.get("interval_rounds", 0)),
        keep_last=int(raw.get("keep_last", 3)),
        resume=str(raw.get("resume", "auto")).lower(),
        exact=bool(raw.get("exact", True)),
    )


def _resolve_master_seed(
    campaign: dict[str, Any],
    *,
    cli_seed: int | None,
) -> int:
    study = campaign.get("study") or {}
    yaml_seed = study.get("seed")
    if cli_seed is not None:
        return int(cli_seed)
    if yaml_seed is not None:
        return int(yaml_seed)
    generated = secrets.randbits(63)
    logger.info("Generated master seed (record before sampling): %s", generated)
    return generated


def _parse_cpu_list(raw: str) -> int:
    """Parse Linux CPU list syntax (``0-3,8``) into a core count."""
    n = 0
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            n += int(hi) - int(lo) + 1
        else:
            n += 1
    return n


def _effective_cpu_budget() -> int:
    """Best-effort CPU count for this process (cgroup / affinity, else os.cpu_count).

    Note: ``/proc/self/cpuset`` is a *cgroup path*, not a CPU list. Prefer
    ``Cpus_allowed_list`` from ``/proc/self/status`` and cgroup v2
    ``cpuset.cpus.effective``.
    """
    try:
        status = Path("/proc/self/status")
        if status.is_file():
            for line in status.read_text(encoding="utf-8").splitlines():
                if line.startswith("Cpus_allowed_list:"):
                    n = _parse_cpu_list(line.split(":", 1)[1].strip())
                    if n > 0:
                        return n
    except (OSError, ValueError):
        pass

    try:
        cgroup_path = Path("/proc/self/cpuset")
        if cgroup_path.is_file():
            rel = cgroup_path.read_text(encoding="utf-8").strip()
            for base in (Path("/sys/fs/cgroup"), Path("/sys/fs/cgroup/cpuset")):
                for name in ("cpuset.cpus.effective", "cpuset.cpus"):
                    candidate = base / rel.lstrip("/") / name if rel else base / name
                    if not candidate.is_file():
                        candidate = base / name
                    if candidate.is_file():
                        text = candidate.read_text(encoding="utf-8").strip()
                        if text:
                            n = _parse_cpu_list(text)
                            if n > 0:
                                return n
    except (OSError, ValueError):
        pass

    return int(os.cpu_count() or 1)


def _warn_cpu_oversubscription(n_replicas: int, n_walkers: int) -> None:
    cpus = _effective_cpu_budget()
    workers = max(1, int(n_replicas)) * max(1, int(n_walkers))
    if cpus < workers:
        logger.warning(
            "CPU budget (%d cores in cpuset/cpu_count) is smaller than OneOPES "
            "parallelism (%d replicas × %d walkers). Set OMP_NUM_THREADS=1 and "
            "run a single study per GPU to avoid livelock.",
            cpus,
            n_replicas,
            n_walkers,
        )


def _build_compatibility_spec(
    *,
    explore_mode: str,
    replica_cfg: ReplicaExchangeConfig,
    bias_engine: str,
    leading_pace: int,
    exchange_interval: int,
    n_walkers: int,
    master_seed: int,
    world_size: int,
    collect_replica0_interval: int,
    shared_explore: bool,
    leading_ndim: int,
    aux_names: tuple[str, ...],
    dump_names: tuple[str, ...] = (),
    deterministic: bool,
    kernel_integrator: str | None = None,
    schedule_power: float | None = None,
    sigma_min_stop: float | None = None,
    sigma_tempering_max: float | None = None,
) -> CompatibilitySpec:
    return CompatibilitySpec(
        oneopes_mode=explore_mode,
        n_replicas=len(replica_cfg.replicas),
        replica_configs=tuple(
            {
                "kbt": float(rep.kbt),
                "bias_scale": float(rep.bias_scale),
                "score_scale": float(rep.score_scale),
                "noise_scale": float(rep.noise_scale),
                "multithermal_temp_max": rep.multithermal_temp_max,
            }
            for rep in replica_cfg.replicas
        ),
        exchange_interval=int(exchange_interval),
        n_walkers_per_replica=int(n_walkers),
        master_seed=int(master_seed),
        world_size=int(world_size),
        collect_replica0_interval=int(collect_replica0_interval),
        shared_explore=bool(shared_explore),
        leading_ndim=int(leading_ndim),
        aux_cv_names=tuple(aux_names),
        dump_cv_names=tuple(dump_names),
        bias_engine=str(bias_engine),
        leading_pace=int(leading_pace),
        deterministic=bool(deterministic),
        replica_tempering_mode=replica_cfg.mode,
        kernel_integrator=kernel_integrator,
        schedule_power=schedule_power,
        sigma_min_stop=sigma_min_stop,
        sigma_tempering_max=sigma_tempering_max,
    )


def _collect_plumed_biases(explore_biases: Sequence[Any] | None) -> list[Any]:
    from tps_cofolding.physics.bias.plumed_bias import PlumedBias
    from tps_cofolding.physics.bias.plumed_composite import PlumedCompositeBias

    found: list[Any] = []
    for bias in explore_biases or []:
        if isinstance(bias, (PlumedBias, PlumedCompositeBias)):
            found.append(bias)
        elif isinstance(bias, ScaledExploreBias) and isinstance(
            bias.inner, (PlumedBias, PlumedCompositeBias),
        ):
            found.append(bias.inner)
    return found


def _finalize_plumed_biases(explore_biases: Sequence[Any] | None) -> None:
    for bias in _collect_plumed_biases(explore_biases):
        try:
            bias.finalize()
        except Exception as exc:
            logger.warning("PLUMED finalize failed for %s: %s", bias, exc)


def _checkpoint_artifacts_exist(output_dir: Path) -> bool:
    checkpoint_root = output_dir / "checkpoints"
    if not checkpoint_root.is_dir():
        return False
    latest = checkpoint_root / "LATEST"
    if latest.is_file():
        return True
    return any(
        child.is_dir() and (child / "manifest.json").is_file()
        for child in checkpoint_root.iterdir()
        if not child.name.startswith(".staging-")
    )


def _plumed_mpi_comms(
    mpi_comm: Any | None,
    *,
    walkers_mpi: bool,
) -> tuple[Any | None, Any | None]:
    """Return (local_mpi_comm, multisim_mpi_comm) for PLUMED WALKERS_MPI."""
    if not walkers_mpi or mpi_comm is None:
        return mpi_comm, None
    try:
        from mpi4py import MPI  # noqa: PLC0415

        return MPI.COMM_SELF, mpi_comm
    except ImportError:
        return mpi_comm, None


def _plumed_restart_state_files(
    generation_dir: Path,
    replica_index: int,
) -> dict[str, Path]:
    """Map action label -> immutable STATE file from a checkpoint generation."""
    session_id = f"replica_{replica_index}_replica_{replica_index}"
    state_dir = generation_dir / "plumed" / session_id
    if not state_dir.is_dir():
        return {}
    return {path.stem: path for path in state_dir.glob("*.state")}


def _build_plumed_explore_biases(
    replica_cfg: ReplicaExchangeConfig,
    *,
    bias_cfg: Any,
    explore_params: dict[str, Any],
    explore_mode: str,
    aux_cvs: tuple[str, ...],
    out: Path,
    walkers_mpi: bool,
    mpi_comm: Any | None,
    restart: bool = False,
    restart_gen_dir: Path | None = None,
) -> list[Any]:
    from tps_cofolding.physics.bias.plumed_composite import build_oneopes_plumed_bias

    local_comm, multisim_comm = _plumed_mpi_comms(mpi_comm, walkers_mpi=walkers_mpi)
    per_replica_biases: list[Any] = []
    for idx, rep in enumerate(replica_cfg.replicas):
        restart_files = (
            _plumed_restart_state_files(restart_gen_dir, idx)
            if restart and restart_gen_dir is not None
            else None
        )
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
                restart=restart and bool(restart_files),
                restart_state_files=restart_files,
                mpi_comm=local_comm,
                mpi_multisim_comm=multisim_comm,
            ),
        )
    return per_replica_biases


def _pack_evaluator_caches(owners: Sequence[Any]) -> list[dict[str, Any]]:
    caches: list[dict[str, Any]] = []
    for owner in owners:
        cache_fn = getattr(owner, "cache_state_dict", None)
        if callable(cache_fn):
            caches.append(cache_fn())
    return caches


def _restore_evaluator_caches(
    owners: Sequence[Any],
    caches: Sequence[dict[str, Any]],
) -> None:
    for owner, cache in zip(owners, caches, strict=False):
        load_fn = getattr(owner, "load_cache_state_dict", None)
        if callable(load_fn):
            load_fn(cache)


def _resolve_resume_mode(
    settings: _CheckpointSettings,
    output_dir: Path,
    *,
    resume_from: Path | None,
) -> tuple[bool, Path | None]:
    has_artifacts = _checkpoint_artifacts_exist(output_dir)
    if resume_from is not None:
        return True, resume_from
    mode = settings.resume
    if mode == "required":
        if not has_artifacts:
            raise CheckpointError("resume=required but no checkpoint artifacts found")
        return True, None
    if mode == "never":
        if has_artifacts:
            raise CheckpointError("resume=never but checkpoint artifacts already exist")
        return False, None
    if has_artifacts:
        return True, None
    return False, None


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
                {**explore_cfg, "kbt": rep.kbt},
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


def _resolve_reweight_cv_index(
    reweight_cv: str,
    *,
    stored_cv_names: Sequence[str],
    sample_cv_len: int,
) -> int:
    """Map ``reweight_cv`` to a column index in stored replica-0 samples."""
    if sample_cv_len < 1:
        raise ValueError("replica-0 samples have no CV columns for reweighting")
    if reweight_cv in stored_cv_names:
        idx = stored_cv_names.index(reweight_cv)
    else:
        logger.warning(
            "reweight_cv %r not in stored replica-0 CVs %s; using column 0",
            reweight_cv,
            list(stored_cv_names),
        )
        idx = 0
    if idx >= sample_cv_len:
        raise ValueError(
            f"reweight_cv {reweight_cv!r} maps to index {idx} but samples only "
            f"have {sample_cv_len} CV column(s) {list(stored_cv_names)}",
        )
    return idx


def _is_thermal_tempering_mode(replica_cfg: ReplicaExchangeConfig) -> bool:
    return replica_cfg.mode == "thermal_tempering"


def _is_noise_tempering_mode(replica_cfg: ReplicaExchangeConfig) -> bool:
    return replica_cfg.mode == "noise_tempering_edm"


def _is_score_tempering_mode(replica_cfg: ReplicaExchangeConfig) -> bool:
    return replica_cfg.mode == "score_tempering"


def _is_cv_umbrella_mode(replica_cfg: ReplicaExchangeConfig) -> bool:
    return replica_cfg.mode == "cv_umbrella"


def _is_cv_tempering_mode(replica_cfg: ReplicaExchangeConfig) -> bool:
    """True when replicas use a shared explore bias with per-replica scale."""
    if replica_cfg.mode in {
        "thermal_tempering",
        "noise_tempering_edm",
        "score_tempering",
        "cv_umbrella",
    }:
        return False
    if replica_cfg.mode == "cv_tempering":
        return True
    return any(
        not math.isclose(float(rep.bias_scale), 1.0, rel_tol=0.0, abs_tol=1e-12)
        for rep in replica_cfg.replicas
    )


def _build_shared_explore_bias(
    replica_cfg: ReplicaExchangeConfig,
    *,
    explore_cfg: dict[str, Any],
    device: str,
    work_dir: Path,
    mpi_comm: Any | None,
    kbt0: float,
) -> Any:
    """One shared OPES-Explore at ``kbt0`` with multi-walker deposit bookkeeping."""
    shared_dir = work_dir / "shared_explore"
    shared_dir.mkdir(parents=True, exist_ok=True)
    n = len(replica_cfg.replicas)
    explore_cfg_shared = {
        **explore_cfg,
        "kbt": float(kbt0),
        "params": {
            **dict(explore_cfg.get("params") or {}),
            "num_walkers": int(n),
        },
    }
    shared = build_bias_from_config(
        explore_cfg_shared,
        device=device,
        work_dir=shared_dir,
        mpi_comm=mpi_comm,
    )
    if hasattr(shared, "num_walkers"):
        shared.num_walkers = int(n)
    return shared


def _build_cv_tempering_stacks(
    replica_cfg: ReplicaExchangeConfig,
    *,
    explore_cfg: dict[str, Any],
    device: str,
    work_dir: Path,
    mpi_comm: Any | None,
) -> tuple[list[Any], list[Any | None], list[tuple[Any, ...]]]:
    """One shared OPES-Explore bias with per-replica ScaledExploreBias wrappers."""
    kbts = {float(rep.kbt) for rep in replica_cfg.replicas}
    if len(kbts) != 1:
        raise ValueError(
            "cv_tempering requires uniform kbt across replicas; "
            f"got {sorted(kbts)}",
        )
    kbt0 = next(iter(kbts))
    n = len(replica_cfg.replicas)
    shared = _build_shared_explore_bias(
        replica_cfg,
        explore_cfg=explore_cfg,
        device=device,
        work_dir=work_dir,
        mpi_comm=mpi_comm,
        kbt0=float(kbt0),
    )
    explore_biases = [
        ScaledExploreBias(shared, bias_scale=float(rep.bias_scale))
        for rep in replica_cfg.replicas
    ]
    return explore_biases, [None] * n, [()] * n


def _build_score_tempering_stacks(
    replica_cfg: ReplicaExchangeConfig,
    *,
    explore_cfg: dict[str, Any],
    device: str,
    work_dir: Path,
    mpi_comm: Any | None,
    n_walkers_per_replica: int,
) -> tuple[list[Any], list[Any | None], list[tuple[Any, ...]]]:
    validate_score_tempering_config(replica_cfg, n_walkers_per_replica=n_walkers_per_replica)
    kbts = {float(rep.kbt) for rep in replica_cfg.replicas}
    kbt0 = float(next(iter(kbts)))
    n = len(replica_cfg.replicas)
    shared = _build_shared_explore_bias(
        replica_cfg,
        explore_cfg=explore_cfg,
        device=device,
        work_dir=work_dir,
        mpi_comm=mpi_comm,
        kbt0=kbt0,
    )
    return [shared for _ in range(n)], [None] * n, [()] * n


def _build_cv_umbrella_stacks(
    replica_cfg: ReplicaExchangeConfig,
    *,
    explore_cfg: dict[str, Any],
    device: str,
    work_dir: Path,
    mpi_comm: Any | None,
    umbrella_cv_index: int = 0,
) -> tuple[list[Any], list[Any | None], list[tuple[Any, ...]]]:
    """Shared OPES-Explore plus per-replica harmonic umbrella on one leading CV."""
    validate_cv_umbrella_config(replica_cfg)
    kbts = {float(rep.kbt) for rep in replica_cfg.replicas}
    kbt0 = float(next(iter(kbts)))
    n = len(replica_cfg.replicas)
    shared = _build_shared_explore_bias(
        replica_cfg,
        explore_cfg=explore_cfg,
        device=device,
        work_dir=work_dir,
        mpi_comm=mpi_comm,
        kbt0=kbt0,
    )
    explore_biases = [shared for _ in range(n)]
    aux_list: list[tuple[Any, ...]] = []
    for rep in replica_cfg.replicas:
        umb = HarmonicUmbrellaBias(
            center=float(rep.umbrella_center),
            kappa=float(rep.umbrella_kappa),
            kbt=float(kbt0),
        )
        aux_list.append((SliceCVBias(umb, cv_index=int(umbrella_cv_index)),))
    return explore_biases, [None] * n, aux_list


def _build_noise_tempering_stacks(
    replica_cfg: ReplicaExchangeConfig,
    *,
    explore_cfg: dict[str, Any],
    device: str,
    work_dir: Path,
    mpi_comm: Any | None,
) -> tuple[list[Any], list[Any | None], list[tuple[Any, ...]]]:
    """Shared OPES explore; per-replica churn-noise scaling happens in the diffusion kernel."""
    validate_noise_tempering_config(replica_cfg)
    kbts = {float(rep.kbt) for rep in replica_cfg.replicas}
    kbt0 = float(next(iter(kbts)))
    n = len(replica_cfg.replicas)
    shared = _build_shared_explore_bias(
        replica_cfg,
        explore_cfg=explore_cfg,
        device=device,
        work_dir=work_dir,
        mpi_comm=mpi_comm,
        kbt0=kbt0,
    )
    explore_biases = [shared for _ in range(n)]
    return explore_biases, [None] * n, [()] * n


def _build_thermal_tempering_stacks(
    replica_cfg: ReplicaExchangeConfig,
    *,
    explore_cfg: dict[str, Any],
    device: str,
    work_dir: Path,
    mpi_comm: Any | None,
    kbt0: float,
) -> tuple[list[Any], list[Any | None], list[tuple[Any, ...]]]:
    """Shared OPES at ``kbt0``; each replica uses the same bias object (T-RE ladder)."""
    n = len(replica_cfg.replicas)
    shared = _build_shared_explore_bias(
        replica_cfg,
        explore_cfg=explore_cfg,
        device=device,
        work_dir=work_dir,
        mpi_comm=mpi_comm,
        kbt0=float(kbt0),
    )
    explore_biases = [shared for _ in range(n)]
    return explore_biases, [None] * n, [()] * n


def _thermal_log_weights_from_samples(
    samples: Sequence[Any],
    *,
    kbt0: float,
) -> Any:
    """Build thermal-tempering log-weights; raises if U / kbt metadata missing."""
    rows = filter_replica_samples(list(samples))
    if not rows:
        raise ValueError("no samples for thermal-tempering reweighting")
    if any(r.physical_energy is None or r.replica_kbt is None for r in rows):
        raise ValueError(
            "thermal_tempering reweighting requires physical_energy and "
            "replica_kbt on every sample",
        )
    return thermal_tempering_log_weights(
        [float(r.explore_bias_kbt) for r in rows],
        [float(r.physical_energy) for r in rows],  # type: ignore[arg-type]
        [float(r.replica_kbt) for r in rows],  # type: ignore[arg-type]
        kbt0=float(kbt0),
    )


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
    collect_replica0_interval: int | None = None,
    seed: int | None = None,
    checkpoint_interval: int | None = None,
    checkpoint_keep_last: int | None = None,
    resume: str | None = None,
    resume_from: str | Path | None = None,
    reshuffle_prob: float | None = None,
    rank: int = 0,
    world_size: int = 1,
) -> dict[str, Any]:
    """Execute OneOPES replica exchange from a parsed campaign YAML."""
    replica_cfg = replica_configs_from_campaign(campaign)
    thermal_tempering = _is_thermal_tempering_mode(replica_cfg)
    thermal_kbt0: float | None = None
    if thermal_tempering:
        replica_cfg, thermal_kbt0 = expand_thermal_tempering_config(replica_cfg)
        logger.info(
            "Thermal tempering enabled: kbt_0=%.6g  λ ladder=%s  effective kBT=%s",
            thermal_kbt0,
            [float(r.bias_scale) for r in replica_cfg.replicas],
            [float(r.kbt) for r in replica_cfg.replicas],
        )
    _warn_cpu_oversubscription(len(replica_cfg.replicas), int(n_walkers))
    bias_cfg = resolve_bias_config_from_campaign(campaign)
    study_block_early = campaign.get("study") or {}
    if reshuffle_prob is None:
        reshuffle_prob = float(study_block_early.get("reshuffle_prob", 0.0))
    else:
        reshuffle_prob = float(reshuffle_prob)
    shoot_min_frac = float(study_block_early.get("shoot_min_frac", 0.0))

    has_multithermal = any(
        rep.multithermal_temp_max is not None for rep in replica_cfg.replicas
    )
    explore_params = dict(bias_cfg.params)
    if walkers_mpi:
        explore_params["walkers_mpi"] = True
    explore_mode = str(explore_params.pop("oneopes_mode", "oneopes"))
    aux_cvs_raw = explore_params.pop("aux_cvs", None)
    aux_cvs = tuple(str(c) for c in (aux_cvs_raw or ()))
    study_block = campaign.get("study") or {}
    fes_cfg_early = study_block.get("fes") or {}
    dump_cvs = parse_dump_cvs(fes_cfg_early if isinstance(fes_cfg_early, dict) else {})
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
    cv_tempering = _is_cv_tempering_mode(replica_cfg)
    cv_umbrella = _is_cv_umbrella_mode(replica_cfg)
    noise_tempering = _is_noise_tempering_mode(replica_cfg)
    score_tempering = _is_score_tempering_mode(replica_cfg)
    rollout_block = campaign.get("rollout") or {}
    yaml_integrator = rollout_block.get("integrator")
    if yaml_integrator is not None and str(integrator).lower() == "heun":
        integrator = str(yaml_integrator)
    if score_tempering and str(integrator).lower() == "heun":
        integrator = "euler"
        logger.info("score_tempering: defaulting integrator to euler (reverse-SDE kernel)")
    tempering_mode = (
        "score_tempering"
        if score_tempering
        else "noise_tempering_edm"
        if noise_tempering
        else "thermal_tempering"
        if thermal_tempering
        else None
    )
    if noise_tempering:
        validate_noise_tempering_config(replica_cfg)
    if score_tempering:
        validate_score_tempering_config(replica_cfg, n_walkers_per_replica=int(n_walkers))
        if str(integrator).lower() == "heun":
            raise ValueError(
                "score_tempering requires reverse-SDE Euler kernel; "
                "set rollout.integrator to euler or use score_tempering mode "
                "which selects BoltzReverseSDEKernel automatically",
            )
        if int(n_walkers) > 1:
            raise ValueError("score_tempering requires n_walkers=1")
    if thermal_tempering and has_multithermal:
        raise ValueError(
            "thermal_tempering cannot be combined with multithermal replicas",
        )
    if thermal_tempering and aux_cvs:
        raise ValueError(
            "thermal_tempering does not support auxiliary MultiCV replicas yet",
        )
    if cv_tempering and has_multithermal:
        raise ValueError(
            "cv_tempering cannot be combined with multithermal replicas; "
            "use uniform kbt + bias_scale ladder instead",
        )
    if cv_tempering and aux_cvs:
        raise ValueError(
            "cv_tempering does not support auxiliary MultiCV replicas yet",
        )
    if noise_tempering and has_multithermal:
        raise ValueError(
            "noise_tempering_edm cannot be combined with multithermal replicas",
        )
    if noise_tempering and aux_cvs:
        raise ValueError(
            "noise_tempering_edm does not support auxiliary MultiCV replicas yet",
        )
    if score_tempering and has_multithermal:
        raise ValueError(
            "score_tempering cannot be combined with multithermal replicas",
        )
    if score_tempering and aux_cvs:
        raise ValueError(
            "score_tempering does not support auxiliary MultiCV replicas yet",
        )
    if score_tempering and (thermal_tempering or cv_tempering or noise_tempering or cv_umbrella):
        raise ValueError("score_tempering cannot be combined with other replica modes")
    if cv_umbrella and (thermal_tempering or cv_tempering or noise_tempering or score_tempering):
        raise ValueError("cv_umbrella cannot be combined with other replica modes")
    if cv_umbrella and has_multithermal:
        raise ValueError("cv_umbrella cannot be combined with multithermal replicas")
    if cv_umbrella and aux_cvs:
        raise ValueError("cv_umbrella does not support auxiliary MultiCV replicas yet")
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

    ckpt_settings = _parse_checkpoint_settings(campaign)
    if resume is not None:
        ckpt_settings = _CheckpointSettings(
            enabled=ckpt_settings.enabled,
            interval_rounds=ckpt_settings.interval_rounds,
            keep_last=ckpt_settings.keep_last,
            resume=str(resume).lower(),
            exact=ckpt_settings.exact,
        )
    if checkpoint_interval is not None:
        ckpt_settings = _CheckpointSettings(
            enabled=ckpt_settings.enabled,
            interval_rounds=int(checkpoint_interval),
            keep_last=ckpt_settings.keep_last,
            resume=ckpt_settings.resume,
            exact=ckpt_settings.exact,
        )
    if checkpoint_keep_last is not None:
        ckpt_settings = _CheckpointSettings(
            enabled=ckpt_settings.enabled,
            interval_rounds=ckpt_settings.interval_rounds,
            keep_last=int(checkpoint_keep_last),
            resume=ckpt_settings.resume,
            exact=ckpt_settings.exact,
        )

    target_rounds = int(n_rounds)
    if ckpt_settings.exact:
        configure_exact_runtime(strict=True)
    master_seed = _resolve_master_seed(campaign, cli_seed=seed)
    rank_seed = seed_rank(master_seed, rank)
    driver_rng = random.Random(rank_seed)
    do_resume, resume_path = _resolve_resume_mode(
        ckpt_settings,
        out,
        resume_from=Path(resume_from) if resume_from is not None else None,
    )

    evaluator_owners: list[Any] = []
    kernel_context: dict[str, Any] | None = None
    if kernel is None or cv_fn is None:
        resolved_yaml = _resolve_yaml_path(campaign, Path(yaml_path) if yaml_path else None)
        if score_tempering:
            kernel, kernel_context = build_live_boltz_score_tempering_kernel(
                campaign,
                yaml_path=resolved_yaml,
                device=device,
                n_sde_steps=n_sde_steps,
                multiplicity=max(1, int(n_walkers)),
                seed=rank_seed,
            )
        else:
            kernel, kernel_context = build_live_boltz_kernel(
                campaign,
                yaml_path=resolved_yaml,
                device=device,
                n_sde_steps=n_sde_steps,
                integrator=integrator,
                multiplicity=max(1, int(n_walkers)),
                seed=rank_seed,
            )
        if cv_fn is None:
            need_extended = bool(aux_cvs) or bool(dump_cvs)
            if need_extended:
                cv_fn, leading_ndim, aux_names = build_oneopes_study_cv_fn(
                    campaign,
                    bias_cfg,
                    aux_cvs=aux_cvs,
                    dump_cvs=dump_cvs,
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
    else:
        leading_ndim = len(bias_cfg.cvs)
        aux_names = aux_cvs

    if dump_cvs:
        benchmark = str((campaign.get("system") or {}).get("benchmark", "")).strip().lower()
        validate_dump_cvs_known(
            dump_cvs,
            bias_cvs=bias_cfg.cvs,
            aux_names=aux_names,
            benchmark=benchmark,
        )

    energy_meta: dict[str, Any] = {}
    if energy_fn is None:
        energy_fn = build_study_energy_fn(campaign, replica_cfg)
        if energy_fn is not None:
            from tps_cofolding.physics.bias.cv_registry import make_gpu_cv_fn_from_specs

            topo = (campaign.get("system") or {}).get("boltz_prep_dir")
            _efn, _, _, owners = make_gpu_cv_fn_from_specs(
                ["openmm_energy"],
                topo_npz=topo,
                return_stateful_evaluators=True,
            )
            evaluator_owners.extend(owners)
        else:
            energy_fn, energy_meta = build_oneopes_boltzmann_energy_fn(
                campaign,
                kernel_context,
                device=device,
            )
            if energy_fn is not None:
                logger.info(
                    "Boltzmann energy_fn enabled: resolved=%s amaro_device=%s",
                    energy_meta.get("energy_backend_resolved"),
                    energy_meta.get("amaro_device"),
                )
    if has_multithermal and energy_fn is None:
        raise ValueError(
            "OneOPES multithermal replicas require a physical energy backend; "
            "none could be resolved from the campaign configuration",
        )
    if thermal_tempering and energy_fn is None:
        raise ValueError(
            "thermal_tempering requires a physical energy backend (e.g. AMARO); "
            "none could be resolved from the campaign configuration",
        )

    resume_gen_dir: Path | None = None

    if bias_cfg.engine == "plumed":
        explore_bias = None
        explore_biases = None  # built after checkpoint manager when resume dir is known
        multithermal_biases = [None] * len(replica_cfg.replicas)
        auxiliary_biases_list = None
    elif thermal_tempering:
        assert thermal_kbt0 is not None
        explore_bias = None
        explore_biases, multithermal_biases, auxiliary_biases_list = (
            _build_thermal_tempering_stacks(
                replica_cfg,
                explore_cfg=explore_cfg,
                device=device,
                work_dir=out,
                mpi_comm=mpi_comm,
                kbt0=float(thermal_kbt0),
            )
        )
        shared_explore = False
        logger.info(
            "Thermal tempering MH: π_i ∝ exp[-β_i(U+V)] with β_i=β_0/λ_i; "
            "swaps use log α = (β_i-β_j)(H_i-H_j), H=U+V",
        )
    elif score_tempering:
        explore_bias = None
        explore_biases, multithermal_biases, auxiliary_biases_list = (
            _build_score_tempering_stacks(
                replica_cfg,
                explore_cfg=explore_cfg,
                device=device,
                work_dir=out,
                mpi_comm=mpi_comm,
                n_walkers_per_replica=int(n_walkers),
            )
        )
        shared_explore = False
        logger.info(
            "Score tempering (reverse-SDE): per-replica score_scale ladder=%s; "
            "reweight with explore_bias_kbt + rescorable path weight",
            [float(r.score_scale) for r in replica_cfg.replicas],
        )
    elif noise_tempering:
        explore_bias = None
        explore_biases, multithermal_biases, auxiliary_biases_list = (
            _build_noise_tempering_stacks(
                replica_cfg,
                explore_cfg=explore_cfg,
                device=device,
                work_dir=out,
                mpi_comm=mpi_comm,
            )
        )
        shared_explore = False
        logger.info(
            "Noise tempering (EDM): per-replica noise_scale ladder=%s; "
            "reweight with explore_bias_kbt + log_path_weight",
            [float(r.noise_scale) for r in replica_cfg.replicas],
        )
    elif cv_tempering:
        explore_bias = None
        explore_biases, multithermal_biases, auxiliary_biases_list = (
            _build_cv_tempering_stacks(
                replica_cfg,
                explore_cfg=explore_cfg,
                device=device,
                work_dir=out,
                mpi_comm=mpi_comm,
            )
        )
        shared_explore = False
    elif cv_umbrella:
        validate_cv_umbrella_config(replica_cfg)
        explore_bias = None
        explore_biases, multithermal_biases, auxiliary_biases_list = (
            _build_cv_umbrella_stacks(
                replica_cfg,
                explore_cfg=explore_cfg,
                device=device,
                work_dir=out,
                mpi_comm=mpi_comm,
                umbrella_cv_index=0,
            )
        )
        shared_explore = False
        logger.info(
            "CV umbrella ladder: centers=%s kappa=%s (leading CV index 0); "
            "reweight with explore_bias_kbt including umbrella V/kBT",
            [float(r.umbrella_center) for r in replica_cfg.replicas],
            [float(r.umbrella_kappa) for r in replica_cfg.replicas],
        )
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
    if not score_tempering:
        validate_oneopes_cadence(
            leading_pace=bias_cfg.pace,
            exchange_interval=replica_cfg.exchange_interval,
            multithermal_pace=expected_multithermal_pace(bias_cfg.pace)
            if has_multithermal
            else None,
        )
    logger.info(
        "OneOPES cadence: leading_pace=%s exchange_interval=%s (expected %s) "
        "multithermal_pace=%s reshuffle_prob=%s shoot_min_frac=%s",
        bias_cfg.pace,
        replica_cfg.exchange_interval,
        expected_exchange if not score_tempering else "n/a (score_tempering)",
        expected_multithermal_pace(bias_cfg.pace) if has_multithermal else "n/a",
        reshuffle_prob,
        shoot_min_frac,
    )

    if collect_replica0_interval is None:
        collect_replica0_interval = (
            1 if int(target_rounds) <= 10_000 else max(1, int(target_rounds) // 1000)
        )
    logger.info(
        "Replica-0 collection interval: every %s MC steps (%s samples expected)",
        collect_replica0_interval,
        int(target_rounds) // int(collect_replica0_interval),
    )

    compatibility = _build_compatibility_spec(
        explore_mode=explore_mode,
        replica_cfg=replica_cfg,
        bias_engine=bias_cfg.engine,
        leading_pace=bias_cfg.pace,
        exchange_interval=replica_cfg.exchange_interval,
        n_walkers=int(n_walkers),
        master_seed=master_seed,
        world_size=int(world_size),
        collect_replica0_interval=int(collect_replica0_interval),
        shared_explore=shared_explore,
        leading_ndim=int(leading_ndim),
        aux_names=tuple(aux_names),
        dump_names=tuple(dump_cvs),
        deterministic=ckpt_settings.exact,
        kernel_integrator=(
            str(kernel_context.get("integrator"))
            if kernel_context and kernel_context.get("integrator") is not None
            else str(integrator)
        ),
        schedule_power=(
            float(kernel_context["schedule_power"])
            if kernel_context and kernel_context.get("schedule_power") is not None
            else None
        ),
        sigma_min_stop=(
            float(kernel_context["sigma_min_stop"])
            if kernel_context and kernel_context.get("sigma_min_stop") is not None
            else None
        ),
        sigma_tempering_max=(
            float(kernel_context["sigma_tempering_max"])
            if kernel_context and kernel_context.get("sigma_tempering_max") is not None
            else None
        ),
    )

    if do_resume and not ckpt_settings.enabled:
        logger.warning("Resume requested but checkpoint.enabled=false; starting fresh")
        do_resume = False

    checkpoint_manager: OneOPESCheckpointManager | None = None
    if ckpt_settings.enabled:
        checkpoint_manager = OneOPESCheckpointManager(
            out,
            compatibility=compatibility,
            rank=int(rank),
            world_size=int(world_size),
            keep_last=ckpt_settings.keep_last,
        )
        OneOPESCheckpointManager.install_signal_handlers()

    if bias_cfg.engine == "plumed":
        if do_resume and checkpoint_manager is not None:
            if resume_path is not None and resume_path.is_dir():
                resume_gen_dir = resume_path
            else:
                resume_gen_dir = checkpoint_manager.discover_latest()
        explore_biases = _build_plumed_explore_biases(
            replica_cfg,
            bias_cfg=bias_cfg,
            explore_params=explore_params,
            explore_mode=explore_mode,
            aux_cvs=aux_cvs,
            out=out,
            walkers_mpi=walkers_mpi,
            mpi_comm=mpi_comm,
            restart=do_resume and resume_gen_dir is not None,
            restart_gen_dir=resume_gen_dir,
        )

    initial_state = None
    resumed_from: str | None = None
    rng_snapshot = None
    if do_resume and checkpoint_manager is not None:
        if resume_gen_dir is None:
            if resume_path is not None and resume_path.is_dir():
                resume_gen_dir = resume_path
            else:
                resume_gen_dir = checkpoint_manager.discover_latest()
        if resume_gen_dir is None:
            raise CheckpointError("resume requested but no valid checkpoint generation found")
        gen_dir = resume_gen_dir
        checkpoint_manager.validate_manifest(gen_dir, runtime_spec=compatibility)
        payload = checkpoint_manager.load_rank_state(int(rank), generation=gen_dir)
        manifest = checkpoint_manager.validate_manifest(gen_dir, runtime_spec=compatibility)
        checkpoint_master = manifest.get("master_seed")
        if checkpoint_master is not None and int(checkpoint_master) != int(master_seed):
            raise CheckpointError(
                f"supplied seed {master_seed} differs from checkpoint seed {checkpoint_master}",
            )
        initial_state, rng_snapshot = restore_run_state_from_checkpoint(
            payload,
            device=device,
            bias_engine=bias_cfg.engine,
        )
        validate_resume_target(
            completed_round=initial_state.completed_round,
            target_rounds=target_rounds,
        )
        cache_payload = payload.get("evaluator_caches")
        if cache_payload and evaluator_owners:
            _restore_evaluator_caches(evaluator_owners, cache_payload)
        if bias_cfg.engine == "plumed" and explore_biases is not None:
            restore_or_replay_plumed(
                explore_biases,
                gen_dir,
                payload,
                completed_round=initial_state.completed_round,
            )
            attach_plumed_to_replicas(initial_state.replicas, explore_biases)
        elif explore_biases is not None:
            explore_biases = [rep.explore_bias for rep in initial_state.replicas]
            multithermal_biases = [rep.multithermal_bias for rep in initial_state.replicas]
            auxiliary_biases_list = [rep.auxiliary_biases for rep in initial_state.replicas]
        if rng_snapshot is not None:
            restore_rng(rng_snapshot, driver_rng)
        resumed_from = gen_dir.name
        logger.info(
            "Resuming from %s at completed_round=%s (target=%s)",
            resumed_from,
            initial_state.completed_round,
            target_rounds,
        )

    additional_rounds = max(0, target_rounds - (initial_state.completed_round if initial_state else 0))

    path_mh_log_ratio_fn = None
    study_block = campaign.get("study") or {}
    if bool(study_block.get("pathwise_mh", False)):
        from tps_cofolding.evaluation.tps.pathwise_mh import (
            make_exact_pathwise_log_ratio_fn,
        )

        path_mh_log_ratio_fn = make_exact_pathwise_log_ratio_fn()
        logger.info(
            "Exact pathwise MH enabled (study.pathwise_mh=true): "
            "α = A min(1, exp[-β(ΔU+ΔV) + Δlog q_fwd + Δlog K_rev]) "
            "with K_rev = churn × SE(3) translation (Haar cancels; "
            "centering/Heun/align in F). See notes/pathwise_boltzmann_tps_mh.tex",
        )

    runner_kwargs: dict[str, Any] = dict(
        kernel=kernel,
        cv_fn=cv_fn,
        replica_configs=replica_cfg.replicas,
        n_rounds=additional_rounds,
        exchange_interval=replica_cfg.exchange_interval,
        explore_bias=explore_bias,
        multithermal_biases=multithermal_biases,
        energy_fn=energy_fn,
        leading_ndim=leading_ndim,
        aux_cv_names=tuple(aux_names),
        rng=driver_rng,
        collect_replica0_interval=int(collect_replica0_interval),
        reshuffle_prob=float(reshuffle_prob),
        shoot_min_frac=float(shoot_min_frac),
    )
    if path_mh_log_ratio_fn is not None:
        runner_kwargs["path_mh_log_ratio_fn"] = path_mh_log_ratio_fn
    if explore_biases is not None:
        runner_kwargs["explore_biases"] = explore_biases
        runner_kwargs["shared_explore"] = shared_explore
    if auxiliary_biases_list is not None:
        runner_kwargs["auxiliary_biases_list"] = auxiliary_biases_list
    if int(n_walkers) > 1:
        runner_kwargs["n_walkers_per_replica"] = int(n_walkers)
    if score_tempering:
        runner_kwargs["score_tempering"] = True
    if noise_tempering:
        runner_kwargs["noise_tempering"] = True
    if tempering_mode is not None:
        runner_kwargs["tempering_mode"] = tempering_mode
    if initial_state is not None:
        runner_kwargs["initial_state"] = initial_state

    hooks: CheckpointRoundHooks | None = None
    if checkpoint_manager is not None and ckpt_settings.enabled:
        runtime = CheckpointRuntime(
            driver_rng=driver_rng,
            rank=int(rank),
            world_size=int(world_size),
            master_seed=master_seed,
            rank_seed=rank_seed,
            target_rounds=target_rounds,
            explore_biases=_collect_plumed_biases(explore_biases),
            evaluator_caches=_pack_evaluator_caches(evaluator_owners) or None,
            exact_runtime=ckpt_settings.exact,
        )
        interval = (
            ckpt_settings.interval_rounds
            if ckpt_settings.interval_rounds > 0
            else max(1, target_rounds)
        )
        stored_cv_names_live = stored_replica0_cv_names(
            bias_cfg.cvs,
            aux_names,
            dump_cvs=dump_cvs,
        )
        fes_cfg_live = (campaign.get("study") or {}).get("fes") or {}

        def _on_checkpoint(gen_dir: Path, state: Any) -> None:
            if dump_cvs:
                try_write_replica0_cv_dump(
                    state.replica0_samples,
                    out_json=Path(gen_dir) / "replica0_cv_dump.json",
                    out_png=None,
                    dump_cvs=dump_cvs,
                    stored_cv_names=stored_cv_names_live,
                    fes_cfg=fes_cfg_live if isinstance(fes_cfg_live, dict) else {},
                    bias_sigma=explore_params.get("sigma", 0.2),
                )
                try_write_all_replicas_cv_dump(
                    state.all_replica_samples,
                    out_json=Path(gen_dir) / "all_replicas_cv_dump.json",
                    dump_cvs=dump_cvs,
                    stored_cv_names=stored_cv_names_live,
                    fes_cfg=fes_cfg_live if isinstance(fes_cfg_live, dict) else {},
                    bias_sigma=explore_params.get("sigma", 0.2),
                    n_replicas=len(state.replicas),
                )
            # Warn when explore bias has collapsed to the ε floor (no drive left).
            try:
                from tps_cofolding.evaluation.tps.prior_explore_metrics import (
                    bias_v_contrast_kbt,
                    warn_if_bias_saturated,
                )
                from tps_cofolding.evaluation.tps.replica_exchange import (
                    ScaledExploreBias,
                )

                probe = None
                if explore_biases:
                    b0 = explore_biases[0]
                    probe = b0.inner if isinstance(b0, ScaledExploreBias) else b0
                if probe is not None and hasattr(probe, "evaluate"):
                    fes_live = fes_cfg_live if isinstance(fes_cfg_live, dict) else {}
                    g_min = fes_live.get("dump_grid_min")
                    g_max = fes_live.get("dump_grid_max")
                    _, _, contrast = bias_v_contrast_kbt(
                        probe,
                        n_bins=24,
                        grid_min=g_min,
                        grid_max=g_max,
                    )
                    msg = warn_if_bias_saturated(contrast)
                    if msg:
                        logger.warning("%s (checkpoint=%s)", msg, Path(gen_dir).name)
            except Exception as exc:  # noqa: BLE001 — diagnostic only
                logger.debug("bias saturation check skipped: %s", exc)

        hooks = CheckpointRoundHooks(
            checkpoint_manager,
            runtime,
            interval_rounds=interval,
            target_rounds=target_rounds,
            plumed_biases=_collect_plumed_biases(explore_biases),
            on_checkpoint=_on_checkpoint,
        )
        runner_kwargs["hooks"] = hooks

        if not do_resume:
            fresh_state = init_oneopes_state(
                kernel,
                cv_fn,
                replica_cfg.replicas,
                explore_bias=explore_bias,
                explore_biases=explore_biases,
                multithermal_biases=multithermal_biases,
                auxiliary_biases_list=auxiliary_biases_list,
                shared_explore=shared_explore,
                score_tempering=score_tempering,
                noise_tempering=noise_tempering,
            )
            gen0 = checkpoint_manager.save_generation(
                fresh_state,
                CheckpointRuntime(
                    driver_rng=driver_rng,
                    rank=int(rank),
                    world_size=int(world_size),
                    master_seed=master_seed,
                    rank_seed=rank_seed,
                    target_rounds=target_rounds,
                    explore_biases=_collect_plumed_biases(explore_biases),
                    evaluator_caches=_pack_evaluator_caches(evaluator_owners) or None,
                    exact_runtime=ckpt_settings.exact,
                ),
            )
            if dump_cvs:
                _on_checkpoint(gen0, fresh_state)
            runner_kwargs["initial_state"] = fresh_state
            runner_kwargs["n_rounds"] = additional_rounds

    runner = run_oneopes_batched if int(n_walkers) > 1 else run_oneopes
    try:
        result = runner(**runner_kwargs)
    finally:
        _finalize_plumed_biases(explore_biases)

    fes_summary: dict[str, Any] | None = None
    cv_dump_summary: dict[str, Any] | None = None
    all_cv_dump_summary: dict[str, Any] | None = None
    fes_samples = (
        result.all_replica_samples
        if (thermal_tempering or noise_tempering or score_tempering) and result.all_replica_samples
        else result.replica0_samples
    )
    if fes_samples:
        study = campaign.get("study") or {}
        fes_cfg = study.get("fes") or {}
        reweight_cv = str(fes_cfg.get("reweight_cv", "phi"))
        stored_cv_names = stored_replica0_cv_names(
            bias_cfg.cvs,
            aux_names,
            dump_cvs=dump_cvs,
        )
        sample_cv_len = len(fes_samples[0].cv)
        cv_index = _resolve_reweight_cv_index(
            reweight_cv,
            stored_cv_names=stored_cv_names,
            sample_cv_len=sample_cv_len,
        )
        sigma_param = explore_params.get("sigma", 0.2)
        if isinstance(sigma_param, (list, tuple)):
            sigma = float(sigma_param[0]) if cv_index == 0 else float(sigma_param[min(cv_index, len(sigma_param) - 1)])
        else:
            sigma = float(sigma_param)
        grid_min = float(fes_cfg.get("grid_min", -3.14))
        grid_max = float(fes_cfg.get("grid_max", 3.14))
        thermal_log_w = None
        if thermal_tempering:
            try:
                assert thermal_kbt0 is not None
                thermal_log_w = _thermal_log_weights_from_samples(
                    fes_samples,
                    kbt0=float(thermal_kbt0),
                )
            except Exception as exc:
                logger.warning("Thermal-tempering log-weights failed: %s", exc)
        score_log_w = None
        path_log_w = None
        if score_tempering or noise_tempering:
            try:
                path_log_w = reweight_log_weights_for_samples(
                    fes_samples,
                    kbt0=float(bias_cfg.kbt if thermal_kbt0 is None else thermal_kbt0),
                    tempering_mode=tempering_mode,
                )
            except Exception as exc:
                logger.warning("Path-tempering log-weights failed: %s", exc)
        combined_log_w = (
            thermal_log_w
            if thermal_tempering
            else path_log_w
        )
        try:
            fes_summary = compute_replica0_reweight_fes(
                fes_samples,
                cv_index=cv_index,
                kbt=float(bias_cfg.kbt if thermal_kbt0 is None else thermal_kbt0),
                sigma=sigma,
                grid_min=grid_min,
                grid_max=grid_max,
                n_bins=int(fes_cfg.get("n_bins", 100)),
                burnin_fraction=float(fes_cfg.get("burnin_fraction", 0.1)),
                period=float(fes_cfg["period"]) if fes_cfg.get("period") is not None else None,
                log_weights=combined_log_w,
            )
            fes_name = (
                "all_replicas_thermal_reweight_fes.json"
                if thermal_tempering
                else "all_replicas_score_reweight_fes.json"
                if score_tempering
                else "all_replicas_noise_reweight_fes.json"
                if noise_tempering
                else "replica0_reweight_fes.json"
            )
            fes_path = out / fes_name
            atomic_write_json(
                fes_path,
                {
                    k: v.tolist() if hasattr(v, "tolist") else v
                    for k, v in fes_summary.items()
                },
            )
            logger.info(
                "%s reweighted FES: n_samples=%s ess=%.2f cv_index=%s",
                "All-replica thermal"
                if thermal_tempering
                else "All-replica score"
                if score_tempering
                else "All-replica noise"
                if noise_tempering
                else "Replica-0",
                fes_summary.get("n_samples"),
                fes_summary.get("effective_sample_size", 0.0),
                cv_index,
            )
        except Exception as exc:
            logger.warning("FES reweighting failed: %s", exc)

        if dump_cvs:
            dump_payload = try_write_replica0_cv_dump(
                result.replica0_samples if result.replica0_samples else fes_samples,
                out_json=out / "replica0_cv_dump.json",
                out_png=out / "replica0_cv_dump.png",
                dump_cvs=dump_cvs,
                stored_cv_names=stored_cv_names,
                fes_cfg=fes_cfg if isinstance(fes_cfg, dict) else {},
                bias_sigma=explore_params.get("sigma", 0.2),
            )
            if dump_payload is not None:
                cv_dump_summary = {
                    "n_samples": dump_payload.get("n_samples"),
                    "effective_sample_size": dump_payload.get("effective_sample_size"),
                    "dump_cvs": dump_payload.get("dump_cvs"),
                }
            if thermal_tempering and thermal_log_w is not None:
                all_thermal_payload = try_write_replica0_cv_dump(
                    fes_samples,
                    out_json=out / "all_replicas_thermal_cv_dump.json",
                    out_png=out / "all_replicas_thermal_cv_dump.png",
                    dump_cvs=dump_cvs,
                    stored_cv_names=stored_cv_names,
                    fes_cfg=fes_cfg if isinstance(fes_cfg, dict) else {},
                    bias_sigma=explore_params.get("sigma", 0.2),
                    log_weights=thermal_log_w,
                )
                if all_thermal_payload is not None:
                    logger.info(
                        "All-replica thermal CV dump: n=%s ess=%.2f",
                        all_thermal_payload.get("n_samples"),
                        all_thermal_payload.get("effective_sample_size", 0.0),
                    )
            all_dump_payload = try_write_all_replicas_cv_dump(
                result.all_replica_samples,
                out_json=out / "all_replicas_cv_dump.json",
                dump_cvs=dump_cvs,
                stored_cv_names=stored_cv_names,
                fes_cfg=fes_cfg if isinstance(fes_cfg, dict) else {},
                bias_sigma=explore_params.get("sigma", 0.2),
                n_replicas=len(replica_cfg.replicas),
            )
            if all_dump_payload is not None:
                all_cv_dump_summary = {
                    "n_replicas": all_dump_payload.get("n_replicas"),
                    "n_samples_pooled": all_dump_payload.get("n_samples_pooled"),
                    "per_replica_n_samples": all_dump_payload.get("per_replica_n_samples"),
                    "dump_cvs": all_dump_payload.get("dump_cvs"),
                }

    progress = result.progress
    summary = {
        "n_replicas": len(replica_cfg.replicas),
        "n_rounds": target_rounds,
        "completed_round": target_rounds,
        "exchange_interval": replica_cfg.exchange_interval,
        "n_replica0_terminals": len(result.replica0_terminals),
        "n_replica0_samples": len(result.replica0_samples),
        "n_all_replica_samples": len(result.all_replica_samples),
        "seed": master_seed,
        "rank_seed": rank_seed,
        "resumed_from": resumed_from,
        "compatibility_fingerprint": compatibility.fingerprint(),
        "checkpoint_enabled": ckpt_settings.enabled,
    }
    if progress is not None:
        summary["progress"] = {
            "n_shoot": progress.n_shoot,
            "n_shoot_accepted": progress.n_shoot_accepted,
            "n_exchange": progress.n_exchange,
            "n_exchange_accepted": progress.n_exchange_accepted,
        }
    else:
        summary["n_stats"] = len(result.stats)
        summary["n_exchanges"] = sum(1 for s in result.stats if s.get("move") == "exchange")
        summary["n_exchange_accepted"] = sum(
            1 for s in result.stats if s.get("move") == "exchange" and s.get("accepted")
        )
    if fes_summary is not None:
        summary["replica0_fes"] = {
            "n_samples": fes_summary.get("n_samples"),
            "effective_sample_size": fes_summary.get("effective_sample_size"),
            "cv_index": fes_summary.get("cv_index"),
        }
    if cv_dump_summary is not None:
        summary["replica0_cv_dump"] = cv_dump_summary
    if all_cv_dump_summary is not None:
        summary["all_replicas_cv_dump"] = all_cv_dump_summary
    summary_path = out / "oneopes_summary.json"
    atomic_write_json(summary_path, summary)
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
    parser.add_argument("--seed", type=int, default=None, help="Master RNG seed (YAML default if omitted)")
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=None,
        help="Checkpoint every N completed outer rounds (YAML default if omitted)",
    )
    parser.add_argument(
        "--checkpoint-keep-last",
        type=int,
        default=None,
        help="Retain this many valid checkpoint generations (YAML default if omitted)",
    )
    parser.add_argument(
        "--resume",
        choices=("auto", "required", "never"),
        default=None,
        help="Resume policy: auto | required | never",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Explicit checkpoint generation directory to resume from",
    )
    parser.add_argument(
        "--collect-replica0-interval",
        type=int,
        default=None,
        help="Record replica-0 samples every N MC steps (default: 1 if n_rounds<=10k else n_rounds//1000)",
    )
    parser.add_argument(
        "--reshuffle-prob",
        type=float,
        default=None,
        help="TPS reshuffle probability (overrides study.reshuffle_prob; default 0)",
    )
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
                "bias_scale": r.bias_scale,
                "score_scale": r.score_scale,
                "noise_scale": r.noise_scale,
                "umbrella_center": r.umbrella_center,
                "umbrella_kappa": r.umbrella_kappa,
            }
            for r in replica_cfg.replicas
        ],
        "mode": replica_cfg.mode,
        "energy_backend": (campaign.get("system") or {}).get("energy_backend"),
        "integrator": (campaign.get("rollout") or {}).get("integrator"),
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
        collect_replica0_interval=args.collect_replica0_interval,
        seed=args.seed,
        checkpoint_interval=args.checkpoint_interval,
        checkpoint_keep_last=args.checkpoint_keep_last,
        resume=args.resume,
        resume_from=args.resume_from,
        reshuffle_prob=args.reshuffle_prob,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
