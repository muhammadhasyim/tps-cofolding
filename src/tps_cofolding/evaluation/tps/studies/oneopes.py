"""Replica-exchange study driver (per-rung OPES stacks, grouped walkers, and seed-law exchange)."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import secrets
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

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
    align_run_state_cv_columns,
    restore_run_state_from_checkpoint,
    validate_resume_target,
)
from tps_cofolding.physics.bias.plumed_restart import attach_plumed_to_replicas
from tps_cofolding.evaluation.tps.deposit_journal import write_composite_reweight_fes
from tps_cofolding.evaluation.tps.oneopes_fes import (
    per_replica_composite_bias_kbt_fn,
    pooled_fes_out_path,
    resolve_fes_estimators,
    should_normalize_per_replica,
    write_pooled_reweight_fes,
)
from tps_cofolding.evaluation.tps.mbar_live import (
    MbarLiveRefreshHooks,
    apply_deposit_weight_config,
    resolve_deposit_weight_mode,
)
from tps_cofolding.evaluation.tps.fes_box_occupancy import (
    OccupancyFreezeHooks,
    current_update_until,
    parse_occupancy_freeze_config,
    sync_occupancy_freeze,
)
from tps_cofolding.evaluation.tps.opes_convergence_freeze import (
    OpesConvergenceFreezeHooks,
    parse_opes_convergence_freeze_config,
    sync_opes_convergence_freeze,
)
from tps_cofolding.evaluation.tps.oneopes_cv_dump import (
    parse_dump_cvs,
    stored_replica0_cv_names,
    try_write_all_replicas_cv_dump,
    try_write_replica0_cv_dump,
    validate_dump_cvs_known,
)
from tps_cofolding.evaluation.tps.bias_epochs import (
    BIAS_EPOCH_DIRNAME,
    epoch_reweight_inputs,
    write_bias_epoch_snapshot,
)
from tps_cofolding.evaluation.tps.replica_config import (
    MW_MODE,
    ReplicaExchangeConfig,
    expand_mw_slots,
    mw_group_sizes,
    mw_slot_group_indices,
    replica_configs_from_campaign,
    resolved_replica_ladder,
    validate_joint_tempering_config,
    validate_mw_config,
    validate_noise_tempering_config,
    validate_score_tempering_config,
)
from tps_cofolding.evaluation.tps.loop import parse_shoot_index_config
from tps_cofolding.evaluation.tps.replica_exchange import (
    ScaledExploreBias,
    _bias_uses_full_cv,
    init_oneopes_state,
    run_oneopes,
    run_oneopes_batched,
    run_oneopes_distributed_worker,
)
from tps_cofolding.evaluation.tps.structure_dump import (
    KNOWN_STRUCTURE_DUMP_FORMATS,
    KNOWN_STRUCTURE_DUMP_SCOPES,
    StructureDumpRuntime,
    StructureDumpSettings,
)
from tps_cofolding.evaluation.tps.studies._kernel_build import (
    build_live_kernel_for_backend,
    build_oneopes_study_cv_fn,
    _resolve_topo_npz,
    build_study_cv_fn_with_context,
)
from tps_cofolding.io.boltz_npz_export import load_topo
from tps_cofolding.utils.atomic_json import atomic_write_json
from tps_cofolding.physics.bias.introspection import as_composite_oneopes_bias
from tps_cofolding.physics.bias.factory import (
    NO_BIAS_METHOD,
    build_bias_from_config,
    composite_cv_names_for_bias,
    resolve_bias_config_from_campaign,
)
from tps_cofolding.physics.bias.plumed_composite import multicv_aux_count_for_replica
from tps_cofolding.physics.bias.slice_cv_bias import SliceCVBias
from tps_cofolding.utils.random_seeds import seed_rank
from tps_cofolding.utils.rng_state import configure_exact_runtime, restore_rng

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_INTEGRATOR",
    "load_campaign_yaml",
    "resolve_integrator",
    "run_oneopes_study",
    "main",
]

#: CLI fallback used when a campaign does not declare ``rollout.integrator``.
DEFAULT_INTEGRATOR = "af3"

#: Names accepted for ``rollout.integrator``. ``_kernel_build`` maps the
#: Karras Heun aliases and reverse-SDE Heun aliases to
#: :class:`BoltzHeunKernel` (the latter by setting
#: ``sampling_solver="stochastic_heun"``) and the rest to
#: :class:`BoltzReverseSDEKernel`.
_KNOWN_INTEGRATORS = frozenset(
    {
        "af3",
        "algorithm18",
        "alg18",
        "native",
        "heun",
        "heun_churn",
        "stochastic_heun",
        "heun_sde",
        "euler",
        "reverse_sde",
        "reverse_sde_euler",
    },
)


def resolve_numeric_bias_sigma(
    sigma_param: Any,
    *,
    cv_index: int = 0,
    fallback: float = 0.2,
) -> float:
    """KDE bandwidth for pooled FES writes.

    OPES explore may set ``sigma: ADAPTIVE`` (a PLUMED flag, not a number).
    That value must not be passed to :func:`float`; use ``fallback`` instead
    (typically ``fes.dump_sigma``).
    """
    if isinstance(sigma_param, (list, tuple)):
        if not sigma_param:
            return float(fallback)
        item = (
            sigma_param[0]
            if cv_index <= 0
            else sigma_param[min(int(cv_index), len(sigma_param) - 1)]
        )
        return resolve_numeric_bias_sigma(item, cv_index=0, fallback=fallback)
    if isinstance(sigma_param, str):
        if sigma_param.strip().upper() == "ADAPTIVE":
            return float(fallback)
        return float(sigma_param)
    if sigma_param is None:
        return float(fallback)
    return float(sigma_param)


def _fes_sigma_fallback(fes_cfg: dict[str, Any], default: float = 0.2) -> float:
    raw = fes_cfg.get("dump_sigma", fes_cfg.get("sigma", default))
    return resolve_numeric_bias_sigma(raw, cv_index=0, fallback=default)


def resolve_integrator(
    *,
    cli_integrator: str,
    rollout_integrator: str | None,
    score_tempering: bool,
) -> str:
    """Resolve the integrator name, with ``rollout.integrator`` authoritative.

    ``build_live_boltz_score_tempering_kernel`` reads ``rollout.integrator`` off
    the campaign dict directly, so the YAML is what actually selects the kernel.
    Deriving a different value here only desynchronises the recorded
    ``kernel_integrator`` from the kernel in use.

    Score tempering runs under either kernel: the Heun path records the
    ``(L, Q)`` Girsanov stats via ``_always_record_score_tempering_stats``.
    Heun is strongly preferred, because the reverse-SDE Euler path accumulates
    ``Q`` against the full schedule variance decrement over the low-noise tail
    and inflates the ladder cost by 40-90x.

    Args:
        cli_integrator: Value from ``--integrator``; used only as a fallback.
        rollout_integrator: ``rollout.integrator`` from the campaign, if set.
        score_tempering: Whether the replica ladder is score tempering.

    Returns:
        Lowercased integrator name.

    Raises:
        ValueError: If the resolved name is not a known integrator.
    """
    del score_tempering  # Both kernels support score tempering.
    chosen = rollout_integrator if rollout_integrator is not None else cli_integrator
    name = str(chosen).strip().lower()
    if name not in _KNOWN_INTEGRATORS:
        raise ValueError(
            f"unknown integrator {name!r}; expected one of {sorted(_KNOWN_INTEGRATORS)}",
        )
    return name


@dataclass(frozen=True)
class _CheckpointSettings:
    enabled: bool = True
    interval_rounds: int = 0
    keep_last: int = 3
    resume: str = "auto"
    exact: bool = True
    #: Write the partial ``tps_terminal_ensemble.npz`` at every checkpoint
    #: (``study.checkpoint.terminal_export``). This is the only ensemble a
    #: cell killed by TIMEOUT ever gets, at the cost of rewriting one float32
    #: file the size of the replica-0 terminals (a few GB late in a run).
    terminal_export: bool = True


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
        terminal_export=bool(raw.get("terminal_export", True)),
    )


def _parse_structure_dump_settings(
    campaign: dict[str, Any],
    *,
    interval_override: int | None = None,
) -> StructureDumpSettings:
    """Parse ``study.structure_dump`` independently of checkpoint cadence.

    Parameters
    ----------
    campaign
        Loaded campaign mapping. Missing ``study.structure_dump`` uses
        ``interval_rounds=250``, ``scope=all_walkers``, ``formats=["npz"]``.
        ``mmcif`` is opt-in: the writer needs the same topology the CVs use,
        so a study that never asked for mmCIF must not be refused for lacking
        one. Ablation cells name both formats in the YAML. ``mmcif_walkers``
        caps the mmCIF files per snapshot; the npz holds every walker
        regardless.
    interval_override
        Cadence from ``--structure-dump-interval``, which wins over the
        campaign's ``interval_rounds``. ``None`` leaves the campaign's value
        alone. Only the cadence is overridable: scope and formats change what
        the snapshot *is*, and a short run should exercise the same writer the
        production cell will.

    Returns
    -------
    StructureDumpSettings
        Validated dump cadence and formats.

    Raises
    ------
    ValueError
        Non-positive interval, unknown scope, unknown format, or an
        ``mmcif_walkers`` that is not a positive integer.
    """
    study = campaign.get("study") or {}
    raw = study.get("structure_dump") or {}
    if not isinstance(raw, dict):
        raw = {}
    if interval_override is None:
        interval = int(raw.get("interval_rounds", 250))
        interval_source = "study.structure_dump.interval_rounds"
    else:
        interval = int(interval_override)
        interval_source = "--structure-dump-interval"
    if interval < 1:
        raise ValueError(f"{interval_source} must be >= 1; got {interval}")
    scope = str(raw.get("scope", "all_walkers")).strip().lower()
    if scope not in KNOWN_STRUCTURE_DUMP_SCOPES:
        raise ValueError(
            f"unknown structure_dump.scope {scope!r}; expected one of "
            f"{sorted(KNOWN_STRUCTURE_DUMP_SCOPES)}",
        )
    formats_raw = raw.get("formats", ["npz"])
    if isinstance(formats_raw, str):
        formats_raw = [formats_raw]
    if not isinstance(formats_raw, (list, tuple)) or not formats_raw:
        raise ValueError(
            "study.structure_dump.formats must be a non-empty list; "
            f"expected one of {sorted(KNOWN_STRUCTURE_DUMP_FORMATS)}",
        )
    formats: list[str] = []
    for item in formats_raw:
        name = str(item).strip().lower()
        if name not in KNOWN_STRUCTURE_DUMP_FORMATS:
            raise ValueError(
                f"unknown structure_dump format {name!r}; expected one of "
                f"{sorted(KNOWN_STRUCTURE_DUMP_FORMATS)}",
            )
        if name not in formats:
            formats.append(name)
    mmcif_walkers = raw.get("mmcif_walkers")
    if mmcif_walkers is not None and (
        isinstance(mmcif_walkers, bool)
        or not isinstance(mmcif_walkers, int)
        or mmcif_walkers < 1
    ):
        raise ValueError(
            "study.structure_dump.mmcif_walkers must be a positive integer or "
            f"omitted; got {mmcif_walkers!r}",
        )
    return StructureDumpSettings(
        interval_rounds=interval,
        scope=scope,
        formats=tuple(formats),
        mmcif_walkers=mmcif_walkers,
    )


def _resolve_structure_dump_topology(
    campaign: dict[str, Any],
    kernel_context: dict[str, Any] | None,
) -> tuple[Any | None, int | None, str | None]:
    """Return the topology the CVs already use, and why not when there is none.

    Absence is legitimate -- a campaign whose ``formats`` omit ``mmcif`` needs no
    topology at all -- so this reports rather than raises, and the caller decides
    based on the formats it was asked for. A topology that exists but fails to
    load still propagates, since silently degrading to npz-only would hide a
    broken cache.

    The third element is ``None`` when a topology was resolved and otherwise
    distinguishes two situations a bare ``None`` cannot: the campaign never
    named a topology, or it named one that has not been built. Only the first is
    a legitimate npz-only campaign; the second is a cache to build.

    Returns
    -------
    tuple
        ``(topology, n_struct, unresolved_reason)``.
    """
    session = (kernel_context or {}).get("session")
    if session is not None:
        bundle = getattr(session, "bundle", session)
        all_atom = getattr(bundle, "all_atom_topology", None)
        if all_atom is None:
            # Backends with no Boltz structure to walk carry their layout as an
            # atom-key list instead; see OF3pEvalSession for why the attribute
            # is separate.
            all_atom = getattr(session, "backend_all_atom_topology", None)
        if all_atom is not None:
            return all_atom, int(all_atom.n_all), None
    try:
        topo_npz = _resolve_topo_npz(campaign)
    except ValueError as exc:
        return None, None, f"no topo_npz is configured for this campaign ({exc})"
    if not topo_npz.is_file():
        return (
            None,
            None,
            f"the configured topology cache has not been built: {topo_npz}",
        )
    structure, n_struct = load_topo(topo_npz)
    return structure, int(n_struct), None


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


def _sucos_bias_bundle_sha256(bias_cvs: Any, study: dict[str, Any]) -> str | None:
    """Content hash of ``study.sucos.bundle`` when a bias CV reads it."""
    from tps_cofolding.physics.cv.rdkit_exact.exact_cpu import EXACT_SUCOS_NAMES  # noqa: PLC0415

    if not any(str(c).startswith("sucos_pocket_") or str(c) in EXACT_SUCOS_NAMES for c in (bias_cvs or ())):
        return None
    return _study_file_sha256((study.get("sucos") or {}).get("bundle"))


def _xtal_bias_reference_sha256(bias_cvs: Any, study: dict[str, Any]) -> str | None:
    """Content hash of ``study.xtal.reference`` when a ``*_xtal`` bias CV reads it."""
    if not any(str(c).endswith("_xtal") for c in (bias_cvs or ())):
        return None
    return _study_file_sha256((study.get("xtal") or {}).get("reference"))


def _study_file_sha256(raw: Any) -> str | None:
    if not raw:
        return None
    path = Path(str(raw))
    if not path.is_absolute():
        from tps_cofolding.paths import repo_root  # noqa: PLC0415

        path = repo_root() / path
    import hashlib  # noqa: PLC0415

    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    sigma_tempering_min: float | None = None,
    tilt_placement: str | None = None,
    tempering_gate: dict[str, Any] | None = None,
    tempering_direction: str | None = None,
    pcn_noise_frame: str | None = None,
    sampler_params: dict[str, Any] | None = None,
    pcn_augmentation: str | None = None,
    structure_dump_interval_rounds: int = 250,
    structure_dump_scope: str = "all_walkers",
    structure_dump_formats: tuple[str, ...] = ("npz",),
    pcn_prob: float = 0.0,
    reshuffle_prob: float = 0.0,
    shoot_min_frac: float = 0.0,
    shoot_index_mode: str | None = None,
    shoot_p_zero: float | None = None,
    independent_shoot_index: bool | None = None,
    pcn_rho: float | None = None,
    pcn_full_seed: bool | None = None,
    move_schedule: str | None = None,
    denoiser_matmul_precision: str | None = None,
    denoiser_cached_conditioning: bool | None = None,
    sucos_bundle_sha256: str | None = None,
    xtal_reference_sha256: str | None = None,
) -> CompatibilitySpec:
    is_mw = replica_cfg.is_mw
    return CompatibilitySpec(
        oneopes_mode=explore_mode,
        n_replicas=len(replica_cfg.replicas),
        replica_configs=tuple(
            {
                "kbt": float(rep.kbt),
                "bias_scale": float(rep.bias_scale),
                "score_scale": float(rep.score_scale),
                "noise_scale": float(rep.noise_scale),
                "n_walkers": int(rep.n_walkers),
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
        replica_tempering_mode=replica_cfg.preset or replica_cfg.mode,
        kernel_integrator=kernel_integrator,
        schedule_power=schedule_power,
        sigma_min_stop=sigma_min_stop,
        sigma_tempering_max=sigma_tempering_max,
        sigma_tempering_min=sigma_tempering_min,
        tilt_placement=tilt_placement,
        tempering_gate=tempering_gate,
        tempering_direction=tempering_direction,
        pcn_noise_frame=pcn_noise_frame,
        sampler_params=dict(sampler_params) if sampler_params is not None else None,
        pcn_augmentation=pcn_augmentation,
        structure_dump_interval_rounds=int(structure_dump_interval_rounds),
        structure_dump_scope=str(structure_dump_scope),
        structure_dump_formats=tuple(structure_dump_formats),
        mw_layout=mw_group_sizes(replica_cfg.replicas) if is_mw else None,
        mw_bias_sharing=replica_cfg.bias_sharing if is_mw else None,
        pcn_prob=float(pcn_prob),
        reshuffle_prob=float(reshuffle_prob),
        shoot_min_frac=float(shoot_min_frac),
        shoot_index_mode=shoot_index_mode,
        shoot_p_zero=shoot_p_zero,
        independent_shoot_index=independent_shoot_index,
        pcn_rho=pcn_rho,
        pcn_full_seed=pcn_full_seed,
        move_schedule=move_schedule,
        denoiser_matmul_precision=denoiser_matmul_precision,
        denoiser_cached_conditioning=denoiser_cached_conditioning,
        sucos_bundle_sha256=sucos_bundle_sha256,
        xtal_reference_sha256=xtal_reference_sha256,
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


def _collect_torch_opes_biases(bias: Any) -> list[Any]:
    """Return every :class:`TorchOPESBias` under wrappers (shared explore stacks)."""
    from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
    from tps_cofolding.physics.bias.walls import CompositeBias

    found: list[Any] = []
    if isinstance(bias, TorchOPESBias):
        found.append(bias)
    elif isinstance(bias, ScaledExploreBias):
        found.extend(_collect_torch_opes_biases(bias.inner))
    elif isinstance(bias, CompositeBias):
        found.extend(_collect_torch_opes_biases(bias.main))
    return found


def apply_yaml_update_until_on_resume(
    explore_biases: Sequence[Any] | None,
    *,
    update_until: int | None,
    completed_round: int,
) -> None:
    """Patch YAML ``update_until`` onto biases restored from checkpoint.

    Checkpoint resume reloads the full OPES graph (including ``update_until`` from
    Phase A, often ``None``). Phase B YAML must freeze deposition at the Phase A
    completion step even though the saved bias object says otherwise.
    """
    if update_until is None or explore_biases is None:
        return
    freeze_at = int(update_until)
    patched_ids: set[int] = set()
    for bias in explore_biases:
        for opes in _collect_torch_opes_biases(bias):
            oid = id(opes)
            if oid in patched_ids:
                continue
            patched_ids.add(oid)
            opes.update_until = freeze_at
    if patched_ids:
        logger.info(
            "Applied YAML update_until=%s to restored bias (completed_round=%s)",
            freeze_at,
            completed_round,
        )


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
    for idx in range(len(replica_cfg.replicas)):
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
                aux_cvs=aux_cvs,
                mode=explore_mode,
                kbt=bias_cfg.kbt,
                work_dir=out / f"replica_{idx}",
                walkers_mpi=walkers_mpi,
                restart=restart and bool(restart_files),
                restart_state_files=restart_files,
                mpi_comm=local_comm,
                mpi_multisim_comm=multisim_comm,
                # Disable auto-multithermal requirement (physical energy removed).
                multithermal_start_replica=10**9,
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
) -> tuple[list[Any], list[tuple[Any, ...]]]:
    """Build per-replica leading explore and aux bias stacks."""
    _ = walkers_mpi  # formerly used for multithermal; kept for call-site compatibility
    use_multicv = explore_mode == "oneopes_multicv" and len(aux_cvs) > 0
    aux_barrier = float(explore_params.get("aux_barrier", 3.0))
    aux_pace = max(1, 2 * int(explore_cfg["pace"]))
    leading_ndim = len(explore_cfg["cvs"])

    explore_biases: list[Any] = []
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

    return explore_biases, auxiliary_lists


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


def _is_noise_tempering_mode(replica_cfg: ReplicaExchangeConfig) -> bool:
    return replica_cfg.preset == "noise"


def _is_score_tempering_mode(replica_cfg: ReplicaExchangeConfig) -> bool:
    return replica_cfg.preset == "score"


def score_tempering_uses_local_explore(
    *,
    aux_cvs: tuple[str, ...] = (),
    explore_params: dict[str, Any] | None = None,
) -> bool:
    """True when score-tempering should build one Explore per replica.

    Dense shared-kernel ladders stay shared (no flag, no aux). A probe that
    sets ``local_explore: true`` or lists ``aux_cvs`` gets OneOPES-style
    per-replica kernels.
    """
    if aux_cvs:
        return True
    params = explore_params or {}
    return bool(params.get("local_explore", False))


def _is_joint_tempering_mode(replica_cfg: ReplicaExchangeConfig) -> bool:
    """True when both ``gamma`` and ``c`` move independently."""
    return replica_cfg.preset == "joint"


def _ladder_is_path_tempered(replica_cfg: ReplicaExchangeConfig) -> bool:
    """True when any rung's seed law is not the untempered ``(1, 1)``."""
    return any(
        abs(float(gamma) - 1.0) > 1e-12 or abs(float(c) - 1.0) > 1e-12
        for gamma, c in (rep.tempering_params for rep in replica_cfg.replicas)
    )


def _needs_mean_shift_kernel(replica_cfg: ReplicaExchangeConfig) -> bool:
    """True when any rung has nonzero drift shift ``m = c^2 gamma - 1``."""
    from tps_cofolding.physics.tilt import drift_shift_scale

    return any(
        abs(
            drift_shift_scale(
                score_scale=rep.tempering_params[0],
                noise_scale=rep.tempering_params[1],
            )
        )
        > 1e-15
        for rep in replica_cfg.replicas
    )


def _is_cv_tempering_mode(replica_cfg: ReplicaExchangeConfig) -> bool:
    """True when rungs differ only through ``bias_scale`` (paper ``a_i``)."""
    if replica_cfg.preset is not None or replica_cfg.is_mw:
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
    num_walkers: int | None = None,
    subdir: str = "shared_explore",
) -> Any:
    """One OPES-Explore at ``kbt0`` with multi-walker deposit bookkeeping.

    ``num_walkers`` must be the number of walkers that actually deposit into
    *this* instance, because OPES advances its counter by that many per deposit
    and normalizes ``Zed`` accordingly. It defaults to the whole ladder, which
    is right for the shared-kernel modes; a per-group MW bias must pass its own
    group's walker count instead.
    """
    shared_dir = work_dir / subdir
    shared_dir.mkdir(parents=True, exist_ok=True)
    n = int(num_walkers) if num_walkers is not None else len(replica_cfg.replicas)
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


def _is_mw_mode(replica_cfg: ReplicaExchangeConfig) -> bool:
    """True when walkers share a rung estimate (``n_i > 1`` or ``mode: mw``)."""
    return replica_cfg.is_mw


def validate_composite_score_pt_campaign(
    replica_cfg: ReplicaExchangeConfig,
    *,
    mw_mode: bool,
    bias_cvs: Sequence[str],
    multithermal_start_replica: int = 4,
) -> None:
    """Fail fast on ``bias.method: opes_composite`` config mistakes."""
    if not bias_cvs:
        raise ValueError(
            "bias.method: opes_composite requires non-empty bias.cvs "
            "for the local CV kernel bank",
        )
    if mw_mode and replica_cfg.bias_sharing != "per_group":
        raise ValueError(
            "bias.method: opes_composite requires "
            "replicas.bias_sharing: per_group "
            f"(got {replica_cfg.bias_sharing!r}); dense single-walker ladders "
            "use one local composite per replica instead",
        )
    start = int(multithermal_start_replica)
    if start < 0:
        raise ValueError(
            f"multithermal_start_replica must be >= 0; got {start}",
        )
    missing = [
        idx
        for idx, rep in enumerate(replica_cfg.replicas)
        if idx >= start and rep.multithermal_temp_max is None
    ]
    if missing:
        raise ValueError(
            "opes_composite requires multithermal_temp_max on rungs "
            f">= multithermal_start_replica={start}; missing on {missing}",
        )
    if any(abs(float(rep.bias_scale) - 1.0) > 1e-12 for rep in replica_cfg.replicas):
        raise ValueError(
            "opes_composite does not yet support per-rung bias_scale "
            "!= 1.0",
        )


def resolve_aux_cv_indices(
    aux_cvs: Sequence[str],
    stored_cv_names: Sequence[str],
) -> tuple[int, ...]:
    """Map MultiCV names onto columns of the stacked study CV vector."""
    names = [str(n) for n in stored_cv_names]
    out: list[int] = []
    for cv in aux_cvs:
        key = str(cv)
        if key not in names:
            raise ValueError(f"aux CV {key!r} not in stored CV names {names}")
        out.append(names.index(key))
    return tuple(out)


def validate_composite_multicv_groups(
    replica_cfg: ReplicaExchangeConfig,
    *,
    aux_cvs: Sequence[str],
) -> None:
    """MultiCV is legal on composite MW only when multi-walker groups have zero aux."""
    names = tuple(str(c) for c in aux_cvs)
    if not names:
        return
    n_aux = len(names)
    for group_idx, rep in enumerate(replica_cfg.replicas):
        depth = multicv_aux_count_for_replica(group_idx, n_aux)
        if int(rep.n_walkers) > 1 and depth > 0:
            raise ValueError(
                "composite MultiCV cannot attach to a multi-walker group "
                f"(group {group_idx} n_walkers > 1 "
                f"n_walkers={rep.n_walkers} n_aux={depth}); "
                "keep aux off r0 / any n_walkers>1 rung",
            )


def validate_expanded_score_pt_campaign(
    replica_cfg: ReplicaExchangeConfig,
    *,
    mw_mode: bool,
    deposit_weight_mode: str,
) -> None:
    """Fail fast on ``bias.method: opes_expanded_score_pt`` config mistakes."""
    if replica_cfg.bias_sharing != "global":
        raise ValueError(
            "bias.method: opes_expanded_score_pt requires "
            "replicas.bias_sharing: global (the (gamma, c) ladder is the "
            "expansion family)",
        )
    if str(deposit_weight_mode) != "vanilla":
        raise ValueError(
            "opes_expanded_score_pt learns DeltaF directly from path weights "
            "at deposit time; set bias.params.deposit_weight_mode to 'vanilla' "
            "(or omit it)",
        )
    if any(abs(float(rep.bias_scale) - 1.0) > 1e-12 for rep in replica_cfg.replicas):
        raise ValueError(
            "opes_expanded_score_pt does not yet support per-rung bias_scale "
            "!= 1.0 (ScaledExploreBias wraps the CV-based protocol, which this "
            "path-sums bias does not implement)",
        )
    if any(int(rep.n_walkers) != 1 for rep in replica_cfg.replicas):
        raise ValueError(
            "opes_expanded_score_pt requires n_walkers: 1 on every rung "
            "(run_tps_walkers does not yet propagate per-walker PathStatSums)",
        )


#: ``bias.params`` keys that only mean something to a composite or expanded
#: bias. Their presence under ``method: none`` says the YAML was derived from a
#: biased arm and the method switch was left half-done.
_BIASED_ONLY_PARAMS: tuple[str, ...] = (
    "score_scales",
    "noise_scales",
    "kernel_method",
    "multithermal_temp_max",
    "multithermal_start_replica",
)


def validate_no_bias_campaign(
    replica_cfg: ReplicaExchangeConfig,
    *,
    bias_method: str,
    bias_params: Mapping[str, Any],
) -> None:
    """Fail fast on ``bias.method: none`` config mistakes.

    The unbiased arm exists to be the reference the biased arms are measured
    against, which makes a silently-misconfigured one worse than a crash: it
    would still produce a plausible free-energy surface.

    Parameters
    ----------
    replica_cfg
        Parsed ``replicas:`` block.
    bias_method
        Resolved ``bias.method``. Anything other than ``none`` returns
        immediately.
    bias_params
        Resolved ``bias.params``, checked for composite/expanded leftovers.

    Raises
    ------
    ValueError
        When ``bias.params`` carries a knob that only a composite or expanded
        bias consumes, since nothing would read it.
    """
    if str(bias_method).strip().lower() != NO_BIAS_METHOD:
        return
    stale = [key for key in _BIASED_ONLY_PARAMS if key in bias_params]
    if stale:
        raise ValueError(
            f"bias.method: none does not consume bias.params {stale!r}; those "
            "belong to the composite (opes_composite) and expanded "
            "(opes_expanded_score_pt) methods. This campaign looks like a "
            "biased YAML with the method switched but the params left behind, "
            "which would run unbiased under a biased label. Drop them, or "
            "restore the method they came from.",
        )
    gammas = {float(rep.score_scale) for rep in replica_cfg.replicas}
    noises = {float(rep.noise_scale) for rep in replica_cfg.replicas}
    if len(gammas) > 1 or len(noises) > 1:
        # Correct but pointless: with no bias to share, every rung regenerates
        # from its own target and the exchange sweep swaps independent draws.
        logger.warning(
            "bias.method: none with a %d-rung tempering ladder "
            "(gamma in %s, c in %s): every rung samples independently, so the "
            "ladder and its exchange sweep add cost without adding mixing. "
            "The unbiased reference arm is a single rung at gamma=c=1.",
            len(replica_cfg.replicas),
            sorted(gammas),
            sorted(noises),
        )


def resolve_unbiased_round_moves(
    *,
    bias_method: str,
    requested_reshuffle_prob: float | None,
    pcn_prob: float = 0.0,
    cv_be_prob: float = 0.0,
    particle_gibbs_n: int = 0,
    move_schedule: str = "composed",
) -> float:
    """Resolve ``study.reshuffle_prob``, forcing full regeneration when unbiased.

    Under ``bias.method: none`` the arm has to draw independent paths, which in
    this loop means every round takes the reshuffle branch of
    :func:`~tps_cofolding.evaluation.tps.replica_exchange._advance_shoot_stage`:
    that branch fixes the shoot index at 0 and regenerates the whole path, and
    with no bias the acceptance is 1 with no Metropolis test. At any rate below
    1 the round is a shooting move instead, which splices a fresh suffix onto
    the *old* prefix -- still a correct sampler, but a correlated chain rather
    than independent draws, which is not what the reference arm is for.

    Parameters
    ----------
    bias_method
        Resolved ``bias.method``. Anything but ``none`` passes through.
    requested_reshuffle_prob
        Rate from ``study.reshuffle_prob`` or ``--reshuffle-prob``; ``None``
        when neither was given.
    pcn_prob, cv_be_prob, particle_gibbs_n
        The other local-move knobs. Each reuses part of the old path, so each
        is refused for the unbiased arm.
    move_schedule
        ``composed`` or ``mixture``. Under ``mixture`` the reshuffle weight is
        scaled by ``1 - exchange_prob``, so even a rate of 1 would leave rounds
        that do something else.

    Returns
    -------
    float
        The rate to run with: ``1.0`` for ``none``, otherwise the request (or
        the historical default of 0).
    """
    requested = requested_reshuffle_prob
    if str(bias_method).strip().lower() != NO_BIAS_METHOD:
        return 0.0 if requested is None else float(requested)
    if requested is not None and abs(float(requested) - 1.0) > 1e-12:
        raise ValueError(
            f"bias.method: none requires study.reshuffle_prob 1.0 (got "
            f"{float(requested)}): below 1 the round splices a new suffix onto "
            "the previous path, so consecutive samples are correlated and the "
            "arm is a shooting chain rather than an independent sampler. Drop "
            "the key to have it set for you.",
        )
    for name, value in (
        ("pcn_prob", float(pcn_prob)),
        ("cv_be_prob", float(cv_be_prob)),
    ):
        if value > 0.0:
            raise ValueError(
                f"bias.method: none cannot combine with study.{name}={value}: "
                "that move keeps part of the previous path, so the arm would "
                "no longer sample independently.",
            )
    if int(particle_gibbs_n) > 0:
        raise ValueError(
            f"bias.method: none cannot combine with study.particle_gibbs_n="
            f"{int(particle_gibbs_n)}: conditional SMC resamples against a "
            "retained reference path, which is a correlated move.",
        )
    if str(move_schedule).strip().lower() != "composed":
        raise ValueError(
            f"bias.method: none requires study.move_schedule: composed (got "
            f"{move_schedule!r}): under 'mixture' the reshuffle weight is "
            "scaled by 1 - exchange_prob, so some rounds would not regenerate.",
        )
    return 1.0


def _validate_one_particle_gibbs_n(n_p: int, name: str) -> None:
    if n_p == 0:
        return
    if n_p == 1:
        raise ValueError(
            f"{name}=1 is the identity kernel; set 0 to disable "
            "or >= 2 to run conditional SMC",
        )
    if n_p < 0:
        raise ValueError(f"{name} must be >= 0; got {n_p}")


def validate_particle_gibbs_campaign(
    *,
    particle_gibbs_n: int,
    particle_gibbs_resample: str,
    integrator: str,
    particle_gibbs_n_r0: int | None = None,
    particle_gibbs_n_hot: int | None = None,
) -> None:
    """cSMC suffix updates need ``N_p >= 2``, stochastic Heun, and a legal resample."""
    counts = [("particle_gibbs_n", int(particle_gibbs_n))]
    if particle_gibbs_n_r0 is not None:
        counts.append(("particle_gibbs_n_r0", int(particle_gibbs_n_r0)))
    if particle_gibbs_n_hot is not None:
        counts.append(("particle_gibbs_n_hot", int(particle_gibbs_n_hot)))
    for name, n_p in counts:
        _validate_one_particle_gibbs_n(n_p, name)
    if all(n_p == 0 for _name, n_p in counts):
        return
    name = str(integrator).strip().lower()
    if name != "stochastic_heun":
        raise ValueError(
            "particle_gibbs_n >= 2 requires rollout.integrator: stochastic_heun "
            f"(got {integrator!r})",
        )
    method = str(particle_gibbs_resample).strip().lower()
    if method not in {"systematic", "multinomial"}:
        raise ValueError(
            "particle_gibbs_resample must be 'systematic' or 'multinomial'; "
            f"got {particle_gibbs_resample!r}",
        )


#: ``study`` keys of the removed FKC/OPES coordinate-steering feature. Every
#: campaign YAML written while the feature existed carries them with the
#: value that meant "off"; anything else asked for the feature itself.
REMOVED_STEER_STUDY_KEYS: tuple[str, ...] = ("opes_steer_lambda", "steer_cv_names")


def reject_removed_steer_study_keys(study_block: Mapping[str, Any] | None) -> None:
    """Accept inert leftovers of the removed OPES coordinate steering; refuse live ones.

    ``opes_steer_lambda: 0.0`` and an empty ``steer_cv_names`` are what the
    campaign files carried while the feature was off, so queued jobs that
    load such a file keep working. A nonzero lambda or a non-empty CV list
    would have switched the steering on, which the sampler can no longer do.

    Raises
    ------
    ValueError
        If either key holds a value other than its inert one.
    """
    if not study_block:
        return
    lam = study_block.get("opes_steer_lambda")
    if lam is not None:
        try:
            lam_f = float(lam)
        except (TypeError, ValueError):
            lam_f = float("nan")
        if not lam_f == 0.0:
            raise ValueError(
                f"study.opes_steer_lambda={lam!r}: FKC/OPES coordinate steering "
                "was removed from the sampler, so only the inert value 0.0 is "
                "accepted; drop the key or set it to 0.0",
            )
    names = study_block.get("steer_cv_names")
    if names is not None and len(list(names)) > 0:
        raise ValueError(
            f"study.steer_cv_names={names!r}: FKC/OPES coordinate steering was "
            "removed from the sampler, so the steer CV list must be absent or "
            "empty",
        )


def mw_layout_summary(replica_cfg: ReplicaExchangeConfig) -> str:
    """One-line description of the walker-group layout, for logs and dry runs."""
    sizes = mw_group_sizes(replica_cfg.replicas)
    rungs = ", ".join(
        f"r{g}[γ={rep.tempering_params[0]:.4g},c={rep.tempering_params[1]:.4g}]x{n}"
        for g, (rep, n) in enumerate(zip(replica_cfg.replicas, sizes, strict=True))
    )
    return (
        f"mw layout: {len(sizes)} groups / {sum(sizes)} walkers, "
        f"bias_sharing={replica_cfg.bias_sharing}; {rungs}"
    )


def _build_mw_stacks(
    replica_cfg: ReplicaExchangeConfig,
    *,
    explore_cfg: dict[str, Any],
    device: str,
    work_dir: Path,
    mpi_comm: Any | None,
) -> tuple[list[Any], list[tuple[Any, ...]]]:
    """One explore bias per group (or one globally), repeated across its walkers.

    The returned lists are per *walker*, and every walker in a group holds the
    identical bias object. That identity is what makes the group deposit as one
    multi-walker bucket and what makes an intra-group swap free.
    """
    validate_mw_config(replica_cfg)
    kbt0 = float(replica_cfg.replicas[0].kbt)
    sizes = mw_group_sizes(replica_cfg.replicas)

    if explore_cfg.get("method") == "opes_expanded_score_pt":
        # Enforced by the caller (bias_sharing: global, deposit_weight_mode:
        # vanilla, bias_scale: 1.0 on every rung); the ladder itself IS the
        # expansion, so every rung's (gamma, c) is threaded into bias.params
        # here rather than read from a single-rung YAML block.
        score_scales = [float(rep.tempering_params[0]) for rep in replica_cfg.replicas]
        noise_scales = [float(rep.tempering_params[1]) for rep in replica_cfg.replicas]
        explore_cfg = {
            **explore_cfg,
            "params": {
                **dict(explore_cfg.get("params") or {}),
                "score_scales": score_scales,
                "noise_scales": noise_scales,
            },
        }

    if replica_cfg.bias_sharing == "global":
        # One kernel for the whole ladder, i.e. the dense score-tempering
        # arrangement, kept so an MW run can be A/B'd against it.
        shared = _build_shared_explore_bias(
            replica_cfg,
            explore_cfg=explore_cfg,
            device=device,
            work_dir=work_dir,
            mpi_comm=mpi_comm,
            kbt0=kbt0,
            num_walkers=sum(sizes),
        )
        group_biases: list[Any] = [shared for _ in sizes]
    else:
        group_biases = [
            _build_shared_explore_bias(
                replica_cfg,
                explore_cfg=explore_cfg,
                device=device,
                work_dir=work_dir,
                mpi_comm=mpi_comm,
                kbt0=kbt0,
                num_walkers=int(sizes[g]),
                subdir=f"group_{g}_explore",
            )
            for g in range(len(sizes))
        ]

    explore_biases: list[Any] = []
    for group_idx, rep in enumerate(replica_cfg.replicas):
        base = group_biases[group_idx]
        scale = float(rep.bias_scale)
        bias = base if abs(scale - 1.0) <= 1e-12 else ScaledExploreBias(base, bias_scale=scale)
        explore_biases.extend([bias] * int(rep.n_walkers))
    return explore_biases, [()] * len(explore_biases)


def _build_composite_oneopes_stacks(
    replica_cfg: ReplicaExchangeConfig,
    *,
    explore_cfg: dict[str, Any],
    device: str,
    work_dir: Path,
    mpi_comm: Any | None,
    aux_cvs: tuple[str, ...] = (),
    aux_barrier: float = 3.0,
    aux_sigma: float | Sequence[float] = 0.1,
    aux_pace: int | None = None,
    aux_cv_indices: tuple[int, ...] = (),
) -> tuple[list[Any], list[tuple[Any, ...]]]:
    """One local composite per group (MW) or replica, with optional multithermal.

    Walkers in the same MW group share one :class:`CompositeOpesBias` object.
    Hot rungs (``group_idx >= multithermal_start_replica``) attach a local
    :class:`TorchOPESExpanded` when ``multithermal_temp_max`` is set.
    Progressive MultiCV aux uses ``aux_cv_indices`` (dump-order columns).
    """
    if replica_cfg.is_mw:
        validate_mw_config(replica_cfg)
        sizes = mw_group_sizes(replica_cfg.replicas)
    else:
        sizes = [1] * len(replica_cfg.replicas)
    params = dict(explore_cfg.get("params") or {})
    params.pop("aux_cvs", None)
    params.pop("aux_barrier", None)
    params.pop("aux_sigma", None)
    params.pop("aux_pace", None)
    start = int(params.get("multithermal_start_replica", 4))
    leading_pace = int(explore_cfg.get("pace", 1))
    mt_pace = int(params.get("multithermal_pace", expected_multithermal_pace(leading_pace)))
    if leading_pace == 1:
        mt_pace = 1
    pace_aux = int(aux_pace) if aux_pace is not None else max(1, 2 * leading_pace)
    if aux_cvs and len(aux_cv_indices) != len(aux_cvs):
        raise ValueError(
            "aux_cv_indices length must match aux_cvs; "
            f"got {len(aux_cv_indices)} vs {len(aux_cvs)}",
        )
    explore_biases: list[Any] = []
    auxiliary_lists: list[tuple[Any, ...]] = []
    for group_idx, rep in enumerate(replica_cfg.replicas):
        gamma, noise = rep.tempering_params
        group_params = dict(params)
        group_params.pop("multithermal_start_replica", None)
        group_params["score_scale"] = float(gamma)
        group_params["noise_scale"] = float(noise)
        n_walkers = int(sizes[group_idx]) if replica_cfg.is_mw else 1
        group_params["num_walkers"] = n_walkers
        temp_max = rep.multithermal_temp_max
        if group_idx >= start and temp_max is not None:
            group_params["multithermal_temp_max"] = float(temp_max)
            group_params["multithermal_pace"] = mt_pace
        else:
            group_params.pop("multithermal_temp_max", None)
            group_params.pop("TEMP_MAX", None)
            group_params.pop("temp_max", None)
        rep_dir = work_dir / f"replica_{group_idx}" / "explore"
        rep_dir.mkdir(parents=True, exist_ok=True)
        bias = build_bias_from_config(
            {
                **explore_cfg,
                "kbt": float(rep.kbt),
                "params": group_params,
            },
            device=device,
            work_dir=rep_dir,
            mpi_comm=mpi_comm,
        )
        if hasattr(bias, "kernel") and hasattr(bias.kernel, "num_walkers"):
            bias.kernel.num_walkers = n_walkers
        n_aux = multicv_aux_count_for_replica(group_idx, len(aux_cvs))
        aux_biases: list[Any] = []
        for aux_idx in range(n_aux):
            sigma_i = (
                float(aux_sigma[aux_idx])
                if isinstance(aux_sigma, (list, tuple))
                else float(aux_sigma)
            )
            inner = build_bias_from_config(
                {
                    "engine": explore_cfg["engine"],
                    "method": "opes_explore",
                    "cvs": [aux_cvs[aux_idx]],
                    "kbt": float(rep.kbt),
                    "pace": pace_aux,
                    "params": {"barrier": float(aux_barrier), "sigma": sigma_i},
                },
                device=device,
                work_dir=work_dir / f"replica_{group_idx}" / f"aux_opesE{aux_idx + 1}",
                mpi_comm=mpi_comm,
            )
            aux_biases.append(
                SliceCVBias(inner=inner, cv_index=int(aux_cv_indices[aux_idx])),
            )
        aux_tuple = tuple(aux_biases)
        explore_biases.extend([bias] * n_walkers)
        auxiliary_lists.extend([aux_tuple] * n_walkers)
    return explore_biases, auxiliary_lists


def _build_cv_tempering_stacks(
    replica_cfg: ReplicaExchangeConfig,
    *,
    explore_cfg: dict[str, Any],
    device: str,
    work_dir: Path,
    mpi_comm: Any | None,
) -> tuple[list[Any], list[tuple[Any, ...]]]:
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
    return explore_biases, [()] * n


def _build_score_tempering_stacks(
    replica_cfg: ReplicaExchangeConfig,
    *,
    explore_cfg: dict[str, Any],
    device: str,
    work_dir: Path,
    mpi_comm: Any | None,
    n_walkers_per_replica: int,
) -> tuple[list[Any], list[tuple[Any, ...]]]:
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
    # Optional per-replica explore-bias scaling (Stage-B): higher rungs may set
    # bias_scale > 1 to broaden exploration while keeping a shared kernel deposit.
    explore_biases: list[Any] = []
    for rep in replica_cfg.replicas:
        scale = float(getattr(rep, "bias_scale", 1.0) or 1.0)
        if abs(scale - 1.0) > 1e-12:
            explore_biases.append(ScaledExploreBias(shared, bias_scale=scale))
        else:
            explore_biases.append(shared)
    return explore_biases, [()] * n


def _mbar_fes_kwargs(
    samples: Sequence[Any],
    root: Path,
    *,
    estimator: str,
    replica_ladder: Sequence[dict[str, Any]],
    per_replica_bias_kbt_fn: Any | None = None,
) -> dict[str, Any]:
    """Extra arguments the pooled FES writer needs under the MBAR estimator.

    Empty under the default estimator, so the per-replica path does no work it
    did not do before. Diagnostics that fail to assemble are dropped rather
    than raised: the writer falls back on its own and records why.
    """
    if estimator != "mbar":
        return {}
    kwargs: dict[str, Any] = {"replica_ladder": list(replica_ladder)}
    if per_replica_bias_kbt_fn is not None:
        kwargs["per_replica_bias_kbt_fn"] = per_replica_bias_kbt_fn
    try:
        kwargs.update(epoch_reweight_inputs(samples, root))
    except Exception as exc:  # noqa: BLE001 — optional diagnostic
        logger.warning("bias epoch inputs unavailable for MBAR FES: %s", exc)
    return kwargs


#: Journal-replay composite FES that :func:`_write_pooled_fes_estimators`
#: returns under the key ``"composite"`` next to the pooled estimators.
COMPOSITE_JOURNAL_FES_FILENAME = "composite_journal_reweight_fes.json"


def _estimator_fes_filename(tempering_mode: str | None, estimator: str) -> str:
    """Filename for every key :func:`_write_pooled_fes_estimators` returns.

    ``"composite"`` is not a pooled estimator, so
    :func:`~tps_cofolding.evaluation.tps.oneopes_fes.pooled_fes_out_path`
    rejects it; resolving it through that function in the checkpoint log loop
    raised and was reported as "Checkpoint pooled FES failed" even though the
    file had been written.
    """
    if estimator == "composite":
        return COMPOSITE_JOURNAL_FES_FILENAME
    return pooled_fes_out_path(tempering_mode, estimator)


def _write_pooled_fes_estimators(
    samples: Sequence[Any],
    *,
    out_dir: Path,
    fes_cfg: dict[str, Any],
    cv_index: int,
    kbt: float,
    sigma: float,
    tempering_mode: str | None,
    replica_ladder: Sequence[dict[str, Any]],
    run_root: Path,
    bias_sharing: str = "global",
    deposit_journal: Sequence[Any] | None = None,
    multithermal_journal: Sequence[Any] | None = None,
    composite_kernels: Mapping[int, Any] | None = None,
    composite_multithermals: Mapping[int, Any] | None = None,
    per_replica_bias_kbt_fn: Any | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> dict[str, dict[str, Any] | None]:
    """Write one pooled reweight FES JSON per configured estimator.

    ``should_stop`` is polled between estimators; once it returns true the
    remaining ones are skipped (and reported as ``None``) so a stop signal is
    not held up by diagnostics the checkpoint itself does not need.
    """
    written: dict[str, dict[str, Any] | None] = {}
    grid_min = float(fes_cfg.get("grid_min", -3.14))
    grid_max = float(fes_cfg.get("grid_max", 3.14))
    period = float(fes_cfg["period"]) if fes_cfg.get("period") is not None else None
    for estimator in resolve_fes_estimators(fes_cfg):
        if should_stop is not None and should_stop():
            logger.info("Stop signal: skipping pooled FES estimator %s", estimator)
            written[estimator] = None
            continue
        fes_name = pooled_fes_out_path(tempering_mode, estimator)
        try:
            summary = write_pooled_reweight_fes(
                samples,
                out_path=out_dir / fes_name,
                cv_index=cv_index,
                kbt=float(kbt),
                sigma=sigma,
                grid_min=grid_min,
                grid_max=grid_max,
                n_bins=int(fes_cfg.get("n_bins", 100)),
                burnin_fraction=float(fes_cfg.get("burnin_fraction", 0.1)),
                period=period,
                tempering_mode=tempering_mode,
                normalize_per_replica=should_normalize_per_replica(tempering_mode),
                estimator=estimator,
                bias_sharing=bias_sharing,
                **_mbar_fes_kwargs(
                    samples,
                    run_root,
                    estimator=estimator,
                    replica_ladder=replica_ladder,
                    per_replica_bias_kbt_fn=per_replica_bias_kbt_fn,
                ),
            )
        except Exception as exc:  # noqa: BLE001 — diagnostic only
            logger.warning("Pooled FES (%s) failed: %s", estimator, exc)
            summary = None
        written[estimator] = summary
    if should_stop is not None and should_stop():
        return written
    if deposit_journal and composite_kernels:
        try:
            period = float(fes_cfg["period"]) if fes_cfg.get("period") is not None else None
            written["composite"] = write_composite_reweight_fes(
                list(deposit_journal),
                list(multithermal_journal or ()),
                kernels=composite_kernels,
                multithermals=composite_multithermals or {},
                out_path=out_dir / COMPOSITE_JOURNAL_FES_FILENAME,
                cv_index=cv_index,
                kbt=float(kbt),
                sigma=sigma,
                grid_min=float(fes_cfg.get("grid_min", -3.14)),
                grid_max=float(fes_cfg.get("grid_max", 3.14)),
                n_bins=int(fes_cfg.get("n_bins", 100)),
                burnin_fraction=float(fes_cfg.get("burnin_fraction", 0.1)),
                period=period,
            )
        except Exception as exc:  # noqa: BLE001 — diagnostic only
            logger.warning("Composite journal FES failed: %s", exc)
            written["composite"] = None
    return written


def _composite_fes_kwargs(state: Any) -> dict[str, Any]:
    """Journal + per-rung composite leaves for checkpoint/end FES writers."""
    kernels: dict[int, Any] = {}
    multithermals: dict[int, Any] = {}
    composites: dict[int, Any] = {}
    for slot, rep in enumerate(getattr(state, "replicas", ())):
        composite = as_composite_oneopes_bias(getattr(rep, "explore_bias", None))
        if composite is None:
            continue
        rid = int(rep.group_idx) if getattr(rep, "group_idx", None) is not None else slot
        composites[rid] = composite
        kernels[rid] = composite.kernel
        multithermals[rid] = composite.multithermal
    kwargs: dict[str, Any] = {
        "deposit_journal": getattr(state, "deposit_journal", None),
        "multithermal_journal": getattr(state, "multithermal_journal", None),
        "composite_kernels": kernels or None,
        "composite_multithermals": multithermals,
    }
    samples = getattr(state, "all_replica_samples", None) or getattr(state, "replica0_samples", None)
    if composites and samples:
        kwargs["per_replica_bias_kbt_fn"] = per_replica_composite_bias_kbt_fn(
            composites,
            samples,
        )
    return kwargs


def _checkpoint_terminal_export(
    state: Any,
    *,
    run_root: Path,
    gen_dir: Path,
    campaign_yaml: Path | None,
    kbt0: float,
    tempering_mode: str | None,
) -> dict[str, Any] | None:
    """Partial ``tps_terminal_ensemble.npz`` from the in-memory state.

    Runs at every checkpoint so a cell that is killed before its final round
    still leaves a suite-readable ensemble. Uses the state the hook already
    holds rather than re-reading ``state.pt``. For a long time this call
    passed a keyword the exporter did not accept and the failure was logged
    at DEBUG, so no checkpoint ensemble was ever written; a failure is now a
    warning, and the checkpoint itself still never fails on it.
    """
    from tps_cofolding.evaluation.tps.terminal_ensemble_export import (
        export_oneopes_terminals_from_state,
    )

    started = time.perf_counter()
    try:
        summary = export_oneopes_terminals_from_state(
            state,
            checkpoint_dir=Path(run_root) / "checkpoints",
            generation=Path(gen_dir).name,
            output_dir=Path(run_root),
            campaign_yaml=campaign_yaml,
            kbt0=float(kbt0),
            tempering_mode=tempering_mode,
            partial=True,
            compress=False,
        )
    except Exception as exc:  # noqa: BLE001 — checkpoint must not fail
        logger.warning("checkpoint terminal export failed: %s", exc)
        return None
    logger.info(
        "Checkpoint terminal ensemble: %s n=%s n_eff=%.1f (%.1f s)",
        summary.get("ensemble_npz"),
        summary.get("n_samples"),
        float(summary.get("n_eff", float("nan"))),
        time.perf_counter() - started,
    )
    return summary


def _maybe_write_bias_epoch(
    probe: Any,
    root: Path,
    *,
    mc_step: int,
    stride: int,
    bias_cv_names: Sequence[str] | None = None,
) -> None:
    """Archive the live bias when this checkpoint opens a new epoch.

    Off unless ``fes.bias_epoch_stride`` is set, since only epoch-MBAR reads
    these and an in-flight run should not start writing files it never used to.
    The archive lives in the run root rather than the generation directory
    because ``keep_last`` deletes generations, and an epoch's bias is needed
    long after its generation is gone.
    """
    if int(stride) <= 0 or probe is None:
        return
    if not (hasattr(probe, "snapshot") and hasattr(probe, "save_state")):
        return
    epoch_index = int(mc_step) // int(stride)
    directory = Path(root) / BIAS_EPOCH_DIRNAME
    if (directory / f"epoch_{epoch_index:06d}.json").is_file():
        return
    write_bias_epoch_snapshot(
        probe.snapshot(),
        root,
        epoch_index=epoch_index,
        mc_step=int(mc_step),
        bias_cv_names=bias_cv_names,
    )
    logger.info(
        "Wrote bias epoch %d snapshot at mc_step=%d under %s",
        epoch_index,
        mc_step,
        directory,
    )


def _build_shared_explore_stacks(
    replica_cfg: ReplicaExchangeConfig,
    *,
    explore_cfg: dict[str, Any],
    device: str,
    work_dir: Path,
    mpi_comm: Any | None,
) -> tuple[list[Any], list[tuple[Any, ...]]]:
    """One shared OPES explore for every rung of a uniform-``kbt`` ladder.

    Used by every path-tempering mode whose replicas differ only through the
    diffusion kernel's ``(gamma, c)``, never through the bias.
    """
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
    return [shared for _ in range(n)], [()] * n


def _build_noise_tempering_stacks(
    replica_cfg: ReplicaExchangeConfig,
    *,
    explore_cfg: dict[str, Any],
    device: str,
    work_dir: Path,
    mpi_comm: Any | None,
) -> tuple[list[Any], list[tuple[Any, ...]]]:
    """Shared OPES explore; per-replica churn-noise scaling happens in the diffusion kernel."""
    validate_noise_tempering_config(replica_cfg)
    return _build_shared_explore_stacks(
        replica_cfg,
        explore_cfg=explore_cfg,
        device=device,
        work_dir=work_dir,
        mpi_comm=mpi_comm,
    )


@dataclass(frozen=True)
class RoundScheduleConfig:
    """Validated round-schedule knobs threaded into ``advance_oneopes_round``."""

    move_schedule: str
    exchange_prob: float
    deposit_timing: str
    terminal_reshoot_dgamma: float | None


def validate_round_schedule(
    study_block: Mapping[str, Any],
    replica_cfg: ReplicaExchangeConfig,
    *,
    n_walkers: int = 1,
    auxiliary_biases_list: Sequence[Any] | None = None,
    explore_biases: Sequence[Any] | None = None,
) -> RoundScheduleConfig:
    """Validate ``study.{move_schedule,exchange_prob,deposit_timing,terminal_reshoot_dgamma}``.

    This is the single source of truth for the round-schedule predicates:
    ``run_oneopes_study`` calls it with the real per-round objects it already
    has in hand (``auxiliary_biases_list``, ``explore_biases``); campaign
    generator gate tests call it directly on a parsed campaign's
    ``study``/``replicas`` blocks so a generated study block is checked
    against these exact predicates rather than a re-implementation of them.

    Parameters
    ----------
    study_block:
        The parsed campaign's ``study`` mapping.
    replica_cfg:
        The parsed ``replicas`` block (``replica_configs_from_campaign``).
    n_walkers:
        CLI-level walker-batching knob (distinct from MW's
        ``replicas[].n_walkers`` group size; see the MW guard in
        ``run_oneopes_study``).
    auxiliary_biases_list:
        Per-replica auxiliary bias tuples, if already built.
    explore_biases:
        Per-replica explore bias objects, if already built.

    Returns
    -------
    RoundScheduleConfig
        The validated, defaulted knobs.

    Raises
    ------
    ValueError
        If any predicate fails.
    """
    allow_biased_terminal_reshoot = bool(
        study_block.get("allow_biased_terminal_reshoot", False),
    )
    raw_reshoot = study_block.get("terminal_reshoot_dgamma")
    terminal_reshoot_dgamma: float | None = None
    if raw_reshoot is not None and str(raw_reshoot).strip() != "":
        if not allow_biased_terminal_reshoot:
            raise ValueError(
                "study.terminal_reshoot_dgamma omits forward/reverse path-generation "
                "weight terms in the swap acceptance ratio, so accepted swaps violate "
                "detailed balance relative to the product-of-path ensemble. "
                "Set study.allow_biased_terminal_reshoot: true to acknowledge this "
                "approximation and proceed.",
            )
        terminal_reshoot_dgamma = float(raw_reshoot)

    move_schedule = str(study_block.get("move_schedule", "composed"))
    if move_schedule not in ("composed", "mixture"):
        raise ValueError(
            f"study.move_schedule must be 'composed' or 'mixture'; got {move_schedule!r}",
        )
    exchange_prob = float(study_block.get("exchange_prob", 0.5))
    if not (0.0 < exchange_prob < 1.0):
        raise ValueError(
            f"study.exchange_prob must satisfy 0.0 < exchange_prob < 1.0; got {exchange_prob}",
        )
    if move_schedule == "mixture":
        if replica_cfg.exchange_interval <= 0:
            raise ValueError(
                "study.move_schedule='mixture' requires exchange_interval > 0 "
                "(mixture draws exchange moves from the categorical; use "
                "move_schedule='composed' for a single-replica OPES cell "
                "or set exchange_interval >= 1)",
            )
        if len(replica_cfg.replicas) < 2:
            raise ValueError(
                "study.move_schedule='mixture' requires at least 2 rungs "
                f"(got {len(replica_cfg.replicas)}); use move_schedule='composed' "
                "for a single-replica OPES cell",
            )

    deposit_timing = str(study_block.get("deposit_timing", "inline"))
    if deposit_timing not in ("inline", "end_of_round"):
        raise ValueError(
            f"study.deposit_timing must be 'inline' or 'end_of_round'; got {deposit_timing!r}",
        )
    if deposit_timing == "end_of_round":
        # n_walkers is the CLI-level walker-batching knob (--n-walkers), not MW's
        # replicas[].n_walkers group size; run_oneopes_study already forces the
        # CLI knob to 1 under mode=MW, so MW campaigns reach this check with
        # n_walkers=1 regardless of how many walkers each group holds.
        if int(n_walkers) != 1:
            raise ValueError(
                "deposit_timing='end_of_round' requires n_walkers_per_replica == 1; "
                f"got {n_walkers}",
            )
        if auxiliary_biases_list is not None and any(auxiliary_biases_list):
            raise ValueError(
                "deposit_timing='end_of_round' requires no replica to have "
                "auxiliary_biases (batched shoot paths cannot suppress "
                "per-replica composite deposits)",
            )
        if explore_biases is not None and any(
            b is not None and _bias_uses_full_cv(b) for b in explore_biases
        ):
            raise ValueError(
                "deposit_timing='end_of_round' requires no replica's explore bias "
                "to use the full CV (composite / wall-bearing / SliceCVBias); "
                "end-of-round deposits truncate to leading_ndim and cannot "
                "pass aux_values to composite biases",
            )

    return RoundScheduleConfig(
        move_schedule=move_schedule,
        exchange_prob=exchange_prob,
        deposit_timing=deposit_timing,
        terminal_reshoot_dgamma=terminal_reshoot_dgamma,
    )


def run_oneopes_study(
    campaign: dict[str, Any],
    *,
    kernel: Any | None = None,
    cv_fn: Any | None = None,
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
    structure_dump_interval: int | None = None,
    resume: str | None = None,
    resume_from: str | Path | None = None,
    reshuffle_prob: float | None = None,
    rank: int = 0,
    world_size: int = 1,
    model_id: str | None = None,
    query_json: Path | str | None = None,
    protenix_json: Path | str | None = None,
    checkpoint: Path | str | None = None,
    strict_layout: bool | None = None,
) -> dict[str, Any]:
    """Execute OneOPES replica exchange from a parsed campaign YAML."""
    study_mut = dict(campaign.get("study") or {})
    changed = False
    if model_id is not None:
        study_mut["model_id"] = str(model_id)
        changed = True
    if query_json is not None:
        study_mut["query_json"] = str(query_json)
        changed = True
    if protenix_json is not None:
        study_mut["protenix_json"] = str(protenix_json)
        changed = True
    if checkpoint is not None:
        study_mut["checkpoint"] = str(checkpoint)
        changed = True
    if strict_layout is not None:
        study_mut["strict_layout"] = bool(strict_layout)
        changed = True
        from tps_cofolding.backends.atom_layout import set_strict_layout_override

        set_strict_layout_override(bool(strict_layout))
    if changed:
        campaign = dict(campaign)
        campaign["study"] = study_mut
    replica_cfg = replica_configs_from_campaign(campaign)
    mw_mode = _is_mw_mode(replica_cfg)
    if mw_mode:
        validate_mw_config(replica_cfg)
        slot_configs = expand_mw_slots(replica_cfg.replicas)
        slot_groups: tuple[int, ...] | None = mw_slot_group_indices(replica_cfg.replicas)
        logger.info("%s", mw_layout_summary(replica_cfg))
    else:
        slot_configs = tuple(replica_cfg.replicas)
        slot_groups = None
    n_slots = len(slot_configs)
    _warn_cpu_oversubscription(n_slots, int(n_walkers))
    bias_cfg = resolve_bias_config_from_campaign(campaign)
    study_block_early = campaign.get("study") or {}
    if reshuffle_prob is not None:
        requested_reshuffle_prob: float | None = float(reshuffle_prob)
    elif "reshuffle_prob" in study_block_early:
        requested_reshuffle_prob = float(study_block_early["reshuffle_prob"])
    else:
        requested_reshuffle_prob = None
    shoot_min_frac = float(study_block_early.get("shoot_min_frac", 0.0))
    shoot_index_config = parse_shoot_index_config(study_block_early)
    pcn_prob = float(study_block_early.get("pcn_prob", 0.0))
    cv_be_prob = float(study_block_early.get("cv_be_prob", 0.0))
    cv_be_dt = float(study_block_early.get("cv_be_dt", 0.01))
    reject_removed_steer_study_keys(study_block_early)
    particle_gibbs_n = int(study_block_early.get("particle_gibbs_n", 0))
    _n_r0_raw = study_block_early.get("particle_gibbs_n_r0")
    _n_hot_raw = study_block_early.get("particle_gibbs_n_hot")
    particle_gibbs_n_r0 = None if _n_r0_raw is None else int(_n_r0_raw)
    particle_gibbs_n_hot = None if _n_hot_raw is None else int(_n_hot_raw)
    particle_gibbs_resample = str(
        study_block_early.get("particle_gibbs_resample", "systematic"),
    ).strip().lower()
    reshuffle_prob = resolve_unbiased_round_moves(
        bias_method=str(bias_cfg.method),
        requested_reshuffle_prob=requested_reshuffle_prob,
        pcn_prob=pcn_prob,
        cv_be_prob=cv_be_prob,
        particle_gibbs_n=particle_gibbs_n,
        move_schedule=str(study_block_early.get("move_schedule", "composed")),
    )
    from tps_cofolding.evaluation.tps.pcn import (
        pcn_config_from_dict,
        reject_legacy_tube_keys,
    )

    reject_legacy_tube_keys(study_block_early)
    pcn_config = pcn_config_from_dict(study_block_early.get("pcn"))
    if pcn_prob > 0.0 and pcn_config is None:
        pcn_config = pcn_config_from_dict({"rho": 0.8})


    def _attach_pcn_controller(state: Any) -> None:
        if pcn_prob <= 0.0 or state is None:
            return
        if getattr(state, "pcn_rho_controller", None) is not None:
            return
        from tps_cofolding.evaluation.tps.pcn import PCNRhoController

        rho0 = 0.8 if pcn_config is None else float(pcn_config.rho)
        state.pcn_rho_controller = PCNRhoController(rho=rho0, enabled=True)
    if float(reshuffle_prob) + pcn_prob + cv_be_prob > 1.0 + 1e-12:
        raise ValueError(
            "study.reshuffle_prob + study.pcn_prob + study.cv_be_prob must be <= 1; "
            f"got {reshuffle_prob} + {pcn_prob} + {cv_be_prob}",
        )

    explore_params = dict(bias_cfg.params)
    if walkers_mpi:
        explore_params["walkers_mpi"] = True
    legacy_oneopes_mode = explore_params.pop("oneopes_mode", None)
    if (
        legacy_oneopes_mode is not None
        and str(legacy_oneopes_mode).strip().lower() == "multiple_walkers"
        and bias_cfg.engine == "torch"
    ):
        raise ValueError(
            "bias.params.oneopes_mode is removed (including multiple_walkers); "
            "walker sharing is replicas.n_walkers + replicas.bias_sharing. "
            "engine=torch cannot use PLUMED WALKERS_MPI; use engine=plumed "
            "if you need that.",
        )
    local_explore = bool(explore_params.pop("local_explore", False))
    deposit_weight_mode = str(explore_params.get("deposit_weight_mode", "vanilla"))
    aux_cvs_raw = explore_params.pop("aux_cvs", None)
    aux_cvs = tuple(str(c) for c in (aux_cvs_raw or ()))
    # Aux CVs select the PLUMED MultiCV graph; walker sharing is n_i.
    explore_mode = "oneopes_multicv" if aux_cvs else "oneopes"
    study_block = campaign.get("study") or {}
    fes_cfg_early = study_block.get("fes") or {}
    dump_cvs = parse_dump_cvs(fes_cfg_early if isinstance(fes_cfg_early, dict) else {})
    shared_explore = False
    cv_tempering = _is_cv_tempering_mode(replica_cfg)
    noise_tempering = _is_noise_tempering_mode(replica_cfg)
    score_tempering = _is_score_tempering_mode(replica_cfg)
    joint_tempering = _is_joint_tempering_mode(replica_cfg)
    path_tempering = _ladder_is_path_tempered(replica_cfg) or mw_mode
    needs_mean_shift_kernel = _needs_mean_shift_kernel(replica_cfg)
    rollout_block = campaign.get("rollout") or {}
    integrator = resolve_integrator(
        cli_integrator=integrator,
        rollout_integrator=rollout_block.get("integrator"),
        score_tempering=needs_mean_shift_kernel,
    )
    # A noise-knob ladder has no mean shift but still needs the tempering
    # builder: its gate, holder frame and tilt recording live there.
    from tps_cofolding.evaluation.tps.studies._kernel_build import campaign_has_tempered_rungs

    if campaign_has_tempered_rungs(campaign):
        needs_mean_shift_kernel = True
    tempering_mode = (
        replica_cfg.preset or replica_cfg.mode if path_tempering else None
    )
    # Stamped into the CV dumps so post-hoc reweighting reads the sampled
    # (gamma, c) rather than re-deriving it from the YAML knobs.
    replica_ladder = resolved_replica_ladder(
        replica_cfg.replicas, mode=replica_cfg.preset or replica_cfg.mode,
    )
    if noise_tempering:
        validate_noise_tempering_config(replica_cfg)
    if score_tempering and not mw_mode:
        validate_score_tempering_config(replica_cfg, n_walkers_per_replica=int(n_walkers))
        if int(n_walkers) > 1:
            raise ValueError("score preset requires n_walkers=1 (use replicas[].n_walkers)")
    if joint_tempering:
        validate_joint_tempering_config(replica_cfg)
    expanded_score_pt = bias_cfg.method == "opes_expanded_score_pt"
    composite_score_pt = bias_cfg.method in {"opes_composite", "opes_composite_score_pt"}
    if mw_mode:
        if int(n_walkers) > 1:
            raise ValueError(
                "walker multiplicity is replicas[].n_walkers, not --n-walkers; "
                f"pass n_walkers=1 (got {n_walkers})",
            )
        if aux_cvs and not composite_score_pt:
            raise ValueError(
                "multi-walker rungs do not support auxiliary MultiCV replicas yet"
            )
        if local_explore:
            raise ValueError(
                "multi-walker rungs own bias sharing through replicas.bias_sharing; "
                "drop bias.params.local_explore",
            )
        if replica_cfg.regrow_exchange is not None:
            rex = replica_cfg.regrow_exchange
            if rex.pair_schedule == "fixed":
                raise ValueError(
                    "multi-walker rungs do not support regrow_exchange with "
                    "pair_schedule=fixed: pairs index flat slots, not walker "
                    "groups; use pair_schedule=staggered_neighbor or drop the "
                    "block",
                )
    if cv_tempering and aux_cvs:
        raise ValueError(
            "bias_scale ladders do not support auxiliary MultiCV replicas yet",
        )
    if path_tempering and aux_cvs and not score_tempering:
        raise ValueError(
            "this (gamma, c) ladder does not support auxiliary MultiCV replicas yet",
        )
    if expanded_score_pt:
        validate_expanded_score_pt_campaign(
            replica_cfg,
            mw_mode=mw_mode,
            deposit_weight_mode=deposit_weight_mode,
        )
    if composite_score_pt:
        validate_composite_score_pt_campaign(
            replica_cfg,
            mw_mode=mw_mode,
            bias_cvs=bias_cfg.cvs,
            multithermal_start_replica=int(
                explore_params.get("multithermal_start_replica", 4),
            ),
        )
        if aux_cvs:
            validate_composite_multicv_groups(replica_cfg, aux_cvs=aux_cvs)
    validate_no_bias_campaign(
        replica_cfg,
        bias_method=str(bias_cfg.method),
        bias_params=explore_params,
    )
    validate_particle_gibbs_campaign(
        particle_gibbs_n=int(particle_gibbs_n),
        particle_gibbs_n_r0=particle_gibbs_n_r0,
        particle_gibbs_n_hot=particle_gibbs_n_hot,
        particle_gibbs_resample=particle_gibbs_resample,
        integrator=str(integrator),
    )
    if composite_score_pt:
        explore_method = "opes_composite"
    elif expanded_score_pt:
        explore_method = "opes_expanded_score_pt"
    else:
        explore_method = bias_cfg.method
    explore_cfg = {
        "engine": bias_cfg.engine,
        "method": explore_method,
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
    campaign_yaml_path = _resolve_yaml_path(campaign, Path(yaml_path) if yaml_path else None)

    ckpt_settings = _parse_checkpoint_settings(campaign)
    dump_settings = _parse_structure_dump_settings(
        campaign, interval_override=structure_dump_interval,
    )
    if resume is not None:
        ckpt_settings = replace(ckpt_settings, resume=str(resume).lower())
    if checkpoint_interval is not None:
        ckpt_settings = replace(ckpt_settings, interval_rounds=int(checkpoint_interval))
    if checkpoint_keep_last is not None:
        ckpt_settings = replace(ckpt_settings, keep_last=int(checkpoint_keep_last))

    target_rounds = int(n_rounds)
    if ckpt_settings.exact:
        configure_exact_runtime(strict=True)
    master_seed = _resolve_master_seed(campaign, cli_seed=seed)
    os.environ["TPS_MASTER_SEED"] = str(master_seed)
    if int(world_size) > 1:
        os.environ.setdefault("TPS_DETERMINISTIC_ROW_RNG", "1")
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
        resolved_model_id = str(
            model_id or (campaign.get("study") or {}).get("model_id") or "boltz2"
        )
        try:
            from tps_cofolding.config.model_registry import get_model

            backend_name = get_model(resolved_model_id).backend
        except Exception:  # noqa: BLE001
            backend_name = str(
                (campaign.get("study") or {}).get("backend")
                or (campaign.get("system") or {}).get("backend")
                or "boltz2"
            )
        # Always dispatch by model/backend. The previous non-score-tempering
        # branch hard-coded Boltz-2, so decaf/of3p/protenix/confornet ``opes``
        # cells silently ran identical Boltz dynamics.
        kernel, kernel_context = build_live_kernel_for_backend(
            campaign,
            yaml_path=resolved_yaml,
            device=device,
            backend=backend_name,
            n_sde_steps=n_sde_steps,
            multiplicity=max(1, int(n_walkers)),
            seed=rank_seed,
            score_tempering=bool(needs_mean_shift_kernel),
            model_id=resolved_model_id,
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

    if (
        int(particle_gibbs_n) >= 2
        or (particle_gibbs_n_r0 is not None and int(particle_gibbs_n_r0) >= 2)
        or (particle_gibbs_n_hot is not None and int(particle_gibbs_n_hot) >= 2)
    ):
        logger.info(
            "Particle Gibbs cSMC: n=%s n_r0=%s n_hot=%s resample=%s "
            "(suffix committed, no MH)",
            particle_gibbs_n,
            particle_gibbs_n_r0,
            particle_gibbs_n_hot,
            particle_gibbs_resample,
        )

    from tps_cofolding.evaluation.nfe_accounting import reset_nfe_counter

    reset_nfe_counter()

    if dump_cvs:
        benchmark = str((campaign.get("system") or {}).get("benchmark", "")).strip().lower()
        validate_dump_cvs_known(
            dump_cvs,
            bias_cvs=bias_cfg.cvs,
            aux_names=aux_names,
            benchmark=benchmark,
        )

    resume_gen_dir: Path | None = None

    if bias_cfg.engine == "plumed":
        if mw_mode:
            raise ValueError(
                f"mode={MW_MODE} requires engine=torch; PLUMED has no per-group "
                "bias wiring here (use WALKERS_MPI instead)",
            )
        explore_bias = None
        explore_biases = None  # built after checkpoint manager when resume dir is known
        auxiliary_biases_list = None
    elif composite_score_pt:
        explore_bias = None
        stored_names = stored_replica0_cv_names(
            bias_cfg.cvs,
            aux_names,
            dump_cvs,
        )
        aux_cv_indices = (
            resolve_aux_cv_indices(aux_cvs, stored_names) if aux_cvs else ()
        )
        aux_sigma_raw = explore_params.get("aux_sigma", (0.08, 0.25, 0.10))
        explore_biases, auxiliary_biases_list = _build_composite_oneopes_stacks(
            replica_cfg,
            explore_cfg=explore_cfg,
            device=device,
            work_dir=out,
            mpi_comm=mpi_comm,
            aux_cvs=aux_cvs,
            aux_barrier=float(explore_params.get("aux_barrier", 3.0)),
            aux_sigma=aux_sigma_raw,
            aux_cv_indices=aux_cv_indices,
        )
        shared_explore = False
        logger.info(
            "composite OPES stacks: local explore + progressive expanded; %s",
            mw_layout_summary(replica_cfg) if mw_mode else f"{len(explore_biases)} replicas",
        )
        if aux_cvs:
            logger.info(
                "composite MultiCV: aux_cvs=%s indices=%s barrier=%s",
                list(aux_cvs),
                list(aux_cv_indices),
                float(explore_params.get("aux_barrier", 3.0)),
            )
    elif mw_mode:
        explore_bias = None
        explore_biases, auxiliary_biases_list = _build_mw_stacks(
            replica_cfg,
            explore_cfg=explore_cfg,
            device=device,
            work_dir=out,
            mpi_comm=mpi_comm,
        )
        shared_explore = False
        logger.info(
            "%s; reweight with explore_bias_kbt + rescorable joint path weight",
            mw_layout_summary(replica_cfg),
        )
    elif score_tempering:
        explore_bias = None
        use_local = score_tempering_uses_local_explore(
            aux_cvs=aux_cvs,
            explore_params={"local_explore": local_explore},
        )
        if use_local:
            explore_biases, auxiliary_biases_list = _build_torch_per_replica_stacks(
                replica_cfg,
                explore_cfg=explore_cfg,
                explore_params=explore_params,
                aux_cvs=aux_cvs,
                explore_mode="oneopes_multicv" if aux_cvs else "oneopes",
                device=device,
                work_dir=out,
                mpi_comm=mpi_comm,
                walkers_mpi=False,
            )
            logger.info(
                "Score tempering (reverse-SDE): local Explore per replica "
                "score_scale ladder=%s aux_cvs=%s; "
                "reweight with explore_bias_kbt + rescorable path weight",
                [float(r.score_scale) for r in replica_cfg.replicas],
                list(aux_cvs),
            )
        else:
            explore_biases, auxiliary_biases_list = _build_score_tempering_stacks(
                replica_cfg,
                explore_cfg=explore_cfg,
                device=device,
                work_dir=out,
                mpi_comm=mpi_comm,
                n_walkers_per_replica=int(n_walkers),
            )
            logger.info(
                "Score tempering (reverse-SDE): per-replica score_scale ladder=%s; "
                "reweight with explore_bias_kbt + rescorable path weight",
                [float(r.score_scale) for r in replica_cfg.replicas],
            )
        shared_explore = False
    elif noise_tempering:
        explore_bias = None
        explore_biases, auxiliary_biases_list = _build_noise_tempering_stacks(
            replica_cfg,
            explore_cfg=explore_cfg,
            device=device,
            work_dir=out,
            mpi_comm=mpi_comm,
        )
        shared_explore = False
        logger.info(
            "Noise tempering (EDM): per-replica noise_scale ladder=%s; "
            "reweight with explore_bias_kbt + log_path_weight",
            [float(r.noise_scale) for r in replica_cfg.replicas],
        )
    elif joint_tempering or path_tempering:
        explore_bias = None
        explore_biases, auxiliary_biases_list = _build_shared_explore_stacks(
            replica_cfg,
            explore_cfg=explore_cfg,
            device=device,
            work_dir=out,
            mpi_comm=mpi_comm,
        )
        shared_explore = False
        logger.info(
            "%s: per-replica (gamma, c) ladder=%s; reweight with "
            "explore_bias_kbt + rescorable joint path weight",
            replica_cfg.preset or replica_cfg.mode,
            [r.tempering_params for r in replica_cfg.replicas],
        )
    elif cv_tempering:
        explore_bias = None
        explore_biases, auxiliary_biases_list = _build_cv_tempering_stacks(
            replica_cfg,
            explore_cfg=explore_cfg,
            device=device,
            work_dir=out,
            mpi_comm=mpi_comm,
        )
        shared_explore = False
    else:
        explore_bias = None
        explore_biases, auxiliary_biases_list = _build_torch_per_replica_stacks(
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
        if shared_explore and explore_biases:
            explore_bias = explore_biases[0]

    expected_exchange = expected_exchange_interval(bias_cfg.pace)
    # The paper's pace/10 rule is about a MD-style OneOPES cadence. A path
    # ladder swaps whole trajectories once per MC round, so the rule does not
    # apply and enforcing it would forbid the ladders already in flight.
    free_cadence = score_tempering or mw_mode
    if not free_cadence:
        validate_oneopes_cadence(
            leading_pace=bias_cfg.pace,
            exchange_interval=replica_cfg.exchange_interval,
        )
    logger.info(
        "OneOPES cadence: leading_pace=%s exchange_interval=%s (expected %s) "
        "reshuffle_prob=%s pcn_prob=%s cv_be_prob=%s shoot_min_frac=%s "
        "shoot_index_mode=%s shoot_p_zero=%s independent_shoot_index=%s",
        bias_cfg.pace,
        replica_cfg.exchange_interval,
        expected_exchange if not free_cadence else f"n/a ({replica_cfg.mode})",
        reshuffle_prob,
        pcn_prob,
        cv_be_prob,
        shoot_min_frac,
        shoot_index_config.mode,
        shoot_index_config.p_zero,
        shoot_index_config.independent_shoot_index,
    )

    if collect_replica0_interval is None:
        study = campaign.get("study") or {}
        yaml_collect = study.get("collect_replica0_interval")
        if yaml_collect is not None:
            collect_replica0_interval = max(1, int(yaml_collect))
        else:
            collect_replica0_interval = (
                1 if int(target_rounds) <= 10_000 else max(1, int(target_rounds) // 1000)
            )
    logger.info(
        "Replica-0 collection interval: every %s MC steps (%s samples expected)",
        collect_replica0_interval,
        int(target_rounds) // int(collect_replica0_interval),
    )
    dump_topology, dump_n_struct, dump_topology_reason = (
        _resolve_structure_dump_topology(campaign, kernel_context)
    )
    if "mmcif" in dump_settings.formats and dump_topology is None:
        # A cell that quietly writes npz only is discovered after it has spent
        # its GPU-days; a single warning line does not survive a 10,000-round
        # log. This check runs before any sampling, so refusing costs nothing.
        raise ValueError(
            "study.structure_dump.formats includes mmcif but no CV topology "
            f"could be resolved: {dump_topology_reason}. Build the topology "
            "cache for this target, or drop mmcif from "
            "study.structure_dump.formats if npz alone is intended -- the "
            "mmCIF writer must use the same topology the CVs use, so it cannot "
            "fall back to anything else.",
        )
    logger.info(
        "All-walker structure dump: every %s MC steps, scope=%s formats=%s "
        "(independent of checkpoint.interval_rounds=%s and collect_replica0_interval)",
        dump_settings.interval_rounds,
        dump_settings.scope,
        list(dump_settings.formats),
        ckpt_settings.interval_rounds,
    )

    tempering_settings = {
        key: (kernel_context or {}).get(key)
        for key in (
            "tilt_placement", "tempering_gate", "tempering_direction", "pcn_noise_frame",
        )
    }
    tempering_settings["integrator"] = (kernel_context or {}).get("integrator")
    tempering_settings["pcn_augmentation"] = (
        pcn_config.augmentation if pcn_config is not None else None
    )
    af3_sampler = (kernel_context or {}).get("sampler_params")
    tempering_settings["align_to_denoised"] = (
        af3_sampler.get("align_to_denoised") if isinstance(af3_sampler, dict) else None
    )
    logger.info(
        "tempering: integrator=%s tilt_placement=%s tempering_gate=%s "
        "tempering_direction=%s pcn_noise_frame=%s pcn_augmentation=%s",
        tempering_settings["integrator"],
        tempering_settings["tilt_placement"],
        tempering_settings["tempering_gate"],
        tempering_settings["tempering_direction"],
        tempering_settings["pcn_noise_frame"],
        tempering_settings["pcn_augmentation"],
    )
    if isinstance(af3_sampler, dict):
        logger.info(
            "af3 sampler: align_to_denoised=%s params=%s",
            tempering_settings["align_to_denoised"],
            af3_sampler,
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
        sigma_tempering_min=(
            float(kernel_context["sigma_tempering_min"])
            if kernel_context and kernel_context.get("sigma_tempering_min") is not None
            else None
        ),
        tilt_placement=(
            str(kernel_context["tilt_placement"])
            if kernel_context and kernel_context.get("tilt_placement") is not None
            else None
        ),
        tempering_gate=(
            dict(kernel_context["tempering_gate"])
            if kernel_context and kernel_context.get("tempering_gate") is not None
            else None
        ),
        tempering_direction=(
            str(kernel_context["tempering_direction"])
            if kernel_context and kernel_context.get("tempering_direction") is not None
            else None
        ),
        pcn_noise_frame=(
            str(kernel_context["pcn_noise_frame"])
            if kernel_context and kernel_context.get("pcn_noise_frame") is not None
            else None
        ),
        structure_dump_interval_rounds=int(dump_settings.interval_rounds),
        structure_dump_scope=str(dump_settings.scope),
        structure_dump_formats=tuple(dump_settings.formats),
        pcn_prob=float(pcn_prob),
        reshuffle_prob=float(reshuffle_prob),
        shoot_min_frac=float(shoot_min_frac),
        shoot_index_mode=str(shoot_index_config.mode),
        shoot_p_zero=float(shoot_index_config.p_zero),
        independent_shoot_index=bool(shoot_index_config.independent_shoot_index),
        sampler_params=(
            dict(kernel_context["sampler_params"])
            if kernel_context and kernel_context.get("sampler_params") is not None
            else None
        ),
        pcn_augmentation=(
            str(pcn_config.augmentation) if pcn_config is not None else None
        ),
        pcn_rho=float(pcn_config.rho) if pcn_config is not None else None,
        pcn_full_seed=bool(pcn_config.full_seed) if pcn_config is not None else None,
        move_schedule=str(study_block_early.get("move_schedule", "composed")),
        denoiser_matmul_precision=(
            str(kernel_context["denoiser_matmul_precision"])
            if kernel_context and kernel_context.get("denoiser_matmul_precision")
            else None
        ),
        denoiser_cached_conditioning=(
            bool(kernel_context["denoiser_cached_conditioning"])
            if kernel_context
            and kernel_context.get("denoiser_cached_conditioning") is not None
            else None
        ),
        sucos_bundle_sha256=_sucos_bias_bundle_sha256(bias_cfg.cvs, study_block_early),
        xtal_reference_sha256=_xtal_bias_reference_sha256(bias_cfg.cvs, study_block_early),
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
        # dump_cv_names may differ from the checkpoint's (observational): match the stored CV columns by name.
        _ckpt_compat = manifest.get("compatibility") or {}
        if "dump_cv_names" in _ckpt_compat or "aux_cv_names" in _ckpt_compat:
            _old_cv_names = stored_replica0_cv_names(
                composite_cv_names_for_bias(bias_cfg),
                tuple(_ckpt_compat.get("aux_cv_names") or ()),
                tuple(_ckpt_compat.get("dump_cv_names") or ()),
            )
            _new_cv_names = stored_replica0_cv_names(composite_cv_names_for_bias(bias_cfg), aux_names, dump_cvs)
            _first = (initial_state.all_replica_samples or initial_state.replica0_samples or [None])[0]
            if _old_cv_names != _new_cv_names and _first is not None and len(_first.cv) == len(_old_cv_names):
                initial_state, _pad = align_run_state_cv_columns(
                    initial_state, old_names=_old_cv_names, new_names=_new_cv_names,
                )
                logger.info(
                    "Resume: stored CV columns %s -> %s (NaN before the resume for %s; dropped %s); "
                    "%d samples re-laid, %d with another width left as is",
                    _old_cv_names, _new_cv_names, _pad["added"], _pad["dropped"], _pad["samples"], _pad["skipped"],
                )
            elif _old_cv_names != _new_cv_names and _first is not None and len(_first.cv) != len(_new_cv_names):
                logger.warning(
                    "Resume: stored samples have %d CV columns, neither the checkpoint's %s nor the current %s; not re-laid",
                    len(_first.cv), _old_cv_names, _new_cv_names,
                )
        _attach_pcn_controller(initial_state)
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
            auxiliary_biases_list = [rep.auxiliary_biases for rep in initial_state.replicas]
            yaml_update_until = explore_params.get("update_until")
            if yaml_update_until is not None:
                apply_yaml_update_until_on_resume(
                    explore_biases,
                    update_until=int(yaml_update_until),
                    completed_round=initial_state.completed_round,
                )
        if rng_snapshot is not None:
            restore_rng(rng_snapshot, driver_rng)
        resumed_from = gen_dir.name
        logger.info(
            "Resuming from %s at completed_round=%s (target=%s)",
            resumed_from,
            initial_state.completed_round,
            target_rounds,
        )
        apply_deposit_weight_config(
            initial_state,
            deposit_weight_mode=deposit_weight_mode,
            local_explore=local_explore,
            replica_ladder=replica_ladder,
            fes_cfg=study_block.get("fes") if isinstance(study_block.get("fes"), dict) else {},
        )
        # Paths/biases now live on their target device, samples have been
        # unpacked, and caches/PLUMED/RNG have consumed the payload. Keeping it
        # here retains unused CPU paths and serialized sample dictionaries for
        # the entire resumed run (several GiB for mature checkpoints).
        del payload, cache_payload

    occupancy_cfg = parse_occupancy_freeze_config(campaign)
    if occupancy_cfg is not None and initial_state is not None:
        resume_occ = sync_occupancy_freeze(
            r0_samples=initial_state.replica0_samples,
            all_samples=initial_state.all_replica_samples,
            explore_biases=explore_biases,
            completed_round=int(initial_state.completed_round),
            config=occupancy_cfg,
            output_dir=out,
        )
        logger.info(
            "Occupancy at resume round=%s r0=%.3f all_rung=%.3f frozen=%s",
            int(initial_state.completed_round),
            resume_occ.r0_occupancy,
            resume_occ.all_rung_occupancy,
            current_update_until(explore_biases) is not None,
        )
    convergence_cfg = parse_opes_convergence_freeze_config(campaign)
    if convergence_cfg is not None and initial_state is not None:
        resume_conv = sync_opes_convergence_freeze(
            explore_biases=explore_biases,
            completed_round=int(initial_state.completed_round),
            config=convergence_cfg,
            output_dir=out,
        )
        logger.info(
            "OPES convergence at resume round=%s zed=%s rct=%s frozen=%s",
            int(initial_state.completed_round),
            None if resume_conv.sample is None else f"{resume_conv.sample.zed:.3e}",
            None if resume_conv.sample is None else f"{resume_conv.sample.rct:.3f}",
            resume_conv.frozen,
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
        replica_configs=slot_configs,
        n_rounds=additional_rounds,
        exchange_interval=replica_cfg.exchange_interval,
        explore_bias=explore_bias,
        leading_ndim=leading_ndim,
        aux_cv_names=tuple(aux_names),
        rng=driver_rng,
        collect_replica0_interval=int(collect_replica0_interval),
        structure_dump=StructureDumpRuntime(
            settings=replace(
                dump_settings,
                formats=(
                    dump_settings.formats
                    if dump_topology is not None
                    else tuple(fmt for fmt in dump_settings.formats if fmt != "mmcif")
                ),
            ),
            checkpoint_root=out / "checkpoints",
            topology=dump_topology,
            n_struct=dump_n_struct,
        ),
        reshuffle_prob=float(reshuffle_prob),
        pcn_prob=float(pcn_prob),
        cv_be_prob=float(cv_be_prob),
        cv_be_dt=float(cv_be_dt),
        pcn_config=pcn_config,
        shoot_min_frac=float(shoot_min_frac),
        shoot_index_config=shoot_index_config,
        particle_gibbs_n=int(particle_gibbs_n),
        particle_gibbs_n_r0=particle_gibbs_n_r0,
        particle_gibbs_n_hot=particle_gibbs_n_hot,
        particle_gibbs_resample=particle_gibbs_resample,
    )
    if slot_groups is not None:
        runner_kwargs["slot_groups"] = slot_groups
    if replica_cfg.regrow_exchange is not None:
        runner_kwargs["regrow_exchange"] = replica_cfg.regrow_exchange
        rex = replica_cfg.regrow_exchange
        logger.info(
            "Regrow exchange enabled: mode=%s interval=%s pair_schedule=%s "
            "regrow_pair_batch=%s lambda_cold=%s lambda_hot=%s window=%s",
            rex.mode,
            rex.interval,
            rex.pair_schedule,
            rex.regrow_pair_batch,
            rex.guide_lambda_cold,
            rex.guide_lambda_hot,
            rex.guide_sigma_window,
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
    schedule = validate_round_schedule(
        study_block,
        replica_cfg,
        n_walkers=n_walkers,
        auxiliary_biases_list=auxiliary_biases_list,
        explore_biases=explore_biases,
    )
    move_schedule = schedule.move_schedule
    exchange_prob = schedule.exchange_prob
    deposit_timing = schedule.deposit_timing
    if schedule.terminal_reshoot_dgamma is not None:
        runner_kwargs["terminal_reshoot_dgamma"] = schedule.terminal_reshoot_dgamma
    runner_kwargs["move_schedule"] = move_schedule
    runner_kwargs["exchange_prob"] = exchange_prob
    runner_kwargs["deposit_timing"] = deposit_timing
    has_regrow = replica_cfg.regrow_exchange is not None
    if move_schedule == "mixture":
        local_frac = 1.0 - exchange_prob
        exchange_frac = exchange_prob / 2.0 if has_regrow else exchange_prob
    else:
        local_frac = 1.0
        exchange_frac = 0.0
    if has_regrow and move_schedule == "mixture":
        logger.info(
            "OneOPES round schedule: move_schedule=%s exchange_prob=%s deposit_timing=%s "
            "local_move_fraction=%.3f exchange_fraction=%.3f "
            "(p_ex/2 split: regrow configured)",
            move_schedule,
            exchange_prob,
            deposit_timing,
            local_frac,
            exchange_frac,
        )
    else:
        logger.info(
            "OneOPES round schedule: move_schedule=%s exchange_prob=%s deposit_timing=%s "
            "local_move_fraction=%.3f exchange_fraction=%.3f",
            move_schedule,
            exchange_prob,
            deposit_timing,
            local_frac,
            exchange_frac,
        )

    shoot_mode = study_block.get("shoot_mode")
    if shoot_mode is not None and str(shoot_mode).strip().lower() not in ("", "single"):
        raise ValueError(
            "Particle Gibbs shooting has been removed; "
            f"got study.shoot_mode={shoot_mode!r}",
        )
    retired_pg = ("n_particles", "pg_ess_threshold", "pg_ancestor_sampling")
    present = [key for key in retired_pg if study_block.get(key) is not None]
    if present:
        raise ValueError(
            "Particle Gibbs shooting has been removed; drop "
            + ", ".join(f"study.{k}" for k in present),
        )

    sparse_interval = int(study_block.get("sparse_confidence_interval", 0) or 0)
    if sparse_interval > 0 and kernel_context and kernel_context.get("session") is not None:
        from tps_cofolding.evaluation.confidence_rescore import build_sparse_confidence_collector

        sparse_collector = build_sparse_confidence_collector(
            kernel_context["session"],
            interval=sparse_interval,
        )
        if sparse_collector is not None:
            runner_kwargs["sparse_confidence_collector"] = sparse_collector
            logger.info(
                "Sparse Boltz confidence enabled every %d replica-0 collections",
                sparse_interval,
            )
    if initial_state is not None:
        runner_kwargs["initial_state"] = initial_state

    hooks: CheckpointRoundHooks | OccupancyFreezeHooks | None = None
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
        # Match cv_fn column order: bias (+ wall-only CVs) then dump extras then aux.
        stored_cv_names_live = stored_replica0_cv_names(
            composite_cv_names_for_bias(bias_cfg),
            aux_names,
            dump_cvs=dump_cvs,
        )
        fes_cfg_live = (campaign.get("study") or {}).get("fes") or {}
        bias_epoch_stride = int(fes_cfg_live.get("bias_epoch_stride", 0) or 0)

        def _on_checkpoint(
            gen_dir: Path,
            state: Any,
            *,
            should_stop: Callable[[], bool] | None = None,
        ) -> None:
            def _stopped(step: str) -> bool:
                if should_stop is None or not should_stop():
                    return False
                logger.info(
                    "Stop signal during checkpoint diagnostics: skipping %s "
                    "(generation %s is complete)",
                    step,
                    Path(gen_dir).name,
                )
                return True

            if occupancy_cfg is not None:
                try:
                    sync_occupancy_freeze(
                        r0_samples=getattr(state, "replica0_samples", ()) or (),
                        all_samples=getattr(state, "all_replica_samples", ()) or (),
                        explore_biases=explore_biases,
                        completed_round=int(getattr(state, "completed_round", 0) or 0),
                        config=occupancy_cfg,
                        output_dir=out,
                        checkpoint_dir=gen_dir,
                    )
                except Exception as exc:  # noqa: BLE001 — diagnostic only
                    logger.warning("Checkpoint occupancy freeze failed: %s", exc)
            if convergence_cfg is not None:
                try:
                    sync_opes_convergence_freeze(
                        explore_biases=explore_biases,
                        completed_round=int(getattr(state, "completed_round", 0) or 0),
                        config=convergence_cfg,
                        output_dir=out,
                        checkpoint_dir=gen_dir,
                    )
                except Exception as exc:  # noqa: BLE001 — diagnostic only
                    logger.warning("Checkpoint OPES convergence freeze failed: %s", exc)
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
                    tempering_mode=tempering_mode,
                    kbt0=float(bias_cfg.kbt),
                    replica_ladder=replica_ladder,
                    bias_sharing=replica_cfg.bias_sharing,
                )
            if _stopped("pooled FES estimators"):
                return
            # Canonical pooled reweight FES at every checkpoint (score/noise PT).
            try:
                fes_live = fes_cfg_live if isinstance(fes_cfg_live, dict) else {}
                ckpt_samples = (
                    state.all_replica_samples
                    if path_tempering and state.all_replica_samples
                    else state.replica0_samples
                )
                if ckpt_samples:
                    reweight_cv = str(fes_live.get("reweight_cv", "phi"))
                    sample_cv_len = len(ckpt_samples[0].cv)
                    cv_index = _resolve_reweight_cv_index(
                        reweight_cv,
                        stored_cv_names=stored_cv_names_live,
                        sample_cv_len=sample_cv_len,
                    )
                    sigma_ckpt = resolve_numeric_bias_sigma(
                        explore_params.get("sigma", 0.2),
                        cv_index=cv_index,
                        fallback=_fes_sigma_fallback(fes_live),
                    )
                    estimator_summaries = _write_pooled_fes_estimators(
                        ckpt_samples,
                        out_dir=Path(gen_dir),
                        fes_cfg=fes_live,
                        cv_index=cv_index,
                        kbt=float(bias_cfg.kbt),
                        sigma=sigma_ckpt,
                        tempering_mode=tempering_mode,
                        replica_ladder=replica_ladder,
                        run_root=out,
                        bias_sharing=replica_cfg.bias_sharing,
                        should_stop=should_stop,
                        **_composite_fes_kwargs(state),
                    )
                    for estimator, written in estimator_summaries.items():
                        if written is None:
                            continue
                        fes_name = _estimator_fes_filename(tempering_mode, estimator)
                        logger.info(
                            "Checkpoint pooled FES (%s): %s n=%s ess=%.2f ess/n_r0=%.3f",
                            estimator,
                            Path(gen_dir) / fes_name,
                            written.get("n_samples"),
                            float(written.get("effective_sample_size", 0.0)),
                            float(written.get("ess_over_n_replica0", float("nan"))),
                        )
            except Exception as exc:  # noqa: BLE001 — diagnostic only
                logger.warning("Checkpoint pooled FES failed: %s", exc)
            if _stopped("bias saturation check"):
                return
            # Warn when explore bias has collapsed to the ε floor (no drive left).
            try:
                from tps_cofolding.evaluation.tps.prior_explore_metrics import (
                    bias_v_contrast_kbt,
                    warn_if_bias_saturated,
                )
                from tps_cofolding.evaluation.tps.replica_exchange import (
                    _unwrap_opes_bias,
                )

                probe = None
                if explore_biases:
                    probe = _unwrap_opes_bias(explore_biases[0])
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
                    # Persist a frozen snapshot once deposits stop.
                    update_until = getattr(probe, "update_until", None)
                    completed = int(getattr(state, "completed_round", 0) or 0)
                    if (
                        update_until is not None
                        and completed > int(update_until)
                        and hasattr(probe, "snapshot")
                        and hasattr(probe, "save_state")
                    ):
                        snap_path = Path(gen_dir) / "frozen_opes_bias.json"
                        if not snap_path.is_file():
                            probe.snapshot().save_state(snap_path)
                            logger.info(
                                "Wrote frozen OPES bias snapshot: %s (update_until=%s)",
                                snap_path,
                                update_until,
                            )
                    _maybe_write_bias_epoch(
                        probe,
                        out,
                        mc_step=int(getattr(state, "completed_round", 0) or 0),
                        stride=bias_epoch_stride,
                        bias_cv_names=stored_cv_names_live,
                    )
            except Exception as exc:  # noqa: BLE001 — diagnostic only
                logger.debug("bias saturation check skipped: %s", exc)

            if _stopped("ESS control-rule report"):
                return
            # ESS control-rule self-report (production diagnostic).
            try:
                from tps_cofolding.evaluation.tps.oneopes_cv_dump import (
                    ess_diagnostics_from_log_weights,
                )
                from tps_cofolding.evaluation.tps.oneopes_fes import (
                    reweight_log_weights_for_samples,
                )

                if state.all_replica_samples:
                    logw = reweight_log_weights_for_samples(
                        state.all_replica_samples,
                        kbt0=float(bias_cfg.kbt),
                        tempering_mode=tempering_mode,
                    )
                    diag = ess_diagnostics_from_log_weights(logw)
                    ess_n = float(diag["ess_over_n"])
                    if ess_n < 0.2:
                        regime = (
                            "low ESS/n — bias likely too aggressive if transitions "
                            "are frequent; suspect CV if transitions are rare"
                        )
                    elif ess_n > 0.7:
                        regime = (
                            "high ESS/n — target may be too close to unbiased; "
                            "check that transitions still occur"
                        )
                    else:
                        regime = "ESS/n in useful 0.2–0.7 operating window"
                    logger.info(
                        "ESS control rule (%s): ESS=%.2f ESS/n=%.4f "
                        "std(betaV)=%.3f max_w_ratio=%.3g — %s",
                        Path(gen_dir).name,
                        float(diag["ess"]),
                        ess_n,
                        float(diag["std_bias_kbt"]),
                        float(diag["max_weight_ratio"]),
                        regime,
                    )
            except Exception as exc:  # noqa: BLE001 — diagnostic only
                logger.debug("ESS control-rule report skipped: %s", exc)

            if _stopped("terminal ensemble export"):
                return
            if ckpt_settings.terminal_export:
                _checkpoint_terminal_export(
                    state,
                    run_root=out,
                    gen_dir=Path(gen_dir),
                    campaign_yaml=campaign_yaml_path,
                    kbt0=float(bias_cfg.kbt),
                    tempering_mode=tempering_mode,
                )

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
                slot_configs,
                explore_bias=explore_bias,
                explore_biases=explore_biases,
                auxiliary_biases_list=auxiliary_biases_list,
                shared_explore=shared_explore,
                score_tempering=score_tempering,
                noise_tempering=noise_tempering,
                slot_groups=slot_groups,
                move_schedule=move_schedule,
                exchange_prob=exchange_prob,
                deposit_timing=deposit_timing,
            )
            _attach_pcn_controller(fresh_state)
            apply_deposit_weight_config(
                fresh_state,
                deposit_weight_mode=deposit_weight_mode,
                local_explore=local_explore,
                replica_ladder=replica_ladder,
                fes_cfg=fes_cfg_live if isinstance(fes_cfg_live, dict) else {},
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

    if occupancy_cfg is not None:
        runner_kwargs["hooks"] = OccupancyFreezeHooks(
            occupancy_cfg,
            explore_biases,
            out,
            inner=runner_kwargs.get("hooks"),
        )
    if convergence_cfg is not None:
        runner_kwargs["hooks"] = OpesConvergenceFreezeHooks(
            convergence_cfg,
            explore_biases,
            out,
            inner=runner_kwargs.get("hooks"),
        )

    fes_cfg_run = study_block.get("fes") or {}
    effective_deposit_mode = resolve_deposit_weight_mode(
        deposit_weight_mode,
        local_explore=local_explore,
    )
    if (
        effective_deposit_mode == "mbar_live"
        and shared_explore
        and not local_explore
        and not isinstance(runner_kwargs.get("hooks"), MbarLiveRefreshHooks)
    ):
        default_refresh = 2000
        if checkpoint_manager is not None and ckpt_settings.enabled:
            default_refresh = (
                ckpt_settings.interval_rounds
                if ckpt_settings.interval_rounds > 0
                else max(1, target_rounds)
            )
        refresh_interval = int(
            fes_cfg_run.get("mbar_live_refresh_interval", default_refresh)
            if isinstance(fes_cfg_run, dict)
            else default_refresh
        )
        runner_kwargs["hooks"] = MbarLiveRefreshHooks(
            ladder=replica_ladder,
            refresh_interval=max(1, refresh_interval),
            burnin_fraction=float(
                fes_cfg_run.get("burnin_fraction", 0.1)
                if isinstance(fes_cfg_run, dict)
                else 0.1
            ),
            inner=runner_kwargs.get("hooks"),
        )
        logger.info(
            "MBAR-live deposit refresh every %d MC rounds (fallback path_weight until ready)",
            max(1, refresh_interval),
        )

    if shared_explore and runner_kwargs.get("initial_state") is None:
        seeded_state = init_oneopes_state(
            kernel,
            cv_fn,
            slot_configs,
            explore_bias=explore_bias,
            explore_biases=explore_biases,
            auxiliary_biases_list=auxiliary_biases_list,
            shared_explore=shared_explore,
            score_tempering=score_tempering,
            noise_tempering=noise_tempering,
            slot_groups=slot_groups,
            move_schedule=move_schedule,
            exchange_prob=exchange_prob,
            deposit_timing=deposit_timing,
        )
        _attach_pcn_controller(seeded_state)
        apply_deposit_weight_config(
            seeded_state,
            deposit_weight_mode=deposit_weight_mode,
            local_explore=local_explore,
            replica_ladder=replica_ladder,
            fes_cfg=fes_cfg_run if isinstance(fes_cfg_run, dict) else {},
        )
        runner_kwargs["initial_state"] = seeded_state

    runner = run_oneopes_batched if int(n_walkers) > 1 else run_oneopes
    runner_ok = False
    try:
        from tps_cofolding.evaluation.tps.distributed_shoot import is_distributed, is_primary

        if is_distributed() and not is_primary():
            import torch

            completed = 0
            if runner_kwargs.get("initial_state") is not None:
                completed = int(runner_kwargs["initial_state"].completed_round)
            run_oneopes_distributed_worker(
                kernel,
                n_rounds=int(runner_kwargs.get("n_rounds", target_rounds)),
                initial_completed_round=completed,
                hooks=runner_kwargs.get("hooks"),
                device=torch.device(device),
            )
            from tps_cofolding.evaluation.tps.distributed_torch import finalize_distributed

            finalize_distributed()
            return {
                "status": "worker",
                "rank": int(rank),
                "world_size": int(world_size),
                "completed_round": completed + int(runner_kwargs.get("n_rounds", target_rounds)),
            }
        result = runner(**runner_kwargs)
        runner_ok = True
    finally:
        try:
            # The final generation may still be saving on the async checkpoint
            # thread; the end-of-run export below must not run beside it. Its
            # failure (or an exit request honoured after the save, as the
            # blocking hook would) is raised only when the runner itself
            # succeeded, so it never replaces the runner's own exception.
            if isinstance(hooks, CheckpointRoundHooks):
                try:
                    hooks.close()
                except BaseException:
                    if runner_ok:
                        raise
                    logger.exception("final checkpoint save failed after the runner failed")
        finally:
            _finalize_plumed_biases(explore_biases)

    try:
        from tps_cofolding.evaluation.tps.terminal_ensemble_export import (
            export_oneopes_terminals_from_state,
        )

        # The runner already holds the complete terminal history. Reloading the
        # checkpoint here duplicates several GB while that live state remains.
        export_oneopes_terminals_from_state(
            result,
            checkpoint_dir=out / "checkpoints",
            generation=(out / "checkpoints" / "LATEST").read_text().strip(),
            output_dir=out,
            campaign_yaml=campaign_yaml_path,
            kbt0=float(bias_cfg.kbt),
            tempering_mode=tempering_mode,
            partial=False,
            compress=True,
        )
    except Exception as exc:  # noqa: BLE001 — run summary still written
        logger.warning("terminal ensemble export failed: %s", exc)

    fes_summary: dict[str, Any] | None = None
    fes_failure: str | None = None
    cv_dump_summary: dict[str, Any] | None = None
    all_cv_dump_summary: dict[str, Any] | None = None
    fes_samples = (
        result.all_replica_samples
        if path_tempering and result.all_replica_samples
        else result.replica0_samples
    )
    if fes_samples:
        study = campaign.get("study") or {}
        fes_cfg = study.get("fes") or {}
        reweight_cv = str(fes_cfg.get("reweight_cv", "phi"))
        stored_cv_names = stored_replica0_cv_names(
            composite_cv_names_for_bias(bias_cfg),
            aux_names,
            dump_cvs=dump_cvs,
        )
        sample_cv_len = len(fes_samples[0].cv)
        cv_index = _resolve_reweight_cv_index(
            reweight_cv,
            stored_cv_names=stored_cv_names,
            sample_cv_len=sample_cv_len,
        )
        sigma = resolve_numeric_bias_sigma(
            explore_params.get("sigma", 0.2),
            cv_index=cv_index,
            fallback=_fes_sigma_fallback(fes_cfg if isinstance(fes_cfg, dict) else {}),
        )
        grid_min = float(fes_cfg.get("grid_min", -3.14))
        grid_max = float(fes_cfg.get("grid_max", 3.14))
        try:
            estimator_summaries = _write_pooled_fes_estimators(
                fes_samples,
                out_dir=out,
                fes_cfg=fes_cfg if isinstance(fes_cfg, dict) else {},
                cv_index=cv_index,
                kbt=float(bias_cfg.kbt),
                sigma=sigma,
                tempering_mode=tempering_mode,
                replica_ladder=replica_ladder,
                run_root=out,
                bias_sharing=replica_cfg.bias_sharing,
                **_composite_fes_kwargs(result),
            )
            fes_summary = estimator_summaries.get("per_replica") or next(
                (v for v in estimator_summaries.values() if v is not None),
                None,
            )
            if fes_summary is not None:
                logger.info(
                    "%s reweighted FES: n_samples=%s ess=%.2f ess/n_r0=%.3f cv_index=%s",
                    f"All-replica {tempering_mode}" if path_tempering else "Replica-0",
                    fes_summary.get("n_samples"),
                    fes_summary.get("effective_sample_size", 0.0),
                    float(fes_summary.get("ess_over_n_replica0", float("nan"))),
                    cv_index,
                )
        except Exception as exc:
            # Deliberately non-fatal: the sampling is already checkpointed and
            # every estimator here can be rebuilt post hoc from the CV dump.
            # But a lone warning is invisible in a 10,000-round log, so the
            # reason goes into the summary where the artifact checker sees it.
            fes_failure = f"{type(exc).__name__}: {exc}"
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
            all_dump_payload = try_write_all_replicas_cv_dump(
                result.all_replica_samples,
                out_json=out / "all_replicas_cv_dump.json",
                dump_cvs=dump_cvs,
                stored_cv_names=stored_cv_names,
                fes_cfg=fes_cfg if isinstance(fes_cfg, dict) else {},
                bias_sigma=explore_params.get("sigma", 0.2),
                tempering_mode=tempering_mode,
                kbt0=float(bias_cfg.kbt),
                replica_ladder=replica_ladder,
                bias_sharing=replica_cfg.bias_sharing,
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
        "tempering": tempering_settings,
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
    if fes_failure is not None:
        summary["fes_failure"] = fes_failure
    if cv_dump_summary is not None:
        summary["replica0_cv_dump"] = cv_dump_summary
    if all_cv_dump_summary is not None:
        summary["all_replicas_cv_dump"] = all_cv_dump_summary
    from tps_cofolding.evaluation.nfe_accounting import snapshot_nfe, write_compute_cost_json

    sampler_method = (
        "tps_opes_pt" if len(replica_cfg.replicas) > 1 else "tps_opes"
    )
    cost = snapshot_nfe(
        method=sampler_method,
        n_samples=len(result.replica0_samples),
        n_mc_rounds=int(target_rounds),
        n_replicas=len(replica_cfg.replicas),
    )
    write_compute_cost_json(out / "compute_cost.json", cost)
    summary["compute_cost"] = cost.to_dict()
    summary_path = out / "oneopes_summary.json"
    atomic_write_json(summary_path, summary)
    logger.info("OneOPES study complete: %s", summary)
    from tps_cofolding.evaluation.tps.distributed_torch import finalize_distributed

    # Rank 0 must join the worker barrier after FES/summary or torchrun hangs.
    finalize_distributed()
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run OneOPES replica-exchange TPS study")
    parser.add_argument("--yaml", required=True, type=Path, help="Campaign YAML path")
    parser.add_argument("--output", "-o", type=Path, default=Path("outputs/oneopes"))
    parser.add_argument("--n-rounds", type=int, default=10)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--n-sde-steps", type=int, default=None)
    parser.add_argument(
        "--integrator",
        default=DEFAULT_INTEGRATOR,
        help="Fallback only; rollout.integrator in the campaign YAML wins.",
    )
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
        "--structure-dump-interval",
        type=int,
        default=None,
        help=(
            "Write an all-walker structure snapshot every N completed outer "
            "rounds (study.structure_dump.interval_rounds if omitted). Lower it "
            "for short runs, which would otherwise finish before the campaign's "
            "cadence fires. Snapshots live outside the checkpoint generations "
            "and are never pruned by keep_last, so a small interval on a long "
            "run accumulates one directory per snapshot."
        ),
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
    parser.add_argument(
        "--model-id",
        type=str,
        default=None,
        help=(
            "Boltz-chassis model id for the perturbation ladder "
            "(boltz2 | shallow_msa_8 | afsample3_p0.2 | confornet_phi). "
            "Baked into the trunk before score-tempering TPS."
        ),
    )
    parser.add_argument(
        "--query-json",
        type=Path,
        default=None,
        help="OF3p InferenceQuerySet JSON (injected into study.query_json)",
    )
    parser.add_argument(
        "--protenix-json",
        type=Path,
        default=None,
        help="Protenix input JSON (injected into study.protenix_json)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Override model checkpoint path (OF3p / Protenix / DeCAF)",
    )
    parser.add_argument(
        "--strict-layout",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Require Boltz atom-layout remapping (default: on for non-Boltz)",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO)

    from tps_cofolding.evaluation.tps.distributed_torch import (
        init_from_env,
        set_cuda_device_from_env,
    )

    dist_rank, dist_world_size, dist_initialized = init_from_env()
    if dist_initialized:
        set_cuda_device_from_env()
        if str(args.device).startswith("cuda"):
            args.device = f"cuda:{os.environ.get('LOCAL_RANK', '0')}"

    campaign = load_campaign_yaml(args.yaml)
    # Refuse a campaign that asks for the removed coordinate steering before
    # the dry-run layout, so the Slurm validate-and-exit path catches it.
    reject_removed_steer_study_keys(campaign.get("study"))
    # Inject CLI overrides into study before dry-run layout / kernel build.
    study_preview = dict(campaign.get("study") or {})
    if args.model_id is not None:
        study_preview["model_id"] = str(args.model_id)
    if args.query_json is not None:
        study_preview["query_json"] = str(args.query_json)
    if args.protenix_json is not None:
        study_preview["protenix_json"] = str(args.protenix_json)
    if args.checkpoint is not None:
        study_preview["checkpoint"] = str(args.checkpoint)
    if args.strict_layout is not None:
        study_preview["strict_layout"] = bool(args.strict_layout)
    if study_preview != dict(campaign.get("study") or {}):
        campaign = dict(campaign)
        campaign["study"] = study_preview
    replica_cfg = replica_configs_from_campaign(campaign)
    bias_cfg = resolve_bias_config_from_campaign(campaign)

    layout = {
        "n_replicas": len(replica_cfg.replicas),
        "exchange_interval": replica_cfg.exchange_interval,
        "explore_cvs": list(bias_cfg.cvs),
        "replicas": [
            {
                "kbt": r.kbt,
                "bias_scale": r.bias_scale,
                "score_scale": r.score_scale,
                "noise_scale": r.noise_scale,
                "n_walkers": r.n_walkers,
                "umbrella_center": r.umbrella_center,
                "umbrella_kappa": r.umbrella_kappa,
            }
            for r in replica_cfg.replicas
        ],
        "mode": replica_cfg.mode,
        "preset": replica_cfg.preset,
        "integrator": (campaign.get("rollout") or {}).get("integrator"),
    }
    if _is_mw_mode(replica_cfg):
        layout["n_slots"] = replica_cfg.n_slots
        layout["mw_layout"] = list(mw_group_sizes(replica_cfg.replicas))
        layout["mw_bias_sharing"] = replica_cfg.bias_sharing
        layout["mw_summary"] = mw_layout_summary(replica_cfg)
    print(json.dumps(layout, indent=2))

    if args.dry_run:
        return 0

    from tps_cofolding.evaluation.tps.distributed_torch import finalize_distributed

    try:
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
            structure_dump_interval=args.structure_dump_interval,
            resume=args.resume,
            resume_from=args.resume_from,
            reshuffle_prob=args.reshuffle_prob,
            rank=dist_rank,
            world_size=dist_world_size,
            model_id=args.model_id,
            query_json=args.query_json,
            protenix_json=args.protenix_json,
            checkpoint=args.checkpoint,
            strict_layout=args.strict_layout,
        )
    finally:
        # Safety net if FES/summary throws before the in-study finalize.
        finalize_distributed()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
