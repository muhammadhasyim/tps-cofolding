"""Continuation-equivalent OneOPES checkpoint bundles (manifest schema v1)."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import random
import signal
import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import torch

from tps_cofolding.evaluation.tps.deposit_journal import (
    expanded_records_from_payload,
    expanded_records_to_payload,
    multithermal_records_from_payload,
    multithermal_records_to_payload,
    records_from_payload,
    records_to_payload,
    save_deposit_journal_jsonl,
    save_expanded_journal_jsonl,
    save_multithermal_journal_jsonl,
)
from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.oneopes_fes import (
    PATH_STAT_FIELDS,
    Replica0Sample,
    ReplicaCVSample,
)
from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
from tps_cofolding.evaluation.tps.replica_exchange import ReplicaState
from tps_cofolding.physics.bias.checkpoint import (
    BiasGraphCheckpoint,
    BiasNodeRecord,
    build_bias_graph_checkpoint,
    restore_bias_graph_checkpoint,
    attach_bias_graph_to_replicas,
)
from tps_cofolding.physics.bias.plumed_restart import (
    archive_plumed_states,
    pack_plumed_checkpoint_payload,
    restore_plumed_biases_from_checkpoint,
)
from tps_cofolding.utils.rng_state import (
    RNGSnapshot,
    capture_rng,
    restore_rng,
)

try:
    from tps_cofolding.evaluation.tps.replica_exchange import (
        OneOPESProgress as _ImportedOneOPESProgress,
        OneOPESRunState as _ImportedOneOPESRunState,
    )

    OneOPESProgress = _ImportedOneOPESProgress
    OneOPESRunState = _ImportedOneOPESRunState
except ImportError:
    @dataclass
    class OneOPESProgress:
        n_shoot: int = 0
        n_shoot_accepted: int = 0
        n_exchange: int = 0
        n_exchange_accepted: int = 0
        per_replica: list[dict[str, int]] = field(default_factory=list)
        n_local_rounds: int = 0
        n_exchange_rounds: int = 0

    @dataclass
    class OneOPESRunState:
        replicas: list[ReplicaState]
        completed_round: int
        exchange_round: int
        replica0_terminals: list[torch.Tensor]
        replica0_samples: list[Replica0Sample]
        all_replica_samples: list[ReplicaCVSample]
        progress: OneOPESProgress
        event_stats: list[dict[str, Any]] | None = None
        move_schedule: str = "composed"
        exchange_prob: float = 0.5
        deposit_timing: str = "inline"
        deposit_journal: list = field(default_factory=list)
        expanded_journal: list = field(default_factory=list)
        multithermal_journal: list = field(default_factory=list)

__all__ = [
    "CheckpointError",
    "CompatibilitySpec",
    "CheckpointRuntime",
    "CheckpointRoundHooks",
    "OneOPESCheckpointManager",
    "OneOPESProgress",
    "OneOPESRunState",
    "pack_run_state_payload",
    "unpack_run_state_payload",
    "restore_run_state_from_checkpoint",
    "align_run_state_cv_columns",
    "restore_or_replay_plumed",
    "validate_resume_target",
    "synchronize_used_cuda_devices",
    "reduce_checkpoint_signal_flags",
]

FORMAT_ID = "oneopes_checkpoint_v1"
SCHEMA_VERSION = 2
LATEST_FILENAME = "LATEST"
STAGING_PREFIX = ".staging-"


def _optional_compat_float(data: dict[str, Any], key: str) -> float | None:
    """Read a fingerprint float; ``None`` when a legacy checkpoint omitted it."""
    if key not in data or data[key] is None:
        return None
    return float(data[key])


def _round_sig(value: float, digits: int = 12) -> float:
    """Round to ``digits`` significant digits so JSON round trips are stable."""
    return float(f"{float(value):.{digits}g}")


def _canonical_sampler_params(params: dict[str, Any] | None) -> dict[str, Any] | None:
    """Sampler parameters with float entries rounded to 12 significant digits."""
    if params is None:
        return None
    out: dict[str, Any] = {}
    for key in sorted(params):
        value = params[key]
        if isinstance(value, bool) or value is None or isinstance(value, str):
            out[key] = value
        elif isinstance(value, (int, float)):
            out[key] = _round_sig(value) if isinstance(value, float) else int(value)
        elif isinstance(value, dict):
            out[key] = _canonical_sampler_params(value)
        elif isinstance(value, (list, tuple)):
            out[key] = [
                _round_sig(v) if isinstance(v, float) and not isinstance(v, bool) else v
                for v in value
            ]
        else:
            out[key] = value
    return out


class CheckpointError(RuntimeError):
    """Raised when checkpoint data is incompatible or corrupt."""


@dataclass(frozen=True)
class CompatibilitySpec:
    """Canonical resolved dynamics spec for continuation-equivalent restart."""

    oneopes_mode: str
    n_replicas: int
    replica_configs: tuple[dict[str, Any], ...]
    exchange_interval: int
    n_walkers_per_replica: int
    master_seed: int
    world_size: int
    collect_replica0_interval: int = 1
    shared_explore: bool = False
    leading_ndim: int | None = None
    aux_cv_names: tuple[str, ...] = ()
    dump_cv_names: tuple[str, ...] = ()
    path_shape: tuple[int, ...] | None = None
    bias_engine: str | None = None
    leading_pace: int | None = None
    deterministic: bool = False
    replica_tempering_mode: str | None = None
    kernel_integrator: str | None = None
    schedule_power: float | None = None
    sigma_min_stop: float | None = None
    sigma_tempering_max: float | None = None
    #: Ramp floor: sigma at and below which the tempering ramp is saturated
    #: at ``c = 1``. Dynamics-affecting -- it changes every rung's drift.
    sigma_tempering_min: float | None = None
    #: Where the rung tilt enters a stochastic-Heun step (``innovation`` or
    #: ``legacy_corrector``); ``None`` for kernels without a Heun predictor.
    #: Dynamics-affecting on every tempered rung, so it is never skipped on
    #: resume: a stochastic-Heun checkpoint written before the key existed is
    #: read as ``legacy_corrector``, which is how it was sampled.
    tilt_placement: str | None = None
    #: Band gate on the rung tilt, as ``TemperingGate.canonical_dict()``;
    #: ``None`` for the legacy ramp. Dynamics-affecting on every tempered rung.
    tempering_gate: dict[str, Any] | None = None
    #: Tilt direction, ``bandpass`` or ``drift``. ``None`` and ``drift`` are
    #: the same thing: checkpoints written before the key existed used drift.
    tempering_direction: str | None = None
    #: Frame pCN refreshes stored noise in, ``holder`` or ``stored``. ``None``
    #: and ``stored`` are the same thing: checkpoints written before the key
    #: existed refreshed the noise as stored. Dynamics-affecting on every
    #: tempered ladder that exchanges paths.
    pcn_noise_frame: str | None = None
    #: AF3 Algorithm 18 sampler parameters (``AF3Params.fingerprint_dict()``:
    #: gamma_0, gamma_min, lambda_, eta, rho, sigma_min, sigma_max, sigma_data,
    #: align_to_denoised, augmentation). ``None`` for every non-af3 kernel and
    #: for checkpoints written before the key existed. Dynamics-affecting.
    sampler_params: dict[str, Any] | None = None
    #: What a suffix move does with the stored SE(3) augmentation, ``keep`` or
    #: ``redraw``. ``None`` and ``keep`` are the same thing: checkpoints
    #: written before the key existed kept it. Dynamics-affecting.
    pcn_augmentation: str | None = None
    #: Observational all-walker dump cadence. Fingerprinted so a resume cannot
    #: silently change which terminals are written or how often.
    structure_dump_interval_rounds: int = 250
    structure_dump_scope: str = "all_walkers"
    structure_dump_formats: tuple[str, ...] = ("npz", "mmcif")
    #: Walkers per rung under ``replicas.mode: mw``, in ladder order. ``None``
    #: for every mode that gives each rung one walker. Dynamics-affecting: the
    #: layout decides which slots share a bias and which pairs are proposed, so
    #: resuming into a different one would silently continue a different chain.
    mw_layout: tuple[int, ...] | None = None
    mw_bias_sharing: str | None = None
    #: Move-mixture weights. Absent (``None``) on pre-pCN checkpoints so
    #: resume of those runs does not false-mismatch; once present they are
    #: dynamics-affecting and must agree.
    pcn_prob: float | None = None
    reshuffle_prob: float | None = None
    shoot_min_frac: float | None = None
    #: Shooting-point law and pCN kernel. Same legacy rule as the move
    #: weights: absent on older checkpoints, dynamics-affecting once recorded.
    shoot_index_mode: str | None = None
    shoot_p_zero: float | None = None
    independent_shoot_index: bool | None = None
    pcn_rho: float | None = None
    pcn_full_seed: bool | None = None
    move_schedule: str | None = None
    #: Float32 matmul precision of the denoiser (``highest`` or ``high``/TF32).
    #: ``None`` for backends that do not record it.
    denoiser_matmul_precision: str | None = None
    #: Whether the denoiser reused a per-trunk conditioning cache. Recorded for
    #: provenance only: the cache reproduces the uncached call to float32
    #: rounding, so it is not checked on resume.
    denoiser_cached_conditioning: bool | None = None
    #: SHA-256 of the SuCOS-pocket reference bundle when a ``sucos_pocket_*``
    #: CV drives the bias: a different memory set is a different CV, so the
    #: OPES state cannot carry over. ``None`` when no bias CV reads a bundle.
    sucos_bundle_sha256: str | None = None
    #: SHA-256 of the crystal reference when a ``*_xtal`` CV (ligand RMSD to
    #: the experimental pose) drives the bias. Same rule as the SuCOS bundle.
    xtal_reference_sha256: str | None = None

    def canonical_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict with stable key ordering.

        ``sampler_params`` and ``pcn_augmentation`` are emitted only when they
        carry information (params present, augmentation not ``keep``), so the
        canonical dict, and therefore the fingerprint, of a checkpoint written
        before they existed is byte-identical to what it was.
        """
        canonical = self._canonical_base()
        sampler_params = _canonical_sampler_params(self.sampler_params)
        if sampler_params is not None:
            canonical["sampler_params"] = sampler_params
        if self.pcn_augmentation not in (None, "keep"):
            canonical["pcn_augmentation"] = str(self.pcn_augmentation)
        if self.shoot_p_zero is not None and float(self.shoot_p_zero) > 0.0:
            canonical["shoot_p_zero"] = float(self.shoot_p_zero)
        if self.independent_shoot_index:
            canonical["independent_shoot_index"] = True
        return canonical

    def _canonical_base(self) -> dict[str, Any]:
        return {
            "aux_cv_names": list(self.aux_cv_names),
            "bias_engine": self.bias_engine,
            "collect_replica0_interval": int(self.collect_replica0_interval),
            "denoiser_cached_conditioning": (
                None
                if self.denoiser_cached_conditioning is None
                else bool(self.denoiser_cached_conditioning)
            ),
            "denoiser_matmul_precision": self.denoiser_matmul_precision,
            "deterministic": bool(self.deterministic),
            "dump_cv_names": list(self.dump_cv_names),
            "exchange_interval": int(self.exchange_interval),
            "kernel_integrator": self.kernel_integrator,
            "leading_ndim": self.leading_ndim,
            "leading_pace": self.leading_pace,
            "master_seed": int(self.master_seed),
            "move_schedule": self.move_schedule,
            "mw_bias_sharing": self.mw_bias_sharing,
            "mw_layout": list(self.mw_layout) if self.mw_layout is not None else None,
            "n_replicas": int(self.n_replicas),
            "n_walkers_per_replica": int(self.n_walkers_per_replica),
            "oneopes_mode": str(self.oneopes_mode),
            "path_shape": list(self.path_shape) if self.path_shape is not None else None,
            "pcn_full_seed": None if self.pcn_full_seed is None else bool(self.pcn_full_seed),
            "pcn_noise_frame": (
                None
                if self.pcn_noise_frame in (None, "stored")
                else str(self.pcn_noise_frame)
            ),
            "pcn_prob": None if self.pcn_prob is None else float(self.pcn_prob),
            "pcn_rho": None if self.pcn_rho is None else float(self.pcn_rho),
            "replica_configs": [
                {
                    "bias_scale": float(cfg.get("bias_scale", 1.0)),
                    "kbt": float(cfg["kbt"]),
                    "multithermal_temp_max": cfg.get("multithermal_temp_max"),
                    "n_walkers": int(cfg.get("n_walkers", 1)),
                    "noise_scale": float(cfg.get("noise_scale", 1.0)),
                    "score_scale": float(cfg.get("score_scale", 1.0)),
                }
                for cfg in self.replica_configs
            ],
            "replica_tempering_mode": self.replica_tempering_mode,
            "reshuffle_prob": None if self.reshuffle_prob is None else float(self.reshuffle_prob),
            "schedule_power": self.schedule_power,
            "shared_explore": bool(self.shared_explore),
            "shoot_index_mode": self.shoot_index_mode,
            "shoot_min_frac": None if self.shoot_min_frac is None else float(self.shoot_min_frac),
            "sigma_min_stop": self.sigma_min_stop,
            "sigma_tempering_max": self.sigma_tempering_max,
            "sigma_tempering_min": self.sigma_tempering_min,
            "structure_dump_formats": list(self.structure_dump_formats),
            "structure_dump_interval_rounds": int(self.structure_dump_interval_rounds),
            "structure_dump_scope": str(self.structure_dump_scope),
            "sucos_bundle_sha256": self.sucos_bundle_sha256,
            "tempering_direction": (
                None
                if self.tempering_direction in (None, "drift")
                else str(self.tempering_direction)
            ),
            "tempering_gate": (
                None if self.tempering_gate is None else dict(self.tempering_gate)
            ),
            "tilt_placement": self.tilt_placement,
            "world_size": int(self.world_size),
            "xtal_reference_sha256": self.xtal_reference_sha256,
        }

    @classmethod
    def from_canonical_dict(cls, data: dict[str, Any]) -> CompatibilitySpec:
        path_shape = data.get("path_shape")
        mw_layout = data.get("mw_layout")
        tilt_placement = data.get("tilt_placement")
        if "tilt_placement" not in data and data.get("kernel_integrator") in (
            "stochastic_heun",
            "heun_sde",
        ):
            tilt_placement = "legacy_corrector"
        tempering_direction = data.get("tempering_direction")
        if tempering_direction is None and data.get("kernel_integrator") == "af3":
            # af3's default direction; the reverse-SDE default stays ``drift``
            # (canonical_dict maps that to None).
            tempering_direction = "prefix_velocity"
        return cls(
            oneopes_mode=str(data["oneopes_mode"]),
            n_replicas=int(data["n_replicas"]),
            replica_configs=tuple(data["replica_configs"]),
            exchange_interval=int(data["exchange_interval"]),
            n_walkers_per_replica=int(data["n_walkers_per_replica"]),
            master_seed=int(data["master_seed"]),
            world_size=int(data["world_size"]),
            collect_replica0_interval=int(data.get("collect_replica0_interval", 1)),
            shared_explore=bool(data.get("shared_explore", False)),
            leading_ndim=data.get("leading_ndim"),
            aux_cv_names=tuple(data.get("aux_cv_names", ())),
            dump_cv_names=tuple(data.get("dump_cv_names", ())),
            path_shape=tuple(path_shape) if path_shape is not None else None,
            bias_engine=data.get("bias_engine"),
            leading_pace=data.get("leading_pace"),
            deterministic=bool(data.get("deterministic", False)),
            replica_tempering_mode=data.get("replica_tempering_mode"),
            kernel_integrator=data.get("kernel_integrator"),
            schedule_power=data.get("schedule_power"),
            sigma_min_stop=data.get("sigma_min_stop"),
            sigma_tempering_max=data.get("sigma_tempering_max"),
            sigma_tempering_min=data.get("sigma_tempering_min"),
            tilt_placement=tilt_placement,
            tempering_gate=data.get("tempering_gate"),
            tempering_direction=tempering_direction,
            pcn_noise_frame=data.get("pcn_noise_frame"),
            sampler_params=(
                None
                if data.get("sampler_params") is None
                else dict(data["sampler_params"])
            ),
            pcn_augmentation=data.get("pcn_augmentation"),
            structure_dump_formats=tuple(
                data.get("structure_dump_formats", ("npz", "mmcif")),
            ),
            structure_dump_interval_rounds=int(
                data.get("structure_dump_interval_rounds", 250),
            ),
            structure_dump_scope=str(data.get("structure_dump_scope", "all_walkers")),
            mw_layout=tuple(int(n) for n in mw_layout) if mw_layout is not None else None,
            mw_bias_sharing=data.get("mw_bias_sharing"),
            pcn_prob=_optional_compat_float(data, "pcn_prob"),
            reshuffle_prob=_optional_compat_float(data, "reshuffle_prob"),
            shoot_min_frac=_optional_compat_float(data, "shoot_min_frac"),
            shoot_index_mode=data.get("shoot_index_mode"),
            shoot_p_zero=_optional_compat_float(data, "shoot_p_zero"),
            independent_shoot_index=(
                None
                if data.get("independent_shoot_index") is None
                else bool(data["independent_shoot_index"])
            ),
            pcn_rho=_optional_compat_float(data, "pcn_rho"),
            pcn_full_seed=(
                None if data.get("pcn_full_seed") is None else bool(data["pcn_full_seed"])
            ),
            move_schedule=data.get("move_schedule"),
            denoiser_matmul_precision=data.get("denoiser_matmul_precision"),
            denoiser_cached_conditioning=(
                None
                if data.get("denoiser_cached_conditioning") is None
                else bool(data["denoiser_cached_conditioning"])
            ),
            sucos_bundle_sha256=data.get("sucos_bundle_sha256"),
            xtal_reference_sha256=data.get("xtal_reference_sha256"),
        )

    def fingerprint(self) -> str:
        """SHA-256 fingerprint of the canonical compatibility object."""
        return OneOPESCheckpointManager.build_compatibility_fingerprint(self)

    def validate_against(self, other: CompatibilitySpec) -> None:
        """Raise :class:`CheckpointError` when dynamics-affecting fields differ.

        ``collect_replica0_interval`` and ``dump_cv_names`` are observational
        (logging / diagnostic dumps only) and may change across resume without
        invalidating the run state. ``structure_dump_*`` is also observational
        but is fingerprinted so a resume cannot silently change the dump cadence.
        """
        ignore = frozenset(
            {"collect_replica0_interval", "dump_cv_names", "denoiser_cached_conditioning"},
        )
        #: Omitted on older checkpoints (or by backends that do not record
        #: them); skip only when one side never recorded the key.
        legacy_optional = frozenset(
            {
                "pcn_prob",
                "reshuffle_prob",
                "shoot_min_frac",
                "shoot_index_mode",
                "pcn_rho",
                "pcn_full_seed",
                "move_schedule",
                "denoiser_matmul_precision",
                "sucos_bundle_sha256",
                "xtal_reference_sha256",
            },
        )
        left = self.canonical_dict()
        right = other.canonical_dict()
        diffs: list[str] = []
        for key in sorted(set(left) | set(right)):
            if key in ignore:
                continue
            if key in legacy_optional and (left.get(key) is None or right.get(key) is None):
                continue
            if key == "sampler_params" and _sampler_param_diffs(
                left.get(key), right.get(key), diffs,
            ):
                continue
            if left.get(key) != right.get(key):
                diffs.append(f"{key}: checkpoint={left.get(key)!r} runtime={right.get(key)!r}")
                if key in _RESUME_KEYS:
                    yaml_key, absent = _RESUME_KEYS[key]
                    value = left.get(key) if left.get(key) is not None else absent
                    diffs.append(
                        f"  to resume the run as it was sampled, set {yaml_key}: {value}",
                    )
        if diffs:
            raise CheckpointError(
                "compatibility mismatch between checkpoint and runtime:\n  "
                + "\n  ".join(diffs),
            )


def _sampler_param_diffs(
    left: dict[str, Any] | None,
    right: dict[str, Any] | None,
    diffs: list[str],
) -> bool:
    """Append one line per differing sampler entry; ``False`` if not both dicts."""
    if not isinstance(left, dict) or not isinstance(right, dict):
        return False
    for name in sorted(set(left) | set(right)):
        if left.get(name) != right.get(name):
            diffs.append(
                f"sampler_params.{name}: checkpoint={left.get(name)!r} "
                f"runtime={right.get(name)!r}",
            )
    return True


#: Fingerprint keys a campaign YAML can set back to what a checkpoint was
#: sampled with: ``key -> (YAML key, value a manifest without the key means)``.
_RESUME_KEYS: dict[str, tuple[str, str]] = {
    "tilt_placement": ("adjoint_sde.tilt_placement", "legacy_corrector"),
    "pcn_noise_frame": ("study.pcn.noise_frame", "stored"),
    "tempering_direction": ("adjoint_sde.tempering_direction", "drift"),
    "kernel_integrator": ("rollout.integrator", "stochastic_heun"),
    "pcn_augmentation": ("study.pcn.augmentation", "keep"),
    "shoot_p_zero": ("study.shoot_p_zero", "0.0"),
    "independent_shoot_index": ("study.independent_shoot_index", "false"),
}


def validate_resume_target(*, completed_round: int, target_rounds: int) -> None:
    """Ensure absolute target is not below the completed round."""
    if int(target_rounds) < int(completed_round):
        raise CheckpointError(
            f"target_rounds={target_rounds} < completed_round={completed_round}",
        )


def synchronize_used_cuda_devices() -> None:
    """Flush CUDA device state before checkpoint capture."""
    if torch.cuda.is_available():
        for idx in range(torch.cuda.device_count()):
            torch.cuda.synchronize(idx)


def _get_mpi_comm() -> Any | None:
    try:
        from mpi4py import MPI  # noqa: PLC0415

        return MPI.COMM_WORLD
    except ImportError:
        return None


def reduce_checkpoint_signal_flags(*, world_size: int = 1) -> tuple[bool, bool]:
    """Combine checkpoint/exit flags across MPI ranks (OR reduction)."""
    ckpt = OneOPESCheckpointManager.request_checkpoint
    exit_req = OneOPESCheckpointManager.request_exit
    if world_size <= 1:
        return ckpt, exit_req
    comm = _get_mpi_comm()
    if comm is None:
        return ckpt, exit_req
    import numpy as np  # noqa: PLC0415

    flags = np.array([int(ckpt), int(exit_req)], dtype=np.int32)
    comm.Allreduce(flags, flags, op=comm.Get_op("sum"))
    return bool(flags[0]), bool(flags[1])


def restore_or_replay_plumed(
    explore_biases: Sequence[Any],
    generation_dir: Path,
    payload: dict[str, Any],
    *,
    completed_round: int,
) -> None:
    """Native-restart or replay PLUMED sessions before RNG restoration."""
    plumed_payload = payload.get("plumed", [])
    if not plumed_payload:
        return
    restore_plumed_biases_from_checkpoint(
        explore_biases,
        generation_dir,
        plumed_payload,
        completed_round=completed_round,
    )


def restore_run_state_from_checkpoint(
    payload: dict[str, Any],
    *,
    device: str = "cpu",
    bias_engine: str | None = None,
) -> tuple[OneOPESRunState, RNGSnapshot | None]:
    """Unpack rank state; restore Torch bias graph when engine is torch."""
    run_state, bias_graph = unpack_run_state_payload(payload)
    target = torch.device(device)
    for replica in run_state.replicas:
        replica.path = replica.path.to(target)
        if replica.cv_committed is not None and isinstance(replica.cv_committed, torch.Tensor):
            replica.cv_committed = replica.cv_committed.to(device=target)
    if bias_engine != "plumed":
        built = restore_bias_graph_checkpoint(bias_graph, device=device)
        attach_bias_graph_to_replicas(run_state.replicas, bias_graph, built)
    rng_raw = payload.get("rng")
    rng_snapshot = RNGSnapshot.from_dict(rng_raw) if isinstance(rng_raw, dict) else None
    return run_state, rng_snapshot


def _remap_cv(values: Any, src: Sequence[int], width: int) -> Any:
    """``values`` (old column order) reordered into the new layout, NaN where the new layout has a column the old lacked."""
    nan = float("nan")
    if isinstance(values, torch.Tensor):
        flat = values.reshape(-1)
        out = torch.full((len(src),), nan, dtype=flat.dtype if flat.dtype.is_floating_point else torch.float64, device=flat.device)
        for j, i in enumerate(src):
            if i >= 0:
                out[j] = flat[i]
        return out
    seq = list(values)
    out_list = [seq[i] if i >= 0 else nan for i in src]
    return tuple(out_list) if isinstance(values, tuple) else out_list


def align_run_state_cv_columns(
    state: OneOPESRunState,
    *,
    old_names: Sequence[str],
    new_names: Sequence[str],
) -> tuple[OneOPESRunState, dict[str, Any]]:
    """Bring the stored CV vectors of a restored state into the current column layout.

    A checkpoint stores every sample's CV vector at the width the run had when it was written (bias CVs, then dump
    extras, then aux CVs). ``dump_cv_names`` may change across a resume (it is observational), but samples written
    before the change keep the old width, and ``np.asarray`` over a mix of widths fails when the CV dump is built.
    The columns are matched by name: a column the old layout lacks is NaN for every earlier round (it was not
    computed then), a column the new layout dropped is removed. Rows whose width is neither the old nor the new
    one are left alone and counted. Returns the (possibly new) state and counts.
    """
    old = [str(n) for n in old_names]
    new = [str(n) for n in new_names]
    stats: dict[str, Any] = {"changed": False, "added": [n for n in new if n not in old], "dropped": [n for n in old if n not in new],
                             "samples": 0, "skipped": 0}
    if old == new:
        return state, stats
    src = [old.index(n) if n in old else -1 for n in new]

    def fix_samples(rows: Sequence[Any]) -> list[Any]:
        out = []
        for row in rows:
            n = len(row.cv)
            if n == len(old):
                out.append(replace(row, cv=_remap_cv(tuple(row.cv), src, len(new))))
                stats["samples"] += 1
            else:
                out.append(row)
                if n != len(new):
                    stats["skipped"] += 1
        return out

    replica0 = fix_samples(state.replica0_samples)
    every = fix_samples(state.all_replica_samples)
    replicas = []
    for rep in state.replicas:
        committed = rep.cv_committed
        if committed is not None and int(torch.as_tensor(committed).numel()) == len(old):
            rep = replace(rep, cv_committed=_remap_cv(committed, src, len(new)))
        replicas.append(rep)
    stats["changed"] = True
    return replace(state, replicas=replicas, replica0_samples=replica0, all_replica_samples=every), stats


class CheckpointRoundHooks:
    """Runner hooks that arm PLUMED dumps and publish atomic checkpoints."""

    def __init__(
        self,
        manager: "OneOPESCheckpointManager",
        runtime: CheckpointRuntime,
        *,
        interval_rounds: int,
        target_rounds: int,
        plumed_biases: Sequence[Any] | None = None,
        on_checkpoint: Any | None = None,
    ) -> None:
        self.manager = manager
        self.runtime = runtime
        self.interval_rounds = max(0, int(interval_rounds))
        self.target_rounds = int(target_rounds)
        self.plumed_biases = list(plumed_biases or [])
        self.on_checkpoint = on_checkpoint
        self._pending_dump_step: int | None = None
        self._async = os.environ.get("TPS_ASYNC_CHECKPOINT", "").strip().lower() in {
            "1", "true", "yes", "on",
        }
        self._executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="oneopes-ckpt")
            if self._async
            else None
        )
        self._pending_save: Future | None = None
        self._save_lock = threading.Lock()

    def _wait_for_pending_save(self) -> None:
        if self._pending_save is not None:
            self._pending_save.result()
            self._pending_save = None

    def close(self) -> None:
        """Finish the last asynchronous save and stop its thread.

        ``after_round`` returns as soon as the final round's save is submitted,
        so the study must call this before anything else touches the run
        directory. Without it the final generation's terminal export (on the
        save thread) and the end-of-run export (on the main thread) wrote the
        same temporary archive at once; on 29 Oct 2026 that left 13 GB of one
        writer's compressed stream inside the other's uncompressed coordinates
        in five EF-Tu cells, while ``state.pt`` stayed intact.
        """
        try:
            with self._save_lock:
                self._wait_for_pending_save()
        finally:
            if self._executor is not None:
                self._executor.shutdown(wait=True)
                self._executor = None

    def _snapshot_state(self, state: "OneOPESRunState") -> "OneOPESRunState":
        """CPU clone of replica paths so the next round can mutate GPU state."""
        replicas = [
            replace(rep, path=rep.path.to("cpu")) for rep in state.replicas
        ]
        return replace(state, replicas=replicas)

    def _save_sync(
        self,
        state: "OneOPESRunState",
        rng: random.Random,
        *,
        completed: int,
        is_final: bool,
    ) -> None:
        self.runtime.driver_rng = rng
        self.runtime.explore_biases = self.plumed_biases
        gen_dir = self.manager.save_generation(
            state, self.runtime, borrow_compact_cpu_terminals=not self._async,
        )
        # The generation is complete and LATEST already points at it; what
        # follows is diagnostics. A USR1 that arrived while saving is
        # satisfied by this generation. One that arrives during the
        # diagnostics (or a TERM/INT) must not wait for them -- on composite
        # cells they ran for hours, during which no signal was honoured -- so
        # the hook is told to stop, and a USR1 keeps its request: the next
        # round boundary then writes the generation the sender is waiting on.
        OneOPESCheckpointManager.request_checkpoint = False
        if self.on_checkpoint is not None:
            self._run_on_checkpoint(gen_dir, state)
        self._pending_dump_step = None
        if OneOPESCheckpointManager.request_exit:
            raise SystemExit(130)

    @staticmethod
    def stop_requested() -> bool:
        """True once a checkpoint or exit signal arrived after the save."""
        return bool(
            OneOPESCheckpointManager.request_exit
            or OneOPESCheckpointManager.request_checkpoint,
        )

    def _run_on_checkpoint(self, gen_dir: Path, state: "OneOPESRunState") -> None:
        """Call ``on_checkpoint``, handing it ``should_stop`` when it takes one."""
        assert self.on_checkpoint is not None
        try:
            takes_stop = "should_stop" in inspect.signature(self.on_checkpoint).parameters
        except (TypeError, ValueError):
            takes_stop = False
        if takes_stop:
            self.on_checkpoint(gen_dir, state, should_stop=self.stop_requested)
        else:
            self.on_checkpoint(gen_dir, state)

    def _should_checkpoint(self, completed_round: int, *, is_final: bool) -> bool:
        if OneOPESCheckpointManager.request_checkpoint:
            return True
        if is_final or completed_round == self.target_rounds:
            return True
        if self.interval_rounds > 0 and completed_round % self.interval_rounds == 0:
            return True
        return False

    def before_round(self, mc_step: int, is_final: bool) -> None:
        if self._async:
            self._wait_for_pending_save()
        ckpt, exit_req = reduce_checkpoint_signal_flags(
            world_size=int(self.manager.world_size),
        )
        OneOPESCheckpointManager.request_checkpoint = ckpt
        OneOPESCheckpointManager.request_exit = exit_req
        if self._should_checkpoint(mc_step - 1, is_final=is_final) or self._should_checkpoint(
            mc_step,
            is_final=is_final,
        ):
            self._pending_dump_step = int(mc_step)
            for bias in self.plumed_biases:
                if hasattr(bias, "request_state_dump"):
                    bias.request_state_dump(mc_step)

    def after_round(self, state: OneOPESRunState, rng: random.Random) -> None:
        completed = int(state.completed_round)
        is_final = completed >= self.target_rounds
        if not self._should_checkpoint(completed, is_final=is_final):
            return
        if self._async and self._executor is not None:
            synchronize_used_cuda_devices()
            snapshot = self._snapshot_state(state)
            rng_copy = random.Random()
            rng_copy.setstate(rng.getstate())
            with self._save_lock:
                self._wait_for_pending_save()
                self._pending_save = self._executor.submit(
                    self._save_sync,
                    snapshot,
                    rng_copy,
                    completed=completed,
                    is_final=is_final,
                )
            return
        self._save_sync(state, rng, completed=completed, is_final=is_final)


def _cpu_tensor(value: torch.Tensor | None) -> torch.Tensor | None:
    if value is None:
        return None
    return value.detach().cpu().clone()


def _terminal_payload_tensor(value: torch.Tensor, *, borrow_compact_cpu: bool) -> torch.Tensor:
    # Only the blocking save hook may borrow live history. Views into the full
    # replica batch must still be compacted: torch.save writes backing storage.
    if (borrow_compact_cpu and value.device.type == "cpu"
        and value.layout == torch.strided and value.is_contiguous()
        and value.storage_offset() == 0
        and value.untyped_storage().nbytes() == value.numel() * value.element_size()):
        return value.detach()
    return _cpu_tensor(value)


def _cv_to_payload(cv: Any) -> list[float] | None:
    if cv is None:
        return None
    if isinstance(cv, torch.Tensor):
        return [float(v) for v in cv.detach().reshape(-1).tolist()]
    if isinstance(cv, (list, tuple)):
        return [float(v) for v in cv]
    return [float(cv)]


def _cv_from_payload(payload: list[float] | None) -> torch.Tensor | None:
    if payload is None:
        return None
    return torch.tensor(payload, dtype=torch.float64)


def _serialize_bias_graph(checkpoint: BiasGraphCheckpoint) -> dict[str, Any]:
    return {
        "nodes": {
            node_id: {
                "node_id": record.node_id,
                "node_type": record.node_type,
                "state": record.state,
                "inner_id": record.inner_id,
                "replica_kbt": record.replica_kbt,
                "bias_scale": record.bias_scale,
                "cv_index": record.cv_index,
            }
            for node_id, record in checkpoint.nodes.items()
        },
        "replica_slots": checkpoint.replica_slots,
    }


def _deserialize_bias_graph(data: dict[str, Any]) -> BiasGraphCheckpoint:
    nodes = {
        node_id: BiasNodeRecord(**record)
        for node_id, record in data.get("nodes", {}).items()
    }
    return BiasGraphCheckpoint(
        nodes=nodes,
        replica_slots=list(data.get("replica_slots", [])),
    )


def _serialize_replica_config(config: ReplicaConfig) -> dict[str, Any]:
    return {
        "kbt": float(config.kbt),
        "bias_scale": float(config.bias_scale),
        "score_scale": float(config.score_scale),
        "noise_scale": float(config.noise_scale),
        "beta_scale": config.beta_scale,
        "temperature_scale": config.temperature_scale,
        "tempering_mode": config.tempering_mode,
        "multithermal_temp_max": config.multithermal_temp_max,
        "n_walkers": int(config.n_walkers),
    }


def _deserialize_replica_config(data: dict[str, Any]) -> ReplicaConfig:
    temp_max = data.get("multithermal_temp_max")
    tau = data.get("temperature_scale")
    beta = data.get("beta_scale")
    return ReplicaConfig(
        kbt=float(data["kbt"]),
        multithermal_temp_max=float(temp_max) if temp_max is not None else None,
        bias_scale=float(data.get("bias_scale", 1.0)),
        score_scale=float(data.get("score_scale", 1.0)),
        noise_scale=float(data.get("noise_scale", 1.0)),
        beta_scale=float(beta) if beta is not None else None,
        temperature_scale=float(tau) if tau is not None else None,
        tempering_mode=data.get("tempering_mode"),
        n_walkers=int(data.get("n_walkers", 1)),
    )


def _serialize_progress(progress: OneOPESProgress) -> dict[str, Any]:
    return {
        "n_shoot": int(progress.n_shoot),
        "n_shoot_accepted": int(progress.n_shoot_accepted),
        "n_exchange": int(progress.n_exchange),
        "n_exchange_accepted": int(progress.n_exchange_accepted),
        "per_replica": list(progress.per_replica),
        "n_local_rounds": int(progress.n_local_rounds),
        "n_exchange_rounds": int(progress.n_exchange_rounds),
    }


def _deserialize_progress(data: dict[str, Any]) -> OneOPESProgress:
    return OneOPESProgress(
        n_shoot=int(data.get("n_shoot", 0)),
        n_shoot_accepted=int(data.get("n_shoot_accepted", 0)),
        n_exchange=int(data.get("n_exchange", 0)),
        n_exchange_accepted=int(data.get("n_exchange_accepted", 0)),
        per_replica=list(data.get("per_replica", [])),
        n_local_rounds=int(data.get("n_local_rounds", 0)),
        n_exchange_rounds=int(data.get("n_exchange_rounds", 0)),
    )


def _path_payload_from_replica_path(path: TPSPath) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "trajectory": _cpu_tensor(path.trajectory),
        "sigmas": _cpu_tensor(path.sigmas),
    }
    for key in (
        "step_logw",
        "step_score_linear",
        "step_score_quadratic",
        "step_eps_quadratic",
        "step_noise_dof",
        "step_tilt_logw",
        "step_eps",
        "step_noise_var",
        "step_rot",
        "step_trans",
        "step_quat",
        "step_tilt_dir",
        "step_tilt_shift",
        "step_noise_scale",
        "step_shell_quadratic",
        "step_virial",
    ):
        val = getattr(path, key)
        if val is not None:
            payload[key] = _cpu_tensor(val)
    if path.step_aug_identity:
        payload["step_aug_identity"] = True
    return payload


def _path_from_payload(rep_data: dict[str, Any]) -> TPSPath:
    traj = rep_data["trajectory"]
    sigmas = rep_data["sigmas"]
    if not isinstance(traj, torch.Tensor):
        traj = torch.as_tensor(traj)
    if not isinstance(sigmas, torch.Tensor):
        sigmas = torch.as_tensor(sigmas)

    def _optional_tensor(key: str) -> torch.Tensor | None:
        raw = rep_data.get(key)
        if raw is None:
            return None
        if isinstance(raw, torch.Tensor):
            return raw
        return torch.as_tensor(raw, dtype=torch.float64)

    return TPSPath(
        trajectory=traj,
        sigmas=sigmas,
        step_eps=_optional_tensor("step_eps"),
        step_noise_var=_optional_tensor("step_noise_var"),
        step_rot=_optional_tensor("step_rot"),
        step_trans=_optional_tensor("step_trans"),
        step_quat=_optional_tensor("step_quat"),
        step_aug_identity=bool(rep_data.get("step_aug_identity", False)),
        step_logw=_optional_tensor("step_logw"),
        step_score_linear=_optional_tensor("step_score_linear"),
        step_score_quadratic=_optional_tensor("step_score_quadratic"),
        step_eps_quadratic=_optional_tensor("step_eps_quadratic"),
        step_noise_dof=_optional_tensor("step_noise_dof"),
        step_tilt_logw=_optional_tensor("step_tilt_logw"),
        step_tilt_dir=_optional_tensor("step_tilt_dir"),
        step_tilt_shift=_optional_tensor("step_tilt_shift"),
        step_noise_scale=_optional_tensor("step_noise_scale"),
        step_shell_quadratic=_optional_tensor("step_shell_quadratic"),
        step_virial=_optional_tensor("step_virial"),
    )


def pack_run_state_payload(
    run_state: OneOPESRunState,
    *,
    rng_snapshot: RNGSnapshot | None = None,
    bias_graph: BiasGraphCheckpoint | None = None,
    explore_biases: Sequence[Any] | None = None,
    evaluator_caches: Sequence[dict[str, Any]] | None = None,
    borrow_compact_cpu_terminals: bool = False,
) -> dict[str, Any]:
    """Pack state into CPU tensors and primitives, cloning tensors by default.

    ``borrow_compact_cpu_terminals`` is reserved for blocking serialization:
    borrowed tensors must not be mutated until serialization finishes.
    """
    if bias_graph is None:
        bias_graph = build_bias_graph_checkpoint(run_state.replicas)

    replicas_payload: list[dict[str, Any]] = []
    for replica in run_state.replicas:
        path_payload: dict[str, Any] = {
            **_path_payload_from_replica_path(replica.path),
            "cv_committed": _cv_to_payload(replica.cv_committed),
        }
        entry: dict[str, Any] = {
            "config": _serialize_replica_config(replica.config),
            **path_payload,
        }
        if replica.group_idx is not None:
            entry["group_idx"] = int(replica.group_idx)
            entry["walker_idx"] = int(replica.walker_idx)
        replicas_payload.append(entry)

    def _sample_fields(sample: Any) -> dict[str, Any]:
        payload = {
            "mc_step": int(sample.mc_step),
            "cv": list(sample.cv),
            "explore_bias_kbt": float(sample.explore_bias_kbt),
        }
        if int(getattr(sample, "walker_idx", 0)):
            payload["walker_idx"] = int(sample.walker_idx)
        lpw = getattr(sample, "log_path_weight", None)
        if lpw is not None:
            payload["log_path_weight"] = float(lpw)
        rss = getattr(sample, "replica_score_scale", None)
        if rss is not None:
            payload["replica_score_scale"] = float(rss)
        tm = getattr(sample, "tempering_mode", None)
        if tm is not None:
            payload["tempering_mode"] = str(tm)
        cc = getattr(sample, "clash_count", None)
        if cc is not None:
            payload["clash_count"] = float(cc)
        mp = getattr(sample, "mean_plddt", None)
        if mp is not None:
            payload["mean_plddt"] = float(mp)
        li = getattr(sample, "ligand_iptm", None)
        if li is not None:
            payload["ligand_iptm"] = float(li)
        for name in PATH_STAT_FIELDS:
            stat = getattr(sample, name, None)
            if stat is not None:
                payload[name] = float(stat)
        for name in (
            "multithermal_bias_kbt",
            "kernel_bias_kbt",
            "frozen_total_bias_kbt",
            "frozen_bias_kbt",
        ):
            val = getattr(sample, name, None)
            if val is not None:
                payload[name] = float(val)
        return payload

    samples_payload = [_sample_fields(sample) for sample in run_state.replica0_samples]
    all_samples_payload = [
        {
            "replica_idx": int(sample.replica_idx),
            **_sample_fields(sample),
        }
        for sample in run_state.all_replica_samples
    ]

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "completed_round": int(run_state.completed_round),
        "exchange_round": int(run_state.exchange_round),
        "replicas": replicas_payload,
        "replica0_terminals": [
            _terminal_payload_tensor(t, borrow_compact_cpu=borrow_compact_cpu_terminals)
            for t in run_state.replica0_terminals
        ],
        "replica0_samples": samples_payload,
        "all_replica_samples": all_samples_payload,
        "progress": _serialize_progress(run_state.progress),
        "bias_graph": _serialize_bias_graph(bias_graph),
    }
    if run_state.event_stats is not None:
        payload["event_stats"] = list(run_state.event_stats)
    controller = getattr(run_state, "pcn_rho_controller", None)
    if controller is not None and hasattr(controller, "state_dict"):
        payload["pcn_rho_controller"] = controller.state_dict()
    if rng_snapshot is not None:
        payload["rng"] = rng_snapshot.to_dict()
    if explore_biases is not None:
        payload["plumed"] = pack_plumed_checkpoint_payload(explore_biases)
    if evaluator_caches:
        payload["evaluator_caches"] = list(evaluator_caches)
    if getattr(run_state, "deposit_weight_mode", "vanilla") != "vanilla":
        payload["deposit_weight_mode"] = str(run_state.deposit_weight_mode)
    if getattr(run_state, "replica_ladder", None):
        payload["replica_ladder"] = list(run_state.replica_ladder)
    if getattr(run_state, "mbar_live_payload", None):
        payload["mbar_live_payload"] = dict(run_state.mbar_live_payload)
    payload["mbar_live_ess_min"] = float(getattr(run_state, "mbar_live_ess_min", 0.01))
    payload["mbar_live_overlap_min"] = float(getattr(run_state, "mbar_live_overlap_min", 0.0))
    if getattr(run_state, "move_schedule", "composed") != "composed":
        payload["move_schedule"] = str(run_state.move_schedule)
    if getattr(run_state, "exchange_prob", 0.5) != 0.5:
        payload["exchange_prob"] = float(run_state.exchange_prob)
    if getattr(run_state, "deposit_timing", "inline") != "inline":
        payload["deposit_timing"] = str(run_state.deposit_timing)
    journal = getattr(run_state, "deposit_journal", None) or []
    if journal:
        payload["deposit_journal"] = records_to_payload(journal)
    expanded_journal = getattr(run_state, "expanded_journal", None) or []
    if expanded_journal:
        payload["expanded_journal"] = expanded_records_to_payload(expanded_journal)
    multithermal_journal = getattr(run_state, "multithermal_journal", None) or []
    if multithermal_journal:
        payload["multithermal_journal"] = multithermal_records_to_payload(multithermal_journal)
    return payload


def load_bias_graph_from_checkpoint_payload(
    payload: dict[str, Any],
) -> tuple[BiasGraphCheckpoint, int, tuple[int, ...]]:
    """Extract the bias graph, completed round, and slot->rung map.

    Lighter than :func:`unpack_run_state_payload` when only the bias history
    is wanted -- e.g. building ITRE's per-epoch cross-evaluator
    (:mod:`tps_cofolding.evaluation.tps.itre_checkpoint_history`) from old
    generation checkpoints -- since it skips reconstructing every replica's
    path and sample history, which is most of the payload's size.

    Returns
    -------
    tuple
        ``(bias_graph, completed_round, rung_of_slot)``.
        ``bias_graph.replica_slots`` and ``rung_of_slot`` are both indexed by
        *slot* (flattened per-walker position), not by ladder rung: under
        ``replicas.mode: mw`` several slots share one rung, and
        ``rung_of_slot[slot]`` is that slot's rung
        (``ReplicaCVSample.replica_idx``'s indexing), falling back to the
        slot index itself when the payload recorded no ``group_idx`` --
        mirroring :func:`~tps_cofolding.evaluation.tps.replica_exchange.slot_group_indices`.
    """
    schema = int(payload.get("schema_version", 0))
    if schema != SCHEMA_VERSION:
        raise CheckpointError(f"unsupported state.pt schema_version={schema}")
    bias_graph = _deserialize_bias_graph(payload["bias_graph"])
    rung_of_slot = tuple(
        int(rep_data.get("group_idx", slot))
        for slot, rep_data in enumerate(payload.get("replicas", []))
    )
    return bias_graph, int(payload.get("completed_round", 0)), rung_of_slot


def unpack_run_state_payload(payload: dict[str, Any]) -> tuple[OneOPESRunState, BiasGraphCheckpoint]:
    """Restore :class:`OneOPESRunState` and bias graph from a checkpoint payload."""
    schema = int(payload.get("schema_version", 0))
    if schema != SCHEMA_VERSION:
        raise CheckpointError(f"unsupported state.pt schema_version={schema}")

    replicas: list[ReplicaState] = []
    for rep_data in payload.get("replicas", []):
        group_idx = rep_data.get("group_idx")
        replicas.append(
            ReplicaState(
                config=_deserialize_replica_config(rep_data["config"]),
                path=_path_from_payload(rep_data),
                cv_committed=_cv_from_payload(rep_data.get("cv_committed")),
                group_idx=int(group_idx) if group_idx is not None else None,
                walker_idx=int(rep_data.get("walker_idx", 0)),
            ),
        )

    def _optional_float(item: dict[str, Any], key: str) -> float | None:
        val = item.get(key)
        return float(val) if val is not None else None

    samples = [
        Replica0Sample(
            mc_step=int(item["mc_step"]),
            cv=tuple(float(v) for v in item["cv"]),
            explore_bias_kbt=float(item["explore_bias_kbt"]),
            log_path_weight=_optional_float(item, "log_path_weight"),
            replica_score_scale=_optional_float(item, "replica_score_scale"),
            tempering_mode=item.get("tempering_mode"),
            clash_count=_optional_float(item, "clash_count"),
            mean_plddt=_optional_float(item, "mean_plddt"),
            ligand_iptm=_optional_float(item, "ligand_iptm"),
            walker_idx=int(item.get("walker_idx", 0)),
            multithermal_bias_kbt=_optional_float(item, "multithermal_bias_kbt"),
            kernel_bias_kbt=_optional_float(item, "kernel_bias_kbt"),
            frozen_total_bias_kbt=_optional_float(item, "frozen_total_bias_kbt"),
            frozen_bias_kbt=_optional_float(item, "frozen_bias_kbt"),
            **{name: _optional_float(item, name) for name in PATH_STAT_FIELDS},
        )
        for item in payload.get("replica0_samples", [])
    ]

    all_samples = [
        ReplicaCVSample(
            replica_idx=int(item["replica_idx"]),
            mc_step=int(item["mc_step"]),
            cv=tuple(float(v) for v in item["cv"]),
            explore_bias_kbt=float(item["explore_bias_kbt"]),
            log_path_weight=_optional_float(item, "log_path_weight"),
            replica_score_scale=_optional_float(item, "replica_score_scale"),
            tempering_mode=item.get("tempering_mode"),
            clash_count=_optional_float(item, "clash_count"),
            mean_plddt=_optional_float(item, "mean_plddt"),
            ligand_iptm=_optional_float(item, "ligand_iptm"),
            walker_idx=int(item.get("walker_idx", 0)),
            multithermal_bias_kbt=_optional_float(item, "multithermal_bias_kbt"),
            kernel_bias_kbt=_optional_float(item, "kernel_bias_kbt"),
            frozen_total_bias_kbt=_optional_float(item, "frozen_total_bias_kbt"),
            frozen_bias_kbt=_optional_float(item, "frozen_bias_kbt"),
            **{name: _optional_float(item, name) for name in PATH_STAT_FIELDS},
        )
        for item in payload.get("all_replica_samples", [])
    ]

    terminals_raw = payload.get("replica0_terminals", [])
    terminals = [
        t if isinstance(t, torch.Tensor) else torch.as_tensor(t)
        for t in terminals_raw
    ]

    run_state = OneOPESRunState(
        replicas=replicas,
        completed_round=int(payload["completed_round"]),
        exchange_round=int(payload["exchange_round"]),
        replica0_terminals=terminals,
        replica0_samples=samples,
        all_replica_samples=all_samples,
        progress=_deserialize_progress(payload.get("progress", {})),
        event_stats=payload.get("event_stats"),
        deposit_weight_mode=str(payload.get("deposit_weight_mode", "vanilla")),
        replica_ladder=payload.get("replica_ladder"),
        mbar_live_payload=payload.get("mbar_live_payload"),
        mbar_live_ess_min=float(payload.get("mbar_live_ess_min", 0.01)),
        mbar_live_overlap_min=float(payload.get("mbar_live_overlap_min", 0.0)),
        move_schedule=str(payload.get("move_schedule", "composed")),
        exchange_prob=float(payload.get("exchange_prob", 0.5)),
        deposit_timing=str(payload.get("deposit_timing", "inline")),
        deposit_journal=records_from_payload(payload.get("deposit_journal") or []),
        expanded_journal=expanded_records_from_payload(payload.get("expanded_journal") or []),
        multithermal_journal=multithermal_records_from_payload(
            payload.get("multithermal_journal") or [],
        ),
    )
    raw_ctrl = payload.get("pcn_rho_controller")
    if raw_ctrl:
        from tps_cofolding.evaluation.tps.pcn import PCNRhoController

        controller = PCNRhoController()
        controller.load_state_dict(raw_ctrl)
        run_state.pcn_rho_controller = controller
    bias_graph = _deserialize_bias_graph(payload.get("bias_graph", {}))
    return run_state, bias_graph


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    dir_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    encoded = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
    _atomic_write_bytes(path, encoded)


def _atomic_write_text(path: Path, text: str) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"))


def _generation_dir_name(completed_round: int, generation_id: str) -> str:
    return f"step_{int(completed_round):012d}-{generation_id}"


@dataclass
class CheckpointRuntime:
    """Live runtime context passed to :meth:`OneOPESCheckpointManager.save_generation`."""

    driver_rng: random.Random | None = None
    rank: int = 0
    world_size: int = 1
    master_seed: int | None = None
    rank_seed: int | None = None
    target_rounds: int | None = None
    plumed_artifacts: dict[str, str] | None = None
    explore_biases: Sequence[Any] | None = None
    evaluator_caches: Sequence[dict[str, Any]] | None = None
    exact_runtime: bool = False


class OneOPESCheckpointManager:
    """Atomic generation-based checkpoint publisher for OneOPES campaigns."""

    request_checkpoint: bool = False
    request_exit: bool = False

    def __init__(
        self,
        output_dir: Path,
        *,
        compatibility: CompatibilitySpec,
        rank: int = 0,
        world_size: int = 1,
        keep_last: int = 3,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.checkpoint_root = self.output_dir / "checkpoints"
        self.compatibility = compatibility
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.keep_last = max(1, int(keep_last))

    @classmethod
    def install_signal_handlers(cls) -> None:
        """Install handlers that set class-level request flags only."""

        def _usr1_handler(_signum: int, _frame: object | None) -> None:
            cls.request_checkpoint = True

        def _term_handler(_signum: int, _frame: object | None) -> None:
            cls.request_checkpoint = True
            cls.request_exit = True

        signal.signal(signal.SIGUSR1, _usr1_handler)
        signal.signal(signal.SIGTERM, _term_handler)
        signal.signal(signal.SIGINT, _term_handler)

    @classmethod
    def reset_signal_flags(cls) -> None:
        cls.request_checkpoint = False
        cls.request_exit = False

    @staticmethod
    def build_compatibility_fingerprint(spec: CompatibilitySpec) -> str:
        canonical = json.dumps(spec.canonical_dict(), sort_keys=True, separators=(",", ":"))
        return _sha256_bytes(canonical.encode("utf-8"))

    @property
    def latest_path(self) -> Path:
        return self.checkpoint_root / LATEST_FILENAME

    def discover_latest(self) -> Path | None:
        """Return the newest fully valid generation directory, or ``None``.

        A readable ``LATEST`` pointer is only a hint. Publishing a generation
        and rewriting that pointer are separate writes, so a quota failure can
        leave ``LATEST`` on an older valid generation. The newest valid
        generation wins, and rank 0 rewrites ``LATEST`` to match it.
        """
        if not self.checkpoint_root.is_dir():
            return None

        # Cold archives are intentional absences, not corrupt generations to
        # skip. Never fall back to an earlier round (or start fresh) when the
        # newest recovery payload has been moved to verified remote storage.
        cold_missing: list[tuple[int, str]] = []
        cold_marker = self.checkpoint_root / ".hf-restore-required.json"
        if cold_marker.is_file():
            try:
                cold = json.loads(cold_marker.read_text(encoding="utf-8"))
                for entry in cold["files"]:
                    relative = Path(entry["path"])
                    if relative.is_absolute() or ".." in relative.parts:
                        raise ValueError("unsafe archived checkpoint path")
                    if not (self.checkpoint_root / relative).is_file():
                        cold_missing.append((int(entry["completed_round"]), str(relative)))
            except (ValueError, KeyError, TypeError) as exc:
                raise CheckpointError(f"invalid cold-storage receipt: {cold_marker}") from exc

        candidates: list[tuple[int, str, Path]] = []
        for child in self.checkpoint_root.iterdir():
            if not child.is_dir():
                continue
            if child.name.startswith(STAGING_PREFIX):
                continue
            manifest = child / "manifest.json"
            if not manifest.is_file():
                continue
            try:
                manifest_data = self.validate_manifest(child)
            except CheckpointError:
                continue
            candidates.append(
                (
                    int(manifest_data.get("completed_round", -1)),
                    child.name,
                    child,
                ),
            )

        if cold_missing and (not candidates or max(r for r, _, _ in candidates) <= max(r for r, _ in cold_missing)):
            raise CheckpointError(
                f"Checkpoint recovery data is archived on Hugging Face; restore it before resuming. "
                f"See {cold_marker} and the adjacent .hf-archive.json receipts."
            )
        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], item[1]))
        newest = candidates[-1][2]
        if self.rank == 0:
            current = ""
            if self.latest_path.is_file():
                current = self.latest_path.read_text(encoding="utf-8").strip()
            if current != newest.name:
                _atomic_write_text(self.latest_path, newest.name)
        return newest

    def discover_generation(self, generation_name: str) -> Path:
        gen_dir = self.checkpoint_root / generation_name
        if not gen_dir.is_dir():
            raise CheckpointError(f"generation directory not found: {gen_dir}")
        self.validate_manifest(gen_dir)
        return gen_dir

    def validate_manifest(
        self,
        generation_dir: Path,
        *,
        runtime_spec: CompatibilitySpec | None = None,
    ) -> dict[str, Any]:
        manifest_path = generation_dir / "manifest.json"
        if not manifest_path.is_file():
            raise CheckpointError(f"missing manifest.json in {generation_dir}")

        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise CheckpointError(f"invalid manifest JSON: {manifest_path}") from exc

        if manifest.get("format_id") != FORMAT_ID:
            raise CheckpointError(
                f"unsupported format_id={manifest.get('format_id')!r}",
            )
        if int(manifest.get("schema_version", 0)) != SCHEMA_VERSION:
            raise CheckpointError(
                f"unsupported schema_version={manifest.get('schema_version')}",
            )

        for entry in manifest.get("files", []):
            rel = entry.get("path")
            expected_hash = entry.get("sha256")
            expected_bytes = entry.get("bytes")
            if not rel or not expected_hash:
                raise CheckpointError("manifest file entry missing path or sha256")
            file_path = generation_dir / rel
            if not file_path.is_file():
                raise CheckpointError(f"manifest references missing file: {rel}")
            actual_bytes = file_path.stat().st_size
            if expected_bytes is not None and int(expected_bytes) != actual_bytes:
                raise CheckpointError(
                    f"byte count mismatch for {rel}: "
                    f"expected {expected_bytes}, got {actual_bytes}",
                )
            actual_hash = _sha256_file(file_path)
            if actual_hash != expected_hash:
                raise CheckpointError(
                    f"checksum mismatch for {rel}: expected {expected_hash}, got {actual_hash}",
                )

        if runtime_spec is not None:
            stored = manifest.get("compatibility")
            if stored is None:
                raise CheckpointError("manifest missing compatibility block")
            checkpoint_spec = CompatibilitySpec.from_canonical_dict(stored)
            checkpoint_spec.validate_against(runtime_spec)

        return manifest

    def save_generation(
        self,
        run_state: OneOPESRunState,
        runtime: CheckpointRuntime | dict[str, Any],
        hooks_context: dict[str, Any] | None = None,
        *,
        borrow_compact_cpu_terminals: bool = False,
    ) -> Path:
        """Publish one immutable generation with atomic staging."""
        if isinstance(runtime, dict):
            runtime = CheckpointRuntime(**runtime)

        synchronize_used_cuda_devices()
        comm = _get_mpi_comm()
        generation_id: str
        if self.rank == 0:
            generation_id = uuid.uuid4().hex[:12]
        else:
            generation_id = ""
        if comm is not None and self.world_size > 1:
            generation_id = comm.bcast(generation_id if self.rank == 0 else None, root=0)
        elif self.rank == 0:
            generation_id = generation_id or uuid.uuid4().hex[:12]
        else:
            generation_id = uuid.uuid4().hex[:12]

        completed_round = int(run_state.completed_round)
        final_name = _generation_dir_name(completed_round, generation_id)
        staging_dir = self.checkpoint_root / f"{STAGING_PREFIX}{generation_id}"
        final_dir = self.checkpoint_root / final_name

        frozen_rng = capture_rng(
            runtime.driver_rng,
            master_seed=runtime.master_seed,
            rank_seed=runtime.rank_seed,
            rank=self.rank,
            include_exact_runtime=runtime.exact_runtime,
        )
        try:
            if self.rank == 0:
                # Free generations past keep_last before the new copy is
                # staged. A full disk then fails this write and leaves the
                # previous generation in place, instead of publishing one more
                # copy and dying before prune.
                self.prune_old_generations(self.keep_last)
            staging_dir.mkdir(parents=True, exist_ok=True)

            rng_snapshot = frozen_rng
            bias_graph = build_bias_graph_checkpoint(run_state.replicas)
            explore_biases = list(runtime.explore_biases or [])
            payload = pack_run_state_payload(
                run_state,
                rng_snapshot=rng_snapshot,
                bias_graph=bias_graph,
                explore_biases=explore_biases or None,
                evaluator_caches=runtime.evaluator_caches,
                borrow_compact_cpu_terminals=borrow_compact_cpu_terminals,
            )

            rank_dir = staging_dir / f"rank_{self.rank:03d}"
            rank_dir.mkdir(parents=True, exist_ok=True)
            state_path = rank_dir / "state.pt"
            tmp_state = state_path.with_suffix(".pt.tmp")
            torch.save(payload, tmp_state)
            os.replace(tmp_state, state_path)
            with state_path.open("rb") as fh:
                os.fsync(fh.fileno())

            journal = getattr(run_state, "deposit_journal", None) or []
            if journal:
                journal_path = rank_dir / "deposit_journal.jsonl"
                save_deposit_journal_jsonl(journal_path, journal)

            expanded_journal = getattr(run_state, "expanded_journal", None) or []
            if expanded_journal:
                expanded_journal_path = rank_dir / "expanded_journal.jsonl"
                save_expanded_journal_jsonl(expanded_journal_path, expanded_journal)

            multithermal_journal = getattr(run_state, "multithermal_journal", None) or []
            if multithermal_journal:
                multithermal_journal_path = rank_dir / "multithermal_journal.jsonl"
                save_multithermal_journal_jsonl(multithermal_journal_path, multithermal_journal)

            file_entries: list[dict[str, Any]] = []
            rel_state = f"rank_{self.rank:03d}/state.pt"
            file_entries.append(
                {
                    "path": rel_state,
                    "bytes": state_path.stat().st_size,
                    "sha256": _sha256_file(state_path),
                    "rank": self.rank,
                },
            )
            if journal:
                file_entries.append(
                    {
                        "path": f"rank_{self.rank:03d}/deposit_journal.jsonl",
                        "bytes": journal_path.stat().st_size,
                        "sha256": _sha256_file(journal_path),
                        "rank": self.rank,
                    },
                )
            if expanded_journal:
                file_entries.append(
                    {
                        "path": f"rank_{self.rank:03d}/expanded_journal.jsonl",
                        "bytes": expanded_journal_path.stat().st_size,
                        "sha256": _sha256_file(expanded_journal_path),
                        "rank": self.rank,
                    },
                )
            if multithermal_journal:
                file_entries.append(
                    {
                        "path": f"rank_{self.rank:03d}/multithermal_journal.jsonl",
                        "bytes": multithermal_journal_path.stat().st_size,
                        "sha256": _sha256_file(multithermal_journal_path),
                        "rank": self.rank,
                    },
                )

            if hooks_context:
                hooks_path = rank_dir / "hooks.json"
                hooks_payload = json.dumps(hooks_context, sort_keys=True).encode("utf-8")
                _atomic_write_bytes(hooks_path, hooks_payload)
                file_entries.append(
                    {
                        "path": f"rank_{self.rank:03d}/hooks.json",
                        "bytes": hooks_path.stat().st_size,
                        "sha256": _sha256_file(hooks_path),
                        "rank": self.rank,
                    },
                )

            plumed_artifacts: dict[str, str] = {}
            if explore_biases and self.rank == 0:
                plumed_artifacts = archive_plumed_states(
                    explore_biases,
                    staging_dir,
                    rank=self.rank,
                )
                for rel, _ in plumed_artifacts.items():
                    artifact_path = staging_dir / rel
                    if artifact_path.is_file():
                        file_entries.append(
                            {
                                "path": rel,
                                "bytes": artifact_path.stat().st_size,
                                "sha256": _sha256_file(artifact_path),
                                "rank": self.rank,
                            },
                        )

            if comm is not None and self.world_size > 1:
                gathered = comm.allgather(file_entries)
                if self.rank == 0:
                    merged_files: list[dict[str, Any]] = []
                    for rank_entries in gathered:
                        merged_files.extend(rank_entries)
                    file_entries = merged_files
                comm.Barrier()

            if self.rank == 0:
                manifest: dict[str, Any] = {
                    "format_id": FORMAT_ID,
                    "schema_version": SCHEMA_VERSION,
                    "generation_id": generation_id,
                    "generation_name": final_name,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "completed_round": completed_round,
                    "exchange_round": int(run_state.exchange_round),
                    "move_schedule": str(run_state.move_schedule),
                    "exchange_prob": float(run_state.exchange_prob),
                    "deposit_timing": str(run_state.deposit_timing),
                    "target_rounds": runtime.target_rounds,
                    "world_size": self.world_size,
                    "master_seed": runtime.master_seed,
                    "compatibility": self.compatibility.canonical_dict(),
                    "compatibility_fingerprint": self.compatibility.fingerprint(),
                    "files": file_entries,
                }
                if plumed_artifacts:
                    manifest["plumed_artifacts"] = dict(plumed_artifacts)
                _atomic_write_json(staging_dir / "manifest.json", manifest)
                os.replace(staging_dir, final_dir)
                _atomic_write_text(self.latest_path, final_name)
                self.prune_old_generations(self.keep_last)
                if comm is not None and self.world_size > 1:
                    comm.Barrier()
                return final_dir

            if comm is not None and self.world_size > 1:
                comm.Barrier()
            if staging_dir.exists() and self.rank != 0:
                import shutil

                shutil.rmtree(staging_dir, ignore_errors=True)
            return staging_dir
        except Exception:
            if staging_dir.exists() and self.rank == 0:
                import shutil

                shutil.rmtree(staging_dir, ignore_errors=True)
            raise
        finally:
            restore_rng(frozen_rng, runtime.driver_rng)

    def load_rank_state(
        self,
        rank: int,
        *,
        generation: Path | None = None,
    ) -> dict[str, Any]:
        """Load one rank shard with ``weights_only=True``."""
        gen_dir = generation or self.discover_latest()
        if gen_dir is None:
            raise CheckpointError("no valid checkpoint generation found")
        self.validate_manifest(gen_dir, runtime_spec=self.compatibility)

        state_path = gen_dir / f"rank_{int(rank):03d}" / "state.pt"
        if not state_path.is_file():
            raise CheckpointError(f"missing rank state: {state_path}")

        payload = torch.load(state_path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict):
            raise CheckpointError(f"rank state must be a dict, got {type(payload)!r}")
        return payload

    def prune_old_generations(self, keep_last: int) -> None:
        """Remove old valid generations, keeping the newest ``keep_last``."""
        if self.rank != 0:
            return
        if not self.checkpoint_root.is_dir():
            return

        valid: list[tuple[int, str, Path]] = []
        for child in self.checkpoint_root.iterdir():
            if not child.is_dir() or child.name.startswith(STAGING_PREFIX):
                continue
            manifest_path = child / "manifest.json"
            if not manifest_path.is_file():
                continue
            try:
                manifest = self.validate_manifest(child)
            except CheckpointError:
                continue
            valid.append(
                (
                    int(manifest.get("completed_round", -1)),
                    child.name,
                    child,
                ),
            )

        valid.sort(key=lambda item: (item[0], item[1]))
        to_remove = valid[:-max(1, int(keep_last))] if valid else []
        import shutil

        for _, _, path in to_remove:
            shutil.rmtree(path, ignore_errors=True)
