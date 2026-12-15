"""`CompatibilitySpec` and what may differ on resume."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

__all__ = [
    "CheckpointError",
    "CompatibilitySpec",
    "validate_resume_target",
]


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
    #: at ``c = 1``. Dynamics-affecting -- it changes every replica's drift.
    sigma_tempering_min: float | None = None
    #: Where the replica tilt enters a stochastic-Heun step (``innovation`` or
    #: ``legacy_corrector``); ``None`` for kernels without a Heun predictor.
    #: Dynamics-affecting on every tempered replica, so it is never skipped on
    #: resume: a stochastic-Heun checkpoint written before the key existed is
    #: read as ``legacy_corrector``, which is how it was sampled.
    tilt_placement: str | None = None
    #: Band gate on the replica tilt, as ``TemperingGate.canonical_dict()``;
    #: ``None`` for the legacy ramp. Dynamics-affecting on every tempered replica.
    tempering_gate: dict[str, Any] | None = None
    #: Tilt direction, ``bandpass`` or ``drift``. ``None`` and ``drift`` are
    #: the same thing: checkpoints written before the key existed used drift.
    tempering_direction: str | None = None
    #: Frame the shooting move refreshes stored noise in, ``holder`` or ``stored``. ``None``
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
    #: Walkers per replica under ``replicas.mode: mw``, in ladder order. ``None``
    #: for every mode that gives each replica one walker. Dynamics-affecting: the
    #: layout decides which slots share a bias and which pairs are proposed, so
    #: resuming into a different one would silently continue a different chain.
    mw_layout: tuple[int, ...] | None = None
    mw_bias_sharing: str | None = None
    #: Move-mixture weights. Absent (``None``) on checkpoints older than the shooting move so
    #: resume of those runs does not false-mismatch; once present they are
    #: dynamics-affecting and must agree.
    pcn_prob: float | None = None
    reshuffle_prob: float | None = None
    shoot_min_frac: float | None = None
    #: Shoot-index distribution and the settings of the shooting move. Same legacy rule as the move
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
            canonical["shoot_p_zero"] = _round_sig(float(self.shoot_p_zero))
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
        from tps_cofolding.io.checkpoint.manager import CheckpointManager

        return CheckpointManager.build_compatibility_fingerprint(self)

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
            if key == "tempering_direction" and _af3_direction(left) == _af3_direction(right):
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


def _af3_direction(spec: Mapping[str, Any]) -> Any:
    """The tempering direction of a canonical spec, with af3's default written out.

    A spec read back from a checkpoint names the default (``prefix_velocity``); one built at run time for a kernel
    that was handed to the driver leaves it unset. Both describe the same sampler.
    """
    value = spec.get("tempering_direction")
    if value is None and spec.get("kernel_integrator") == "af3":
        return "prefix_velocity"
    return value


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
