"""Settings of the `study:` block: checkpoint, structure dumps, round schedule, method flags."""

from __future__ import annotations

import logging
import functools
import math
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
import yaml

from tps_cofolding.campaign import files as campaign_files
from tps_cofolding.campaign.integrators import DEFAULT_INTEGRATOR  # CLI fallback when a campaign names no rollout.integrator
from tps_cofolding.io.checkpoint.compatibility import CheckpointError
from tps_cofolding.campaign.replicas import ReplicaExchangeConfig
from tps_cofolding.tps.layout import mw_group_sizes
from tps_cofolding.enhanced.unwrap import _bias_uses_full_cv
from tps_cofolding.io.structures import (
    KNOWN_STRUCTURE_DUMP_FORMATS,
    KNOWN_STRUCTURE_DUMP_SCOPES,
    StructureDumpSettings,
)
from tps_cofolding.cvs.campaign_inputs import _resolve_topo_npz
from tps_cofolding.io.boltz_npz_export import load_topo
from tps_cofolding.enhanced.from_campaign import NO_BIAS_METHOD

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_INTEGRATOR",
    "load_campaign_yaml",
    "resolve_integrator",
]


#: Names accepted for ``rollout.integrator``. ``_kernel_build`` maps the
#: Karras Heun aliases and reverse-SDE Heun aliases to
#: :class:`BoltzHeunKernel` (the latter by setting
#: ``sampling_solver="stochastic_heun"``); the rest named the reverse-SDE Euler
#: kernel, which :func:`reject_removed_feature_keys` refuses.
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
    """KDE bandwidth for pooled landscape writes.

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
        one. The paper's campaigns name both formats in the YAML. ``mmcif_walkers``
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
    sets ``local_explore: true`` or lists ``aux_cvs`` gets one explore kernel
    per replica.
    """
    if aux_cvs:
        return True
    params = explore_params or {}
    return bool(params.get("local_explore", False))


def _is_joint_tempering_mode(replica_cfg: ReplicaExchangeConfig) -> bool:
    """True when both ``gamma`` and ``c`` move independently."""
    return replica_cfg.preset == "joint"


def _ladder_is_path_tempered(replica_cfg: ReplicaExchangeConfig) -> bool:
    """True when any replica's input distribution is not the untempered ``(1, 1)``."""
    return any(
        abs(float(gamma) - 1.0) > 1e-12 or abs(float(c) - 1.0) > 1e-12
        for gamma, c in (rep.tempering_params for rep in replica_cfg.replicas)
    )


def _needs_mean_shift_kernel(replica_cfg: ReplicaExchangeConfig) -> bool:
    """True when any replica has nonzero drift shift ``m = c^2 gamma - 1``."""
    from tps_cofolding.enhanced.tempering.distribution import drift_shift_scale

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
    """True when replicas differ only through ``bias_scale`` (paper ``a_i``)."""
    if replica_cfg.preset is not None or replica_cfg.is_mw:
        return False
    if replica_cfg.mode == "cv_tempering":
        return True
    return any(
        not math.isclose(float(rep.bias_scale), 1.0, rel_tol=0.0, abs_tol=1e-12)
        for rep in replica_cfg.replicas
    )


def _is_mw_mode(replica_cfg: ReplicaExchangeConfig) -> bool:
    """True when walkers share a replica estimate (``n_i > 1`` or ``mode: mw``)."""
    return replica_cfg.is_mw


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


def resolve_unbiased_round_moves(
    *,
    bias_method: str,
    requested_reshuffle_prob: float | None,
    pcn_prob: float = 0.0,
    move_schedule: str = "composed",
) -> float:
    """Resolve ``study.reshuffle_prob``, forcing full regeneration when unbiased.

    Under ``bias.method: none`` the arm has to draw independent paths, which in
    this loop means every round takes the reshuffle branch of
    :func:`~tps_cofolding.tps.round._advance_shoot_stage`:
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
    pcn_prob
        The other local-move knob. It reuses part of the old path, so it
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
    ):
        if value > 0.0:
            raise ValueError(
                f"bias.method: none cannot combine with study.{name}={value}: "
                "that move keeps part of the previous path, so the arm would "
                "no longer sample independently.",
            )
    if str(move_schedule).strip().lower() != "composed":
        raise ValueError(
            f"bias.method: none requires study.move_schedule: composed (got "
            f"{move_schedule!r}): under 'mixture' the reshuffle weight is "
            "scaled by 1 - exchange_prob, so some rounds would not regenerate.",
        )
    return 1.0


def mw_layout_summary(replica_cfg: ReplicaExchangeConfig) -> str:
    """One-line description of the walker-group layout, for logs and dry runs."""
    sizes = mw_group_sizes(replica_cfg.replicas)
    groups_text = ", ".join(
        f"r{g}[γ={rep.tempering_params[0]:.4g},c={rep.tempering_params[1]:.4g}]x{n}"
        for g, (rep, n) in enumerate(zip(replica_cfg.replicas, sizes, strict=True))
    )
    return (
        f"mw layout: {len(sizes)} groups / {sum(sizes)} walkers, "
        f"bias_sharing={replica_cfg.bias_sharing}; {groups_text}"
    )


@dataclass(frozen=True)
class RoundScheduleConfig:
    """Validated round-schedule knobs threaded into :class:`~tps_cofolding.tps.state.RoundSettings`."""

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
    ``run_study`` calls it with the real per-round objects it already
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
        ``run_study``).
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
                "study.move_schedule='mixture' requires at least 2 replicas "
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
        # replicas[].n_walkers group size; run_study already forces the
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


def _in_campaign_files(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Run ``fn`` with its ``root`` and ``yaml_path`` as the places relative paths of the campaign are looked for."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with campaign_files.use(root=kwargs.get("root"), campaign_file=kwargs.get("yaml_path")):
            return fn(*args, **kwargs)

    return wrapper
