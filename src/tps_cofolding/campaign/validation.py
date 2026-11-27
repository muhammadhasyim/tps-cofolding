"""Checks of a campaign and rejected keys."""

from __future__ import annotations

import logging
from typing import Any, Mapping, Sequence

from tps_cofolding.campaign.replicas import ReplicaExchangeConfig
from tps_cofolding.enhanced.from_campaign import NO_BIAS_METHOD
from tps_cofolding.campaign.bias_stacks import multicv_aux_count_for_replica

logger = logging.getLogger(__name__)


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
            "opes_composite requires multithermal_temp_max on replicas "
            f">= multithermal_start_replica={start}; missing on {missing}",
        )
    if any(abs(float(rep.bias_scale) - 1.0) > 1e-12 for rep in replica_cfg.replicas):
        raise ValueError(
            "opes_composite does not yet support per-replica bias_scale "
            "!= 1.0",
        )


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
                "keep aux off r0 / any n_walkers>1 replica",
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
            "opes_expanded_score_pt does not yet support per-replica bias_scale "
            "!= 1.0 (ScaledExploreBias wraps the CV-based protocol, which this "
            "path-sums bias does not implement)",
        )
    if any(int(rep.n_walkers) != 1 for rep in replica_cfg.replicas):
        raise ValueError(
            "opes_expanded_score_pt requires n_walkers: 1 on every replica "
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
    would still produce a plausible landscape.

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
        # Correct but pointless: with no bias to share, every replica regenerates
        # from its own target and the exchange sweep swaps independent draws.
        logger.warning(
            "bias.method: none with a %d-replica tempering ladder "
            "(gamma in %s, c in %s): every replica samples independently, so the "
            "ladder and its exchange sweep add cost without adding mixing. "
            "The unbiased reference arm is a single replica at gamma=c=1.",
            len(replica_cfg.replicas),
            sorted(gammas),
            sorted(noises),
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


#: Campaign keys of features this release does not include: ``(section, key) -> what is missing``.
_REMOVED_FEATURE_KEYS: dict[tuple[str, str], str] = {
    ("study", "strict_layout"): (
        "this release does not check reference coordinates against an atom-layout sidecar"
    ),
    ("study", "holo_fallback_ensemble"): (
        "this release does not rebuild reference coordinates from a deposited structure; "
        "study.native_cache_dir has to hold them in the model's atom layout"
    ),
}


#: ``study`` keys of the removed particle Gibbs (conditional SMC) move; ``0`` is what campaigns carried while it was off.
_PARTICLE_GIBBS_COUNT_KEYS = ("particle_gibbs_n", "particle_gibbs_n_r0", "particle_gibbs_n_hot")


#: Spellings of ``rollout.integrator`` (or ``system.integrator``, ``study.integrator``) that asked for the removed
#: reverse-SDE Euler kernel or the stochastic Heun integrator of the reverse SDE.
_REMOVED_INTEGRATORS = frozenset({"euler", "reverse_sde", "reverse_sde_euler", "euler_sde", "stochastic_heun", "heun_sde"})


#: ``study`` switches of removed features: ``key -> the feature``. ``false`` is accepted.
_REMOVED_SWITCH_KEYS: dict[str, str] = {
    "pathwise_mh": "the exact pathwise acceptance",
}


#: ``study`` keys that turned a removed move on with a probability: ``key -> the move``. ``0`` is what campaigns
#: carried while the move was off.
_REMOVED_MOVE_PROBABILITY_KEYS: dict[str, str] = {
    "cv_be_prob": "the terminal move (a backward-Euler proposal of the terminal collective variable)",
}


def reject_removed_feature_keys(campaign: Mapping[str, Any] | None) -> None:
    """Refuse a campaign that sets a key of a feature this release does not include.

    ``study.particle_gibbs_n: 0`` (and the same for ``_n_r0``, ``_n_hot``) is the inert value the campaign
    files carried while the move was off, so it is accepted.

    Raises
    ------
    ValueError
        Naming the first such key that holds a value.
    """
    study = (campaign or {}).get("study")
    if isinstance(study, Mapping):
        for key in _PARTICLE_GIBBS_COUNT_KEYS:
            value = study.get(key)
            if value is None:
                continue
            try:
                inert = int(value) == 0
            except (TypeError, ValueError):
                inert = False
            if not inert:
                raise ValueError(
                    f"study.{key}={value!r} is not supported: this release does not include the particle Gibbs "
                    "(conditional SMC) move; drop the key or set it to 0"
                )
    if isinstance(study, Mapping):
        for key, what in _REMOVED_MOVE_PROBABILITY_KEYS.items():
            value = study.get(key)
            if value is None:
                continue
            try:
                inert = float(value) == 0.0
            except (TypeError, ValueError):
                inert = False
            if not inert:
                raise ValueError(
                    f"study.{key}={value!r} is not supported: this release does not include {what}; "
                    "drop the key or set it to 0"
                )
    if isinstance(study, Mapping):
        for key, what in _REMOVED_SWITCH_KEYS.items():
            if bool(study.get(key, False)):
                raise ValueError(
                    f"study.{key}={study.get(key)!r} is not supported: this release does not include {what}; "
                    "drop the key"
                )
    for section in ("rollout", "system", "study"):
        block = (campaign or {}).get(section)
        value = block.get("integrator") if isinstance(block, Mapping) else None
        if value is not None and str(value).strip().lower() in _REMOVED_INTEGRATORS:
            raise ValueError(
                f"{section}.integrator={value!r} is not supported: this release does not include the reverse-SDE "
                "Euler kernel or the stochastic Heun integrator; use af3"
            )
    for (section, key), why in _REMOVED_FEATURE_KEYS.items():
        block = (campaign or {}).get(section)
        if isinstance(block, Mapping) and block.get(key) is not None:
            raise ValueError(f"{section}.{key} is not supported: {why}; remove the key")


def reject_multi_process_environment(environ: Mapping[str, str]) -> None:
    """Refuse a launch that asks for several ranks: this release runs one process on one GPU.

    ``WORLD_SIZE`` greater than 1 (what ``torchrun`` exports) asked for shooting spread over ranks of
    ``torch.distributed``, which this release does not include.
    """
    raw = str(environ.get("WORLD_SIZE", "1")).strip()
    try:
        world_size = int(raw)
    except ValueError:
        world_size = 1
    if world_size > 1:
        raise ValueError(
            f"WORLD_SIZE={raw} is not supported: this release does not include shooting spread over several "
            "ranks; run one process per campaign"
        )
