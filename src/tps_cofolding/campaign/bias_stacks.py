"""The bias stack of every replica, per method; exchange interval and multithermal pace."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

from tps_cofolding.campaign.replicas import (
    ReplicaExchangeConfig,
    validate_mw_config,
    validate_noise_tempering_config,
    validate_score_tempering_config,
)
from tps_cofolding.tps.layout import mw_group_sizes
from tps_cofolding.enhanced.opes.scaled_explore import ScaledExploreBias
from tps_cofolding.enhanced.from_campaign import build_bias_from_config
from tps_cofolding.enhanced.base import SliceCVBias

if TYPE_CHECKING:
    from tps_cofolding.campaign.config import CampaignConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CampaignBiasStacks:
    """Per-slot explore and auxiliary bias stacks built for a campaign."""

    explore_bias: Any | None
    explore_biases: list[Any] | None
    auxiliary_biases_list: list[tuple[Any, ...]] | None
    shared_explore: bool


def _collect_torch_opes_biases(bias: Any) -> list[Any]:
    """Return every :class:`TorchOPESBias` under wrappers (shared explore stacks)."""
    from tps_cofolding.enhanced.composite.bias import CompositeOpesBias
    from tps_cofolding.enhanced.opes.bias import TorchOPESBias
    from tps_cofolding.enhanced.restraints import CompositeBias

    found: list[Any] = []
    if isinstance(bias, TorchOPESBias):
        found.append(bias)
    elif isinstance(bias, ScaledExploreBias):
        found.extend(_collect_torch_opes_biases(bias.inner))
    elif isinstance(bias, CompositeBias):
        found.extend(_collect_torch_opes_biases(bias.main))
    elif isinstance(bias, CompositeOpesBias):
        found.extend(_collect_torch_opes_biases(bias.kernel))
    return found


def apply_yaml_update_until_on_resume(
    explore_biases: Sequence[Any] | None,
    *,
    update_until: int | None,
    completed_round: int,
) -> None:
    """Patch YAML ``update_until`` onto biases restored from checkpoint.

    Checkpoint resume reloads the full OPES graph (including the ``update_until`` of
    the run that wrote it, often ``None``). A continuation campaign must freeze deposition
    at the step where that run ended even though the saved bias object says otherwise.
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


def multicv_aux_count_for_replica(replica_index: int, n_aux_cvs: int) -> int:
    """Progressive MultiCV depth: rep 1→1 aux, rep 2→2, rep ≥3→min(3, n_aux)."""
    rep = int(replica_index)
    if rep < 1 or n_aux_cvs <= 0:
        return 0
    return min(rep, 3, n_aux_cvs)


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
) -> tuple[list[Any], list[tuple[Any, ...]]]:
    """Build per-replica leading explore and aux bias stacks."""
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
        # vanilla, bias_scale: 1.0 on every replica); the ladder itself IS the
        # expansion, so every replica's (gamma, c) is threaded into bias.params
        # here rather than read from a single-replica YAML block.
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


def _build_composite_stacks(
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
    Hot replicas (``group_idx >= multithermal_start_replica``) attach a local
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


_build_composite_oneopes_stacks = _build_composite_stacks  # old name, kept for the tests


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
    # Optional per-replica explore-bias scaling: higher replicas may set
    # bias_scale > 1 to broaden exploration while keeping a shared kernel deposit.
    explore_biases: list[Any] = []
    for rep in replica_cfg.replicas:
        scale = float(getattr(rep, "bias_scale", 1.0) or 1.0)
        if abs(scale - 1.0) > 1e-12:
            explore_biases.append(ScaledExploreBias(shared, bias_scale=scale))
        else:
            explore_biases.append(shared)
    return explore_biases, [()] * n


def _build_shared_explore_stacks(
    replica_cfg: ReplicaExchangeConfig,
    *,
    explore_cfg: dict[str, Any],
    device: str,
    work_dir: Path,
    mpi_comm: Any | None,
) -> tuple[list[Any], list[tuple[Any, ...]]]:
    """One shared OPES explore for every replica of a uniform-``kbt`` ladder.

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


def expected_exchange_interval(leading_pace: int) -> int:
    """Exchange every ~10th deposition (paper: exchange 10× faster than leading PACE)."""
    return max(1, int(leading_pace) // 10)


def expected_multithermal_pace(leading_pace: int) -> int:
    """MultiThermal PACE = leading PACE / 100 (paper)."""
    return max(1, int(leading_pace) // 100)


def validate_exchange_cadence(
    *,
    leading_pace: int,
    exchange_interval: int,
    multithermal_pace: int | None = None,
) -> None:
    """Raise if cadence ordering violates the paper's relative frequencies."""
    pace = max(1, int(leading_pace))
    if int(exchange_interval) <= 0:
        return
    ex = max(1, int(exchange_interval))
    expected_ex = expected_exchange_interval(pace)
    if ex != expected_ex:
        raise ValueError(
            f"exchange_interval={ex} but the OPES replica-exchange cadence expects leading_pace//10={expected_ex} "
            f"(leading_pace={pace})",
        )
    if multithermal_pace is not None:
        expected_mt = expected_multithermal_pace(pace)
        if int(multithermal_pace) != expected_mt:
            raise ValueError(
                f"multithermal_pace={multithermal_pace} but paper expects "
                f"leading_pace//100={expected_mt}",
            )


validate_oneopes_cadence = validate_exchange_cadence  # old name, kept for the tests


def build_campaign_bias_stacks(
    cfg: CampaignConfig,
    *,
    aux_names: Sequence[str],
    device: str,
    work_dir: Path,
    mpi_comm: Any | None,
    n_walkers: int,
) -> CampaignBiasStacks:
    """Build per-slot explore and auxiliary bias stacks for a parsed ``CampaignConfig``."""
    from tps_cofolding.campaign.schema import (
        mw_layout_summary,
        resolve_aux_cv_indices,
        score_tempering_uses_local_explore,
    )
    from tps_cofolding.io.cv_dump import stored_replica0_cv_names

    replica_cfg = cfg.replicas
    bias_cfg = cfg.bias
    method = cfg.method
    mw_mode = method.mw_mode
    explore_cfg = method.explore_cfg
    explore_params = method.explore_params
    aux_cvs = method.aux_cvs
    dump_cvs = cfg.study.fes.dump_cvs
    shared_explore = False
    explore_bias: Any | None = None

    if method.composite_score_pt:
        stored_names = stored_replica0_cv_names(
            bias_cfg.cvs,
            aux_names,
            dump_cvs,
        )
        aux_cv_indices = (
            resolve_aux_cv_indices(aux_cvs, stored_names) if aux_cvs else ()
        )
        aux_sigma_raw = explore_params.get("aux_sigma", (0.08, 0.25, 0.10))
        explore_biases, auxiliary_biases_list = _build_composite_stacks(
            replica_cfg,
            explore_cfg=explore_cfg,
            device=device,
            work_dir=work_dir,
            mpi_comm=mpi_comm,
            aux_cvs=aux_cvs,
            aux_barrier=float(explore_params.get("aux_barrier", 3.0)),
            aux_sigma=aux_sigma_raw,
            aux_cv_indices=aux_cv_indices,
        )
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
        explore_biases, auxiliary_biases_list = _build_mw_stacks(
            replica_cfg,
            explore_cfg=explore_cfg,
            device=device,
            work_dir=work_dir,
            mpi_comm=mpi_comm,
        )
        logger.info(
            "%s; reweight with explore_bias_kbt + rescorable joint path weight",
            mw_layout_summary(replica_cfg),
        )
    elif method.score_tempering:
        use_local = score_tempering_uses_local_explore(
            aux_cvs=aux_cvs,
            explore_params={"local_explore": method.local_explore},
        )
        if use_local:
            explore_biases, auxiliary_biases_list = _build_torch_per_replica_stacks(
                replica_cfg,
                explore_cfg=explore_cfg,
                explore_params=explore_params,
                aux_cvs=aux_cvs,
                explore_mode="oneopes_multicv" if aux_cvs else "oneopes",
                device=device,
                work_dir=work_dir,
                mpi_comm=mpi_comm,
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
                work_dir=work_dir,
                mpi_comm=mpi_comm,
                n_walkers_per_replica=int(n_walkers),
            )
            logger.info(
                "Score tempering (reverse-SDE): per-replica score_scale ladder=%s; "
                "reweight with explore_bias_kbt + rescorable path weight",
                [float(r.score_scale) for r in replica_cfg.replicas],
            )
    elif method.noise_tempering:
        explore_biases, auxiliary_biases_list = _build_noise_tempering_stacks(
            replica_cfg,
            explore_cfg=explore_cfg,
            device=device,
            work_dir=work_dir,
            mpi_comm=mpi_comm,
        )
        logger.info(
            "Noise tempering (EDM): per-replica noise_scale ladder=%s; "
            "reweight with explore_bias_kbt + log_path_weight",
            [float(r.noise_scale) for r in replica_cfg.replicas],
        )
    elif method.joint_tempering or method.path_tempering:
        explore_biases, auxiliary_biases_list = _build_shared_explore_stacks(
            replica_cfg,
            explore_cfg=explore_cfg,
            device=device,
            work_dir=work_dir,
            mpi_comm=mpi_comm,
        )
        logger.info(
            "%s: per-replica (gamma, c) ladder=%s; reweight with "
            "explore_bias_kbt + rescorable joint path weight",
            replica_cfg.preset or replica_cfg.mode,
            [r.tempering_params for r in replica_cfg.replicas],
        )
    elif method.cv_tempering:
        explore_biases, auxiliary_biases_list = _build_cv_tempering_stacks(
            replica_cfg,
            explore_cfg=explore_cfg,
            device=device,
            work_dir=work_dir,
            mpi_comm=mpi_comm,
        )
    else:
        explore_biases, auxiliary_biases_list = _build_torch_per_replica_stacks(
            replica_cfg,
            explore_cfg=explore_cfg,
            explore_params=explore_params,
            aux_cvs=aux_cvs,
            explore_mode=method.explore_mode if aux_cvs else "oneopes",
            device=device,
            work_dir=work_dir,
            mpi_comm=mpi_comm,
        )
        if shared_explore and explore_biases:
            explore_bias = explore_biases[0]

    return CampaignBiasStacks(
        explore_bias=explore_bias,
        explore_biases=explore_biases,
        auxiliary_biases_list=auxiliary_biases_list,
        shared_explore=shared_explore,
    )
