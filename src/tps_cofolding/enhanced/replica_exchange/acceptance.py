"""Hamiltonian replica-exchange acceptance ratios combining CV biases and path weights.

Paper: Eqs. (16)-(18) [eq:main-replica-target, eq:main-swap-ratio, eq:main-swap];
SI Alg. S6 [alg:replica-exchange].
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from typing import Any
import torch

from tps_cofolding.tps.path import (
    TPSPath,
    _path_stat_sum_vectors_from_paths,
    _path_stat_sums,
    _path_stat_sums_batch,
)
from tps_cofolding.cvs.batch import _cv_batch
from tps_cofolding.enhanced.base import CVValue, EnhancedSamplingBias
from tps_cofolding.enhanced.unwrap import as_composite_bias, as_expanded_score_pt_bias
from tps_cofolding.enhanced.tempering.distribution import drift_shift_scale
from tps_cofolding.enhanced.tempering.path_weight import joint_tempering_log_weight_from_sum_tensors
from tps_cofolding.enhanced.opes.scaled_explore import (
    ScaledExploreBias,
    _as_bias_value_tensor,
    _explore_scale,
    _notify_explore_walker_discontinuity,
    _unwrap_explore,
)
from tps_cofolding.enhanced.unwrap import (
    _bias_energy,
    _bias_uses_full_cv,
    _bias_value_tensor,
    _has_static_funnel_walls,
    _leading_cv_for_bias,
)
from tps_cofolding.tps.state import ReplicaState, _exchange_terminal, _replica_bias_stack, _replica_path_device

__all__ = [
    "attempt_replica_swap",
    "pair_uses_terminal_reshoot",
    "replica_total_bias",
]


def _assert_tempering_swap_stats(left: "ReplicaState", right: "ReplicaState") -> None:
    """Raise if a neighbour pair is missing the stats the cross term needs."""
    gi, ci = left.config.tempering_params
    gj, cj = right.config.tempering_params
    if math.isclose(gi, gj, rel_tol=0.0, abs_tol=1e-12) and math.isclose(
        ci, cj, rel_tol=0.0, abs_tol=1e-12,
    ):
        return
    needs_variance_stats = any(abs(c - 1.0) > 1e-15 for c in (ci, cj))
    needs_drift_stats = any(
        abs(drift_shift_scale(score_scale=g, noise_scale=c)) > 1e-15
        for g, c in ((gi, ci), (gj, cj))
    )
    for name, state in (("left", left), ("right", right)):
        if needs_variance_stats and not state.path.has_joint_tempering_stats:
            raise RuntimeError(
                f"replica exchange across noise scales needs {name} path "
                "step_eps_quadratic / step_noise_dof; got none "
                f"(replicas ({gi}, {ci}) and ({gj}, {cj}))",
            )
        if needs_drift_stats and not state.path.has_score_tempering_stats:
            raise RuntimeError(
                f"replica exchange across drift shifts needs {name} path "
                "step_score_linear / step_score_quadratic; got none "
                f"(replicas ({gi}, {ci}) and ({gj}, {cj}))",
            )


def _tempering_swap_log_path(left: "ReplicaState", right: "ReplicaState") -> float:
    """Path-weight swap cross-difference ``Delta l_{ij} = l_i(Omega_i) + l_j(Omega_j) - l_i(Omega_j) - l_j(Omega_i)``.

    Paper: Eqs. (17)-(18) [eq:main-swap-ratio, eq:main-swap]; SI Alg. S6 [alg:replica-exchange].

    Valid across differing ``c`` because ``attempt_replica_swap`` exchanges whole
    :class:`TPSPath` objects (the extended input state), so each weight rescores
    a frozen noise realisation without any Jacobian through the denoising map.
    """
    gi, ci = left.config.tempering_params
    gj, cj = right.config.tempering_params
    if math.isclose(gi, gj, rel_tol=0.0, abs_tol=1e-12) and math.isclose(
        ci, cj, rel_tol=0.0, abs_tol=1e-12,
    ):
        return 0.0
    _assert_tempering_swap_stats(left, right)

    def _w(state: "ReplicaState", gamma: float, c: float) -> float:
        return state.path.joint_tempering_log_weight(score_scale=gamma, noise_scale=c)

    return (
        _w(left, gi, ci)
        + _w(right, gj, cj)
        - _w(right, gi, ci)
        - _w(left, gj, cj)
    )


def _score_tempering_swap_log_path(left: "ReplicaState", right: "ReplicaState") -> float:
    """Fixed-variance alias kept so the ``c = 1`` path stays exercised by name."""
    return _tempering_swap_log_path(left, right)


def _conditioning_swap_log_path(
    left: "ReplicaState",
    right: "ReplicaState",
    *,
    path_density_fn: Callable[..., float] | None = None,
) -> float:
    """Level-A/B cross-conditioning RN correction for replica exchange.

    ``Δlog W_cond = log P^{c_i}(X_j) + log P^{c_j}(X_i)
                    - log P^{c_i}(X_i) - log P^{c_j}(X_j)``

    When ``conditioning_id`` matches (or ``path_density_fn`` is None), returns 0.
    Cross terms cost ``2L`` denoiser calls when ``path_density_fn`` is supplied.
    """
    ci = str(getattr(left.config, "conditioning_id", "full_msa"))
    cj = str(getattr(right.config, "conditioning_id", "full_msa"))
    if ci == cj:
        return 0.0
    if path_density_fn is None:
        raise RuntimeError(
            "cross-conditioning replica exchange requires path_density_fn when "
            f"conditioning_id differs ({ci!r} vs {cj!r})",
        )
    # Own-terms may be cached on the path; cross terms always need evaluation.
    log_pii = path_density_fn(left.path, conditioning_id=ci)
    log_pjj = path_density_fn(right.path, conditioning_id=cj)
    log_pij = path_density_fn(left.path, conditioning_id=cj)   # X_i under c_j
    log_pji = path_density_fn(right.path, conditioning_id=ci)  # X_j under c_i
    return float(log_pij + log_pji - log_pii - log_pjj)


def replica_total_bias(
    replica: ReplicaState,
    x: torch.Tensor,
    *,
    cv_fn: Callable[[torch.Tensor], CVValue],
    evaluate_fn: Callable[[EnhancedSamplingBias, CVValue], float] | None = None,
    shared_explore_bias: EnhancedSamplingBias | None = None,
    leading_ndim: int | None = None,
    aux_cv_names: tuple[str, ...] = (),
    path: TPSPath | None = None,
) -> float:
    """Return V_i^TOT(x) (explore + auxiliary) for the isothermal exchange of Rizzi et al. (2023), Eq. 3."""
    sums = None if path is None else _path_stat_sums(path)
    return _replica_total_bias_from_cv(
        replica,
        cv_fn(x),
        evaluate_fn=evaluate_fn,
        shared_explore_bias=shared_explore_bias,
        leading_ndim=leading_ndim,
        aux_cv_names=aux_cv_names,
        sums=sums,
    )


def _replica_total_bias_from_cv(
    replica: ReplicaState,
    cv: CVValue,
    *,
    evaluate_fn: Callable[[EnhancedSamplingBias, CVValue], float] | None = None,
    shared_explore_bias: EnhancedSamplingBias | None = None,
    leading_ndim: int | None = None,
    aux_cv_names: tuple[str, ...] = (),
    sums: Any | None = None,
) -> float:
    """``replica_total_bias`` after the CV of ``x`` has already been evaluated."""
    n_leading = leading_ndim
    if n_leading is None and isinstance(cv, torch.Tensor):
        n_leading = int(cv.reshape(-1).numel()) - len(aux_cv_names)
    elif n_leading is None:
        n_leading = 1
    total = 0.0
    for bias in _replica_bias_stack(replica, shared_explore_bias=shared_explore_bias):
        if _bias_uses_full_cv(bias):
            bias_cv = cv
        else:
            bias_cv = _leading_cv_for_bias(cv, leading_ndim=n_leading)
        total += _bias_energy(
            bias,
            bias_cv,
            evaluate_fn=evaluate_fn,
            sums=sums,
        )
    return total


def _replica_pair_can_exchange(left: ReplicaState, right: ReplicaState) -> bool:
    """Allow isothermal Eq. 3 swaps only (equal ``kBT``)."""
    return math.isclose(float(left.config.kbt), float(right.config.kbt))


def pair_uses_terminal_reshoot(
    left: ReplicaState,
    right: ReplicaState,
    *,
    dgamma_min: float | None,
) -> bool:
    """True when ``|Δγ|`` is large enough to import terminals instead of paths.

    When true, callers swap full paths but compute an acceptance ratio that
    omits the forward/reverse path-generation weight terms that a true
    terminal-only reshoot would require, so accepted swaps do not sample the
    intended product-of-path ensemble. This is an approximate/legacy option;
    YAML campaigns must opt in via ``study.allow_biased_terminal_reshoot`` in
    :mod:`tps_cofolding.campaign.schema`.
    """
    if dgamma_min is None:
        return False
    threshold = float(dgamma_min)
    if not math.isfinite(threshold) or threshold <= 0.0:
        return False
    gi, _ = left.config.tempering_params
    gj, _ = right.config.tempering_params
    return abs(float(gi) - float(gj)) >= threshold


def attempt_replica_swap(
    left: ReplicaState,
    right: ReplicaState,
    *,
    explore_bias: EnhancedSamplingBias | None,
    cv_fn: Callable[[torch.Tensor], CVValue],
    evaluate_fn: Callable[[EnhancedSamplingBias, CVValue], float] | None = None,
    rng: random.Random | None = None,
    leading_ndim: int | None = None,
    aux_cv_names: tuple[str, ...] = (),
    path_density_fn: Callable[..., float] | None = None,
    terminal_reshoot_dgamma: float | None = None,
) -> tuple[bool, float]:
    """Metropolis swap ``a_{ij} = min(1, exp(Delta V_{ij} + Delta l_{ij}))`` on a replica pair.

    Paper: Eqs. (16)-(18) [eq:main-replica-target, eq:main-swap-ratio, eq:main-swap];
    SI Alg. S6 [alg:replica-exchange].
    """
    rng = rng or random.Random()
    kbt_left = float(left.config.kbt)
    kbt_right = float(right.config.kbt)
    if not math.isclose(kbt_left, kbt_right):
        raise ValueError(
            "Replica exchange requires equal kBT (isothermal); "
            f"got kbt={kbt_left} and {kbt_right}",
        )
    if kbt_left <= 0.0:
        raise ValueError(f"replica kBT must be positive; got {kbt_left}")

    if _eq3_bias_vanishes((left, right), explore_bias):
        log_accept = 0.0
    else:
        def _path_total_bias(holder: ReplicaState, source_path: Any) -> float:
            term = source_path.terminal
            n_w = int(term.shape[0]) if term.ndim == 3 else 1
            if n_w <= 1:
                return replica_total_bias(
                    holder, _exchange_terminal(source_path), cv_fn=cv_fn, evaluate_fn=evaluate_fn,
                    shared_explore_bias=explore_bias,
                    leading_ndim=leading_ndim,
                    aux_cv_names=aux_cv_names,
                    path=source_path,
                )
            return sum(
                replica_total_bias(
                    holder, term[w : w + 1], cv_fn=cv_fn, evaluate_fn=evaluate_fn,
                    shared_explore_bias=explore_bias,
                    leading_ndim=leading_ndim,
                    aux_cv_names=aux_cv_names,
                    path=source_path if w == 0 else None,
                )
                for w in range(n_w)
            )

        beta = 1.0 / kbt_left
        u_left_at_left = _path_total_bias(left, left.path)
        u_left_at_right = _path_total_bias(left, right.path)
        u_right_at_left = _path_total_bias(right, left.path)
        u_right_at_right = _path_total_bias(right, right.path)
        log_accept = beta * (
            -u_left_at_right + u_left_at_left - u_right_at_left + u_right_at_right
        )
    if not pair_uses_terminal_reshoot(
        left, right, dgamma_min=terminal_reshoot_dgamma,
    ):
        log_accept += _tempering_swap_log_path(left, right)
        log_accept += _conditioning_swap_log_path(
            left, right, path_density_fn=path_density_fn
        )

    if math.isnan(log_accept):
        accepted = False
    elif log_accept >= 0.0:
        accepted = True
    else:
        u = rng.random()
        accepted = True if u <= 0.0 else math.log(u) < log_accept

    if accepted:
        left.path, right.path = right.path, left.path
        left.cv_committed, right.cv_committed = right.cv_committed, left.cv_committed
        _notify_explore_walker_discontinuity(left.explore_bias, left.walker_idx)
        _notify_explore_walker_discontinuity(right.explore_bias, right.walker_idx)

    return accepted, log_accept


def _path_stat_sum_vectors(
    replicas: Sequence[ReplicaState],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stack path ``(E, L, Q, D)`` sums as ``(R,)`` tensors on the path device."""
    return _path_stat_sum_vectors_from_paths(
        [rep.path for rep in replicas],
        device=_replica_path_device(replicas),
    )


def _tempering_swap_log_accepts(
    replicas: Sequence[ReplicaState],
    pairs: Sequence[tuple[int, int]],
) -> torch.Tensor:
    """Batched ``Delta l_{ij}`` (``[P]``) for proposed pairs from stacked ``(E, L, Q, D)`` (Paper Eq. 18)."""
    device = _replica_path_device(replicas)
    if not pairs:
        return torch.zeros(0, dtype=torch.float64, device=device)
    for a, b in pairs:
        _assert_tempering_swap_stats(replicas[a], replicas[b])
    eps, linear, quadratic, dof = _path_stat_sum_vectors(replicas)
    gamma = torch.tensor(
        [float(rep.config.tempering_params[0]) for rep in replicas],
        dtype=torch.float64,
        device=device,
    )
    noise = torch.tensor(
        [float(rep.config.tempering_params[1]) for rep in replicas],
        dtype=torch.float64,
        device=device,
    )
    left = torch.tensor([int(a) for a, _ in pairs], dtype=torch.long, device=device)
    right = torch.tensor([int(b) for _, b in pairs], dtype=torch.long, device=device)

    def _w(
        stat_idx: torch.Tensor,
        replica_idx: torch.Tensor,
    ) -> torch.Tensor:
        return joint_tempering_log_weight_from_sum_tensors(
            eps[stat_idx],
            linear[stat_idx],
            quadratic[stat_idx],
            dof[stat_idx],
            score_scale=gamma[replica_idx],
            noise_scale=noise[replica_idx],
        )

    return (
        _w(left, left)
        + _w(right, right)
        - _w(right, left)
        - _w(left, right)
    )


def _eq3_bias_vanishes(
    replicas: Sequence[ReplicaState],
    explore_bias: EnhancedSamplingBias | None,
) -> bool:
    """True when every replica sees the same V, so Eq. 3 is identically 0."""
    if any(rep.auxiliary_biases for rep in replicas):
        return False
    scales: list[float] = []
    inners: list[Any] = []
    for replica in replicas:
        bias = explore_bias if explore_bias is not None else replica.explore_bias
        if bias is None:
            scales.append(1.0)
            inners.append(None)
            continue
        if isinstance(bias, ScaledExploreBias):
            scales.append(float(bias.bias_scale))
            inners.append(bias.inner)
        else:
            scales.append(1.0)
            inners.append(bias)
    if all(inner is None for inner in inners):
        return True
    if any(inner is None for inner in inners):
        return False
    first = inners[0]
    if not all(inner is first for inner in inners):
        return False
    return all(math.isclose(scale, scales[0], rel_tol=0.0, abs_tol=1e-15) for scale in scales)


def _bias_swap_log_accepts(
    replicas: Sequence[ReplicaState],
    pairs: Sequence[tuple[int, int]],
    *,
    explore_bias: EnhancedSamplingBias | None,
    cv_fn: Callable[[torch.Tensor], CVValue],
    evaluate_fn: Callable[[EnhancedSamplingBias, CVValue], float] | None = None,
    leading_ndim: int | None = None,
    aux_cv_names: tuple[str, ...] = (),
) -> torch.Tensor:
    """Batched bias swap difference ``Delta V_{ij}`` (``[P]``) from one CV evaluation pass (Paper Eq. 18)."""
    device = _replica_path_device(replicas)
    if not pairs:
        return torch.zeros(0, dtype=torch.float64, device=device)
    if _eq3_bias_vanishes(replicas, explore_bias):
        return torch.zeros(len(pairs), dtype=torch.float64, device=device)
    if any(int(rep.path.terminal.shape[0]) > 1 for rep in replicas if rep.path.terminal.ndim == 3):
        all_terms = torch.cat([rep.path.terminal for rep in replicas], dim=0)
        all_cvs = _cv_batch(cv_fn, all_terms)
        offsets: list[tuple[int, int]] = []
        cursor = 0
        for rep in replicas:
            w = int(rep.path.terminal.shape[0])
            offsets.append((cursor, cursor + w))
            cursor += w
        multi_vals: list[torch.Tensor] = []
        for a, b in pairs:
            left, right = replicas[a], replicas[b]
            s_a, e_a = offsets[a]
            s_b, e_b = offsets[b]
            sums_l = _path_stat_sums(left.path)
            sums_r = _path_stat_sums(right.path)
            u_ll = sum(
                _replica_total_bias_from_cv(
                    left, all_cvs[i], evaluate_fn=evaluate_fn,
                    shared_explore_bias=explore_bias, leading_ndim=leading_ndim,
                    aux_cv_names=aux_cv_names, sums=sums_l if i == s_a else None,
                )
                for i in range(s_a, e_a)
            )
            u_lr = sum(
                _replica_total_bias_from_cv(
                    left, all_cvs[i], evaluate_fn=evaluate_fn,
                    shared_explore_bias=explore_bias, leading_ndim=leading_ndim,
                    aux_cv_names=aux_cv_names, sums=sums_r if i == s_b else None,
                )
                for i in range(s_b, e_b)
            )
            u_rl = sum(
                _replica_total_bias_from_cv(
                    right, all_cvs[i], evaluate_fn=evaluate_fn,
                    shared_explore_bias=explore_bias, leading_ndim=leading_ndim,
                    aux_cv_names=aux_cv_names, sums=sums_l if i == s_a else None,
                )
                for i in range(s_a, e_a)
            )
            u_rr = sum(
                _replica_total_bias_from_cv(
                    right, all_cvs[i], evaluate_fn=evaluate_fn,
                    shared_explore_bias=explore_bias, leading_ndim=leading_ndim,
                    aux_cv_names=aux_cv_names, sums=sums_r if i == s_b else None,
                )
                for i in range(s_b, e_b)
            )
            multi_vals.append(
                _as_bias_value_tensor(
                    (-u_lr + u_ll - u_rl + u_rr) / float(left.config.kbt),
                    device=all_cvs.device,
                )
            )
        return torch.stack(multi_vals)
    terminals = torch.cat(
        [_exchange_terminal(rep.path) for rep in replicas],
        dim=0,
    )
    cvs_batch = _cv_batch(cv_fn, terminals)
    if any(
        as_composite_bias(
            explore_bias if explore_bias is not None else rep.explore_bias,
        )
        is not None
        or as_expanded_score_pt_bias(
            explore_bias if explore_bias is not None else rep.explore_bias,
        )
        is not None
        for rep in replicas
    ):
        has_aux = any(rep.auxiliary_biases for rep in replicas)
        has_expanded_pt_or_walls = any(
            (
                as_expanded_score_pt_bias(b) is not None
                or _has_static_funnel_walls(b)
            )
            for rep in replicas
            if (b := (explore_bias if explore_bias is not None else rep.explore_bias)) is not None
        )
        has_cpu_nlist = cvs_batch.device.type == "cpu" and any(
            getattr(comp.kernel, "nlist", False)
            for rep in replicas
            if (
                comp := as_composite_bias(
                    explore_bias if explore_bias is not None else rep.explore_bias,
                )
            )
            is not None
        )
        if not has_aux and evaluate_fn is None and not has_expanded_pt_or_walls and not has_cpu_nlist:
            eps_v, lin_v, quad_v, dof_v = _path_stat_sum_vectors(replicas)
            n_pairs = len(pairs)
            u_ll = torch.zeros(n_pairs, dtype=torch.float64, device=cvs_batch.device)
            u_lr = torch.zeros(n_pairs, dtype=torch.float64, device=cvs_batch.device)
            u_rl = torch.zeros(n_pairs, dtype=torch.float64, device=cvs_batch.device)
            u_rr = torch.zeros(n_pairs, dtype=torch.float64, device=cvs_batch.device)
            targets = (u_ll, u_lr, u_rl, u_rr)
            req_buckets: dict[int, tuple[Any, list[tuple[int, int, int, float]]]] = {}
            for p_idx, (a, b) in enumerate(pairs):
                lb = explore_bias if explore_bias is not None else replicas[a].explore_bias
                rb = explore_bias if explore_bias is not None else replicas[b].explore_bias
                l_in = _unwrap_explore(lb)
                r_in = _unwrap_explore(rb)
                if l_in is not None:
                    ls = _explore_scale(lb)
                    req_buckets.setdefault(id(l_in), (l_in, []))[1].extend(
                        ((0, p_idx, int(a), ls), (1, p_idx, int(b), ls)),
                    )
                if r_in is not None:
                    rs = _explore_scale(rb)
                    req_buckets.setdefault(id(r_in), (r_in, []))[1].extend(
                        ((2, p_idx, int(a), rs), (3, p_idx, int(b), rs)),
                    )
            for inner_obj, reqs in req_buckets.values():
                slot_idx = torch.tensor(
                    [s for _, _, s, _ in reqs], dtype=torch.long, device=cvs_batch.device,
                )
                scales_t = torch.tensor(
                    [sc for _, _, _, sc in reqs], dtype=torch.float64, device=cvs_batch.device,
                )
                comp = as_composite_bias(inner_obj)
                if comp is not None:
                    s_sum = slot_idx.to(device=eps_v.device)
                    vals = (
                        comp.evaluate_batch_from_sum_tensors(
                            cvs_batch.index_select(0, slot_idx),
                            eps_v.index_select(0, s_sum),
                            lin_v.index_select(0, s_sum),
                            quad_v.index_select(0, s_sum),
                            dof_v.index_select(0, s_sum),
                        ).to(device=cvs_batch.device, dtype=torch.float64)
                        * scales_t
                    )
                else:
                    vals = (
                        _bias_value_tensor(
                            inner_obj,
                            cvs_batch.index_select(0, slot_idx),
                            evaluate_fn=None,
                            leading_ndim=leading_ndim,
                        ).to(device=cvs_batch.device, dtype=torch.float64)
                        * scales_t
                    )
                for t_idx in range(4):
                    sel = [i for i, (ti, _, _, _) in enumerate(reqs) if ti == t_idx]
                    if not sel:
                        continue
                    dst = torch.tensor(
                        [reqs[i][1] for i in sel], dtype=torch.long, device=cvs_batch.device,
                    )
                    src = torch.tensor(sel, dtype=torch.long, device=cvs_batch.device)
                    targets[t_idx].index_copy_(0, dst, vals.index_select(0, src))
            kbt_c = torch.tensor(
                [float(replicas[int(a)].config.kbt) for a, _ in pairs],
                dtype=torch.float64,
                device=cvs_batch.device,
            )
            return (-u_lr + u_ll - u_rl + u_rr) / kbt_c

        all_sums = _path_stat_sums_batch([rep.path for rep in replicas])
        values: list[torch.Tensor] = []
        for a, b in pairs:
            left = replicas[a]
            right = replicas[b]
            sums_l = all_sums[a]
            sums_r = all_sums[b]
            u_ll = _as_bias_value_tensor(
                _replica_total_bias_from_cv(
                    left, cvs_batch[a], evaluate_fn=evaluate_fn,
                    shared_explore_bias=explore_bias, leading_ndim=leading_ndim,
                    aux_cv_names=aux_cv_names, sums=sums_l,
                ),
                device=cvs_batch.device,
            )
            u_lr = _as_bias_value_tensor(
                _replica_total_bias_from_cv(
                    left, cvs_batch[b], evaluate_fn=evaluate_fn,
                    shared_explore_bias=explore_bias, leading_ndim=leading_ndim,
                    aux_cv_names=aux_cv_names, sums=sums_r,
                ),
                device=cvs_batch.device,
            )
            u_rl = _as_bias_value_tensor(
                _replica_total_bias_from_cv(
                    right, cvs_batch[a], evaluate_fn=evaluate_fn,
                    shared_explore_bias=explore_bias, leading_ndim=leading_ndim,
                    aux_cv_names=aux_cv_names, sums=sums_l,
                ),
                device=cvs_batch.device,
            )
            u_rr = _as_bias_value_tensor(
                _replica_total_bias_from_cv(
                    right, cvs_batch[b], evaluate_fn=evaluate_fn,
                    shared_explore_bias=explore_bias, leading_ndim=leading_ndim,
                    aux_cv_names=aux_cv_names, sums=sums_r,
                ),
                device=cvs_batch.device,
            )
            values.append((-u_lr + u_ll - u_rl + u_rr) / float(left.config.kbt))
        return torch.stack(values)
    left_idx = torch.tensor(
        [int(a) for a, _ in pairs], dtype=torch.long, device=cvs_batch.device,
    )
    right_idx = torch.tensor(
        [int(b) for _, b in pairs], dtype=torch.long, device=cvs_batch.device,
    )
    kbt = torch.tensor(
        [float(replicas[int(a)].config.kbt) for a, _ in pairs],
        dtype=torch.float64,
        device=cvs_batch.device,
    )
    if bool((kbt <= 0).any()):
        raise ValueError(f"replica kBT must be positive; got {kbt.tolist()}")

    shared_inner = _unwrap_explore(explore_bias)
    if shared_inner is None:
        shared_inner = _shared_explore_inner(replicas)
    has_aux = any(rep.auxiliary_biases for rep in replicas)
    if (
        shared_inner is not None
        and not has_aux
        and evaluate_fn is None
        and hasattr(shared_inner, "evaluate_batch")
    ):
        v = _bias_value_tensor(
            shared_inner,
            cvs_batch,
            evaluate_fn=None,
            leading_ndim=leading_ndim,
        )
        scales = torch.tensor(
            [
                _explore_scale(
                    explore_bias if explore_bias is not None else replicas[i].explore_bias,
                )
                for i in range(len(replicas))
            ],
            dtype=torch.float64,
            device=v.device,
        )
        return (
            (scales[left_idx] - scales[right_idx])
            * (v[left_idx] - v[right_idx])
            / kbt
        )

    if not has_aux and evaluate_fn is None:
        n_pairs = len(pairs)
        u_ll = torch.zeros(n_pairs, dtype=torch.float64, device=cvs_batch.device)
        u_lr = torch.zeros(n_pairs, dtype=torch.float64, device=cvs_batch.device)
        u_rl = torch.zeros(n_pairs, dtype=torch.float64, device=cvs_batch.device)
        u_rr = torch.zeros(n_pairs, dtype=torch.float64, device=cvs_batch.device)
        targets = (u_ll, u_lr, u_rl, u_rr)
        req_buckets_plain: dict[int, tuple[Any, list[tuple[int, int, int, float]]]] = {}
        for p_idx, (a, b) in enumerate(pairs):
            lb = explore_bias if explore_bias is not None else replicas[a].explore_bias
            rb = explore_bias if explore_bias is not None else replicas[b].explore_bias
            l_in = _unwrap_explore(lb)
            r_in = _unwrap_explore(rb)
            if l_in is not None:
                ls = _explore_scale(lb)
                req_buckets_plain.setdefault(id(l_in), (l_in, []))[1].extend(
                    ((0, p_idx, int(a), ls), (1, p_idx, int(b), ls)),
                )
            if r_in is not None:
                rs = _explore_scale(rb)
                req_buckets_plain.setdefault(id(r_in), (r_in, []))[1].extend(
                    ((2, p_idx, int(a), rs), (3, p_idx, int(b), rs)),
                )
        for inner_obj, reqs in req_buckets_plain.values():
            slot_idx = torch.tensor(
                [s for _, _, s, _ in reqs], dtype=torch.long, device=cvs_batch.device,
            )
            scales_t = torch.tensor(
                [sc for _, _, _, sc in reqs], dtype=torch.float64, device=cvs_batch.device,
            )
            vals = (
                _bias_value_tensor(
                    inner_obj,
                    cvs_batch.index_select(0, slot_idx),
                    evaluate_fn=None,
                    leading_ndim=leading_ndim,
                ).to(device=cvs_batch.device, dtype=torch.float64)
                * scales_t
            )
            for t_idx in range(4):
                sel = [i for i, (ti, _, _, _) in enumerate(reqs) if ti == t_idx]
                if not sel:
                    continue
                dst = torch.tensor(
                    [reqs[i][1] for i in sel], dtype=torch.long, device=cvs_batch.device,
                )
                src = torch.tensor(sel, dtype=torch.long, device=cvs_batch.device)
                targets[t_idx].index_copy_(0, dst, vals.index_select(0, src))
        return (-u_lr + u_ll - u_rl + u_rr) / kbt

    values: list[torch.Tensor] = []
    for a, b in pairs:
        left = replicas[a]
        right = replicas[b]
        pair_cv = torch.stack([cvs_batch[a], cvs_batch[b]], dim=0)
        if left.auxiliary_biases or right.auxiliary_biases:
            u_ll = _as_bias_value_tensor(
                _replica_total_bias_from_cv(
                    left, pair_cv[0], evaluate_fn=evaluate_fn,
                    shared_explore_bias=explore_bias, leading_ndim=leading_ndim,
                    aux_cv_names=aux_cv_names,
                ),
                device=pair_cv.device,
            )
            u_lr = _as_bias_value_tensor(
                _replica_total_bias_from_cv(
                    left, pair_cv[1], evaluate_fn=evaluate_fn,
                    shared_explore_bias=explore_bias, leading_ndim=leading_ndim,
                    aux_cv_names=aux_cv_names,
                ),
                device=pair_cv.device,
            )
            u_rl = _as_bias_value_tensor(
                _replica_total_bias_from_cv(
                    right, pair_cv[0], evaluate_fn=evaluate_fn,
                    shared_explore_bias=explore_bias, leading_ndim=leading_ndim,
                    aux_cv_names=aux_cv_names,
                ),
                device=pair_cv.device,
            )
            u_rr = _as_bias_value_tensor(
                _replica_total_bias_from_cv(
                    right, pair_cv[1], evaluate_fn=evaluate_fn,
                    shared_explore_bias=explore_bias, leading_ndim=leading_ndim,
                    aux_cv_names=aux_cv_names,
                ),
                device=pair_cv.device,
            )
            values.append((-u_lr + u_ll - u_rl + u_rr) / float(left.config.kbt))
            continue
        left_bias = explore_bias if explore_bias is not None else left.explore_bias
        right_bias = explore_bias if explore_bias is not None else right.explore_bias
        u_left = _bias_value_tensor(
            left_bias, pair_cv, evaluate_fn=evaluate_fn, leading_ndim=leading_ndim,
        )
        u_right = _bias_value_tensor(
            right_bias, pair_cv, evaluate_fn=evaluate_fn, leading_ndim=leading_ndim,
        )
        values.append(
            (-u_left[1] + u_left[0] - u_right[0] + u_right[1])
            / float(left.config.kbt),
        )
    return torch.stack(values)


def _shared_scaled_explore_inner(
    replicas: Sequence[ReplicaState],
) -> EnhancedSamplingBias | None:
    """Return the shared OPES inner if every replica uses the same ScaledExploreBias.inner."""
    inners: list[EnhancedSamplingBias] = []
    for rep in replicas:
        bias = rep.explore_bias
        if not isinstance(bias, ScaledExploreBias):
            return None
        inners.append(bias.inner)
    if not inners:
        return None
    first = inners[0]
    if all(inner is first for inner in inners):
        return first
    return None


def _shared_explore_inner(
    replicas: Sequence[ReplicaState],
) -> EnhancedSamplingBias | None:
    """Shared explore bias for CV-tempering (scaled wrappers) or identical explore refs."""
    scaled = _shared_scaled_explore_inner(replicas)
    if scaled is not None:
        return scaled
    biases = [rep.explore_bias for rep in replicas]
    if not biases or any(b is None for b in biases):
        return None
    first = biases[0]
    if first is not None and all(b is first for b in biases):
        return first
    return None
