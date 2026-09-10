"""Conditional SMC (Particle Gibbs) on a TPS suffix.

Andrieu–Doucet–Holenstein cSMC: particle 0 is the immortal reference
trajectory; other particles are steered (or free) Heun steps. Incremental
weights are Girsanov plus a myopic ``V(s(x))`` telescope. The draw from the
genealogy is an exact MCMC move on ``π_V`` — no extra Metropolis step.

``n_particles=1`` is the identity kernel (always keep the reference).
Callers that want today's steer+MH path should leave ``particle_gibbs_n``
at 0 rather than invoking this module.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch

from tps_cofolding.evaluation.tps.fkc_steer import resolve_steer_bias
from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.opes_steer import make_opes_steer_guide_fn
from tps_cofolding.evaluation.tps.opes_steer_rn import _steer_shift, _step_variance
from tps_cofolding.physics.tilt import log_rn_increment

__all__ = [
    "csmc_replica_chunk_size",
    "csmc_suffix_update",
    "csmc_suffix_update_batch",
    "expand_guide_fn_across_particles",
    "format_csmc_cohort_log",
    "incremental_log_g",
    "is_untempered_r0",
    "overwrite_reference_rows",
    "particle_row_replica_index",
    "partition_csmc_cohorts",
    "reference_row_mask",
    "require_csmc_split_wired",
    "resample_ancestors",
    "resolve_replica_particle_n",
    "walk_genealogy",
]

_R0_TOL = 1e-12


def is_untempered_r0(replica: Any) -> bool:
    """True when this walker's resolved ``(gamma, c)`` is the base law ``(1, 1)``."""
    gamma, c = replica.config.tempering_params
    return abs(float(gamma) - 1.0) < _R0_TOL and abs(float(c) - 1.0) < _R0_TOL


def resolve_replica_particle_n(
    replica: Any,
    *,
    n: int,
    n_r0: int | None,
    n_hot: int | None,
) -> int:
    """Particle count for one walker. Overrides fall back to the uniform ``n``."""
    default = int(n)
    if is_untempered_r0(replica):
        return default if n_r0 is None else int(n_r0)
    return default if n_hot is None else int(n_hot)


def partition_csmc_cohorts(
    replicas: Sequence[Any],
    *,
    n: int,
    n_r0: int | None,
    n_hot: int | None,
) -> tuple[tuple[int, tuple[int, ...]], ...]:
    """Group slots that share a cSMC particle count ``>= 2``.

    Order is first-seen particle count so the untempered cohort is logged
    first when it appears first in a group-major ladder.
    """
    buckets: dict[int, list[int]] = {}
    order: list[int] = []
    for slot, replica in enumerate(replicas):
        n_p = resolve_replica_particle_n(replica, n=n, n_r0=n_r0, n_hot=n_hot)
        if n_p < 2:
            continue
        if n_p not in buckets:
            buckets[n_p] = []
            order.append(n_p)
        buckets[n_p].append(int(slot))
    return tuple((n_p, tuple(buckets[n_p])) for n_p in order)


def require_csmc_split_wired(
    replicas: Sequence[Any],
    *,
    n: int,
    n_r0: int | None,
    n_hot: int | None,
) -> None:
    """Reject a mixed enable/disable split; ``n_hot=0`` is not a MH fallback."""
    counts = [
        resolve_replica_particle_n(rep, n=n, n_r0=n_r0, n_hot=n_hot)
        for rep in replicas
    ]
    if any(c >= 2 for c in counts) and any(c < 2 for c in counts):
        raise ValueError(
            "particle_gibbs_n_hot=0 (or any 0-particle cohort) is not wired; "
            "set >= 2 to run cSMC or disable Particle Gibbs on every replica",
        )


def format_csmc_cohort_log(
    replicas: Sequence[Any],
    cohorts: Sequence[tuple[int, tuple[int, ...]]],
) -> str:
    """``r0 n=8 slots=10; hot n=2 slots=138`` for the first-round cSMC line."""
    parts: list[str] = []
    for n_p, slots in cohorts:
        if not slots:
            continue
        label = "r0" if is_untempered_r0(replicas[slots[0]]) else "hot"
        parts.append(f"{label} n={n_p} slots={len(slots)}")
    return "; ".join(parts)

_RESAMPLE_METHODS = frozenset({"systematic", "multinomial"})


def particle_row_replica_index(n_replicas: int, n_particles: int) -> torch.Tensor:
    """Replica index for each row of an ``(R * N_p, ...)`` particle batch."""
    n_r = int(n_replicas)
    n_p = int(n_particles)
    return torch.arange(n_r * n_p, dtype=torch.int64) // n_p


def reference_row_mask(n_replicas: int, n_particles: int) -> torch.Tensor:
    """True on immortal-reference rows ``r * N_p``."""
    n_r = int(n_replicas)
    n_p = int(n_particles)
    rows = torch.arange(n_r * n_p, dtype=torch.int64)
    return (rows % n_p) == 0


def overwrite_reference_rows(
    x: torch.Tensor,
    reference: torch.Tensor,
    *,
    n_particles: int,
) -> torch.Tensor:
    """Copy each replica's reference frame onto row ``r * N_p``."""
    n_p = int(n_particles)
    n_r = int(reference.shape[0])
    out = x.clone()
    out[::n_p] = reference.reshape(n_r, *x.shape[1:])
    return out


def csmc_replica_chunk_size(n_particles: int, batch_cap: int) -> int:
    """Largest replica chunk with ``chunk * N_p <= batch_cap`` (at least 1)."""
    n_p = int(n_particles)
    cap = int(batch_cap)
    if n_p < 1:
        raise ValueError(f"n_particles must be >= 1; got {n_particles}")
    if cap < 1:
        raise ValueError(f"batch_cap must be >= 1; got {batch_cap}")
    return max(1, cap // n_p)


def expand_guide_fn_across_particles(
    guide_fn: Callable[[torch.Tensor, int], torch.Tensor] | None,
    n_particles: int,
) -> Callable[[torch.Tensor, int], torch.Tensor] | None:
    """Remap a per-replica ``guide_fn`` so row ``i`` uses replica ``i // N_p``.

    The incoming ``guide_fn`` is the existing cross-replica steer closure
    (``_tube_steer_guide_fn``), which indexes ``row_guides[row]``. After the
    particle expand, replica ``r`` occupies rows ``[r N_p, (r+1) N_p)``.
    """
    if guide_fn is None:
        return None
    n_p = int(n_particles)

    def _guide(x: torch.Tensor, step_idx: int) -> torch.Tensor:
        if x.ndim == 2:
            return guide_fn(x, step_idx)
        n_rows = int(x.shape[0])
        if n_rows % n_p != 0:
            raise ValueError(
                f"particle batch width {n_rows} is not divisible by n_particles={n_p}",
            )
        n_r = n_rows // n_p
        # Evaluate replica r's force at every particle of that replica by
        # building a width-R batch whose row r holds the particle coords,
        # then taking row r of the guide output. N_p sequential R-batches
        # is cheaper than R * N_p scalar calls when R is the steer width.
        out = torch.zeros_like(x)
        for p in range(n_p):
            packed = x[p::n_p]
            if packed.shape[0] != n_r:
                raise ValueError("particle stride lost a replica row")
            g_pack = guide_fn(packed, step_idx)
            out[p::n_p] = g_pack
        return out

    return _guide


def incremental_log_g(
    *,
    log_rn: torch.Tensor,
    v_next_kbt: torch.Tensor,
    v_curr_kbt: torch.Tensor,
    terminal: bool = False,
    alive: torch.Tensor | None = None,
) -> torch.Tensor:
    """``log G_j = Δlog w^{Girsanov} - (V_{j+1} - V_j)/kBT``.

    ``alive`` is a boolean mask; False entries become ``-inf`` when
    ``terminal`` (non-reactive / basin-fail at the last step).
    """
    log_g = log_rn.to(dtype=torch.float64) - (
        v_next_kbt.to(dtype=torch.float64) - v_curr_kbt.to(dtype=torch.float64)
    )
    if terminal and alive is not None:
        log_g = torch.where(
            alive.to(device=log_g.device, dtype=torch.bool),
            log_g,
            torch.full_like(log_g, float("-inf")),
        )
    return log_g


def resample_ancestors(
    log_g: torch.Tensor,
    *,
    n_particles: int,
    method: str = "systematic",
    rng: random.Random | None = None,
) -> torch.Tensor:
    """Resample all slots from ``softmax(log G)``, then force ``A[0] = 0``."""
    rng = rng or random.Random()
    name = str(method).strip().lower()
    if name not in _RESAMPLE_METHODS:
        raise ValueError(
            f"particle_gibbs_resample must be systematic or multinomial; got {method!r}",
        )
    n_p = int(n_particles)
    if int(log_g.numel()) != n_p:
        raise ValueError(f"log_g length {int(log_g.numel())} != n_particles {n_p}")
    if name == "systematic":
        idx = _systematic_indices(log_g, n_p, rng)
    else:
        idx = _multinomial_indices(log_g, n_p, rng)
    idx = idx.clone()
    idx[0] = 0
    return idx


def walk_genealogy(ancestors: torch.Tensor, terminal_idx: int) -> list[int]:
    """Walk ``ancestors[j, p]`` backward from the terminal particle.

    ``ancestors`` has shape ``(n_suffix_steps - 1, n_particles)``: the parent
    assignment after each *non-terminal* resample. Returns the particle index
    at every suffix frame including the start (frame 0 is always 0 after the
    shared prefix) and the terminal index.
    """
    n_inter = int(ancestors.shape[0])
    idx = int(terminal_idx)
    # frames: 0 (prefix), 1 .. n_inter (after each resample), n_inter+1 (terminal)
    chosen_rev = [idx]
    for j in range(n_inter - 1, -1, -1):
        idx = int(ancestors[j, idx].item())
        chosen_rev.append(idx)
    chosen_rev.append(0)
    chosen_rev.reverse()
    return chosen_rev


def csmc_suffix_update(
    kernel: Any,
    current_path: TPSPath,
    *,
    shoot_index: int,
    n_particles: int,
    resample: str = "systematic",
    opes_bias: Any | None = None,
    cv_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    steer_cv_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    opes_steer_lambda: float = 0.0,
    noise_scale: float = 1.0,
    score_scale: float = 1.0,
    rng: random.Random | None = None,
    basin_fn: Callable[[torch.Tensor], bool] | None = None,
    reactivity_fn: Callable[[list[float]], bool] | None = None,
    on_after_resample: Callable[[int, torch.Tensor], None] | None = None,
    guide_fn: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
    auxiliary_biases: Sequence[Any] | None = None,
) -> TPSPath | None:
    """Conditional SMC on ``X_{k:L} | x_k``. Returns the suffix path, or None."""
    results = csmc_suffix_update_batch(
        kernel,
        [current_path],
        shoot_index=int(shoot_index),
        n_particles=int(n_particles),
        resample=resample,
        opes_biases=[opes_bias],
        cv_fn=cv_fn,
        steer_cv_fn=steer_cv_fn,
        opes_steer_lambda=float(opes_steer_lambda),
        noise_scales=torch.tensor([float(noise_scale)], dtype=torch.float64),
        score_scales=torch.tensor([float(score_scale)], dtype=torch.float64),
        rng=rng,
        basin_fn=basin_fn,
        reactivity_fn=reactivity_fn,
        on_after_resample=on_after_resample,
        guide_fn=guide_fn,
        auxiliary_biases=[tuple(auxiliary_biases or ())],
    )
    return results[0]


def csmc_suffix_update_batch(
    kernel: Any,
    paths: Sequence[TPSPath],
    *,
    shoot_index: int,
    n_particles: int,
    resample: str = "systematic",
    opes_biases: Sequence[Any | None] | None = None,
    cv_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    steer_cv_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    opes_steer_lambda: float = 0.0,
    noise_scales: torch.Tensor | float = 1.0,
    score_scales: torch.Tensor | float = 1.0,
    rng: random.Random | None = None,
    basin_fn: Callable[[torch.Tensor], bool] | None = None,
    reactivity_fn: Callable[[list[float]], bool] | None = None,
    on_after_resample: Callable[[int, torch.Tensor], None] | None = None,
    guide_fn: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
    auxiliary_biases: Sequence[Sequence[Any]] | None = None,
) -> list[TPSPath | None]:
    """One cSMC sweep for ``R`` replicas as a single ``(R * N_p)`` Heun batch."""
    n_p = int(n_particles)
    if n_p < 1:
        raise ValueError(f"n_particles must be >= 1; got {n_particles}")
    rng = rng or random.Random()
    paths = list(paths)
    n_r = len(paths)
    if n_r < 1:
        return []
    k = int(shoot_index)
    L = paths[0].n_steps
    if any(p.n_steps != L for p in paths):
        raise ValueError("cSMC batch requires a shared path length")
    if k < 0 or k > L:
        raise ValueError(f"shoot_index={k} out of range [0, {L}]")
    if any(p.step_eps is None for p in paths):
        raise ValueError("cSMC requires path.step_eps (stochastic_heun replay)")
    n_suffix = L - k
    biases: list[Any | None]
    if opes_biases is None:
        biases = [None] * n_r
    else:
        biases = list(opes_biases)
        if len(biases) != n_r:
            raise ValueError("opes_biases length must match n_replicas")
    if auxiliary_biases is None:
        aux_stacks: list[tuple[Any, ...]] = [() for _ in range(n_r)]
    else:
        aux_stacks = [tuple(stack) for stack in auxiliary_biases]
        if len(aux_stacks) != n_r:
            raise ValueError("auxiliary_biases length must match n_replicas")

    device = paths[0].trajectory.device
    dtype = paths[0].trajectory.dtype
    ns = _as_row_scales(noise_scales, n_r, device=device)
    ss = _as_row_scales(score_scales, n_r, device=device)
    ns_exp = ns.repeat_interleave(n_p)
    ss_exp = ss.repeat_interleave(n_p)

    x_k = torch.cat([p.trajectory[k] for p in paths], dim=0)
    x = x_k.repeat_interleave(n_p, dim=0)
    # suffix_x[s, row]: coords at suffix frame s (s=0 is x_k)
    suffix_x = x.new_empty((n_suffix + 1, n_r * n_p, *x.shape[1:]))
    suffix_x[0] = x
    suffix_eps = x.new_empty((max(n_suffix, 1), n_r * n_p, *x.shape[1:]))
    n_rows = n_r * n_p
    suffix_score_lin = torch.zeros(n_suffix, n_rows, dtype=torch.float64, device=device)
    suffix_score_quad = torch.zeros(n_suffix, n_rows, dtype=torch.float64, device=device)
    suffix_eps_quad = torch.zeros(n_suffix, n_rows, dtype=torch.float64, device=device)
    suffix_noise_dof = torch.zeros(n_suffix, n_rows, dtype=torch.float64, device=device)
    suffix_logw = torch.zeros(n_suffix, n_rows, dtype=torch.float64, device=device)
    ancestors = torch.zeros((max(n_suffix - 1, 0), n_r, n_p), dtype=torch.int64)

    used_guide = guide_fn
    if used_guide is None and float(opes_steer_lambda) > 0.0:
        used_guide = _batch_steer_guide(
            paths,
            biases,
            cv_fn=steer_cv_fn if steer_cv_fn is not None else cv_fn,
            lambda_t=float(opes_steer_lambda),
            n_particles=n_p,
        )
    used_guide = expand_guide_fn_across_particles(used_guide, n_p)

    if n_suffix <= 0:
        return [paths[r] for r in range(n_r)]

    log_g = torch.zeros(n_r, n_p, dtype=torch.float64, device=device)
    for j in range(n_suffix):
        abs_step = k + j
        x_new, eps_new, meta = _one_segment_step(
            kernel,
            x,
            abs_step,
            noise_scale=ns_exp,
            score_scale=ss_exp,
            guide_fn=used_guide,
        )
        ref_x = torch.cat([p.trajectory[abs_step + 1] for p in paths], dim=0)
        ref_eps = torch.cat([p.step_eps[abs_step] for p in paths], dim=0)  # type: ignore[index]
        x_new = overwrite_reference_rows(x_new, ref_x, n_particles=n_p)
        eps_new = overwrite_reference_rows(eps_new, ref_eps, n_particles=n_p)
        suffix_x[j + 1] = x_new
        suffix_eps[j] = eps_new
        lin = _meta_stat_row(meta, "score_linear", n_rows, device)
        quad = _meta_stat_row(meta, "score_quadratic", n_rows, device)
        e2 = _meta_stat_row(meta, "eps_quadratic", n_rows, device)
        dof = _meta_stat_row(meta, "noise_dof", n_rows, device)
        logw = _meta_stat_row(meta, "log_w_k", n_rows, device)
        for r, path in enumerate(paths):
            row0 = r * n_p
            lin[row0] = _path_step_stat(path.step_score_linear, abs_step, device)
            quad[row0] = _path_step_stat(path.step_score_quadratic, abs_step, device)
            e2[row0] = _path_step_stat(path.step_eps_quadratic, abs_step, device)
            dof[row0] = _path_step_stat(path.step_noise_dof, abs_step, device)
            logw[row0] = _path_step_stat(path.step_logw, abs_step, device)
        suffix_score_lin[j] = lin
        suffix_score_quad[j] = quad
        suffix_eps_quad[j] = e2
        suffix_noise_dof[j] = dof
        suffix_logw[j] = logw

        v_curr = _v_kbt_rows(
            biases,
            x,
            cv_fn,
            n_particles=n_p,
            auxiliary_biases=aux_stacks,
        )
        v_next = _v_kbt_rows(
            biases,
            x_new,
            cv_fn,
            n_particles=n_p,
            auxiliary_biases=aux_stacks,
        )
        log_rn = _girsanov_rows(
            paths,
            biases,
            x_curr=x,
            residual=eps_new,
            step_idx=abs_step,
            lambda_t=float(opes_steer_lambda),
            noise_scales=ns,
            n_particles=n_p,
            steer_cv_fn=steer_cv_fn if steer_cv_fn is not None else cv_fn,
        )
        terminal = j == n_suffix - 1
        alive = None
        if terminal:
            alive = _terminal_alive(
                paths,
                x_new,
                n_particles=n_p,
                basin_fn=basin_fn,
                reactivity_fn=reactivity_fn,
            )
        log_g = incremental_log_g(
            log_rn=log_rn,
            v_next_kbt=v_next,
            v_curr_kbt=v_curr,
            terminal=terminal,
            alive=alive,
        ).reshape(n_r, n_p)

        if terminal:
            break
        parents = torch.zeros(n_r, n_p, dtype=torch.int64)
        x_perm = x_new.clone()
        for r in range(n_r):
            a_r = resample_ancestors(
                log_g[r],
                n_particles=n_p,
                method=resample,
                rng=rng,
            )
            parents[r] = a_r
            sl = slice(r * n_p, (r + 1) * n_p)
            x_perm[sl] = x_new[sl][a_r]
        ancestors[j] = parents
        x_perm = overwrite_reference_rows(x_perm, ref_x, n_particles=n_p)
        if on_after_resample is not None:
            on_after_resample(j, x_perm[:n_p])
        x = x_perm

    out: list[TPSPath | None] = []
    for r in range(n_r):
        sl = slice(r * n_p, (r + 1) * n_p)
        drawn = _draw_replica_suffix(
            paths[r],
            k=k,
            suffix_x=suffix_x[:, sl],
            suffix_eps=suffix_eps[:n_suffix, sl],
            suffix_score_lin=suffix_score_lin[:n_suffix, sl],
            suffix_score_quad=suffix_score_quad[:n_suffix, sl],
            suffix_eps_quad=suffix_eps_quad[:n_suffix, sl],
            suffix_noise_dof=suffix_noise_dof[:n_suffix, sl],
            suffix_logw=suffix_logw[:n_suffix, sl],
            ancestors_r=ancestors[:, r, :] if n_suffix > 1 else ancestors.new_zeros((0, n_p)),
            log_g_r=log_g[r],
            rng=rng,
        )
        out.append(drawn)
    return out


def _as_row_scales(
    scales: torch.Tensor | float,
    n_rows: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    if isinstance(scales, torch.Tensor):
        t = scales.reshape(-1).to(device=device, dtype=torch.float64)
        if int(t.numel()) == 1:
            return t.expand(n_rows).clone()
        if int(t.numel()) != n_rows:
            raise ValueError(f"scale length {int(t.numel())} != n_replicas {n_rows}")
        return t
    return torch.full((n_rows,), float(scales), device=device, dtype=torch.float64)


def _resolve_generate_segment(kernel: Any) -> Callable[..., Any]:
    if hasattr(kernel, "generate_segment"):
        return kernel.generate_segment
    core = getattr(kernel, "core", None)
    if core is not None and hasattr(core, "generate_segment"):
        return core.generate_segment
    raise TypeError(
        "cSMC requires kernel.generate_segment or kernel.core.generate_segment",
    )


def _one_segment_step(
    kernel: Any,
    x: torch.Tensor,
    step_idx: int,
    *,
    noise_scale: torch.Tensor | float,
    score_scale: torch.Tensor | float,
    guide_fn: Callable[[torch.Tensor, int], torch.Tensor] | None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    gen = _resolve_generate_segment(kernel)
    kwargs: dict[str, Any] = {
        "noise_scale": noise_scale,
        "score_scale": score_scale,
    }
    if guide_fn is not None:
        kwargs["guide_fn"] = guide_fn
    traj, eps_list, *rest = gen(x, int(step_idx), int(step_idx) + 1, **kwargs)
    if not traj or not eps_list:
        raise RuntimeError("generate_segment returned an empty one-step segment")
    meta: dict[str, Any] = {}
    if rest:
        meta_list = rest[-1]
        if isinstance(meta_list, list) and meta_list and isinstance(meta_list[0], dict):
            meta = meta_list[0]
    return traj[-1], eps_list[0], meta


def _v_kbt_rows(
    biases: Sequence[Any | None],
    x: torch.Tensor,
    cv_fn: Callable[[torch.Tensor], torch.Tensor] | None,
    *,
    n_particles: int,
    auxiliary_biases: Sequence[Sequence[Any]] | None = None,
) -> torch.Tensor:
    n_p = int(n_particles)
    n_r = len(biases)
    out = torch.zeros(n_r * n_p, dtype=torch.float64, device=x.device)
    if cv_fn is None:
        return out
    for r, bias in enumerate(biases):
        sl = slice(r * n_p, (r + 1) * n_p)
        out[sl] = _evaluate_v_kbt(bias, x[sl], cv_fn)
    if not auxiliary_biases:
        return out
    if len(auxiliary_biases) != n_r:
        raise ValueError("auxiliary_biases length must match n_replicas")
    for r, aux_stack in enumerate(auxiliary_biases):
        if not aux_stack:
            continue
        sl = slice(r * n_p, (r + 1) * n_p)
        out[sl] = out[sl] + _evaluate_aux_v_kbt(aux_stack, x[sl], cv_fn)
    return out


def _evaluate_aux_v_kbt(
    aux_stack: Sequence[Any],
    x: torch.Tensor,
    cv_fn: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    n = int(x.shape[0])
    total = torch.zeros(n, dtype=torch.float64, device=x.device)
    cv = cv_fn(x)
    cv_t = torch.as_tensor(cv, device=x.device)
    if cv_t.ndim == 0:
        cv_t = cv_t.reshape(1, 1).expand(n, 1)
    elif cv_t.ndim == 1:
        if int(cv_t.numel()) == n:
            cv_t = cv_t.reshape(n, 1)
        else:
            cv_t = cv_t.reshape(1, -1).expand(n, -1)
    for aux in aux_stack:
        kbt = float(getattr(aux, "kbt", 1.0)) or 1.0
        vals: list[torch.Tensor] = []
        for i in range(n):
            v_i = aux.evaluate(cv_t[i])
            vals.append(
                torch.as_tensor(v_i, dtype=torch.float64, device=x.device).reshape(()),
            )
        total = total + torch.stack(vals, dim=0) / kbt
    return total


def _evaluate_v_kbt(
    bias: Any | None,
    x: torch.Tensor,
    cv_fn: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    n = int(x.shape[0])
    zero = torch.zeros(n, dtype=torch.float64, device=x.device)
    if bias is None:
        return zero
    steer, ndim, full = resolve_steer_bias(bias)
    kernel = steer if steer is not None else full
    if kernel is None:
        return zero
    cv = cv_fn(x)
    cv_t = torch.as_tensor(cv, device=x.device)
    if cv_t.ndim == 0:
        cv_t = cv_t.reshape(1, 1)
    elif cv_t.ndim == 1:
        if int(cv_t.numel()) == n:
            cv_t = cv_t.reshape(n, 1)
        else:
            cv_t = cv_t.reshape(1, -1).expand(n, -1)
    # Dump / MultiCV ``cv_fn`` is wider than the leading OPES bank.
    # ``resolve_steer_bias`` unwraps CompositeOpesBias to that 2-D kernel.
    if ndim is not None and cv_t.ndim >= 1 and int(cv_t.shape[-1]) > int(ndim):
        cv_t = cv_t[..., : int(ndim)]
    kbt = float(getattr(kernel, "kbt", 1.0)) or 1.0
    if hasattr(kernel, "evaluate_batch"):
        v = kernel.evaluate_batch(cv_t)
        return v.reshape(n).to(dtype=torch.float64) / kbt
    vals: list[torch.Tensor] = []
    for i in range(n):
        v_i = kernel.evaluate(cv_t[i])
        vals.append(torch.as_tensor(v_i, dtype=torch.float64, device=x.device).reshape(()))
    return torch.stack(vals, dim=0) / kbt


def _girsanov_rows(
    paths: Sequence[TPSPath],
    biases: Sequence[Any | None],
    *,
    x_curr: torch.Tensor,
    residual: torch.Tensor,
    step_idx: int,
    lambda_t: float,
    noise_scales: torch.Tensor,
    n_particles: int,
    steer_cv_fn: Callable[[torch.Tensor], torch.Tensor] | None,
) -> torch.Tensor:
    n_p = int(n_particles)
    n_r = len(paths)
    device = x_curr.device
    out = torch.zeros(n_r * n_p, dtype=torch.float64, device=device)
    if float(lambda_t) <= 0.0 or steer_cv_fn is None:
        return out
    for r, (path, bias) in enumerate(zip(paths, biases, strict=True)):
        steer, _ndim, _full = resolve_steer_bias(bias)
        if steer is None or not hasattr(steer, "evaluate_with_grad"):
            continue
        sl = slice(r * n_p, (r + 1) * n_p)
        h_j = _step_variance(path.sigmas, step_idx, noise_scale=float(noise_scales[r]))
        if h_j <= 1e-30:
            continue
        a_j = _steer_shift(
            coords=x_curr[sl],
            opes_bias=steer,
            cv_fn=steer_cv_fn,
            lambda_t=float(lambda_t),
            h_j=h_j,
            sigma=float(path.sigmas[step_idx]),
            step_idx=int(step_idx),
        )
        if a_j.ndim == 2:
            a_j = a_j.unsqueeze(0).expand(n_p, -1, -1)
        out[sl] = log_rn_increment(a_j, residual[sl], h_j).to(dtype=torch.float64)
    return out


def _batch_steer_guide(
    paths: Sequence[TPSPath],
    biases: Sequence[Any | None],
    *,
    cv_fn: Callable[[torch.Tensor], torch.Tensor] | None,
    lambda_t: float,
    n_particles: int,
) -> Callable[[torch.Tensor, int], torch.Tensor] | None:
    del n_particles
    if float(lambda_t) <= 0.0 or cv_fn is None:
        return None
    sigmas = paths[0].sigmas
    inners: list[Any | None] = []
    for bias in biases:
        steer, _ndim, _full = resolve_steer_bias(bias)
        inners.append(steer if steer is not None and hasattr(steer, "evaluate_with_grad") else None)
    if not any(b is not None for b in inners):
        return None
    if all(b is inners[0] for b in inners) and inners[0] is not None:
        return make_opes_steer_guide_fn(
            inners[0],
            cv_fn,
            lambda_t=float(lambda_t),
            sigmas=sigmas,
            noise_scale=1.0,
        )
    row_guides: list[Callable[[torch.Tensor, int], torch.Tensor] | None] = []
    for bias_inner in inners:
        if bias_inner is None:
            row_guides.append(None)
            continue
        row_guides.append(
            make_opes_steer_guide_fn(
                bias_inner,
                cv_fn,
                lambda_t=float(lambda_t),
                sigmas=sigmas,
                noise_scale=1.0,
            ),
        )

    def _guide(x: torch.Tensor, step_idx: int) -> torch.Tensor:
        if x.ndim == 2:
            g0 = row_guides[0]
            return torch.zeros_like(x) if g0 is None else g0(x, step_idx)
        rows: list[torch.Tensor] = []
        for i in range(int(x.shape[0])):
            gi = row_guides[i] if i < len(row_guides) else None
            rows.append(torch.zeros_like(x[i]) if gi is None else gi(x[i], step_idx))
        return torch.stack(rows, dim=0)

    return _guide


def _terminal_alive(
    paths: Sequence[TPSPath],
    x_term: torch.Tensor,
    *,
    n_particles: int,
    basin_fn: Callable[[torch.Tensor], bool] | None,
    reactivity_fn: Callable[[list[float]], bool] | None,
) -> torch.Tensor:
    n_p = int(n_particles)
    n_r = len(paths)
    alive = torch.ones(n_r * n_p, dtype=torch.bool, device=x_term.device)
    for r, path in enumerate(paths):
        sigmas = [float(s) for s in path.sigmas.detach().cpu().tolist()]
        reactive = True
        if reactivity_fn is not None:
            reactive = bool(reactivity_fn(sigmas))
        for p in range(n_p):
            row = r * n_p + p
            ok = reactive
            if ok and basin_fn is not None:
                ok = bool(basin_fn(x_term[row : row + 1]))
            alive[row] = ok
    return alive


def _draw_replica_suffix(
    path: TPSPath,
    *,
    k: int,
    suffix_x: torch.Tensor,
    suffix_eps: torch.Tensor,
    suffix_score_lin: torch.Tensor,
    suffix_score_quad: torch.Tensor,
    suffix_eps_quad: torch.Tensor,
    suffix_noise_dof: torch.Tensor,
    suffix_logw: torch.Tensor,
    ancestors_r: torch.Tensor,
    log_g_r: torch.Tensor,
    rng: random.Random,
) -> TPSPath | None:
    terminal = _categorical_index(log_g_r, rng)
    if terminal is None:
        return None
    n_suffix = int(suffix_x.shape[0]) - 1
    if n_suffix <= 0:
        return path
    lineage = walk_genealogy(ancestors_r, terminal)
    # lineage[0]=0 (x_k), lineage[s] = particle at frame s for s=1..n_suffix-1,
    # lineage[-1] is the parent after the last resample; the terminal frame
    # uses ``terminal`` (pre-resample last step).
    if len(lineage) != n_suffix + 1:
        # walk_genealogy returns n_inter+2 = (n_suffix-1)+2 = n_suffix+1
        raise RuntimeError(
            f"genealogy length {len(lineage)} != n_suffix+1={n_suffix + 1}",
        )
    frames = [suffix_x[0, 0]]
    eps_rows: list[torch.Tensor] = []
    lin_rows: list[torch.Tensor] = []
    quad_rows: list[torch.Tensor] = []
    e2_rows: list[torch.Tensor] = []
    dof_rows: list[torch.Tensor] = []
    logw_rows: list[torch.Tensor] = []
    for s in range(n_suffix):
        p_idx = terminal if s == n_suffix - 1 else lineage[s + 1]
        frames.append(suffix_x[s + 1, p_idx])
        eps_rows.append(suffix_eps[s, p_idx])
        lin_rows.append(suffix_score_lin[s, p_idx])
        quad_rows.append(suffix_score_quad[s, p_idx])
        e2_rows.append(suffix_eps_quad[s, p_idx])
        dof_rows.append(suffix_noise_dof[s, p_idx])
        logw_rows.append(suffix_logw[s, p_idx])
    suffix_traj = torch.stack(frames, dim=0).unsqueeze(1)
    suffix_eps_out = torch.stack(eps_rows, dim=0).unsqueeze(1)
    return _splice_full_path(
        path,
        k,
        suffix_traj,
        suffix_eps_out,
        suffix_score_lin=torch.stack(lin_rows, dim=0),
        suffix_score_quad=torch.stack(quad_rows, dim=0),
        suffix_eps_quad=torch.stack(e2_rows, dim=0),
        suffix_noise_dof=torch.stack(dof_rows, dim=0),
        suffix_logw=torch.stack(logw_rows, dim=0),
    )


def _splice_full_path(
    prefix: TPSPath,
    k: int,
    suffix_traj: torch.Tensor,
    suffix_eps: torch.Tensor,
    *,
    suffix_score_lin: torch.Tensor | None = None,
    suffix_score_quad: torch.Tensor | None = None,
    suffix_eps_quad: torch.Tensor | None = None,
    suffix_noise_dof: torch.Tensor | None = None,
    suffix_logw: torch.Tensor | None = None,
) -> TPSPath:
    """Prefix frames ``0..k-1`` plus suffix (which includes ``x_k``)."""
    if suffix_traj.ndim == 3:
        suffix_traj = suffix_traj.unsqueeze(1)
    if suffix_eps.ndim == 3:
        suffix_eps = suffix_eps.unsqueeze(1)
    traj = torch.cat([prefix.trajectory[:k], suffix_traj], dim=0)
    if prefix.step_eps is None:
        raise ValueError("cSMC splice requires prefix.step_eps")
    step_eps = torch.cat([prefix.step_eps[:k], suffix_eps], dim=0)
    noise_var = None
    if prefix.step_noise_var is not None:
        n_suff = int(suffix_eps.shape[0])
        noise_var = torch.cat(
            [prefix.step_noise_var[:k], prefix.step_noise_var[k : k + n_suff]],
            dim=0,
        )
    device = traj.device
    return TPSPath(
        trajectory=traj,
        sigmas=prefix.sigmas,
        step_eps=step_eps,
        step_noise_var=noise_var,
        step_aug_identity=prefix.step_aug_identity,
        step_logw=_cat_prefix_stat(prefix.step_logw, k, suffix_logw, device=device),
        step_score_linear=_cat_prefix_stat(
            prefix.step_score_linear, k, suffix_score_lin, device=device,
        ),
        step_score_quadratic=_cat_prefix_stat(
            prefix.step_score_quadratic, k, suffix_score_quad, device=device,
        ),
        step_eps_quadratic=_cat_prefix_stat(
            prefix.step_eps_quadratic, k, suffix_eps_quad, device=device,
        ),
        step_noise_dof=_cat_prefix_stat(
            prefix.step_noise_dof, k, suffix_noise_dof, device=device,
        ),
    )


def _meta_stat_row(
    meta: Mapping[str, Any],
    key: str,
    n_rows: int,
    device: torch.device,
) -> torch.Tensor:
    raw = meta.get(key, 0.0)
    if isinstance(raw, torch.Tensor):
        row = raw.detach().to(device=device, dtype=torch.float64).reshape(-1)
        if int(row.numel()) == 1:
            return row.expand(n_rows).clone()
        if int(row.numel()) != n_rows:
            raise ValueError(f"meta[{key!r}] length {int(row.numel())} != n_rows {n_rows}")
        return row
    return torch.full((n_rows,), float(raw), dtype=torch.float64, device=device)


def _path_step_stat(
    stat: torch.Tensor | None,
    step_idx: int,
    device: torch.device,
) -> torch.Tensor:
    if stat is None:
        return torch.zeros((), dtype=torch.float64, device=device)
    row = stat[int(step_idx)]
    return row.reshape(-1)[0].to(device=device, dtype=torch.float64)


def _cat_prefix_stat(
    prefix_stat: torch.Tensor | None,
    k: int,
    suffix_stat: torch.Tensor | None,
    *,
    device: torch.device,
) -> torch.Tensor | None:
    if prefix_stat is None and suffix_stat is None:
        return None
    n_suff = 0 if suffix_stat is None else int(suffix_stat.reshape(-1).shape[0])
    if prefix_stat is None:
        pref = torch.zeros(k, dtype=torch.float64, device=device)
    else:
        pref = prefix_stat[:k]
        if pref.ndim > 1:
            pref = pref.reshape(int(pref.shape[0]), -1)[:, 0]
        pref = pref.to(device=device, dtype=torch.float64)
    if suffix_stat is None:
        suff = torch.zeros(n_suff, dtype=torch.float64, device=device)
    else:
        suff = suffix_stat.reshape(-1).to(device=device, dtype=torch.float64)
    return torch.cat([pref, suff], dim=0)


def _softmax_weights(log_g: torch.Tensor) -> torch.Tensor | None:
    finite = torch.isfinite(log_g)
    if not bool(finite.any()):
        return None
    clipped = log_g.to(dtype=torch.float64).clone()
    clipped = torch.where(finite, clipped, torch.full_like(clipped, -1.0e30))
    shift = clipped[finite].max()
    w = torch.exp(clipped - shift)
    w = torch.where(finite, w, torch.zeros_like(w))
    total = w.sum()
    if float(total) <= 0.0 or not math.isfinite(float(total)):
        return None
    return w / total


def _categorical_index(log_g: torch.Tensor, rng: random.Random) -> int | None:
    w = _softmax_weights(log_g)
    if w is None:
        return None
    u = float(rng.random())
    cdf = torch.cumsum(w, dim=0)
    hit = (cdf >= u).nonzero(as_tuple=False)
    if hit.numel() == 0:
        return int(w.numel()) - 1
    return int(hit[0, 0].item())


def _systematic_indices(
    log_g: torch.Tensor,
    n: int,
    rng: random.Random,
) -> torch.Tensor:
    w = _softmax_weights(log_g)
    if w is None:
        return torch.zeros(n, dtype=torch.int64)
    cdf = torch.cumsum(w, dim=0)
    u0 = float(rng.random()) / float(n)
    us = u0 + torch.arange(n, dtype=torch.float64, device=cdf.device) / float(n)
    idx = torch.searchsorted(cdf, us, right=False).to(dtype=torch.int64)
    return torch.clamp(idx, min=0, max=n - 1).cpu()


def _multinomial_indices(
    log_g: torch.Tensor,
    n: int,
    rng: random.Random,
) -> torch.Tensor:
    w = _softmax_weights(log_g)
    if w is None:
        return torch.zeros(n, dtype=torch.int64)
    cdf = torch.cumsum(w, dim=0)
    out = torch.empty(n, dtype=torch.int64)
    for i in range(n):
        u = float(rng.random())
        hit = (cdf >= u).nonzero(as_tuple=False)
        out[i] = int(hit[0, 0].item()) if hit.numel() else n - 1
    return out
