"""Architecture-agnostic TPS MCMC loop (forward shooting + reshuffle + OPES)."""

from __future__ import annotations

import json
import logging
import math
import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from tps_cofolding.backends.boltz.reactivity import check_reactive_sigma
from tps_cofolding.evaluation.tps.kernel import TPSForwardKernel, TPSPath
from tps_cofolding.physics.bias import CVValue, EnhancedSamplingBias

logger = logging.getLogger(__name__)

__all__ = ["run_tps", "tps_step"]

_DEFAULT_SIGMA_A = (2.0, 1e6)
_DEFAULT_SIGMA_B = (0.0, 0.5)


def _metropolis_accept_log_ratio(log_ratio: float, rng: random.Random) -> bool:
    """Metropolis accept from a host float log-ratio (no GPU sync)."""
    if log_ratio >= 0.0:
        return True
    return math.log(rng.random()) < log_ratio


def _metropolis_accept_from_factor(
    opes_factor: torch.Tensor,
    rng: random.Random,
) -> tuple[bool, float]:
    """Single D2H sync: factor -> log_ratio float, then CPU Metropolis."""
    log_ratio = float(opes_factor.log().reshape(()).item())
    return _metropolis_accept_log_ratio(log_ratio, rng), log_ratio


def _sigmas_list(path: TPSPath) -> list[float]:
    return [float(s) for s in path.sigmas.detach().cpu().tolist()]


def _splice_sigmas_list(prefix: list[float], suffix: list[float], shoot_index: int) -> list[float]:
    """Build candidate sigma ladder on CPU without transferring the full path."""
    return prefix[: int(shoot_index)] + suffix


def _is_reactive(
    sigmas: list[float],
    *,
    sigma_a_range: tuple[float, float],
    sigma_b_range: tuple[float, float],
    reactivity_fn: Callable[[list[float]], bool] | None,
) -> bool:
    if reactivity_fn is not None:
        return bool(reactivity_fn(sigmas))
    return check_reactive_sigma(
        sigmas,
        sigma_a_range[0],
        sigma_a_range[1],
        sigma_b_range[0],
        sigma_b_range[1],
    )


def _splice_path(prefix: TPSPath, suffix: TPSPath, shoot_index: int) -> TPSPath:
    k = int(shoot_index)
    trajectory = torch.cat([prefix.trajectory[:k], suffix.trajectory], dim=0)
    sigmas = torch.cat([prefix.sigmas[:k], suffix.sigmas], dim=0)
    return TPSPath(trajectory=trajectory, sigmas=sigmas)


def _record_step_diag(
    step_diag: dict[str, Any] | None,
    *,
    reject_reason: str,
    delta_u_kj_mol: float | None = None,
    u_old_kj_mol: float | None = None,
    u_new_kj_mol: float | None = None,
    clash_count: int | None = None,
) -> None:
    if step_diag is None:
        return
    step_diag["reject_reason"] = reject_reason
    if delta_u_kj_mol is not None:
        step_diag["delta_u_kj_mol"] = float(delta_u_kj_mol)
    if u_old_kj_mol is not None:
        step_diag["u_old_kj_mol"] = float(u_old_kj_mol)
    if u_new_kj_mol is not None:
        step_diag["u_new_kj_mol"] = float(u_new_kj_mol)
    if clash_count is not None:
        step_diag["clash_count"] = int(clash_count)


def _terminal_clash_count(terminal: torch.Tensor) -> int:
    from tps_cofolding.backends.boltz.cv_geometric import clash_count

    frame = terminal.detach()
    if frame.ndim == 3 and frame.shape[0] == 1:
        frame = frame.squeeze(0)
    shim = type("_CoordShim", (), {})()
    shim.coordinates = frame.cpu().numpy()
    return int(clash_count(shim).reshape(()).item())


def tps_step(
    kernel: TPSForwardKernel,
    current_path: TPSPath,
    opes_bias: EnhancedSamplingBias | None,
    cv_fn: Callable[[torch.Tensor], torch.Tensor] | None,
    *,
    shoot_index: int | None = None,
    basin_fn: Callable[[torch.Tensor], bool] | None = None,
    sigma_a_range: tuple[float, float] = _DEFAULT_SIGMA_A,
    sigma_b_range: tuple[float, float] = _DEFAULT_SIGMA_B,
    reactivity_fn: Callable[[list[float]], bool] | None = None,
    mc_step: int = 0,
    cv_committed: CVValue | None = None,
    rng: random.Random | None = None,
    current_sigmas: list[float] | None = None,
    sigmas_cache: list[list[float] | None] | None = None,
    pre_opes_update_callback: Callable[[TPSPath], None] | None = None,
    aux_bias: EnhancedSamplingBias | None = None,
    energy_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    kbt: float | None = None,
    step_diag: dict[str, Any] | None = None,
) -> tuple[TPSPath, bool, float, CVValue | None]:
    """One forward-shooting TPS step with optional bias terminal tilt.

    kMC semantics: ``mc_step`` is one proposal-move time tick regardless of
    whether the move is accepted. If a bias + ``cv_fn`` are given,
    ``opes_bias.update(...)`` is called exactly once per call, on the
    *committed* CV (the new state if accepted, the held old state if
    rejected) -- this is what lets a PLUMED-backed bias advance its own
    internal step/PACE counter in lockstep with proposal-move time. Pass the
    previous call's returned ``cv_committed`` back in as ``cv_committed`` to
    avoid recomputing ``cv_fn`` on the held (unchanged) state when rejecting.
    """
    L = current_path.n_steps
    rng = rng or random.Random()

    if shoot_index is None:
        if L == 0:
            k = 0
        elif L == 1:
            k = 1
        else:
            k = rng.randint(1, L - 1)
    else:
        k = int(shoot_index)

    use_bias = opes_bias is not None and cv_fn is not None
    cv_old: CVValue | None = cv_committed
    if use_bias and cv_old is None:
        cv_old = cv_fn(current_path.terminal)

    x_k = current_path.trajectory[k]
    suffix = kernel.generate_suffix(x_k, start_step=k)
    candidate = _splice_path(current_path, suffix, k)
    if current_sigmas is not None:
        candidate_sigmas = _splice_sigmas_list(current_sigmas, _sigmas_list(suffix), k)
    else:
        candidate_sigmas = _sigmas_list(candidate)

    if not _is_reactive(
        candidate_sigmas,
        sigma_a_range=sigma_a_range,
        sigma_b_range=sigma_b_range,
        reactivity_fn=reactivity_fn,
    ):
        if use_bias:
            opes_bias.update(cv_old, mc_step)
        _record_step_diag(step_diag, reject_reason="non_reactive")
        return current_path, False, float("-inf"), cv_old

    if basin_fn is not None and not basin_fn(candidate.terminal):
        if use_bias:
            opes_bias.update(cv_old, mc_step)
        _record_step_diag(
            step_diag,
            reject_reason="basin",
            clash_count=_terminal_clash_count(candidate.terminal),
        )
        return current_path, False, float("-inf"), cv_old

    log_ratio = 0.0
    cv_new: CVValue | None = None
    clash_new = _terminal_clash_count(candidate.terminal)
    delta_u: float | None = None
    u_old_val: float | None = None
    u_new_val: float | None = None
    if use_bias:
        cv_new = cv_fn(candidate.terminal)
        opes_factor = opes_bias.compute_acceptance_factor(cv_old, cv_new)
        if energy_fn is not None:
            if kbt is None or kbt <= 0:
                raise ValueError("energy_fn requires positive kbt for Boltzmann acceptance")
            u_old = energy_fn(current_path.terminal).reshape(())
            u_new = energy_fn(candidate.terminal).reshape(())
            u_old_val = float(u_old.detach().cpu().item())
            u_new_val = float(u_new.detach().cpu().item())
            delta_u = u_new_val - u_old_val
            energy_factor = torch.exp(-(u_new - u_old) / float(kbt))
            opes_factor = opes_factor * energy_factor
        if aux_bias is not None:
            if energy_fn is None:
                raise ValueError("aux_bias requires energy_fn for multithermal acceptance")
            e_old = energy_fn(current_path.terminal)
            e_new = energy_fn(candidate.terminal)
            opes_factor = opes_factor * aux_bias.compute_acceptance_factor(e_old, e_new)
        accepted, log_ratio = _metropolis_accept_from_factor(opes_factor, rng)
    elif energy_fn is not None:
        if kbt is None or kbt <= 0:
            raise ValueError("energy_fn requires positive kbt for Boltzmann acceptance")
        u_old = energy_fn(current_path.terminal).reshape(())
        u_new = energy_fn(candidate.terminal).reshape(())
        u_old_val = float(u_old.detach().cpu().item())
        u_new_val = float(u_new.detach().cpu().item())
        delta_u = u_new_val - u_old_val
        energy_factor = torch.exp(-(u_new - u_old) / float(kbt))
        accepted, log_ratio = _metropolis_accept_from_factor(energy_factor, rng)
    else:
        accepted = True

    _record_step_diag(
        step_diag,
        reject_reason="accept" if accepted else "metropolis",
        delta_u_kj_mol=delta_u,
        u_old_kj_mol=u_old_val,
        u_new_kj_mol=u_new_val,
        clash_count=clash_new,
    )

    result = candidate if accepted else current_path
    committed_cv = (cv_new if accepted else cv_old) if use_bias else None

    if accepted and pre_opes_update_callback is not None:
        pre_opes_update_callback(result)
    if use_bias:
        opes_bias.update(committed_cv, mc_step)
        if aux_bias is not None:
            if energy_fn is None:
                raise ValueError("aux_bias requires energy_fn for multithermal deposition")
            energy_cv = energy_fn(result.terminal)
            aux_bias.update(energy_cv, mc_step)

    if sigmas_cache is not None:
        sigmas_cache[0] = candidate_sigmas if accepted else current_sigmas
    return result, accepted, log_ratio, committed_cv


def run_tps(
    kernel: TPSForwardKernel,
    init_path: TPSPath | None = None,
    n_rounds: int = 1,
    *,
    opes_bias: EnhancedSamplingBias | None = None,
    cv_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    basin_fn: Callable[[torch.Tensor], bool] | None = None,
    sigma_a_range: tuple[float, float] = _DEFAULT_SIGMA_A,
    sigma_b_range: tuple[float, float] = _DEFAULT_SIGMA_B,
    reactivity_fn: Callable[[list[float]], bool] | None = None,
    reshuffle_prob: float = 0.20,
    log_path: Path | None = None,
    step_callback: Callable[[int, dict[str, Any]], None] | None = None,
    terminal_callback: Callable[[int, torch.Tensor, bool], None] | None = None,
    mc_step_start: int = 0,
    seed: int | None = None,
    rng: random.Random | None = None,
    energy_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    kbt: float | None = None,
) -> tuple[TPSPath, EnhancedSamplingBias | None, list[dict[str, Any]]]:
    """Run TPS+OPES for ``n_rounds`` MC steps."""
    if init_path is None:
        n_kernel_steps = getattr(kernel, "n_steps", None)
        logger.info(
            "TPS init path: generating full path (batch=1, n_sde_steps=%s, n_mc_rounds=%d)",
            n_kernel_steps,
            int(n_rounds),
        )
        init_t0 = time.perf_counter()
        init_path = kernel.generate_path(batch_size=1)
        logger.info(
            "TPS init path done in %.1f s (%d frames)",
            time.perf_counter() - init_t0,
            int(init_path.trajectory.shape[0]),
        )

    current_path = init_path
    stats: list[dict[str, Any]] = []
    log_fh = open(log_path, "a") if log_path is not None else None

    use_bias = opes_bias is not None and cv_fn is not None
    # Cache of the committed chain's CV on CPU/GPU (whichever device cv_fn
    # returns) so a rejected move can re-deposit the *held* state into the
    # bias without recomputing cv_fn (kMC tick: PLUMED still advances even
    # though the chain didn't move) -- see loop.py perf-syncs notes.
    cv_committed: CVValue | None = cv_fn(current_path.terminal) if use_bias else None
    rng = rng if rng is not None else random.Random(seed)
    sigmas_cache: list[list[float] | None] = [_sigmas_list(current_path)]

    try:
        for mc_step in range(mc_step_start + 1, mc_step_start + n_rounds + 1):
            step_t0 = time.perf_counter()
            do_reshuffle = reshuffle_prob > 0.0 and rng.random() < reshuffle_prob
            accepted = False
            log_ratio = 0.0
            move = "shoot"

            if do_reshuffle:
                move = "reshuffle"
                step_diag: dict[str, Any] = {}
                candidate = kernel.generate_path(batch_size=current_path.terminal.shape[0])
                candidate_sigmas = _sigmas_list(candidate)
                cv_new: CVValue | None = None
                if _is_reactive(
                    candidate_sigmas,
                    sigma_a_range=sigma_a_range,
                    sigma_b_range=sigma_b_range,
                    reactivity_fn=reactivity_fn,
                ):
                    if basin_fn is not None and not basin_fn(candidate.terminal):
                        accepted = False
                        log_ratio = float("-inf")
                        _record_step_diag(
                            step_diag,
                            reject_reason="basin",
                            clash_count=_terminal_clash_count(candidate.terminal),
                        )
                    elif use_bias:
                        cv_new = cv_fn(candidate.terminal)
                        opes_factor = opes_bias.compute_acceptance_factor(cv_committed, cv_new)
                        delta_u = None
                        u_old_val = None
                        u_new_val = None
                        if energy_fn is not None:
                            if kbt is None or kbt <= 0:
                                raise ValueError("energy_fn requires positive kbt")
                            u_old = energy_fn(current_path.terminal).reshape(())
                            u_new = energy_fn(candidate.terminal).reshape(())
                            u_old_val = float(u_old.detach().cpu().item())
                            u_new_val = float(u_new.detach().cpu().item())
                            delta_u = u_new_val - u_old_val
                            opes_factor = opes_factor * torch.exp(-(u_new - u_old) / float(kbt))
                        accepted, log_ratio = _metropolis_accept_from_factor(opes_factor, rng)
                        _record_step_diag(
                            step_diag,
                            reject_reason="accept" if accepted else "metropolis",
                            delta_u_kj_mol=delta_u,
                            u_old_kj_mol=u_old_val,
                            u_new_kj_mol=u_new_val,
                            clash_count=_terminal_clash_count(candidate.terminal),
                        )
                    elif energy_fn is not None:
                        if kbt is None or kbt <= 0:
                            raise ValueError("energy_fn requires positive kbt")
                        u_old = energy_fn(current_path.terminal).reshape(())
                        u_new = energy_fn(candidate.terminal).reshape(())
                        u_old_val = float(u_old.detach().cpu().item())
                        u_new_val = float(u_new.detach().cpu().item())
                        delta_u = u_new_val - u_old_val
                        energy_factor = torch.exp(-(u_new - u_old) / float(kbt))
                        accepted, log_ratio = _metropolis_accept_from_factor(energy_factor, rng)
                        _record_step_diag(
                            step_diag,
                            reject_reason="accept" if accepted else "metropolis",
                            delta_u_kj_mol=delta_u,
                            u_old_kj_mol=u_old_val,
                            u_new_kj_mol=u_new_val,
                            clash_count=_terminal_clash_count(candidate.terminal),
                        )
                    else:
                        accepted = True
                        log_ratio = 0.0
                        _record_step_diag(
                            step_diag,
                            reject_reason="accept",
                            clash_count=_terminal_clash_count(candidate.terminal),
                        )
                    if accepted:
                        current_path = candidate
                        sigmas_cache[0] = candidate_sigmas
                        if terminal_callback is not None:
                            terminal_callback(mc_step, current_path.terminal, True)
                else:
                    accepted = False
                    log_ratio = float("-inf")
                    _record_step_diag(step_diag, reject_reason="non_reactive")

                if use_bias:
                    cv_committed = cv_new if accepted else cv_committed
                    opes_bias.update(cv_committed, mc_step)
            else:
                step_diag = {}
                def _pre_update(path: TPSPath) -> None:
                    if terminal_callback is not None:
                        terminal_callback(mc_step, path.terminal, True)

                current_path, accepted, log_ratio, cv_committed = tps_step(
                    kernel,
                    current_path,
                    opes_bias,
                    cv_fn,
                    basin_fn=basin_fn,
                    sigma_a_range=sigma_a_range,
                    sigma_b_range=sigma_b_range,
                    reactivity_fn=reactivity_fn,
                    mc_step=mc_step,
                    cv_committed=cv_committed,
                    rng=rng,
                    current_sigmas=sigmas_cache[0],
                    sigmas_cache=sigmas_cache,
                    pre_opes_update_callback=_pre_update,
                    energy_fn=energy_fn,
                    kbt=kbt,
                    step_diag=step_diag,
                )

            elapsed_s = time.perf_counter() - step_t0
            entry: dict[str, Any] = {
                "step": mc_step,
                "accepted": accepted,
                "move": move,
                "log_ratio": log_ratio,
                "elapsed_s": round(elapsed_s, 3),
            }
            if step_diag:
                for key in (
                    "reject_reason",
                    "delta_u_kj_mol",
                    "u_old_kj_mol",
                    "u_new_kj_mol",
                    "clash_count",
                ):
                    if key in step_diag:
                        entry[key] = step_diag[key]
            if opes_bias is not None:
                entry["n_kernels"] = int(getattr(opes_bias, "n_kernels", 0))
            stats.append(entry)

            if mc_step <= 3 or mc_step % 10 == 0 or accepted:
                logger.info(
                    "TPS MC step %d: move=%s accepted=%s elapsed=%.1fs log_ratio=%.3f",
                    mc_step,
                    move,
                    accepted,
                    elapsed_s,
                    log_ratio,
                )

            if step_callback is not None:
                step_callback(mc_step, entry)
            if log_fh is not None:
                log_fh.write(json.dumps(entry) + "\n")
                log_fh.flush()
    finally:
        if log_fh is not None:
            log_fh.close()

    return current_path, opes_bias, stats
