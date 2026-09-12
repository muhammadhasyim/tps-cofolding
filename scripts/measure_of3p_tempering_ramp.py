#!/usr/bin/env python3
"""Measure, then retune, the OF3p score-tempering ramp on a real target.

The ramp ``c(sigma)`` was tuned on Boltz, which spans 3.44 log-sigma units. OF3p
spans 12.72, and there the inherited ``power=2`` leaves ``c`` below 0.1 for the
first half of the trajectory. Since a score rung's cost is
``0.5 (dgamma)^2 Q`` with ``Q = sum_k c_k^2 G_k`` and ``G_k = h_k |s_k|^2``, a
suppressed ramp collapses ``Q``, every neighbour swap is accepted for free, and
the ladder stops being a ladder.

Three modes:

``measure``
    One ``gamma = 1`` rollout under ``power=0``. At ``gamma = 1`` the drift shift
    ``(gamma - 1) c h s`` is identically zero, so the trajectory does not depend
    on the ramp and the recorded ``step_score_quadratic`` is the bare geometry
    ``G_k``. This single rollout prices every candidate profile.

``report``
    Sweep ramp profiles against the stored geometry and print the three P3 gate
    criteria for each: bulk coverage of ``c``, per-rung KL, and swap acceptance.

``verify``
    Take one chosen profile and roll out at both ends of the resulting ladder, so
    the acceptance claim covers the *whole* ladder rather than only the cold end.
    ``Q`` is re-measured at the hot rung because a hot walker visits a different
    region and need not share the cold rung's geometry.

Run under the OF3p environment::

    pixi run -e of3p python scripts/measure_of3p_tempering_ramp.py measure \
        --query data/of3p_queries/confornets/PF0708.json --n-walkers 8
    pixi run python scripts/measure_of3p_tempering_ramp.py report

``report`` needs no GPU and no model. Only ``measure`` and ``verify`` load a trunk.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any

import torch

from tps_cofolding.evaluation.tps.tempering_ramp import (
    USABLE_ACCEPTANCE_BAND,
    RampProfile,
    effective_step_count,
    is_usable_acceptance,
    ladder_diagnostics,
    quadratic_for_ramp,
    ramp_coverage,
)

logger = logging.getLogger("of3p_ramp")

DEFAULT_GEOMETRY = Path("outputs/profile/of3p_ramp/pf0708_geometry.json")

#: Hot end of the ConforNet ablation ladder, which is the ladder this gate
#: governs: 139 rungs and 148 walkers over score_scale 1.0 down to 0.60, so
#: Delta_gamma = 0.002899. The Boltz per_group composites (mek1, 1a9u) stop at
#: 0.70 and are a different backend with a different sigma span, so they are the
#: wrong reference here even though they share the rung count.
DEFAULT_GAMMA_HOT = 0.6


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("mode", choices=("measure", "report", "verify"))
    p.add_argument(
        "--query",
        default="data/of3p_queries/confornets/PF0708.json",
        help="OF3p query JSON (default: PF0708, the ramp gate's target)",
    )
    p.add_argument(
        "--model-id",
        default="of3p_confornet_pf0708",
        help="registered model supplying the ConforNet adapter",
    )
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--n-steps", type=int, default=200)
    p.add_argument("--n-walkers", type=int, default=8)
    p.add_argument("--recycles", type=int, default=3)
    p.add_argument("--seed", type=int, default=20260911)
    p.add_argument("--geometry", default=str(DEFAULT_GEOMETRY))
    p.add_argument(
        "--gamma-hot",
        type=float,
        default=DEFAULT_GAMMA_HOT,
        help="hot end of the ladder the gate is evaluated against",
    )
    p.add_argument(
        "--n-rungs",
        type=int,
        default=139,
        help="rung count used for the verify-mode ladder",
    )
    p.add_argument("--power", type=float, default=2.0, help="verify: ramp exponent")
    p.add_argument(
        "--sigma-max", type=float, default=None, help="verify: ramp ceiling",
    )
    p.add_argument(
        "--tempering-sigma-min", type=float, default=None, help="verify: ramp floor",
    )
    p.add_argument("--report-json", default=None)
    return p.parse_args(argv)


# --- model plumbing -----------------------------------------------------------


def _build_kernel(args: argparse.Namespace, *, schedule_power: float) -> Any:
    """Load one real OF3p trunk and wrap it in the production kernel."""
    from tps_cofolding.backends.cache_paths import default_of3p_checkpoint
    from tps_cofolding.backends.factory import build_tps_kernel_from_session
    from tps_cofolding.backends.of3p.denoiser_accel import OF3pAccelConfig
    from tps_cofolding.backends.of3p.session import build_of3p_session
    from tps_cofolding.config.model_registry import get_model

    confornet_ckpt = None
    if args.model_id and args.model_id != "of3p":
        confornet_ckpt = get_model(args.model_id).confornet_ckpt
        if confornet_ckpt is None:
            raise ValueError(f"model {args.model_id!r} carries no ConforNet adapter")
        confornet_ckpt = str(confornet_ckpt)

    checkpoint = (
        Path(args.checkpoint) if args.checkpoint else default_of3p_checkpoint()
    )
    session = build_of3p_session(
        Path(args.query),
        checkpoint=checkpoint,
        device=str(args.device),
        num_sampling_steps=int(args.n_steps),
        multiplicity=int(args.n_walkers),
        cfg={
            "use_reverse_sde": True,
            "num_recycles": int(args.recycles),
            "confornet_ckpt": confornet_ckpt,
            "accel_config": OF3pAccelConfig(),
        },
    )
    # No CV is evaluated anywhere in this script -- only the score statistics
    # (L, Q, E, D), which live in the backend's own atom order. Skipping the
    # Boltz layout remap is therefore not a shortcut around the CV-corruption
    # guard; there are no CVs for it to corrupt.
    kernel = build_tps_kernel_from_session(
        session, "of3p", n_sde_steps=int(args.n_steps), require_layout=False,
    )
    for target in (kernel, getattr(kernel, "inner", None)):
        if target is None:
            continue
        if hasattr(target, "_schedule_power"):
            target._schedule_power = float(schedule_power)
        if hasattr(target, "_sigma_tempering_max"):
            target._sigma_tempering_max = args.sigma_max
        if hasattr(target, "_sigma_tempering_min"):
            target._sigma_tempering_min = args.tempering_sigma_min
    return kernel


def _rollout_quadratic(
    kernel: Any, *, n_walkers: int, score_scale: float, seed: int,
) -> tuple[list[float], list[float]]:
    """Return per-step mean ``Q_k`` over walkers, plus the sigma ladder.

    Averaging over walkers is the right reduction here: ``Q`` is a per-path sum,
    and the ladder is sized against a typical path rather than an extreme one.
    """
    torch.manual_seed(int(seed))
    with torch.no_grad():
        path = kernel.generate_path(
            batch_size=int(n_walkers), score_scale=float(score_scale),
        )
    quadratic = path.step_score_quadratic
    if quadratic is None:
        raise RuntimeError("kernel recorded no step_score_quadratic")
    per_step = quadratic.to(dtype=torch.float64)
    if per_step.ndim == 2:
        per_step = per_step.mean(dim=1)
    sigmas = [float(s) for s in path.sigmas.tolist()]
    return [float(v) for v in per_step.tolist()], sigmas


# --- modes --------------------------------------------------------------------


def run_measure(args: argparse.Namespace) -> int:
    """Record the ramp-free geometry ``G_k`` from one ``gamma = 1`` rollout."""
    # power=0 saturates c at 1 over the whole interior, so the recorded
    # step_score_quadratic IS the geometry. Step 0 sits at the schedule top where
    # c is 0 under every admissible profile, so its zero entry is exact, not lost.
    kernel = _build_kernel(args, schedule_power=0.0)
    geometry, sigmas = _rollout_quadratic(
        kernel,
        n_walkers=int(args.n_walkers),
        score_scale=1.0,
        seed=int(args.seed),
    )
    payload = {
        "query": str(args.query),
        "model_id": str(args.model_id),
        "n_steps": int(args.n_steps),
        "n_walkers": int(args.n_walkers),
        "seed": int(args.seed),
        "sigmas": sigmas,
        "step_geometry": geometry,
        "geometry_sum": sum(geometry),
    }
    out = Path(args.geometry)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info(
        "wrote %s: %d transitions, sum G = %.6g, sigma %.4g -> %.6g",
        out,
        len(geometry),
        payload["geometry_sum"],
        sigmas[0],
        min(s for s in sigmas if s > 0.0),
    )
    return 0


def _candidate_profiles() -> list[RampProfile]:
    powers = (0.25, 0.5, 1.0, 2.0)
    # 16.0 is OF3p's ``sigma_data``, i.e. full tempering once the noise drops
    # below the natural coordinate scale; 160.0 is the AF3 ``s_max``, which
    # leaves the ramp spanning 2.77 log-sigma units, close to the 3.44 the
    # exponent was originally tuned against on Boltz.
    floors = (None, 0.1, 1.0, 4.0, 16.0, 64.0, 160.0)
    ceilings = (None, 160.0)
    return [
        RampProfile(power=power, sigma_max=ceiling, sigma_min=floor)
        for ceiling in ceilings
        for power in powers
        for floor in floors
    ]


def _evaluate(
    profile: RampProfile,
    sigmas: list[float],
    geometry: list[float],
    *,
    gamma_hot: float,
    n_rungs: int,
) -> dict[str, Any]:
    coverage = ramp_coverage(sigmas, profile)
    quadratic = quadratic_for_ramp(geometry, sigmas, profile)
    ramp = profile.values(sigmas)
    n_eff = effective_step_count(
        [c * c * g for c, g in zip(ramp, geometry)],
    )
    diag = ladder_diagnostics(
        quadratic=quadratic, n_rungs=n_rungs, gamma_hot=gamma_hot,
    )
    # The gamma span 139 rungs would need to hold one nat per rung. A span above
    # 1 is unreachable: gamma_hot would have to go non-positive, which reverses
    # the drift rather than weakening it.
    span_at_one_nat = (
        (n_rungs - 1) * math.sqrt(2.0 / quadratic) if quadratic > 0.0 else math.inf
    )
    return {
        "power": profile.power,
        "sigma_max": profile.sigma_max,
        "sigma_min": profile.sigma_min,
        "mean_c": coverage.mean_c,
        "fraction_above_tenth": coverage.fraction_above_tenth,
        "fraction_above_half": coverage.fraction_above_half,
        "first_step_above_tenth": coverage.first_step_above_tenth,
        "quadratic": quadratic,
        "n_eff_steps": n_eff,
        "per_rung_kl": diag.per_rung_kl,
        "swap_acceptance": diag.swap_acceptance,
        "span_at_one_nat": span_at_one_nat,
        "coverage_ok": coverage.fraction_above_tenth >= 0.5,
        "acceptance_ok": is_usable_acceptance(diag.swap_acceptance),
        "concentration_ok": n_eff >= MIN_EFFECTIVE_STEPS,
        "span_reachable": span_at_one_nat <= 1.0,
    }


#: Quarter-nat tolerance around the one-nat-per-rung budget that
#: :mod:`~tps_cofolding.evaluation.tps.tempering_ladder` documents as the target.
KL_TOLERANCE = 0.25

#: Fewest steps that may carry the drift statistic. Below this the ramp has
#: become a step function, Q is concentrated in a handful of transitions, and
#: the central-limit argument behind the acceptance model no longer holds.
MIN_EFFECTIVE_STEPS = 40.0


def _clears_gate(row: dict[str, Any]) -> bool:
    """All three P3 criteria, plus the validity check on the acceptance model."""
    return bool(
        row["coverage_ok"] and row["acceptance_ok"] and row["concentration_ok"],
    )


def _recommend(passing: list[dict[str, Any]]) -> dict[str, Any]:
    """Pick the smallest change to the inherited ramp that clears the gate.

    Many profiles satisfy all three criteria, so a further principle is needed.
    The inherited exponent encodes a deliberate design choice -- roll tempering
    off steeply where the noise is largest -- and it is not what broke on this
    backend. What broke is that the ramp *floor* was pinned to the schedule's own
    bottom, which on OF3p is 0.0077, stretching the ramp over 12.7 log units.

    So the exponent is preserved where possible and the floor does the work.
    Within the steepest surviving exponent the tie-break depends on whether the
    one-nat-per-rung budget is even reachable: ``Q`` is bounded above by
    ``sum_k G_k``, so at a dense ladder the whole family can sit below one nat.
    When that happens acceptance is not the binding criterion and the most
    distinct rungs -- the largest per-rung KL -- is the right choice; otherwise
    the floor landing nearest one nat is.
    """
    near_target = [
        row for row in passing if abs(row["per_rung_kl"] - 1.0) <= KL_TOLERANCE
    ]
    reachable = bool(near_target)
    pool = near_target or passing
    steepest = max(row["power"] for row in pool)
    candidates = [row for row in pool if row["power"] == steepest]
    if reachable:
        return min(candidates, key=lambda row: abs(row["per_rung_kl"] - 1.0))
    return max(candidates, key=lambda row: row["per_rung_kl"])


def run_report(args: argparse.Namespace) -> int:
    """Price every candidate profile against the stored geometry."""
    path = Path(args.geometry)
    if not path.is_file():
        logger.error("no geometry at %s; run `measure` first", path)
        return 2
    payload = json.loads(path.read_text(encoding="utf-8"))
    sigmas = [float(s) for s in payload["sigmas"]]
    geometry = [float(g) for g in payload["step_geometry"]]

    rows = []
    for profile in _candidate_profiles():
        try:
            rows.append(
                _evaluate(
                    profile,
                    sigmas,
                    geometry,
                    gamma_hot=float(args.gamma_hot),
                    n_rungs=int(args.n_rungs),
                ),
            )
        except ValueError as exc:
            # The grid crosses the ceiling and floor axes independently, so some
            # combinations leave no sigma range for the ramp to cover.
            logger.debug("skipping %r: %s", profile, exc)

    print(
        f"\nPF0708 tempering ramp, {len(geometry)} transitions, "
        f"sigma {sigmas[0]:.4g} -> {min(s for s in sigmas if s > 0):.6g}",
    )
    print(
        f"ladder: {args.n_rungs} rungs over gamma [{args.gamma_hot:g}, 1], "
        f"usable acceptance {USABLE_ACCEPTANCE_BAND[0]:g}-{USABLE_ACCEPTANCE_BAND[1]:g}\n",
    )
    header = (
        f"{'power':>6} {'ceil':>7} {'floor':>7} {'mean c':>7} {'f(c>.1)':>8} "
        f"{'1st>.1':>7} {'Q':>11} {'n_eff':>7} {'KL/rung':>9} {'accept':>7} {'gate':>6}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        verdict = "PASS" if _clears_gate(row) else ""
        print(
            f"{row['power']:6.2f} "
            f"{'-' if row['sigma_max'] is None else format(row['sigma_max'], '.4g'):>7} "
            f"{'-' if row['sigma_min'] is None else format(row['sigma_min'], '.4g'):>7} "
            f"{row['mean_c']:7.4f} {row['fraction_above_tenth']:8.3f} "
            f"{row['first_step_above_tenth']:7d} {row['quadratic']:11.4g} "
            f"{row['n_eff_steps']:7.1f} {row['per_rung_kl']:9.4g} "
            f"{row['swap_acceptance']:7.4f} {verdict:>6}",
        )

    passing = [r for r in rows if _clears_gate(r)]
    print()
    if not passing:
        logger.error(
            "no candidate profile satisfies both bulk coverage and a usable "
            "acceptance at %d rungs over gamma [%g, 1]",
            args.n_rungs,
            args.gamma_hot,
        )
    else:
        best = _recommend(passing)
        print(
            "recommended: schedule_power=%g, tempering_sigma_min=%s, sigma_max=%s\n"
            "  mean c %.4f over %.0f%% of the trajectory, Q %.4g, "
            "KL/rung %.3g, acceptance %.3f"
            % (
                best["power"],
                best["sigma_min"],
                best["sigma_max"],
                best["mean_c"],
                100.0 * best["fraction_above_tenth"],
                best["quadratic"],
                best["per_rung_kl"],
                best["swap_acceptance"],
            ),
        )

    if args.report_json:
        out = Path(args.report_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "geometry": str(path),
                    "n_rungs": int(args.n_rungs),
                    "gamma_hot": float(args.gamma_hot),
                    "rows": rows,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        logger.info("wrote %s", out)
    return 0 if passing else 1


def run_verify(args: argparse.Namespace) -> int:
    """Check acceptance at both ends of the ladder under one chosen profile."""
    profile = RampProfile(
        power=float(args.power),
        sigma_max=args.sigma_max,
        sigma_min=args.tempering_sigma_min,
    )
    kernel = _build_kernel(args, schedule_power=float(args.power))
    diag_cold = None
    ends: dict[str, Any] = {}

    # The cold rung first: gamma=1 is the base law, so its Q also fixes the
    # spacing the whole ladder is built on.
    cold_steps, sigmas = _rollout_quadratic(
        kernel, n_walkers=int(args.n_walkers), score_scale=1.0, seed=int(args.seed),
    )
    quadratic_cold = sum(cold_steps)
    diag_cold = ladder_diagnostics(
        quadratic=quadratic_cold,
        n_rungs=int(args.n_rungs),
        gamma_hot=float(args.gamma_hot),
    )
    ends["cold"] = {
        "score_scale": 1.0,
        "quadratic": quadratic_cold,
        "per_rung_kl": diag_cold.per_rung_kl,
        "swap_acceptance": diag_cold.swap_acceptance,
    }

    hot_steps, _ = _rollout_quadratic(
        kernel,
        n_walkers=int(args.n_walkers),
        score_scale=float(args.gamma_hot),
        seed=int(args.seed) + 1,
    )
    quadratic_hot = sum(hot_steps)
    diag_hot = ladder_diagnostics(
        quadratic=quadratic_hot,
        n_rungs=int(args.n_rungs),
        gamma_hot=float(args.gamma_hot),
    )
    ends["hot"] = {
        "score_scale": float(args.gamma_hot),
        "quadratic": quadratic_hot,
        "per_rung_kl": diag_hot.per_rung_kl,
        "swap_acceptance": diag_hot.swap_acceptance,
    }

    coverage = ramp_coverage(sigmas, profile)
    # Measured on the live cold rung's own per-step statistic, so this is the
    # concentration the acceptance model actually rests on, not a prediction.
    n_eff = effective_step_count(cold_steps)
    both_usable = is_usable_acceptance(
        diag_cold.swap_acceptance,
    ) and is_usable_acceptance(diag_hot.swap_acceptance)
    report = {
        "query": str(args.query),
        "model_id": str(args.model_id),
        "profile": {
            "schedule_power": profile.power,
            "sigma_max": profile.sigma_max,
            "tempering_sigma_min": profile.sigma_min,
        },
        "n_rungs": int(args.n_rungs),
        "gamma_hot": float(args.gamma_hot),
        "coverage": {
            "mean_c": coverage.mean_c,
            "fraction_above_tenth": coverage.fraction_above_tenth,
            "fraction_above_half": coverage.fraction_above_half,
            "first_step_above_tenth": coverage.first_step_above_tenth,
        },
        "ends": ends,
        "n_eff_steps": n_eff,
        "quadratic_ratio_hot_over_cold": (
            quadratic_hot / quadratic_cold if quadratic_cold else float("nan")
        ),
        "coverage_ok": coverage.fraction_above_tenth >= 0.5,
        "acceptance_ok_both_ends": bool(both_usable),
        "concentration_ok": n_eff >= MIN_EFFECTIVE_STEPS,
    }
    print(json.dumps(report, indent=2))
    if args.report_json:
        out = Path(args.report_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        logger.info("wrote %s", out)

    if not report["coverage_ok"]:
        logger.error(
            "effective c is negligible over the bulk: only %.0f%% of steps reach 0.1",
            100.0 * coverage.fraction_above_tenth,
        )
        return 1
    if not both_usable:
        logger.error(
            "acceptance leaves the usable band across the ladder: cold %.3f, hot %.3f",
            diag_cold.swap_acceptance,
            diag_hot.swap_acceptance,
        )
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.mode == "measure":
        return run_measure(args)
    if args.mode == "report":
        return run_report(args)
    return run_verify(args)


if __name__ == "__main__":
    raise SystemExit(main())
