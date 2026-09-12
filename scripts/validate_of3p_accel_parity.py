#!/usr/bin/env python3
"""Numerical parity and speed for the OF3p denoiser acceleration levers.

Loads one real OF3p trunk and A/Bs the denoiser across eager fp32, compiled
fp32, and compiled bf16 on identical inputs. Parity is the gate: compile must
be bit-comparable within float32 rounding, and bf16 is only acceptable if the
*score* it induces stays close enough that the reweighting statistics do not
move (``docs/oneopes_gpu_profile.md`` set the same bar for Boltz).

Reports the score error rather than only the denoiser error, because the
reverse-SDE step uses ``s = (D(x) - x) / sigma^2``: at small sigma a modest
absolute error in ``D`` is amplified into the drift. For the same reason the
comparison sweeps sigmas across the whole schedule instead of probing only the
first one -- OF3p spans 12.9 log units of sigma, and a dtype that is invisible
at sigma 2560 can still move the drift near sigma 0.006.

Run with::

    pixi run -e of3p python scripts/validate_of3p_accel_parity.py \
        --query data/of3p_queries/confornets/TM_0287v2.json --batch 4

Never run this while another job needs the whole GPU; it allocates a real
trunk. Use ``--max-free-frac`` to bound how much of the free VRAM it may take.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger("validate_of3p_accel")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--query",
        default="data/of3p_queries/confornets/TM_0287v2.json",
        help="OF3p query JSON (default: the TM_0287v2 transfer-ladder target)",
    )
    p.add_argument("--checkpoint", default=None, help="OF3p checkpoint (default: cache)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch", type=int, default=4, help="walkers per denoiser call")
    p.add_argument("--steps", type=int, default=200, help="SDE steps for the schedule")
    p.add_argument("--recycles", type=int, default=3)
    p.add_argument(
        "--repeats", type=int, default=6, help="timed calls per arm (after warmup)",
    )
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument(
        "--compile-mode", default="reduce-overhead", help="torch.compile mode",
    )
    p.add_argument(
        "--batch-pad", type=int, default=None, help="pad the sample axis to this size",
    )
    p.add_argument(
        "--score-rtol",
        type=float,
        default=2.0e-2,
        help="max relative score error accepted for bf16 (default 2%%)",
    )
    p.add_argument(
        "--n-sigma-probes",
        type=int,
        default=6,
        help="sigmas sampled log-uniformly across the schedule (default 6)",
    )
    p.add_argument("--report", default=None, help="write the JSON report here")
    p.add_argument(
        "--max-free-frac",
        type=float,
        default=0.85,
        help="abort if the trunk would exceed this fraction of free VRAM",
    )
    return p.parse_args(argv)


def _relative_error(got: torch.Tensor, ref: torch.Tensor) -> float:
    """``||got - ref|| / ||ref||`` in float64, for a scale-free comparison."""
    a = got.to(dtype=torch.float64)
    b = ref.to(dtype=torch.float64)
    denominator = float(b.norm())
    if denominator == 0.0:
        return float((a - b).norm())
    return float((a - b).norm() / denominator)


def _score_from_denoised(
    denoised: torch.Tensor, x: torch.Tensor, sigma: float,
) -> torch.Tensor:
    """VE score ``(D(x) - x) / sigma^2``, the quantity the SDE actually uses."""
    return (denoised.to(torch.float64) - x.to(torch.float64)) / (sigma * sigma)


def _time_arm(
    call: Any, x: torch.Tensor, sigma: float, *, warmup: int, repeats: int,
) -> tuple[torch.Tensor, float]:
    """Return the last output and the mean wall time per call, in ms."""
    with torch.no_grad():
        for _ in range(warmup):
            out = call(x, sigma)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(repeats):
            out = call(x, sigma)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) / max(repeats, 1)
    return out, elapsed * 1.0e3


def _sigma_probes(schedule: torch.Tensor, n_probes: int) -> list[float]:
    """Sigmas spread log-uniformly over the schedule, coarse and fine ends kept.

    The final schedule entry is exactly 0 (the AF3 convention) and carries no
    denoiser call, so it is excluded.
    """
    positive = [float(s) for s in schedule.tolist() if float(s) > 0.0]
    if not positive:
        raise ValueError("schedule has no positive sigma")
    n = max(1, int(n_probes))
    if n >= len(positive):
        return positive
    lo, hi = math.log(min(positive)), math.log(max(positive))
    targets = [math.exp(hi + (lo - hi) * i / (n - 1)) for i in range(n)] if n > 1 else [hi]
    picks: list[float] = []
    for target in targets:
        nearest = min(positive, key=lambda s: abs(math.log(s) - math.log(target)))
        if nearest not in picks:
            picks.append(nearest)
    return picks


def _probe_arm(
    call: Any,
    core: Any,
    sigmas: list[float],
    batch: int,
    *,
    warmup: int,
    repeats: int,
    reference: dict[float, torch.Tensor] | None,
) -> tuple[dict[float, torch.Tensor], dict[str, Any]]:
    """Run one accel configuration over every probe sigma.

    Coordinates are drawn per sigma at that sigma's own scale, so the denoiser
    sees a physically plausible state rather than schedule-head noise rescaled.
    The draws are reproducible across arms because the generator is reseeded
    from the sigma index, which is what makes the arm-to-arm error meaningful.

    Returns the per-sigma outputs and a summary carrying the worst-case score
    error over the sweep -- the worst sigma is the one that gates, not the mean.
    """
    outputs: dict[float, torch.Tensor] = {}
    per_sigma: list[dict[str, Any]] = []
    times: list[float] = []
    for idx, sigma in enumerate(sigmas):
        generator = torch.Generator(device="cpu").manual_seed(20260911 + idx)
        x = (
            torch.randn(
                batch,
                int(core.conditioning.n_atoms),
                3,
                generator=generator,
                dtype=torch.float32,
            ).to(core.device)
            * sigma
        )
        out, ms = _time_arm(call, x, sigma, warmup=warmup, repeats=repeats)
        outputs[sigma] = out.detach().clone()
        times.append(ms)
        row: dict[str, Any] = {"sigma": sigma, "ms_per_call": ms}
        if reference is not None:
            ref = reference[sigma]
            row["denoised_rel_err"] = _relative_error(out, ref)
            row["score_rel_err"] = _relative_error(
                _score_from_denoised(out, x, sigma),
                _score_from_denoised(ref, x, sigma),
            )
        per_sigma.append(row)
    summary: dict[str, Any] = {
        "ms_per_call": sum(times) / len(times),
        "per_sigma": per_sigma,
    }
    if reference is not None:
        summary["max_score_rel_err"] = max(r["score_rel_err"] for r in per_sigma)
        summary["max_denoised_rel_err"] = max(r["denoised_rel_err"] for r in per_sigma)
        summary["worst_sigma"] = max(
            per_sigma, key=lambda r: r["score_rel_err"],
        )["sigma"]
    return outputs, summary


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if not torch.cuda.is_available():
        logger.error("this probe needs a CUDA device")
        return 2
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    free_before, total = torch.cuda.mem_get_info()
    logger.info(
        "GPU free %.1f GiB of %.1f GiB before load",
        free_before / 2**30,
        total / 2**30,
    )

    from tps_cofolding.backends.cache_paths import default_of3p_checkpoint
    from tps_cofolding.backends.of3p.denoiser_accel import OF3pAccelConfig
    from tps_cofolding.backends.of3p.session import build_of3p_session
    from tps_cofolding.backends.boltz import compile_diagnostics as diag

    checkpoint = Path(args.checkpoint) if args.checkpoint else default_of3p_checkpoint()
    session = build_of3p_session(
        Path(args.query),
        checkpoint=checkpoint,
        device=str(device),
        num_sampling_steps=int(args.steps),
        multiplicity=int(args.batch),
        cfg={
            "use_reverse_sde": True,
            "num_recycles": int(args.recycles),
            # Start eager; the arms below toggle the levers on this one trunk.
            "accel_config": OF3pAccelConfig(compile_batch_pad=args.batch_pad),
        },
    )
    core = session.bundle.core if hasattr(session, "bundle") else session.core
    accel = getattr(core.denoise_net, "accel", None)
    if accel is None:
        logger.error(
            "denoise_net has no .accel hook; OF3p trunk is not the accelerated path",
        )
        return 2

    free_after, _ = torch.cuda.mem_get_info()
    used = (free_before - free_after) / 2**30
    logger.info("trunk resident: %.2f GiB", used)
    if used > args.max_free_frac * (free_before / 2**30):
        logger.error("trunk exceeded --max-free-frac of free VRAM; aborting")
        return 2

    core.build_schedule()
    sigmas = _sigma_probes(core._schedule, int(args.n_sigma_probes))  # noqa: SLF001
    logger.info(
        "probing %d sigma(s) from %.4g down to %.4g",
        len(sigmas),
        sigmas[0],
        sigmas[-1],
    )

    def _call(x_in: torch.Tensor, sigma_in: float) -> torch.Tensor:
        return core.call_denoiser(x_in, sigma_in)

    def _run(name: str, reference: dict[float, torch.Tensor] | None) -> tuple[
        dict[float, torch.Tensor], dict[str, Any],
    ]:
        outputs, summary = _probe_arm(
            _call,
            core,
            sigmas,
            int(args.batch),
            warmup=max(args.warmup, 3),
            repeats=int(args.repeats),
            reference=reference,
        )
        logger.info(
            "%s: %.1f ms/call%s",
            name,
            summary["ms_per_call"],
            (
                ""
                if reference is None
                else " (max score rel err %.3g at sigma %.4g)"
                % (summary["max_score_rel_err"], summary["worst_sigma"])
            ),
        )
        return outputs, summary

    arms: dict[str, dict[str, Any]] = {}

    # --- eager fp32: the reference -----------------------------------------
    accel.set_compile(enabled=False)
    accel.set_inference_dtype(None)
    reference, arms["eager_fp32"] = _run("eager fp32", None)
    ms_eager = arms["eager_fp32"]["ms_per_call"]

    # --- compiled fp32 -----------------------------------------------------
    graphs_before = diag.cudagraphs_recorded()
    accel.set_compile(enabled=True, mode=args.compile_mode)
    _, arms["compiled_fp32"] = _run("compiled fp32", reference)
    arms["compiled_fp32"]["cudagraphs_recorded_delta"] = (
        diag.cudagraphs_recorded() - graphs_before
    )

    # --- compiled bf16 -----------------------------------------------------
    accel.set_inference_dtype(torch.bfloat16)
    accel.set_compile(enabled=True, mode=args.compile_mode)
    _, arms["compiled_bf16"] = _run("compiled bf16", reference)

    for name in ("compiled_fp32", "compiled_bf16"):
        ms = arms[name]["ms_per_call"]
        arms[name]["speedup_vs_eager"] = ms_eager / ms if ms else float("nan")

    report = {
        "query": str(args.query),
        "batch": int(args.batch),
        "n_atoms": int(core.conditioning.n_atoms),
        "sigmas_probed": sigmas,
        "compile_mode": args.compile_mode,
        "batch_pad": args.batch_pad,
        "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30,
        "arms": arms,
        "compile_status": diag.compile_status(accel),
    }

    # Gates on the WORST sigma, not the mean: the drift error at the fine end
    # is what would move the sampled ensemble. Compile must be numerically
    # invisible; bf16 gets a stated budget.
    compiled_ok = arms["compiled_fp32"]["max_score_rel_err"] < 1.0e-4
    bf16_ok = arms["compiled_bf16"]["max_score_rel_err"] < float(args.score_rtol)
    report["compiled_fp32_parity_ok"] = bool(compiled_ok)
    report["compiled_bf16_parity_ok"] = bool(bf16_ok)

    if args.report:
        out_path = Path(args.report)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        logger.info("wrote %s", out_path)
    print(json.dumps(report, indent=2))

    if not compiled_ok:
        logger.error(
            "compiled fp32 changed the score beyond float32 rounding "
            "(max %.3g at sigma %.4g)",
            arms["compiled_fp32"]["max_score_rel_err"],
            arms["compiled_fp32"]["worst_sigma"],
        )
        return 1
    if not bf16_ok:
        logger.warning(
            "bf16 score error %.3g at sigma %.4g exceeds --score-rtol %.3g; "
            "do not enable bf16",
            arms["compiled_bf16"]["max_score_rel_err"],
            arms["compiled_bf16"]["worst_sigma"],
            args.score_rtol,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
