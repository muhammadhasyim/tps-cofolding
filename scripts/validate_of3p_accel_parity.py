#!/usr/bin/env python3
"""Numerical parity and speed for the OF3p denoiser acceleration levers.

Loads one real OF3p trunk and A/Bs the denoiser on identical inputs. The
reference arm is the pre-fix call layout (``legacy_wide_fp32``: trunk
conditioning and batch expanded to every walker, eager float32). The other
arms, selectable with ``--arms``:

* ``width1_fp32`` -- trunk tensors at sample width 1, uncached;
* ``cached_fp32`` -- per-trunk conditioning cache
  (:mod:`tps_cofolding.backends.of3p.diffusion_cache`);
* ``cached_tf32`` -- the cache plus TF32 float32 matmuls;
* ``compiled_cached_fp32`` / ``compiled_cached_tf32`` -- the same, compiled;
* ``compiled_cached_bf16`` -- bf16 autocast (rejected before; off by default).

Parity is the gate: the exact levers (width 1, cache, compile) must match
within float32 rounding, TF32 gets ``--tf32-score-rtol``, and bf16 is only
acceptable if the *score* it induces stays close enough that the reweighting
statistics do not move (``docs/oneopes_gpu_profile.md`` set the same bar for
Boltz). A batch-invariance probe checks that a walker's output does not
depend on how many other walkers share its call -- the iid and TPS arms see
different batch compositions, so this is what keeps them on the same numerics.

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

#: arm -> (cache_conditioning, compile, matmul_precision, inference dtype name)
ARM_SETTINGS: dict[str, tuple[bool, bool, str, str | None]] = {
    "width1_fp32": (False, False, "highest", None),
    "cached_fp32": (True, False, "highest", None),
    "cached_tf32": (True, False, "high", None),
    "compiled_cached_fp32": (True, True, "highest", None),
    "compiled_cached_tf32": (True, True, "high", None),
    "compiled_cached_bf16": (True, True, "highest", "bfloat16"),
}
ALL_ARMS = tuple(ARM_SETTINGS)
DEFAULT_ARMS = tuple(a for a in ALL_ARMS if not a.endswith("bf16"))

#: Score-error gates. Eager exact levers only reorder float32 arithmetic;
#: compile may fuse kernels, so it keeps the budget it was held to before.
EXACT_EAGER_SCORE_RTOL = 1.0e-5
EXACT_COMPILED_SCORE_RTOL = 1.0e-4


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
        "--tf32-score-rtol",
        type=float,
        default=2.0e-2,
        help=(
            "max relative score error accepted for TF32 arms (default 2%%, the "
            "reduced-precision drift budget in docs/oneopes_gpu_profile.md)"
        ),
    )
    p.add_argument(
        "--arms",
        default=",".join(DEFAULT_ARMS),
        help=f"comma-separated arms to run after the reference (choices: "
        f"{', '.join(ALL_ARMS)})",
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

    from tps_cofolding.backends.of3p.trunk import widened_diffusion_conditioning_kwargs

    def _call(x_in: torch.Tensor, sigma_in: float) -> torch.Tensor:
        return core.call_denoiser(x_in, sigma_in)

    def _legacy_call(x_in: torch.Tensor, sigma_in: float) -> torch.Tensor:
        """The pre-fix layout: every trunk tensor expanded to the walker count."""
        m = int(x_in.shape[0])
        xl = accel.coords_for_module(x_in).unsqueeze(0)
        t = torch.full((1, m), float(sigma_in), device=xl.device, dtype=xl.dtype)
        out = accel.raw_module(
            xl_noisy=xl,
            t=t,
            use_conditioning=True,
            _mask_trans=True,
            use_high_precision_attention=True,
            **widened_diffusion_conditioning_kwargs(core.conditioning, m),
        )
        return out.squeeze(0)

    def _run(
        name: str,
        call: Any,
        reference: dict[float, torch.Tensor] | None,
    ) -> tuple[dict[float, torch.Tensor], dict[str, Any]]:
        torch.cuda.reset_peak_memory_stats()
        outputs, summary = _probe_arm(
            call,
            core,
            sigmas,
            int(args.batch),
            warmup=max(args.warmup, 3),
            repeats=int(args.repeats),
            reference=reference,
        )
        summary["peak_vram_gib"] = torch.cuda.max_memory_allocated() / 2**30
        logger.info(
            "%s: %.1f ms/call, peak %.2f GiB%s",
            name,
            summary["ms_per_call"],
            summary["peak_vram_gib"],
            (
                ""
                if reference is None
                else " (max score rel err %.3g at sigma %.4g)"
                % (summary["max_score_rel_err"], summary["worst_sigma"])
            ),
        )
        return outputs, summary

    def _configure(name: str) -> None:
        cache, compiled, precision, dtype_name = ARM_SETTINGS[name]
        accel.set_cache_conditioning(cache)
        accel.set_matmul_precision(precision)
        accel.set_inference_dtype(getattr(torch, dtype_name) if dtype_name else None)
        accel.set_compile(enabled=compiled, mode=args.compile_mode)

    def _batch_invariance(call: Any) -> float:
        """Worst relative error of walker 0 alone vs inside the full batch."""
        worst = 0.0
        for idx, sigma in enumerate((sigmas[0], sigmas[len(sigmas) // 2], sigmas[-1])):
            generator = torch.Generator(device="cpu").manual_seed(20260927 + idx)
            x = (
                torch.randn(
                    int(args.batch), int(core.conditioning.n_atoms), 3,
                    generator=generator, dtype=torch.float32,
                ).to(core.device)
                * sigma
            )
            with torch.no_grad():
                # Clone before the next call: under reduce-overhead the output
                # lives in a CUDA-graph pool the next replay may reuse.
                full = call(x, sigma).clone()
                alone = call(x[:1].clone(), sigma).clone()
            worst = max(worst, _relative_error(alone[0], full[0]))
        return worst

    requested = [a.strip() for a in str(args.arms).split(",") if a.strip()]
    unknown = sorted(set(requested) - set(ARM_SETTINGS))
    if unknown:
        logger.error("unknown arm(s) %s; choices: %s", unknown, ", ".join(ALL_ARMS))
        return 2
    if accel.cached_module is None and any(ARM_SETTINGS[a][0] for a in requested):
        logger.error("no cached module was built; load with cache_conditioning=True")
        return 2

    arms: dict[str, dict[str, Any]] = {}

    # --- reference: the pre-fix m-wide layout, eager fp32 --------------------
    accel.set_compile(enabled=False)
    accel.set_inference_dtype(None)
    accel.set_matmul_precision("highest")
    reference, arms["legacy_wide_fp32"] = _run("legacy wide fp32", _legacy_call, None)
    ms_ref = arms["legacy_wide_fp32"]["ms_per_call"]

    gates: dict[str, float] = {}
    for name in requested:
        _configure(name)
        graphs_before = diag.cudagraphs_recorded()
        _, arms[name] = _run(name, _call, reference)
        arms[name]["cudagraphs_recorded_delta"] = (
            diag.cudagraphs_recorded() - graphs_before
        )
        ms = arms[name]["ms_per_call"]
        arms[name]["speedup_vs_legacy"] = ms_ref / ms if ms else float("nan")
        arms[name]["batch_invariance_rel_err"] = _batch_invariance(_call)
        cache, compiled, precision, dtype_name = ARM_SETTINGS[name]
        if dtype_name is not None:
            gates[name] = float(args.score_rtol)
        elif precision == "high":
            gates[name] = float(args.tf32_score_rtol)
        else:
            gates[name] = (
                EXACT_COMPILED_SCORE_RTOL if compiled else EXACT_EAGER_SCORE_RTOL
            )
        arms[name]["score_rtol_gate"] = gates[name]
        arms[name]["parity_ok"] = bool(arms[name]["max_score_rel_err"] < gates[name])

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

    if args.report:
        out_path = Path(args.report)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        logger.info("wrote %s", out_path)
    print(json.dumps(report, indent=2))

    # Gates on the WORST sigma, not the mean: the drift error at the fine end
    # is what would move the sampled ensemble.
    failed = [name for name in requested if not arms[name]["parity_ok"]]
    for name in failed:
        logger.error(
            "%s: score error %.3g at sigma %.4g exceeds its %.3g budget",
            name,
            arms[name]["max_score_rel_err"],
            arms[name]["worst_sigma"],
            gates[name],
        )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
