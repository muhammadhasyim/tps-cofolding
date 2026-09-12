#!/usr/bin/env python3
"""Numerical parity and speed for the OF3p denoiser acceleration levers.

Loads one real OF3p trunk and A/Bs the denoiser across eager fp32, compiled
fp32, and compiled bf16 on identical inputs. Parity is the gate: compile must
be bit-comparable within float32 rounding, and bf16 is only acceptable if the
*score* it induces stays close enough that the reweighting statistics do not
move (``docs/oneopes_gpu_profile.md`` set the same bar for Boltz).

Reports the score error rather than only the denoiser error, because the
reverse-SDE step uses ``s = (D(x) - x) / sigma^2``: at small sigma a modest
absolute error in ``D`` is amplified into the drift.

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
    sigma = float(core._schedule[0].item())  # noqa: SLF001 - diagnostic probe
    x = core.sample_initial_noise(batch_size=int(args.batch))

    def _call(x_in: torch.Tensor, sigma_in: float) -> torch.Tensor:
        return core.call_denoiser(x_in, sigma_in)

    arms: dict[str, dict[str, Any]] = {}

    # --- eager fp32: the reference -----------------------------------------
    accel.set_compile(enabled=False)
    accel.set_inference_dtype(None)
    reference, ms_eager = _time_arm(
        _call, x, sigma, warmup=args.warmup, repeats=args.repeats,
    )
    score_ref = _score_from_denoised(reference, x, sigma)
    arms["eager_fp32"] = {"ms_per_call": ms_eager, "denoised_rel_err": 0.0}
    logger.info("eager fp32: %.1f ms/call", ms_eager)

    # --- compiled fp32 -----------------------------------------------------
    graphs_before = diag.cudagraphs_recorded()
    accel.set_compile(enabled=True, mode=args.compile_mode)
    out, ms_compiled = _time_arm(
        _call, x, sigma, warmup=max(args.warmup, 3), repeats=args.repeats,
    )
    arms["compiled_fp32"] = {
        "ms_per_call": ms_compiled,
        "speedup_vs_eager": ms_eager / ms_compiled if ms_compiled else float("nan"),
        "denoised_rel_err": _relative_error(out, reference),
        "score_rel_err": _relative_error(
            _score_from_denoised(out, x, sigma), score_ref,
        ),
        "cudagraphs_recorded_delta": diag.cudagraphs_recorded() - graphs_before,
    }
    logger.info(
        "compiled fp32: %.1f ms/call (%.2fx), score rel err %.3g, +%d graph(s)",
        ms_compiled,
        arms["compiled_fp32"]["speedup_vs_eager"],
        arms["compiled_fp32"]["score_rel_err"],
        arms["compiled_fp32"]["cudagraphs_recorded_delta"],
    )

    # --- compiled bf16 -----------------------------------------------------
    accel.set_inference_dtype(torch.bfloat16)
    accel.set_compile(enabled=True, mode=args.compile_mode)
    out_bf16, ms_bf16 = _time_arm(
        _call, x, sigma, warmup=max(args.warmup, 3), repeats=args.repeats,
    )
    arms["compiled_bf16"] = {
        "ms_per_call": ms_bf16,
        "speedup_vs_eager": ms_eager / ms_bf16 if ms_bf16 else float("nan"),
        "denoised_rel_err": _relative_error(out_bf16, reference),
        "score_rel_err": _relative_error(
            _score_from_denoised(out_bf16, x, sigma), score_ref,
        ),
    }
    logger.info(
        "compiled bf16: %.1f ms/call (%.2fx), score rel err %.3g",
        ms_bf16,
        arms["compiled_bf16"]["speedup_vs_eager"],
        arms["compiled_bf16"]["score_rel_err"],
    )

    report = {
        "query": str(args.query),
        "batch": int(args.batch),
        "n_atoms": int(core.conditioning.n_atoms),
        "sigma_probed": sigma,
        "compile_mode": args.compile_mode,
        "batch_pad": args.batch_pad,
        "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30,
        "arms": arms,
        "compile_status": diag.compile_status(accel),
    }

    # Gates. Compile must be numerically invisible; bf16 gets a stated budget.
    compiled_ok = arms["compiled_fp32"]["score_rel_err"] < 1.0e-4
    bf16_ok = arms["compiled_bf16"]["score_rel_err"] < float(args.score_rtol)
    report["compiled_fp32_parity_ok"] = bool(compiled_ok)
    report["compiled_bf16_parity_ok"] = bool(bf16_ok)

    if args.report:
        out_path = Path(args.report)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        logger.info("wrote %s", out_path)
    print(json.dumps(report, indent=2))

    if not compiled_ok:
        logger.error("compiled fp32 changed the score beyond float32 rounding")
        return 1
    if not bf16_ok:
        logger.warning(
            "bf16 score error %.3g exceeds --score-rtol %.3g; do not enable bf16",
            arms["compiled_bf16"]["score_rel_err"],
            args.score_rtol,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
