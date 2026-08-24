#!/usr/bin/env python
"""Answer empirically whether CUDA graphs engage on the OneOPES study path.

``system.boltz_compile`` requests ``torch.compile``, but three things can quietly
undo it: Inductor's CUDA graphs are disabled by several eval entry points, a
graph break drops part of the step back to eager, and a changing batch size
forces a recompile every round. This probe re-execs itself with
``TORCH_LOGS=recompiles,graph_breaks,cudagraphs``, runs the requested workload,
and reports the verdict plus every graph break Dynamo recorded.

Two workloads:

``--synthetic`` (default)
    A small compiled module driven with the batch-size and per-row-scale pattern
    the shoot path uses. Runs anywhere, catches the structural triggers.

``--yaml CAMPAIGN``
    Real rounds through the study entry point. Needs a prepped campaign and a GPU.

Example::

    pixi run python scripts/probe_compile_graphs.py --synthetic
    CUDA_VISIBLE_DEVICES=1 pixi run python scripts/probe_compile_graphs.py \
        --yaml data/campaigns/studies/oneopes_cryptic_stochastic_heun_dense.yaml --rounds 3
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

TORCH_LOGS = "recompiles,graph_breaks,cudagraphs"
_REEXEC_FLAG = "TPS_COMPILE_PROBE_CHILD"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--yaml", default=None, help="campaign YAML; omit for the synthetic probe")
    p.add_argument("--rounds", type=int, default=3, help="rounds for the --yaml workload")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--synthetic", action="store_true", help="force the synthetic workload")
    p.add_argument(
        "--report",
        default="outputs/profile/compile_probe.json",
        help="where the verdict is written",
    )
    p.add_argument(
        "--batch-sizes",
        default="58,58,58,2,58",
        help="synthetic batch sizes per call; the 2 mimics a regrow pair (default 58,58,58,2,58)",
    )
    return p.parse_args(argv)


def _reexec_with_torch_logs() -> int:
    """Re-run this script with TORCH_LOGS set, since torch reads it at import."""
    env = dict(os.environ)
    env["TORCH_LOGS"] = TORCH_LOGS
    env[_REEXEC_FLAG] = "1"
    return subprocess.call([sys.executable, *sys.argv], env=env)


def _run_synthetic(batch_sizes: list[int]) -> None:
    """Drive a compiled module the way the shoot path drives the denoiser."""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"

    class Denoiser(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(3, 3)

        def forward(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
            return self.lin(x) * sigma.view(-1, 1, 1)

    model = Denoiser().to(device)
    compiled = torch.compile(model, mode="reduce-overhead")
    with torch.inference_mode():
        for b in batch_sizes:
            x = torch.randn(b, 16, 3, device=device)
            sigma = torch.full((b,), 0.5, device=device)
            compiled(x, sigma)
    if device == "cuda":
        torch.cuda.synchronize()


def _run_study(yaml_path: str, rounds: int, device: str) -> int:
    import tempfile

    from tps_cofolding.evaluation.tps.studies import oneopes

    with tempfile.TemporaryDirectory(prefix="compile_probe_") as out:
        return oneopes.main(
            [
                "--yaml", yaml_path,
                "--output", out,
                "--n-rounds", str(rounds),
                "--device", device,
                "--integrator", "stochastic_heun",
                "--resume", "never",
                "--reshuffle-prob", "0.0",
                "--checkpoint-interval", str(rounds + 1),
            ],
        )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not os.environ.get(_REEXEC_FLAG):
        return _reexec_with_torch_logs()

    from tps_cofolding.backends.boltz import compile_diagnostics as diag

    diag.reset_dynamo_counters()

    if args.yaml and not args.synthetic:
        rc = _run_study(args.yaml, args.rounds, args.device)
        workload = f"study:{args.yaml}"
        if rc != 0:
            print(f"study exited {rc}", file=sys.stderr)
            return rc
    else:
        batch_sizes = [int(b) for b in str(args.batch_sizes).split(",") if b.strip()]
        _run_synthetic(batch_sizes)
        workload = f"synthetic:{batch_sizes}"

    snapshot = diag.dynamo_counters()
    breaks = diag.graph_breaks(snapshot)
    recorded = diag.cudagraphs_recorded()
    verdict = {
        "workload": workload,
        "torch_logs": TORCH_LOGS,
        "cudagraphs_config_default": diag.cudagraphs_config_default(),
        "cudagraphs_recorded": recorded,
        "recompiles": diag.recompile_count(snapshot),
        "graph_break_total": sum(breaks.values()),
        "graph_breaks": breaks,
        "counters": snapshot,
    }
    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")

    print("\n=== compile / cuda-graph verdict ===")
    print(f"workload              {workload}")
    print(f"cuda-graphs captured  {recorded}")
    print(f"triton.cudagraphs     {verdict['cudagraphs_config_default']} (global default)")
    print(f"recompiles            {verdict['recompiles']}")
    print(f"graph breaks          {verdict['graph_break_total']}")
    for reason, count in sorted(breaks.items(), key=lambda kv: -kv[1]):
        print(f"  {count:5d}  {reason}")
    if recorded:
        print("\nCUDA graphs DO engage; each distinct batch size records its own graph,")
        print("so every extra batch shape costs one capture plus one Dynamo recompile.")
    else:
        print("\nNo CUDA graph was captured on this path.")
    print(f"\nwrote {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
