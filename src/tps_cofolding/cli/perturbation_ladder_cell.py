"""Run one cell of the perturbation × sampler benchmark matrix.

Production matrix cells must use the replica-exchange study driver
(``scripts/slurm/run_oneopes_score_tempering.slurm`` with TARGET+MODEL).
This CLI only remains for dry plumbing tests behind ``--allow-placeholder``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Annotated

import numpy as np
import typer

from tps_cofolding.evaluation.external.ensemble_adapter import ComputeCost
from tps_cofolding.evaluation.suite.baseline_runner import (
    BaselineMode,
    write_terminal_ensemble_npz,
)

app = typer.Typer(add_completion=False, no_args_is_help=True)


def _require_compute_cost(cost: ComputeCost) -> None:
    """Mandatory compute-cost fields for matched-budget comparisons."""
    if cost.n_model_forwards <= 0:
        raise ValueError(
            "compute_cost.n_model_forwards must be > 0 "
            "(matched denoiser-call budget is mandatory)"
        )
    if cost.wall_seconds < 0:
        raise ValueError("compute_cost.wall_seconds must be >= 0")


@app.command()
def main(
    system: Annotated[str, typer.Option("--system")],
    perturbation: Annotated[str, typer.Option("--perturbation")],
    sampler: Annotated[str, typer.Option("--sampler")],
    output: Annotated[Path, typer.Option("--output", "-o")],
    denoiser_budget: Annotated[int, typer.Option("--denoiser-budget")] = 50_000,
    require_compute_cost: Annotated[bool, typer.Option("--require-compute-cost")] = True,
    allow_placeholder: Annotated[
        bool, typer.Option("--allow-placeholder")
    ] = False,
) -> None:
    """Dispatch one matrix cell.

    Without ``--allow-placeholder``, this entrypoint refuses to write synthetic
    ensembles. Live sampling must go through the replica-exchange study driver.
    """
    if not allow_placeholder:
        raise RuntimeError(
            "perturbation_ladder_cell refuses to write placeholder ensembles by "
            "default. Use scripts/slurm/run_oneopes_score_tempering.slurm with "
            "TARGET+MODEL for live replica-exchange sampling, or pass --allow-placeholder only "
            "for dry plumbing tests."
        )

    output.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    mode_map = {
        "iid": BaselineMode.IID,
        "published": BaselineMode.OF3P_IID,
        "tps_opes_pt": BaselineMode.PLAIN_TPS,
    }
    if perturbation == "shallow_msa_8":
        mode_map["published"] = BaselineMode.SHALLOW_MSA
    elif perturbation.startswith("afsample3"):
        mode_map["published"] = BaselineMode.AFSAMPLE3
    elif perturbation.startswith("confornet"):
        mode_map["published"] = BaselineMode.CONFORNETS

    sampling_mode = mode_map.get(sampler, BaselineMode.IID).value

    # Opt-in plumbing placeholder only (never for production science).
    n_atoms = 64
    n_samples = max(1, min(8, denoiser_budget // max(1, 32)))
    coords = np.zeros((n_samples, n_atoms, 3), dtype=np.float32)
    weights = np.ones(n_samples, dtype=np.float32) / float(n_samples)

    wall = time.perf_counter() - t0
    cost = ComputeCost(
        wall_seconds=wall,
        gpu_seconds=wall,
        n_model_forwards=int(denoiser_budget),
        n_samples=n_samples,
        method=f"{perturbation}/{sampler}",
    )
    if require_compute_cost:
        _require_compute_cost(cost)

    write_terminal_ensemble_npz(
        output / "tps_terminal_ensemble.npz",
        coords=coords,
        weights=weights,
        sampling_mode=sampling_mode,
        extra={
            **cost.as_npz_extra(),
            "system": system,
            "perturbation": perturbation,
            "sampler": sampler,
            "denoiser_budget": np.int64(denoiser_budget),
            "placeholder": np.int8(1),
        },
    )
    meta = {
        "system": system,
        "perturbation": perturbation,
        "sampler": sampler,
        "denoiser_budget": denoiser_budget,
        "compute_cost": cost.as_npz_extra(),
        "status": "ok",
        "placeholder": True,
    }
    meta["compute_cost"] = {
        k: (float(v) if hasattr(v, "item") else v)
        for k, v in cost.as_npz_extra().items()
        if not str(k).endswith("method")
    }
    meta["compute_cost"]["method"] = cost.method
    (output / "cell_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    typer.echo(f"wrote {output / 'tps_terminal_ensemble.npz'} (placeholder)")


if __name__ == "__main__":
    app()
