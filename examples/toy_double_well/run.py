#!/usr/bin/env python
"""Run one sampling method on the analytic double well and compare the recovered landscape with the exact one.

    python examples/toy_double_well/run.py METHOD [--rounds N] [--seed S] [--out DIR]

``METHOD`` is ``iid`` (independent generation), ``opes_metad``, ``opes_explore``, ``composite_metad`` or
``composite_explore``; each has a campaign file next to this script, in the format of ``reproduce/campaigns``. The
model is ``tps_cofolding.backends.toy``: no weights, no GPU. The run goes through the study driver of the package
(``run_oneopes_study``) with the toy's kernel and collective variables handed in, and its files are then read back
with ``tps_cofolding.analysis`` exactly as the files of a Boltz-2 run are.

Three landscapes are printed along the well coordinate, each as ``F = -ln p`` of the probability of a bin, with
its minimum at zero and in units of kT:

``run``      recovered from the run: the samples kept after burn-in, weighted back to the unbiased model;
``sampler``  what Algorithm 18 samples with these steps, by quadrature (the reference the run must reproduce);
``data``     the data distribution of the model, in closed form. The sampler does not reproduce it: with the
             Boltz-2 step and noise scales its wells are narrower and its barrier higher.
"""
from __future__ import annotations

import argparse
import copy
import logging
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
METHODS = ("iid", "opes_metad", "opes_explore", "composite_metad", "composite_explore")
DEFAULT_ROUNDS = {"iid": 300, "opes_metad": 300, "opes_explore": 300, "composite_metad": 300,
                  "composite_explore": 300}


def set_environment_defaults() -> None:
    """One model call serves every walker of a round, and one thread is enough for a model this small.

    Called by the command line only, so that importing this file leaves the environment as it was.
    """
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("TPS_CROSS_REPLICA_SHOOT_BATCH", "64")


def run_method(method: str, out: Path, *, rounds: int | None = None, seed: int | None = None,
               campaign_file: Path | None = None, overrides: dict | None = None) -> dict:
    """Run ``method`` into ``out``; returns the campaign as it was run and the toy model."""
    import torch
    import yaml

    from tps_cofolding.backends.toy import build_double_well
    from tps_cofolding.campaign.driver import run_oneopes_study

    torch.set_num_threads(1)
    source = Path(campaign_file) if campaign_file is not None else HERE / f"{method}.yaml"
    campaign = yaml.safe_load(source.read_text())
    for dotted, value in (overrides or {}).items():
        node = campaign
        keys = dotted.split(".")
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = value
    n_rounds = int(rounds if rounds is not None else DEFAULT_ROUNDS.get(method, 300))
    run_seed = int(seed if seed is not None else campaign["study"]["seed"])
    campaign["study"]["checkpoint"]["interval_rounds"] = min(
        int(campaign["study"]["checkpoint"]["interval_rounds"]), n_rounds)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    campaign_as_run = out.parent / f"{out.name}.campaign.yaml"  # the driver wants the file the campaign came from
    campaign_as_run.write_text(yaml.safe_dump(campaign, sort_keys=False))
    toy = build_double_well(campaign)
    start = time.time()
    summary = run_oneopes_study(
        copy.deepcopy(campaign), kernel=toy.kernel, cv_fn=toy.cv_fn, n_rounds=n_rounds, output_dir=out,
        device="cpu", seed=run_seed, integrator="af3", n_sde_steps=toy.n_steps, yaml_path=campaign_as_run,
    )
    return {"campaign": campaign, "campaign_file": campaign_as_run, "toy": toy, "summary": summary,
            "rounds": n_rounds, "seed": run_seed, "seconds": time.time() - start}


def recovered(out: Path, campaign: dict, toy, **load_kwargs) -> dict:
    """The landscape of a finished run on the campaign's grid, next to the two exact ones."""
    import numpy as np

    from tps_cofolding.analysis import bin_edges, load_cell, surface

    cell = load_cell(out, campaign, **load_kwargs)
    fes = campaign["study"]["fes"]
    x_edges = bin_edges(fes["dump_grid_min"][0], fes["dump_grid_max"][0], fes["dump_n_bins"][0])
    y_edges = bin_edges(fes["dump_grid_min"][1], fes["dump_grid_max"][1], fes["dump_n_bins"][1])
    xy, w = cell.on_plane(), cell.weights
    surf = surface(xy, w, x_edges, y_edges)
    reference = toy.sampler_reference()
    well = xy[:, 0]
    return {
        "cell": cell,
        "surface": surf,
        "x_edges": x_edges,
        "y_edges": y_edges,
        "centres": 0.5 * (x_edges[1:] + x_edges[:-1]),
        "run": surf.marginal_x,
        "sampler": reference.binned_landscape(x_edges),
        "data": toy.exact_binned_landscape(x_edges),
        "plane_sampler": reference.binned_plane_landscape(x_edges, y_edges),
        "right_basin": float(np.sum(w * (well > 0)) / np.sum(w)),
        "barrier_population": float(np.sum(w * (np.abs(well) < 0.4)) / np.sum(w)),
        "barrier_visits": int(np.sum(np.abs(well) < 0.4)),
        "reference": reference,
    }


def report(method: str, run: dict, rec: dict) -> str:
    import numpy as np

    cell, reference, toy = rec["cell"], rec["reference"], run["toy"]
    lines = [
        f"{method}: {run['rounds']} rounds, seed {run['seed']}, {run['seconds']:.0f} s in the study driver",
        f"model: a = {toy.model.a:g}, v = {toy.model.variance:g}; sampler: {toy.n_steps} steps of Algorithm 18, "
        f"eta = {toy.core.af3_params.eta:g}, lambda = {toy.core.af3_params.lambda_:g}",
        f"kept samples: {cell.n} (estimator {cell.estimator}, effective sample size {cell.ess:.0f})",
        "",
        "   well     F run   F sampler    F data",
    ]
    for s, f_run, f_sampler, f_data in zip(rec["centres"], rec["run"], rec["sampler"], rec["data"]):
        if not (abs(s) < 3.4):
            continue
        shown = "      --" if not np.isfinite(f_run) else f"{f_run:8.2f}"
        lines.append(f"{s:7.2f}  {shown}  {f_sampler:10.2f}  {f_data:8.2f}")
    both = np.isfinite(rec["run"]) & (rec["sampler"] < 8.0)
    rms = float(np.sqrt(np.mean((rec["run"][both] - rec["sampler"][both]) ** 2))) if both.any() else float("nan")
    covered = int(np.sum(np.isfinite(rec["run"]) & (rec["sampler"] < 8.0)))
    wanted = int(np.sum(rec["sampler"] < 8.0))
    left, right = reference.basin_populations()
    lines += [
        "",
        f"bins below 8 kT with samples: {covered} of {wanted}; root-mean-square difference run - sampler there: "
        f"{rms:.2f} kT",
        f"population of the right well: run {rec['right_basin']:.3f}, exact {right:.3f}",
        f"population of the barrier |well| < 0.4: run {rec['barrier_population']:.5f}, sampler "
        f"{reference.barrier_population():.5f}, data {toy.model.barrier_population():.5f} "
        f"({rec['barrier_visits']} kept samples there)",
        f"barrier height: sampler {reference.barrier:.2f} kT, data {toy.model.barrier:.2f} kT",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("method", choices=METHODS)
    ap.add_argument("--rounds", type=int, default=None, help="Monte Carlo rounds (default: 300)")
    ap.add_argument("--seed", type=int, default=None, help="random-number seed (default: study.seed of the campaign)")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: a temporary one)")
    ap.add_argument("--verbose", action="store_true", help="show the log of the study driver")
    args = ap.parse_args(argv)
    set_environment_defaults()
    if not args.verbose:
        logging.disable(logging.WARNING)
    with tempfile.TemporaryDirectory() as tmp:
        out = args.out if args.out is not None else Path(tmp) / args.method
        run = run_method(args.method, out, rounds=args.rounds, seed=args.seed)
        rec = recovered(out, run["campaign"], run["toy"])
        print(report(args.method, run, rec))
    return 0


if __name__ == "__main__":
    sys.exit(main())
