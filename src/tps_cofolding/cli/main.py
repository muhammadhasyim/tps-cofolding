"""The ``tps-cofolding`` command line: ``run`` a campaign, ``analyze`` a finished run, ``score`` structures with
Boltz-2 confidence/affinity/trunk/potential heads, ``fetch`` the data of the paper's reproduction, ``doctor`` the
installation.

Nothing here imports torch at start-up; each command imports what it needs when it runs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Optional

import typer

app = typer.Typer(
    name="tps-cofolding",
    help=(
        "Transition path sampling with OPES biases and score-tempered replica exchange on the Boltz-2 "
        "co-folding model."
    ),
    no_args_is_help=True,
    add_completion=False,
)

_ROOT_HELP = (
    "Folder that relative paths (the campaign, the files it names, the output) are taken against first. Without "
    "it they are looked for in the working directory, then beside the campaign file, and outputs go under the "
    "working directory."
)

_RUN_EPILOG = (
    "Environment: BOLTZ_CACHE (weights folder; default ~/.boltz), TPS_CROSS_REPLICA_SHOOT_BATCH and "
    "TPS_COMPILE_BATCH_PAD (set by --walkers-per-call), TPS_COMPILE_BATCH_BUCKETS, "
    "TPS_COMPILE_BATCH_BUCKET_SPACING, TPS_ASYNC_CHECKPOINT, TPS_PHASE_TIMING."
)


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    return "cuda:0" if torch.cuda.is_available() else "cpu"


@app.command("run", epilog=_RUN_EPILOG)
def run(
    campaign: Annotated[Path, typer.Argument(help="Campaign YAML: the run definition.", show_default=False)],
    output: Annotated[
        Path, typer.Option("--output", "-o", help="Run folder (created; a resumed run reads it).", show_default=False)
    ],
    rounds: Annotated[
        int, typer.Option("--rounds", "-n", help="Number of rounds to reach (a resumed run continues to it).",
                          show_default=False)
    ],
    seed: Annotated[
        Optional[int], typer.Option("--seed", help="Master seed; default: study.seed of the campaign.", show_default=False)
    ] = None,
    walkers_per_call: Annotated[
        Optional[int],
        typer.Option(
            "--walkers-per-call",
            "--walkers",
            help=(
                "Walkers evaluated in one model call (shoot_batch of the paper's cell lists; 148 there). Sets "
                "TPS_CROSS_REPLICA_SHOOT_BATCH and, unless already set, TPS_COMPILE_BATCH_PAD. The walkers of "
                "each replica are in the campaign (replicas.configs[].n_walkers)."
            ),
            show_default=False,
        ),
    ] = None,
    resume: Annotated[
        Optional[str],
        typer.Option("--resume", help="auto | required | never; default: study.checkpoint.resume of the campaign.", show_default=False),
    ] = None,
    resume_from: Annotated[
        Optional[Path], typer.Option("--resume-from", help="A checkpoint generation folder to resume from.", show_default=False)
    ] = None,
    device: Annotated[
        str, typer.Option("--device", help="Torch device; auto is cuda:0 when CUDA is available, else cpu.")
    ] = "auto",
    root: Annotated[Optional[Path], typer.Option("--root", help=_ROOT_HELP, show_default=False)] = None,
    boltz_cache: Annotated[
        Optional[Path],
        typer.Option("--boltz-cache", help="Folder of the Boltz-2 weights and CCD molecules; sets BOLTZ_CACHE.", show_default=False),
    ] = None,
    checkpoint_interval: Annotated[
        Optional[int], typer.Option("--checkpoint-interval", help="Checkpoint every N rounds; default: campaign.", show_default=False)
    ] = None,
    checkpoint_keep_last: Annotated[
        Optional[int],
        typer.Option("--checkpoint-keep-last", help="Checkpoint generations kept; default: campaign.", show_default=False),
    ] = None,
    structure_dump_interval: Annotated[
        Optional[int],
        typer.Option("--structure-dump-interval", help="Write all walkers' structures every N rounds; default: campaign.", show_default=False),
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Check the campaign and print the replica layout; do not sample.")
    ] = False,
) -> None:
    """Run a campaign: sample ROUNDS rounds into OUTPUT, checkpointing and resuming as the campaign says."""
    import os

    if resume is not None and resume not in ("auto", "required", "never"):
        raise typer.BadParameter("must be auto, required or never", param_hint="--resume")
    if boltz_cache is not None:
        os.environ["BOLTZ_CACHE"] = str(boltz_cache.expanduser().resolve())
    if walkers_per_call is not None:
        if walkers_per_call < 1:
            raise typer.BadParameter("must be at least 1", param_hint="--walkers-per-call")
        os.environ["TPS_CROSS_REPLICA_SHOOT_BATCH"] = str(walkers_per_call)
        os.environ.setdefault("TPS_COMPILE_BATCH_PAD", str(walkers_per_call))

    argv = ["--yaml", str(campaign), "--output", str(output), "--n-rounds", str(rounds)]
    if root is not None:
        argv += ["--root", str(root)]
    if seed is not None:
        argv += ["--seed", str(seed)]
    if resume is not None:
        argv += ["--resume", resume]
    if resume_from is not None:
        argv += ["--resume-from", str(resume_from)]
    if checkpoint_interval is not None:
        argv += ["--checkpoint-interval", str(checkpoint_interval)]
    if checkpoint_keep_last is not None:
        argv += ["--checkpoint-keep-last", str(checkpoint_keep_last)]
    if structure_dump_interval is not None:
        argv += ["--structure-dump-interval", str(structure_dump_interval)]
    if dry_run:
        argv += ["--dry-run", "--device", "cpu" if device == "auto" else device]
    else:
        argv += ["--device", _resolve_device(device)]

    from tps_cofolding.campaign.driver import main as study_main

    try:
        code = study_main(argv)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(2) from exc
    raise typer.Exit(code)


@app.command("analyze")
def analyze(
    run_dir: Annotated[Path, typer.Argument(help="Run folder (the --output of run).", show_default=False)],
    campaign: Annotated[Path, typer.Argument(help="The campaign YAML the run was started from.", show_default=False)],
    output: Annotated[
        Optional[Path],
        typer.Option("--output", "-o", help="Folder for landscape.npz and summary.json; default: RUN_DIR/analysis.", show_default=False),
    ] = None,
    estimator: Annotated[
        str,
        typer.Option(
            "--estimator",
            help="paper | uniform | snis | epoch_mbar; paper picks the one the paper uses for this kind of run.",
        ),
    ] = "paper",
    burnin: Annotated[
        Optional[float],
        typer.Option("--burnin", help="Fraction of each replica's samples dropped; default: campaign.", show_default=False),
    ] = None,
    bins: Annotated[int, typer.Option("--bins", help="Bins per axis of the landscape.")] = 88,
    root: Annotated[Optional[Path], typer.Option("--root", help=_ROOT_HELP, show_default=False)] = None,
) -> None:
    """Weights towards the unbiased model and the landscape on the campaign's CV plane, from a run folder.

    Writes landscape.npz (the landscape F = -ln(p / p_max) with its bin edges, the kept samples on the plane and
    their log-weights) and summary.json (kind of run, estimator, sample counts, effective sample size, axes).
    """
    import json

    import numpy as np

    from tps_cofolding.analysis import ESTIMATORS, bin_edges, load_cell, mass_range, surface
    from tps_cofolding.campaign import files as campaign_files
    from tps_cofolding.reweighting.epoch_mbar import ReplayMismatchError

    if estimator not in ESTIMATORS:
        raise typer.BadParameter(f"must be one of {', '.join(ESTIMATORS)}", param_hint="--estimator")
    try:
        campaign_path = campaign_files.existing_path(campaign, key="CAMPAIGN", root=root)
        run_path = campaign_files.existing_path(run_dir, key="RUN_DIR", root=root, campaign_file=campaign_path)
        cell = load_cell(run_path, campaign_path, estimator=estimator, burnin_fraction=burnin, finite_plane=True)
    except ReplayMismatchError as exc:
        typer.echo(
            f"Error: epoch MBAR needs the bias of every epoch, and replaying the deposits of this run does not "
            f"give the bias it recorded: {exc}. --estimator snis weights every sample with the bias recorded "
            "when it was drawn instead.",
            err=True,
        )
        raise typer.Exit(2) from exc
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(2) from exc
    out_dir = campaign_files.output_path(output, root=root) if output is not None else run_path / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    xy, weights = cell.on_plane(), cell.weights
    low, high = mass_range([xy], [weights])
    x_edges, y_edges = bin_edges(low[0], high[0], bins), bin_edges(low[1], high[1], bins)
    result = surface(xy, weights, x_edges, y_edges)
    npz_path, json_path = out_dir / "landscape.npz", out_dir / "summary.json"
    np.savez_compressed(
        npz_path,
        landscape=result.landscape,
        marginal_x=result.marginal_x,
        x_edges=result.x_edges,
        y_edges=result.y_edges,
        cv=xy,
        log_weights=cell.log_weights,
        round=cell.round,
        walker=cell.walker,
        replica=cell.replica,
        plane=np.array(cell.plane),
    )
    finite = result.landscape[np.isfinite(result.landscape)]
    summary = {
        "run_dir": str(run_path),
        "campaign": str(campaign_path),
        "kind": cell.kind,
        "estimator": cell.estimator,
        "plane": list(cell.plane),
        "n_samples": cell.n,
        "effective_sample_size": cell.ess,
        "effective_sample_fraction": cell.ess_fraction,
        "burnin_fraction": cell.burnin_fraction,
        "last_round": cell.last_round,
        "bins": [int(len(x_edges) - 1), int(len(y_edges) - 1)],
        "x_range": [float(x_edges[0]), float(x_edges[-1])],
        "y_range": [float(y_edges[0]), float(y_edges[-1])],
        "weight_on_grid": result.inside,
        "bins_with_samples": int(finite.size),
        "landscape_max": float(finite.max()) if finite.size else None,
        "cv_dump": cell.info.get("dump"),
        "files": {"landscape": npz_path.name, "summary": json_path.name},
    }
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    typer.echo(
        f"{cell.kind} run, estimator {cell.estimator}: {cell.n} samples, effective sample size {cell.ess:.1f} "
        f"({100 * cell.ess_fraction:.1f}%), plane {cell.plane[0]} x {cell.plane[1]}"
    )
    typer.echo(f"wrote {npz_path}")
    typer.echo(f"wrote {json_path}")


@app.command("score")
def score(
    source: Annotated[
        Path,
        typer.Argument(
            help="Run folder (containing tps_terminal_ensemble.npz) or explicit coordinate .npz file.",
            show_default=False,
        ),
    ],
    yaml_input: Annotated[
        Path,
        typer.Argument(
            help="Campaign YAML or standalone Boltz-2 input YAML.",
            show_default=False,
        ),
    ],
    output: Annotated[
        Optional[Path],
        typer.Option(
            "--output",
            "-o",
            help="Output folder for scored archives; default: SOURCE/boltz_scores.",
            show_default=False,
        ),
    ] = None,
    batch_size: Annotated[int, typer.Option("--batch-size", help="Poses per ConfidenceModule forward.")] = 8,
    max_frames: Annotated[
        Optional[int], typer.Option("--max-frames", help="Cap total scored poses.", show_default=False)
    ] = None,
    stride: Annotated[int, typer.Option("--stride", help="Subsample every K-th pose.")] = 1,
    full_pae: Annotated[bool, typer.Option("--full-pae", help="Store full pairwise PAE matrices in confidence.npz.")] = False,
    full_pde: Annotated[bool, typer.Option("--full-pde", help="Store full pairwise PDE matrices in confidence.npz.")] = False,
    affinity: Annotated[
        bool,
        typer.Option("--affinity", help="Also evaluate pose-conditioned binding affinity with boltz2_aff.ckpt."),
    ] = False,
    binder_chain: Annotated[
        Optional[str],
        typer.Option("--binder-chain", help="Ligand chain ID/name for affinity; auto-detected if omitted.", show_default=False),
    ] = None,
    affinity_mw_correction: Annotated[
        bool,
        typer.Option("--affinity-mw-correction", help="Apply Boltz-2 molecular-weight linear calibration to log10(IC50)."),
    ] = False,
    affinity_checkpoint: Annotated[
        Optional[Path],
        typer.Option("--affinity-checkpoint", help="Explicit boltz2_aff.ckpt path; default: BOLTZ_CACHE/boltz2_aff.ckpt.", show_default=False),
    ] = None,
    distogram: Annotated[
        bool,
        typer.Option("--distogram", help="Export decoded trunk distogram probabilities, distances, and contact map."),
    ] = False,
    embeddings: Annotated[
        bool,
        typer.Option("--embeddings", help="Export trunk (s, z) embeddings to embeddings.npz."),
    ] = False,
    potentials: Annotated[
        bool,
        typer.Option("--potentials", help="Evaluate Boltz-2 analytical VdW overlap and stereochemical potentials."),
    ] = False,
    write_mmcif_top: Annotated[
        int,
        typer.Option("--write-mmcif-top", help="Write top-K poses ranked by confidence_score as pLDDT-annotated mmCIFs."),
    ] = 0,
    method: Annotated[
        Optional[str],
        typer.Option("--method", help="Override Boltz-2 experimental method conditioning (e.g. 'x-ray diffraction', 'md').", show_default=False),
    ] = None,
    device: Annotated[
        str, typer.Option("--device", help="Torch device; auto is cuda:0 when CUDA is available, else cpu.")
    ] = "auto",
    boltz_cache: Annotated[
        Optional[Path],
        typer.Option("--boltz-cache", help="Folder of the Boltz-2 weights and CCD molecules; sets BOLTZ_CACHE.", show_default=False),
    ] = None,
    root: Annotated[Optional[Path], typer.Option("--root", help=_ROOT_HELP, show_default=False)] = None,
) -> None:
    """Score a run folder or coordinate archive with Boltz-2 confidence, affinity, trunk, and physical potentials."""
    import os

    if batch_size < 1:
        raise typer.BadParameter("must be at least 1", param_hint="--batch-size")
    if stride < 1:
        raise typer.BadParameter("must be at least 1", param_hint="--stride")
    if write_mmcif_top < 0:
        raise typer.BadParameter("must be >= 0", param_hint="--write-mmcif-top")
    if boltz_cache is not None:
        os.environ["BOLTZ_CACHE"] = str(boltz_cache.expanduser().resolve())

    from tps_cofolding.cli.score import run_score_command

    try:
        run_score_command(
            source=source,
            yaml_input=yaml_input,
            output=output,
            batch_size=batch_size,
            max_frames=max_frames,
            stride=stride,
            full_pae=full_pae,
            full_pde=full_pde,
            affinity=affinity,
            binder_chain=binder_chain,
            affinity_mw_correction=affinity_mw_correction,
            affinity_checkpoint=affinity_checkpoint,
            distogram=distogram,
            embeddings=embeddings,
            potentials=potentials,
            write_mmcif_top=write_mmcif_top,
            method=method,
            device=_resolve_device(device),
            root=root,
            echo=typer.echo,
        )
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(2) from exc


@app.command("fetch")
def fetch(
    cells: Annotated[Optional[list[str]], typer.Option("--cells", help="Cells by case/target/method, target/method or target (globs allowed); repeatable.", show_default=False)] = None,
    case: Annotated[Optional[list[str]], typer.Option("--case", help="Every file the cells of a case need (matrix, p38_two_site, eftu_inputs, runs_n_poses, activation); repeatable.", show_default=False)] = None,
    for_: Annotated[Optional[list[str]], typer.Option("--for", help="Every file a command needs, e.g. landscapes or landscapes:analyze; repeatable.", show_default=False)] = None,
    tier: Annotated[Optional[list[str]], typer.Option("--tier", help="Keep only entries of a tier: data, product or run_output; repeatable.", show_default=False)] = None,
    all_: Annotated[bool, typer.Option("--all", help="Every entry of the index.")] = False,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="List what would be fetched and how much; download nothing.")] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="With --dry-run, one line per file.")] = False,
    force: Annotated[bool, typer.Option("--force", help="Replace files in place whose checksum differs from the index.")] = False,
    accept_licence: Annotated[bool, typer.Option("--accept-licence", help="Also fetch files that come with their own terms (the AMARO weights, CC BY-NC-ND 4.0).")] = False,
    no_hub: Annotated[bool, typer.Option("--no-hub", help="Plain HTTPS even when huggingface_hub is installed.")] = False,
    index: Annotated[Optional[Path], typer.Option("--index", help="The index; default reproduce/data/index.jsonl under --root.", show_default=False)] = None,
    root: Annotated[Optional[Path], typer.Option("--root", help="Repository root that index paths are relative to; default the working directory.", show_default=False)] = None,
    analysis: Annotated[Optional[Path], typer.Option("--analysis", help="Root of the analysis products; default TPS_PAPER_ANALYSIS, else reproduce/data/analysis.", show_default=False)] = None,
    runs: Annotated[Optional[Path], typer.Option("--runs", help="Root of the run outputs; default TPS_PAPER_RUNS, else reproduce/data/runs.", show_default=False)] = None,
    boltz_cache: Annotated[Optional[Path], typer.Option("--boltz-cache", help="Folder of the Boltz-2 weights; default BOLTZ_CACHE, else ~/.boltz.", show_default=False)] = None,
    amaro: Annotated[Optional[Path], typer.Option("--amaro-dir", help="Folder of the AMARO weights; default reproduce/data/amaro.", show_default=False)] = None,
) -> None:
    """Download the data files of the paper's reproduction listed in reproduce/data/index.jsonl, checking each
    against its size and SHA-256; partial downloads resume, and tar members are read from the stream."""
    from tps_cofolding.cli.fetch import FetchError, fetch_command

    try:
        code = fetch_command(
            cells=cells, case=case, for_=for_, tier=tier, all_=all_, dry_run=dry_run, force=force,
            accept_licence=accept_licence, no_hub=no_hub, verbose=verbose, index=index, root=root,
            analysis=analysis, runs=runs, boltz_cache=boltz_cache, amaro=amaro, echo=typer.echo,
        )
    except FetchError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(2) from exc
    raise typer.Exit(code)


@app.command("doctor")
def doctor() -> None:
    """Report the installation: versions, optional parts, and where the Boltz-2 weights are looked for.

    Exits non-zero only when the sampler cannot run at all (a core dependency is missing or too old).
    """
    from tps_cofolding.cli.doctor import report

    lines, problems = report()
    for line in lines:
        typer.echo(line)
    if problems:
        typer.echo("")
        for problem in problems:
            typer.echo(f"PROBLEM: {problem}", err=True)
        raise typer.Exit(1)
    typer.echo("")
    typer.echo("no problems found")


if __name__ == "__main__":
    app()
