"""DEPRECATED. ``tps-cofolding suite external`` — isolated-env baseline runners.

Each subcommand shells out into the appropriate pixi environment (or uses the
current interpreter when already inside it), then adapts CIF/PDB outputs into
``tps_terminal_ensemble.npz`` via the ensemble adapter.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Annotated, Any

import typer

from tps_cofolding.evaluation.suite.baseline_runner import BaselineMode, TERMINAL_ENSEMBLE_FILENAME
from tps_cofolding.paths import repo_root as default_repo_root

external_app = typer.Typer(
    help="Run external multi-model baselines (OF3p / ConforNets / ConforMix / AFsample3).",
    no_args_is_help=True,
)


def register_external_commands(suite_app: typer.Typer) -> None:
    suite_app.add_typer(external_app, name="external")


def _repo() -> Path:
    return default_repo_root()


def _venv_python(env: str) -> Path | None:
    """Return ``.venv-{env}/bin/python`` when the standalone stack exists."""
    root = _repo()
    candidates = [
        root / f".venv-{env}" / "bin" / "python",
        Path(os.environ.get(f"{env.upper()}_VENV", "")) / "bin" / "python",
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


def _stack_run(env: str, argv: list[str], *, cwd: Path | None = None) -> int:
    """Run CMD under the standalone venv for ``env``, else current interpreter."""
    py = _venv_python(env)
    if py is None:
        typer.echo(
            f"WARNING: .venv-{env} not found; using current python. "
            f"Install with: bash scripts/install_{env}_stack.sh",
            err=True,
        )
        cmd = list(argv)
    elif argv and Path(argv[0]).name in {"python", "python3"}:
        cmd = [str(py), *argv[1:]]
    else:
        cmd = [str(py), *argv]
    typer.echo(f"[suite external] {' '.join(cmd)}")
    return subprocess.call(cmd, cwd=str(cwd or _repo()))


def _write_manifest(
    run_dir: Path,
    *,
    method: str,
    env: str,
    extra: dict[str, Any],
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "external_run.json"
    payload = {
        "method": method,
        "env": env,
        "extra": extra,
        "pid": os.getpid(),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _adapt_samples(
    *,
    samples_dir: Path,
    topo_npz: Path | None,
    run_dir: Path,
    sampling_mode: str,
    wall_seconds: float,
    n_model_forwards: int,
    max_samples: int | None,
) -> Path:
    from tps_cofolding.evaluation.external.ensemble_adapter import (
        ComputeCost,
        cif_dir_to_terminal_ensemble,
        write_external_terminal_ensemble,
    )
    import numpy as np

    out = run_dir / TERMINAL_ENSEMBLE_FILENAME
    cost = ComputeCost(
        wall_seconds=wall_seconds,
        gpu_seconds=wall_seconds,
        n_model_forwards=n_model_forwards,
        n_samples=0,
        method=sampling_mode,
    )
    if topo_npz is not None and topo_npz.is_file():
        path = cif_dir_to_terminal_ensemble(
            samples_dir,
            topo_npz,
            out,
            sampling_mode=sampling_mode,
            compute_cost=cost,
            max_samples=max_samples,
        )
    else:
        # No Boltz topo: write a stub NPZ listing sample count only (coords empty).
        # Callers that need scoring must supply --topo-npz.
        typer.echo(
            "WARNING: --topo-npz not provided; writing empty coords placeholder. "
            "Re-run adapt with topo for suite score.",
            err=True,
        )
        path = write_external_terminal_ensemble(
            out,
            np.zeros((0, 1, 3), dtype=np.float32),
            sampling_mode=sampling_mode,
            compute_cost=cost,
            extra={"samples_dir": str(samples_dir)},
        )
    return path


@external_app.command("of3p-iid")
def of3p_iid(
    output: Annotated[Path, typer.Option("--output", "-o")],
    benchmark: Annotated[str, typer.Option("--benchmark", help="ConforNets assets benchmark name")] = "toy_benchmark",
    assets_dir: Annotated[
        Path | None,
        typer.Option("--assets-dir", help="ConforNets assets root"),
    ] = None,
    checkpoint: Annotated[
        Path | None,
        typer.Option("--checkpoint", help="OF3p2 checkpoint (of3-p2-155k.pt)"),
    ] = None,
    num_seeds: Annotated[int, typer.Option("--num-seeds")] = 4,
    num_samples: Annotated[int, typer.Option("--num-samples")] = 2,
    topo_npz: Annotated[
        Path | None,
        typer.Option("--topo-npz", help="Boltz topo for atom-order remapping"),
    ] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
) -> None:
    """OF3p i.i.d. diffusion sampling via ConforNets ``scripts/run_baseline.py``."""
    root = _repo()
    assets = assets_dir or (root / "third_party" / "confornets" / "repo" / "toy_assets")
    out_samples = output / "raw_samples"
    out_samples.mkdir(parents=True, exist_ok=True)
    ckpt = checkpoint or Path(
        os.environ.get("OPENFOLD_CACHE", root / ".cache" / "openfold")
    ) / "of3-p2-155k.pt"
    argv = [
        "python",
        "-m",
        "scripts.run_baseline",
        "--benchmark",
        benchmark,
        "--assets-dir",
        str(assets),
        "--checkpoint",
        str(ckpt),
        "--num-seeds",
        str(num_seeds),
        "--num-samples",
        str(num_samples),
        "--output-dir",
        str(out_samples),
    ]
    _write_manifest(output, method="of3p_iid", env="of3p", extra={"argv": argv})
    if dry_run:
        typer.echo(f"dry-run: {' '.join(argv)}")
        raise typer.Exit(0)
    t0 = time.time()
    rc = _stack_run("of3p", argv, cwd=root / "third_party" / "confornets")
    wall = time.time() - t0
    if rc != 0:
        raise typer.Exit(rc)
    _adapt_samples(
        samples_dir=out_samples,
        topo_npz=topo_npz,
        run_dir=output,
        sampling_mode=BaselineMode.OF3P_IID.value,
        wall_seconds=wall,
        n_model_forwards=num_seeds * num_samples,
        max_samples=None,
    )
    typer.echo(f"Wrote ensemble under {output}")


@external_app.command("confornets")
def confornets(
    output: Annotated[Path, typer.Option("--output", "-o")],
    benchmark: Annotated[str, typer.Option("--benchmark")] = "toy_benchmark",
    assets_dir: Annotated[Path | None, typer.Option("--assets-dir")] = None,
    checkpoint: Annotated[Path | None, typer.Option("--checkpoint")] = None,
    k_confornets: Annotated[int, typer.Option("--k-confornets")] = 2,
    num_runs: Annotated[int, typer.Option("--num-runs")] = 2,
    num_samples: Annotated[int, typer.Option("--num-samples")] = 5,
    topo_npz: Annotated[Path | None, typer.Option("--topo-npz")] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
) -> None:
    """ConforNets diversity sampling via ``scripts/run_diversity.py``."""
    root = _repo()
    assets = assets_dir or (root / "third_party" / "confornets" / "repo" / "toy_assets")
    out_samples = output / "raw_samples"
    out_samples.mkdir(parents=True, exist_ok=True)
    ckpt = checkpoint or Path(
        os.environ.get("OPENFOLD_CACHE", root / ".cache" / "openfold")
    ) / "of3-p2-155k.pt"
    argv = [
        "python",
        "-m",
        "scripts.run_diversity",
        "--benchmark",
        benchmark,
        "--assets-dir",
        str(assets),
        "--checkpoint",
        str(ckpt),
        "--k-confornets",
        str(k_confornets),
        "--num-runs",
        str(num_runs),
        "--num-samples",
        str(num_samples),
        "--output-dir",
        str(out_samples),
    ]
    _write_manifest(output, method="confornets", env="of3p", extra={"argv": argv})
    if dry_run:
        typer.echo(f"dry-run: {' '.join(argv)}")
        raise typer.Exit(0)
    t0 = time.time()
    rc = _stack_run("of3p", argv, cwd=root / "third_party" / "confornets")
    wall = time.time() - t0
    if rc != 0:
        raise typer.Exit(rc)
    _adapt_samples(
        samples_dir=out_samples,
        topo_npz=topo_npz,
        run_dir=output,
        sampling_mode=BaselineMode.CONFORNETS.value,
        wall_seconds=wall,
        n_model_forwards=k_confornets * num_runs * num_samples * 4,
        max_samples=None,
    )


@external_app.command("afsample3")
def afsample3(
    output: Annotated[Path, typer.Option("--output", "-o")],
    query_json: Annotated[
        Path,
        typer.Option("--query-json", help="OF3p InferenceQuerySet JSON"),
    ],
    mask_prob: Annotated[float, typer.Option("--mask-prob", help="MSA column X-mask prob")] = 0.2,
    num_seeds: Annotated[int, typer.Option("--num-seeds")] = 20,
    num_samples: Annotated[int, typer.Option("--num-samples")] = 5,
    topo_npz: Annotated[Path | None, typer.Option("--topo-npz")] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
) -> None:
    """AFsample3 reimplementation: OF3p MSA column masking (X at mask_prob)."""
    root = _repo()
    runner = root / "scripts" / "run_of3p_afsample3.py"
    out_samples = output / "raw_samples"
    argv = [
        "python",
        str(runner),
        "--query-json",
        str(query_json),
        "--mask-prob",
        str(mask_prob),
        "--num-seeds",
        str(num_seeds),
        "--num-samples",
        str(num_samples),
        "--output-dir",
        str(out_samples),
    ]
    _write_manifest(
        output,
        method="afsample3",
        env="of3p",
        extra={"mask_prob": mask_prob, "argv": argv},
    )
    if dry_run:
        typer.echo(f"dry-run: {' '.join(argv)}")
        raise typer.Exit(0)
    t0 = time.time()
    rc = _stack_run("of3p", argv)
    wall = time.time() - t0
    if rc != 0:
        raise typer.Exit(rc)
    _adapt_samples(
        samples_dir=out_samples,
        topo_npz=topo_npz,
        run_dir=output,
        sampling_mode=BaselineMode.AFSAMPLE3.value,
        wall_seconds=wall,
        n_model_forwards=num_seeds * num_samples,
        max_samples=None,
    )


@external_app.command("shallow-msa")
def shallow_msa(
    output: Annotated[Path, typer.Option("--output", "-o")],
    query_json: Annotated[Path, typer.Option("--query-json")],
    max_msa_rows: Annotated[int, typer.Option("--max-msa-rows")] = 8,
    num_seeds: Annotated[int, typer.Option("--num-seeds")] = 20,
    num_samples: Annotated[int, typer.Option("--num-samples")] = 5,
    topo_npz: Annotated[Path | None, typer.Option("--topo-npz")] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
) -> None:
    """Shallow MSA subsampling on OF3p (default 8 rows vs 1024)."""
    root = _repo()
    runner = root / "scripts" / "run_of3p_afsample3.py"
    out_samples = output / "raw_samples"
    argv = [
        "python",
        str(runner),
        "--query-json",
        str(query_json),
        "--mask-prob",
        "0.0",
        "--max-msa-rows",
        str(max_msa_rows),
        "--num-seeds",
        str(num_seeds),
        "--num-samples",
        str(num_samples),
        "--output-dir",
        str(out_samples),
    ]
    _write_manifest(
        output,
        method="shallow_msa",
        env="of3p",
        extra={"max_msa_rows": max_msa_rows, "argv": argv},
    )
    if dry_run:
        typer.echo(f"dry-run: {' '.join(argv)}")
        raise typer.Exit(0)
    t0 = time.time()
    rc = _stack_run("of3p", argv)
    wall = time.time() - t0
    if rc != 0:
        raise typer.Exit(rc)
    _adapt_samples(
        samples_dir=out_samples,
        topo_npz=topo_npz,
        run_dir=output,
        sampling_mode=BaselineMode.SHALLOW_MSA.value,
        wall_seconds=wall,
        n_model_forwards=num_seeds * num_samples,
        max_samples=None,
    )


@external_app.command("conformix")
def conformix(
    output: Annotated[Path, typer.Option("--output", "-o")],
    fasta: Annotated[Path, typer.Option("--fasta", help="Input FASTA")],
    num_twist_targets: Annotated[int, typer.Option("--num-twist-targets")] = 10,
    samples_per_target: Annotated[int, typer.Option("--samples-per-target")] = 2,
    topo_npz: Annotated[Path | None, typer.Option("--topo-npz")] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
) -> None:
    """ConforMix-RMSD on Boltz-1 fork (isolated ``conformix`` env)."""
    out_samples = output / "raw_samples"
    out_samples.mkdir(parents=True, exist_ok=True)
    argv = [
        "python",
        "-m",
        "boltz.run_conformixrmsd_boltz",
        "--fasta_path",
        str(fasta),
        "--out_dir",
        str(out_samples),
        "--num_twist_targets",
        str(num_twist_targets),
        "--samples_per_target",
        str(samples_per_target),
        "--structured_regions_only",
    ]
    _write_manifest(output, method="conformix", env="conformix", extra={"argv": argv})
    if dry_run:
        typer.echo(f"dry-run: {' '.join(argv)}")
        raise typer.Exit(0)
    t0 = time.time()
    rc = _stack_run("conformix", argv)
    wall = time.time() - t0
    if rc != 0:
        raise typer.Exit(rc)
    _adapt_samples(
        samples_dir=out_samples,
        topo_npz=topo_npz,
        run_dir=output,
        sampling_mode=BaselineMode.CONFORMIX.value,
        wall_seconds=wall,
        n_model_forwards=num_twist_targets * samples_per_target,
        max_samples=None,
    )


@external_app.command("adapt")
def adapt_only(
    samples_dir: Annotated[Path, typer.Option("--samples-dir")],
    output: Annotated[Path, typer.Option("--output", "-o")],
    sampling_mode: Annotated[str, typer.Option("--sampling-mode")],
    topo_npz: Annotated[Path, typer.Option("--topo-npz")],
    max_samples: Annotated[int | None, typer.Option("--max-samples")] = None,
) -> None:
    """Re-adapt an existing CIF/PDB directory into ``tps_terminal_ensemble.npz``."""
    path = _adapt_samples(
        samples_dir=samples_dir,
        topo_npz=topo_npz,
        run_dir=output,
        sampling_mode=sampling_mode,
        wall_seconds=0.0,
        n_model_forwards=0,
        max_samples=max_samples,
    )
    typer.echo(f"Wrote {path}")
