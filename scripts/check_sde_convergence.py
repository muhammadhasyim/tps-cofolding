#!/usr/bin/env python3
"""Establish that SDE discretization error is negligible at the campaign's step counts.

The ablation matrix reads free energies off two backends and places them on one
absolute scale. Matching ``n_sde_steps`` does not underwrite that: Boltz spans
3.44 log-sigma units at 64 stochastic-Heun steps (37 NFE per log-sigma unit)
while OF3p spans 12.9 at 200 reverse-SDE Euler steps (15.5 per unit), so the two
numbers are not comparable and OF3p is the coarser side by more than a factor of
two. What underwrites the common scale is each backend's discretization error
being negligible *at the step count it will run*, which is a statement about the
observable and is therefore tested on the observable: the 1-D FES along the
reweight CV must stop moving, within Monte Carlo error, between the two largest
step counts tried.

Three modes:

``run``
    One short cell at one step count. The only mode that touches a GPU. Writes
    the cell's reweight-CV samples and importance weights to
    ``<report-dir>/steps_<n>/cv_samples.json``. Every step count must be given
    the *same* ``--seed``: the comparison is between discretizations, and
    different random draws would confound it with ordinary sampling noise.

``extract``
    Re-derive a cell's ``cv_samples.json`` from a run directory that already
    exists, without rolling anything out. Needs no GPU and no model. Split out
    from ``run`` so a reweighting choice can be revisited without paying for the
    rollout again.

``report``
    Read every ``steps_*/cv_samples.json`` under the report directory, build each
    one's FES on the *shared* grid the campaign itself reports on, and test the
    two largest step counts against their bootstrap error. Needs no GPU and no
    model. Exits non-zero when the FES is still moving.

``rollout.n_sde_steps`` is overridden by writing a patched copy of the campaign
YAML into the cell directory rather than by flag alone, because
``--n-sde-steps`` does not reach the Boltz stochastic-Heun kernel on its own
(see :func:`_write_cell_campaign`). Run from the repo root: campaign YAMLs
reference ``data/...`` paths relative to the working directory, not to
themselves.

Boltz cell (default pixi environment)::

    for n in 32 64 128; do
      pixi run python scripts/check_sde_convergence.py run \
          --yaml data/campaigns/studies/ablation_5x11/oneopes_chignolin_opes_composite_pt_metad.yaml \
          --n-sde-steps "$n" --report-dir outputs/gates/sde_convergence/chignolin \
          --n-rounds 400 --seed 20260911 --device cuda:0
    done
    pixi run python scripts/check_sde_convergence.py report \
        --report-dir outputs/gates/sde_convergence/chignolin

OF3p cell (``of3p`` pixi environment), which is the side to weight effort on::

    for n in 100 200 400; do
      pixi run -e of3p python scripts/check_sde_convergence.py run \
          --yaml data/campaigns/studies/ablation_5x11/oneopes_confornets_PF0708_opes_composite_pt_metad.yaml \
          --n-sde-steps "$n" --report-dir outputs/gates/sde_convergence/pf0708 \
          --n-rounds 600 --seed 20260911 --device cuda:0
    done
    pixi run python scripts/check_sde_convergence.py report \
        --report-dir outputs/gates/sde_convergence/pf0708
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from tps_cofolding.evaluation.tps.oneopes_cv_dump import stable_weights_from_logw
from tps_cofolding.evaluation.tps.oneopes_fes import (
    filter_replica_samples,
    resolve_pooling_policy,
    reweight_log_weights_pooled,
)
from tps_cofolding.evaluation.tps.sde_convergence import (
    DEFAULT_N_BOOTSTRAP,
    FAMILY_WISE_ALPHA,
    FesGrid,
    StepCell,
    assess_step_counts,
)

logger = logging.getLogger("sde_convergence")

#: Per-cell sample file. ``report`` mode globs for it, so the name is shared
#: rather than reconstructed in two places.
CV_SAMPLES_NAME = "cv_samples.json"

#: Per-cell directory prefix; the suffix is the step count.
CELL_DIR_PREFIX = "steps_"

#: Patched campaign YAML written per cell, kept next to the samples so the run
#: that produced them is reproducible from the report directory alone.
CELL_CAMPAIGN_NAME = "campaign.yaml"

#: Artifact the extraction reads. It carries the raw per-sample CV rows;
#: ``replica0_cv_dump.json`` does not.
CV_DUMP_NAME = "all_replicas_cv_dump.json"


# --- campaign reading ---------------------------------------------------------


def _load_campaign(path: Path) -> dict[str, Any]:
    """Parse a campaign YAML, insisting on a mapping root."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"campaign YAML root must be a mapping: {path}")
    return data


def _reweight_fes_cfg(campaign: dict[str, Any]) -> dict[str, Any]:
    """The ``study.fes`` block, which fixes the CV, the grid and the burn-in.

    Taken from the campaign rather than from flags so the gate's curve is the
    one the campaign will report, on the same bins.
    """
    fes_cfg = ((campaign.get("study") or {}).get("fes")) or {}
    if not fes_cfg:
        raise ValueError(
            "campaign has no study.fes block; the gate needs reweight_cv plus "
            "grid_min/grid_max/n_bins to bin every step count identically",
        )
    if not fes_cfg.get("reweight_cv"):
        raise ValueError(
            "study.fes has no reweight_cv; the gate compares the FES along that "
            "CV and cannot pick one for you",
        )
    return dict(fes_cfg)


def _campaign_kbt(campaign: dict[str, Any]) -> float:
    """``bias.kbt`` in kJ/mol, the energy unit the campaign's FES is reported in."""
    kbt = (campaign.get("bias") or {}).get("kbt")
    if kbt is None:
        raise ValueError(
            "campaign has no bias.kbt; the FES would come out in unknown units",
        )
    return float(kbt)


def _write_cell_campaign(
    campaign: dict[str, Any], *, n_sde_steps: int, destination: Path,
) -> Path:
    """Patch both step-count keys and write the cell's own campaign YAML.

    ``--n-sde-steps`` is a real ``oneopes`` flag and does override
    ``system.diffusion_steps``, but it does not reliably reach the Boltz
    stochastic-Heun kernel: ``build_boltz_inference_session`` already calls
    ``core.build_schedule(diffusion_steps)``, and ``BoltzHeunKernel`` only
    rebuilds the schedule ``if self._core._schedule is None``, so the override
    schedule is never built (the OF3p reverse-SDE kernel rebuilds
    unconditionally and is unaffected). Patching ``system.diffusion_steps``
    makes the session build the intended schedule in the first place, which is
    correct on both backends and does not depend on that ordering.

    ``rollout.n_sde_steps`` is patched to the same value because the two keys
    disagreeing is a silent inconsistency: ``_resolved_n_steps`` reads only
    ``system.diffusion_steps``, so a stale ``rollout.n_sde_steps`` would be
    recorded in the run's own metadata while a different count was integrated.
    """
    patched = json.loads(json.dumps(campaign))
    patched.setdefault("system", {})["diffusion_steps"] = int(n_sde_steps)
    patched.setdefault("rollout", {})["n_sde_steps"] = int(n_sde_steps)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        yaml.safe_dump(patched, sort_keys=False), encoding="utf-8",
    )
    return destination


def cell_dir(report_dir: Path, n_sde_steps: int) -> Path:
    """Directory holding one step count's campaign, run and samples."""
    return Path(report_dir) / f"{CELL_DIR_PREFIX}{int(n_sde_steps)}"


# --- sample extraction (no GPU, no model) -------------------------------------


def _resolve_cv_column(reweight_cv: str, stored_cv_names: list[str]) -> int:
    """Column index of ``reweight_cv`` among the dump's stored CV names.

    Strict on purpose. ``oneopes._resolve_reweight_cv_index`` falls back to
    column 0 with a warning when the name is absent, which is defensible for a
    plot but not here: the gate would then compare two step counts along a CV
    nobody asked for and report a verdict about the wrong observable.
    """
    if not stored_cv_names:
        raise ValueError(
            f"{CV_DUMP_NAME} records no stored_cv_names, so the column holding "
            f"{reweight_cv!r} cannot be identified",
        )
    if reweight_cv not in stored_cv_names:
        raise ValueError(
            f"reweight CV {reweight_cv!r} is not among the dumped CVs "
            f"{stored_cv_names}; add it to study.fes.dump_cvs and re-run rather "
            "than comparing a different CV",
        )
    return stored_cv_names.index(reweight_cv)


def _campaign_bias_sharing(campaign: dict[str, Any]) -> str:
    """``replicas.bias_sharing``, which decides the valid SNIS pooling policy.

    Read from the campaign rather than from the CV dump. The dump does now
    record ``bias_sharing``, but it did not always, and a dump written before
    that omits the key entirely -- indistinguishable, to a reader that trusts
    the artifact, from a run that really was ``global``. Getting this wrong is
    not a noisy FES but a wrong one: a ``per_group`` ladder pooled globally
    hands every rung equal mass, where its valid estimator is ``opes_r0``. The
    campaign always states it, so it is the safer source for a gate.
    """
    replicas = campaign.get("replicas") or {}
    sharing = replicas.get("bias_sharing")
    if sharing is None:
        # Matches resolve_pooling_policy's own default, and is only reached for
        # a campaign that never set the key.
        return "global"
    return str(sharing).strip().lower()


def extract_cv_samples(
    run_dir: Path,
    *,
    reweight_cv: str,
    burnin_fraction: float,
    bias_sharing: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Reweight-CV values and importance weights from a completed run.

    Reuses the study's own reweighting rather than recomputing it: the pooling
    policy comes from :func:`resolve_pooling_policy`, so a ``per_group`` ladder
    is restricted to its untempered group (``opes_r0``) exactly as the campaign
    does, and the log weights come from
    :func:`reweight_log_weights_pooled`, which marks burned-in and non-base-rung
    samples ``-inf`` rather than down-weighting them.

    Parameters
    ----------
    run_dir :
        Directory containing ``all_replicas_cv_dump.json``.
    reweight_cv :
        CV name from ``study.fes.reweight_cv``.
    burnin_fraction :
        Leading fraction of each rung's own ``mc_step`` order to discard.
    bias_sharing :
        ``replicas.bias_sharing`` from the campaign; see
        :func:`_campaign_bias_sharing` for why it cannot come from the dump.

    Returns
    -------
    values : numpy.ndarray
        Reweight-CV samples with a finite weight, in CV units.
    weights : numpy.ndarray
        Matching non-negative importance weights, unnormalized.
    meta : dict
        Counts and the policy used, for the cell file's provenance.

    Raises
    ------
    FileNotFoundError
        If the dump is absent. The study writes it through
        ``try_write_all_replicas_cv_dump``, which logs and swallows any failure,
        so a missing dump is a silently failed run and must stop the gate rather
        than be worked around.
    """
    dump_path = Path(run_dir) / CV_DUMP_NAME
    if not dump_path.is_file():
        raise FileNotFoundError(
            f"{dump_path} is missing. The study writes it via "
            "try_write_all_replicas_cv_dump, which logs and swallows failures, "
            "so check the run log for a CV-dump warning; without the raw samples "
            "there is nothing to bin",
        )
    dump = json.loads(dump_path.read_text(encoding="utf-8"))
    rows = filter_replica_samples(dump.get("samples") or [])
    if not rows:
        raise ValueError(f"{dump_path} holds no replica CV samples")

    stored_cv_names = [str(name) for name in (dump.get("stored_cv_names") or [])]
    column = _resolve_cv_column(reweight_cv, stored_cv_names)

    tempering_mode = dump.get("tempering_mode")
    policy = resolve_pooling_policy(tempering_mode, bias_sharing=str(bias_sharing))
    ladder = dump.get("replica_ladder") or []
    bias_scale = {
        int(rung["replica_idx"]): float(rung.get("bias_scale", 1.0))
        for rung in ladder
        if "replica_idx" in rung
    }
    log_w = reweight_log_weights_pooled(
        rows,
        kbt0=1.0,
        policy=policy,
        tempering_mode=tempering_mode,
        bias_scale_by_replica=bias_scale or None,
        burnin_fraction=float(burnin_fraction),
    )
    # kbt0=1 because the stored bias is already in kBT; the FES is put into the
    # campaign's energy unit once, by kt in the report, not twice.
    keep = np.isfinite(log_w)
    if not keep.any():
        raise ValueError(
            f"{dump_path}: every sample was excluded by policy {policy!r} with "
            f"burnin_fraction={burnin_fraction}; nothing survives to reweight",
        )

    cv = np.asarray([row.cv for row in rows], dtype=np.float64)
    if cv.ndim == 1:
        cv = cv.reshape(-1, 1)
    if column >= cv.shape[1]:
        raise ValueError(
            f"reweight CV {reweight_cv!r} is column {column} but the samples "
            f"carry only {cv.shape[1]} CV column(s)",
        )
    values = cv[keep, column]
    weights = stable_weights_from_logw(log_w[keep])
    meta = {
        "pooling_policy": policy,
        "tempering_mode": tempering_mode,
        "bias_sharing": str(bias_sharing),
        "burnin_fraction": float(burnin_fraction),
        "cv_column": int(column),
        "stored_cv_names": stored_cv_names,
        "n_samples_dumped": int(len(rows)),
        "n_samples_reweighted": int(values.size),
    }
    return values, weights, meta


def write_cv_samples(
    path: Path,
    *,
    n_sde_steps: int,
    reweight_cv: str,
    kbt: float,
    grid: FesGrid,
    values: np.ndarray,
    weights: np.ndarray,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Write one cell's samples, with the grid and CV it must be compared on."""
    payload: dict[str, Any] = {
        "n_sde_steps": int(n_sde_steps),
        "reweight_cv": str(reweight_cv),
        "kbt": float(kbt),
        "grid": {
            "grid_min": float(grid.grid_min),
            "grid_max": float(grid.grid_max),
            "n_bins": int(grid.n_bins),
        },
        "values": [float(v) for v in np.asarray(values).reshape(-1)],
        "weights": [float(w) for w in np.asarray(weights).reshape(-1)],
    }
    if meta:
        payload.update(meta)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _load_cv_samples(path: Path) -> dict[str, Any]:
    """Read one cell file, insisting on everything the comparison needs."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    required = ("n_sde_steps", "reweight_cv", "kbt", "grid", "values", "weights")
    missing = [key for key in required if payload.get(key) is None]
    if missing:
        raise ValueError(f"{path} is missing {missing}")
    if len(payload["values"]) != len(payload["weights"]):
        raise ValueError(
            f"{path} has {len(payload['values'])} values but "
            f"{len(payload['weights'])} weights",
        )
    return payload


# --- modes --------------------------------------------------------------------


def run_cell(args: argparse.Namespace) -> int:
    """Roll out one step count and extract its reweight-CV samples."""
    # Heavy: pulls in torch and the whole study stack. Kept local so ``report``
    # and ``extract`` stay importable on a machine with neither GPU nor model.
    from tps_cofolding.evaluation.tps.studies import oneopes

    campaign_path = Path(args.yaml)
    campaign = _load_campaign(campaign_path)
    fes_cfg = _reweight_fes_cfg(campaign)
    grid = FesGrid.from_fes_cfg(fes_cfg)
    kbt = _campaign_kbt(campaign)

    steps = int(args.n_sde_steps)
    cell = cell_dir(Path(args.report_dir), steps)
    cell.mkdir(parents=True, exist_ok=True)
    cell_yaml = _write_cell_campaign(
        campaign, n_sde_steps=steps, destination=cell / CELL_CAMPAIGN_NAME,
    )
    run_dir = cell / "run"

    argv = [
        "--yaml",
        str(cell_yaml),
        "--output",
        str(run_dir),
        "--n-rounds",
        str(int(args.n_rounds)),
        "--n-sde-steps",
        str(steps),
        "--device",
        str(args.device),
        "--seed",
        str(int(args.seed)),
        "--n-walkers",
        str(int(args.n_walkers)),
        "--collect-replica0-interval",
        "1",
        "--resume",
        str(args.resume),
    ]
    logger.info(
        "cell n_sde_steps=%d: oneopes %s", steps, " ".join(argv),
    )
    status = oneopes.main(argv)
    if status != 0:
        raise RuntimeError(
            f"the {steps}-step cell's rollout exited {status}; its samples would "
            "be a partial run and are not extracted",
        )

    values, weights, meta = extract_cv_samples(
        run_dir,
        reweight_cv=str(fes_cfg["reweight_cv"]),
        burnin_fraction=float(fes_cfg.get("burnin_fraction") or 0.0),
        bias_sharing=_campaign_bias_sharing(campaign),
    )
    meta["campaign_yaml"] = str(campaign_path)
    meta["run_dir"] = str(run_dir)
    meta["seed"] = int(args.seed)
    meta["n_rounds"] = int(args.n_rounds)
    out = write_cv_samples(
        cell / CV_SAMPLES_NAME,
        n_sde_steps=steps,
        reweight_cv=str(fes_cfg["reweight_cv"]),
        kbt=kbt,
        grid=grid,
        values=values,
        weights=weights,
        meta=meta,
    )
    logger.info(
        "wrote %s: %d reweighted samples along %s under policy %s",
        out,
        values.size,
        fes_cfg["reweight_cv"],
        meta["pooling_policy"],
    )
    return 0


def run_extract(args: argparse.Namespace) -> int:
    """Re-derive one cell's samples from a run directory that already exists."""
    campaign_path = Path(args.yaml)
    campaign = _load_campaign(campaign_path)
    fes_cfg = _reweight_fes_cfg(campaign)
    grid = FesGrid.from_fes_cfg(fes_cfg)
    steps = int(args.n_sde_steps)
    cell = cell_dir(Path(args.report_dir), steps)
    run_dir = Path(args.run_dir) if args.run_dir else cell / "run"

    values, weights, meta = extract_cv_samples(
        run_dir,
        reweight_cv=str(fes_cfg["reweight_cv"]),
        burnin_fraction=float(fes_cfg.get("burnin_fraction") or 0.0),
        bias_sharing=_campaign_bias_sharing(campaign),
    )
    meta["campaign_yaml"] = str(campaign_path)
    meta["run_dir"] = str(run_dir)
    out = write_cv_samples(
        cell / CV_SAMPLES_NAME,
        n_sde_steps=steps,
        reweight_cv=str(fes_cfg["reweight_cv"]),
        kbt=_campaign_kbt(campaign),
        grid=grid,
        values=values,
        weights=weights,
        meta=meta,
    )
    logger.info("wrote %s: %d reweighted samples", out, values.size)
    return 0


def _collect_cells(report_dir: Path) -> list[dict[str, Any]]:
    """Every cell file under ``report_dir``, ordered by step count."""
    paths = sorted(Path(report_dir).glob(f"{CELL_DIR_PREFIX}*/{CV_SAMPLES_NAME}"))
    if not paths:
        raise FileNotFoundError(
            f"no {CV_SAMPLES_NAME} found under {report_dir} "
            f"({CELL_DIR_PREFIX}<n>/{CV_SAMPLES_NAME}); run the cells first",
        )
    cells = [_load_cv_samples(path) for path in paths]
    return sorted(cells, key=lambda cell: int(cell["n_sde_steps"]))


def _shared_grid(cells: list[dict[str, Any]]) -> tuple[FesGrid, str, float]:
    """The one grid, CV and temperature every cell must agree on.

    A bin-by-bin comparison across different binnings, different CVs or
    different energy units is meaningless, so a disagreement is refused rather
    than resolved by picking one.
    """
    grids = {
        (
            float(cell["grid"]["grid_min"]),
            float(cell["grid"]["grid_max"]),
            int(cell["grid"]["n_bins"]),
        )
        for cell in cells
    }
    if len(grids) != 1:
        raise ValueError(
            f"the cells disagree about the reweight-FES grid: {sorted(grids)}; "
            "regenerate them from one campaign YAML",
        )
    cvs = {str(cell["reweight_cv"]) for cell in cells}
    if len(cvs) != 1:
        raise ValueError(
            f"the cells disagree about the reweight CV: {sorted(cvs)}",
        )
    kbts = {round(float(cell["kbt"]), 9) for cell in cells}
    if len(kbts) != 1:
        raise ValueError(
            f"the cells disagree about bias.kbt: {sorted(kbts)}; the FES would "
            "be in two different energy units",
        )
    grid_min, grid_max, n_bins = next(iter(grids))
    return (
        FesGrid(grid_min=grid_min, grid_max=grid_max, n_bins=n_bins),
        next(iter(cvs)),
        next(iter(kbts)),
    )


def run_report(args: argparse.Namespace) -> int:
    """Build every cell's FES on the shared grid and test the two largest."""
    report_dir = Path(args.report_dir)
    cells = _collect_cells(report_dir)
    grid, reweight_cv, kbt = _shared_grid(cells)

    assessment = assess_step_counts(
        [
            StepCell(
                n_sde_steps=int(cell["n_sde_steps"]),
                values=np.asarray(cell["values"], dtype=np.float64),
                weights=np.asarray(cell["weights"], dtype=np.float64),
            )
            for cell in cells
        ],
        grid=grid,
        kt=kbt,
        n_boot=int(args.n_boot),
        seed=int(args.seed),
        alpha=float(args.alpha),
    )
    verdict = assessment.verdict

    print(f"reweight CV       : {reweight_cv}")
    print(
        f"grid              : [{grid.grid_min}, {grid.grid_max}] "
        f"in {grid.n_bins} bins of {grid.bin_width:.4g}",
    )
    print(f"energy unit (kbt) : {kbt:.6g}")
    print(f"{'steps':>7} {'samples':>9} {'ESS':>10} {'ESS/N':>8} {'bins>=10':>9}")
    for steps in assessment.step_counts:
        fes = assessment.fes_by_step[steps]
        print(
            f"{steps:>7} {fes.n_in_grid:>9} {fes.ess:>10.1f} "
            f"{fes.ess_fraction:>8.3f} {int(fes.adequately_populated().sum()):>9}",
        )
    print(
        f"\ncompared {assessment.coarse_steps} vs {assessment.fine_steps} over "
        f"{verdict.n_bins_compared} bins",
    )
    print(
        f"  max |dF|        : {verdict.max_abs_deviation:.4g} "
        f"(mean {verdict.mean_abs_deviation:.4g})",
    )
    print(f"  fitted offset   : {verdict.offset_shift:.4g}")
    print(
        f"  max z           : {verdict.max_z:.3f} vs Bonferroni "
        f"{verdict.z_critical:.3f} at family-wise alpha={verdict.family_wise_alpha:g}",
    )
    print(f"  detectable |dF| : {verdict.detectable_deviation:.4g}")
    print(f"  verdict         : {'CONVERGED' if verdict.converged else 'STILL MOVING'}")
    print(f"  {verdict.reason}")

    if args.report_json:
        out = Path(args.report_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "report_dir": str(report_dir),
                    "reweight_cv": reweight_cv,
                    "kbt": kbt,
                    "grid": {
                        "grid_min": grid.grid_min,
                        "grid_max": grid.grid_max,
                        "n_bins": grid.n_bins,
                    },
                    "n_boot": int(args.n_boot),
                    "seed": int(args.seed),
                    "step_counts": [int(s) for s in assessment.step_counts],
                    "compared": [
                        int(assessment.coarse_steps),
                        int(assessment.fine_steps),
                    ],
                    "fes_by_step": {
                        str(steps): {
                            "centers": grid.centers.tolist(),
                            "fes": [
                                None if not np.isfinite(v) else float(v)
                                for v in assessment.fes_by_step[steps].fes
                            ],
                            "stderr": [
                                None if not np.isfinite(v) else float(v)
                                for v in assessment.stderr_by_step[steps]
                            ],
                            "bin_effective_count": assessment.fes_by_step[
                                steps
                            ].bin_effective_count.tolist(),
                            "ess": assessment.fes_by_step[steps].ess,
                            "n_in_grid": assessment.fes_by_step[steps].n_in_grid,
                        }
                        for steps in assessment.step_counts
                    },
                    "verdict": verdict.to_dict(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        logger.info("wrote %s", out)

    if not verdict.converged:
        logger.error(
            "the FES is still moving between %d and %d steps: %s",
            assessment.coarse_steps,
            assessment.fine_steps,
            verdict.reason,
        )
        return 1
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("mode", choices=("run", "extract", "report"))
    p.add_argument(
        "--yaml", default=None, help="campaign YAML (run, extract)",
    )
    p.add_argument(
        "--report-dir",
        required=True,
        help="holds one steps_<n>/ directory per step count",
    )
    p.add_argument(
        "--n-sde-steps",
        type=int,
        default=None,
        help="integrator steps for this cell (run, extract)",
    )
    p.add_argument(
        "--run-dir",
        default=None,
        help="extract: run directory, if not <report-dir>/steps_<n>/run",
    )
    p.add_argument("--n-rounds", type=int, default=400, help="run: MC rounds")
    p.add_argument("--n-walkers", type=int, default=1)
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--resume",
        choices=("auto", "required", "never"),
        default="never",
        help="run: resume policy; 'never' keeps each cell a clean rollout",
    )
    p.add_argument(
        "--seed",
        type=int,
        required=True,
        help=(
            "run: master RNG seed, which must be identical across step counts "
            "so the comparison is between discretizations rather than between "
            "random draws. report: bootstrap seed"
        ),
    )
    p.add_argument(
        "--n-boot",
        type=int,
        default=DEFAULT_N_BOOTSTRAP,
        help="report: bootstrap replicates per cell",
    )
    p.add_argument(
        "--alpha",
        type=float,
        default=FAMILY_WISE_ALPHA,
        help="report: family-wise false-positive rate over the compared bins",
    )
    p.add_argument("--report-json", default=None, help="report: write the verdict here")
    args = p.parse_args(argv)

    if args.mode in ("run", "extract"):
        for flag, value in (("--yaml", args.yaml), ("--n-sde-steps", args.n_sde_steps)):
            if value is None:
                raise SystemExit(f"{args.mode} mode requires {flag}")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.mode == "run":
        return run_cell(args)
    if args.mode == "extract":
        return run_extract(args)
    return run_report(args)


if __name__ == "__main__":
    raise SystemExit(main())
