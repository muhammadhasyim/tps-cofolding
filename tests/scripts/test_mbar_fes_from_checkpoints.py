"""Offline MBAR driver over a finished run directory.

The point of the driver is that the epoch partition is a *post-hoc* choice:
the sampler archives snapshots, and the analyst decides afterwards how coarsely
to group them. These tests build a minimal run tree and check that the driver
finds the newest CV dump, honours the archived ladder, and re-partitions
epochs on request.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tps_cofolding.evaluation.tps.bias_epochs import write_bias_epoch_snapshot
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias

from scripts.mbar_fes_from_checkpoints import build_parser, main, rebuild_mbar_fes

KAPPA = 0.4
DIM = 4


def _sample_rows(replica_idx: int, c: float, n: int, *, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    var_biased = c * c / (1.0 + KAPPA * c * c)
    eta = rng.normal(0.0, c, size=(n, DIM))
    eta[:, 0] = rng.normal(0.0, np.sqrt(var_biased), size=n)
    return [
        {
            "replica_idx": replica_idx,
            "mc_step": step,
            "cv": [float(vec[0])],
            "explore_bias_kbt": 0.5 * KAPPA * float(vec[0]) ** 2,
            "path_eps_quadratic": float(np.dot(vec, vec)),
            "path_score_linear": 0.0,
            "path_score_quadratic": 0.0,
            "path_noise_dof": float(DIM),
            "tempering_mode": "noise_tempering_edm",
        }
        for step, vec in enumerate(eta)
    ]


def _rung(replica_idx: int, c: float) -> dict[str, float]:
    return {
        "replica_idx": replica_idx,
        "gamma": 1.0 / (c * c),
        "c": c,
        "bias_scale": 1.0,
    }


def _write_run(
    root: Path,
    *,
    steps: tuple[int, ...] = (100, 400),
    with_ladder: bool = True,
    n_epochs: int = 0,
) -> Path:
    """A run tree with one CV dump per generation, newest last."""
    for step in steps:
        gen = root / "checkpoints" / f"step_{step:012d}-gen"
        gen.mkdir(parents=True, exist_ok=True)
        rows = _sample_rows(0, 1.0, 300, seed=step) + _sample_rows(
            1, 1.3, 300, seed=step + 1,
        )
        payload = {
            "samples": rows,
            "tempering_mode": "noise_tempering_edm",
            "dump_cvs": ["cv0", "cv1"],
        }
        if with_ladder:
            payload["replica_ladder"] = [_rung(0, 1.0), _rung(1, 1.3)]
        (gen / "all_replicas_cv_dump.json").write_text(json.dumps(payload))

    for index in range(n_epochs):
        bias = TorchOPESBias(ndim=1, kbt=1.0, barrier=5.0, biasfactor=10.0, device="cpu")
        bias._add_kernel(  # noqa: SLF001
            torch.tensor([0.02 * index], dtype=torch.float64),
            torch.tensor([0.6], dtype=torch.float64),
            1.0,
        )
        write_bias_epoch_snapshot(
            bias, root, epoch_index=index, mc_step=75 * index,
        )
    return root


# --- the core rebuild -----------------------------------------------------


def test_max_replica_truncates_ladder_and_samples(tmp_path: Path) -> None:
    run = _write_run(tmp_path)
    full = rebuild_mbar_fes(run, out_path=run / "mbar_all.json")
    cut = rebuild_mbar_fes(
        run,
        out_path=run / "mbar_r0.json",
        max_replica=0,
    )
    assert full.get("mbar_n_states") == 2
    assert cut.get("max_replica") == 0
    assert cut.get("n_replicas_used") == 1
    assert cut["n_samples"] <= full["n_samples"]


def test_rebuilds_a_surface_from_the_newest_dump(tmp_path: Path) -> None:
    run = _write_run(tmp_path)
    result = rebuild_mbar_fes(run, out_path=run / "mbar.json")

    assert result["estimator"] == "mbar"
    assert result["mbar_n_states"] == 2
    assert (run / "mbar.json").is_file()


def test_recovers_the_analytic_free_energy(tmp_path: Path) -> None:
    run = _write_run(tmp_path)
    result = rebuild_mbar_fes(run, out_path=run / "mbar.json", burnin_fraction=0.0)
    expected = 0.5 * np.log1p(KAPPA * np.array([1.0, 1.3]) ** 2)
    np.testing.assert_allclose(
        result["mbar_free_energies_kbt"], expected - expected[0], atol=0.08,
    )


def test_the_newest_generation_wins(tmp_path: Path) -> None:
    """Generations accumulate; the driver must not analyse a stale one."""
    run = _write_run(tmp_path, steps=(100, 400, 250))
    result = rebuild_mbar_fes(run, out_path=run / "mbar.json")
    assert result["source_mc_step"] == 400


def test_bias_epochs_are_picked_up_when_present(tmp_path: Path) -> None:
    run = _write_run(tmp_path, n_epochs=3)
    result = rebuild_mbar_fes(run, out_path=run / "mbar.json")
    assert result["mbar_n_states"] == 2 * 3
    assert "adiabatic_ok" in result["adiabaticity"]


def test_epochs_can_be_regrouped_without_touching_the_sampler(tmp_path: Path) -> None:
    """The whole reason the driver exists: coarser epochs, same archive."""
    run = _write_run(tmp_path, n_epochs=4)
    fine = rebuild_mbar_fes(run, out_path=run / "fine.json")
    coarse = rebuild_mbar_fes(run, out_path=run / "coarse.json", epoch_group=2)
    assert fine["mbar_n_states"] == 8
    assert coarse["mbar_n_states"] == 4


def test_grouping_every_epoch_together_is_the_static_reading(tmp_path: Path) -> None:
    run = _write_run(tmp_path, n_epochs=4)
    result = rebuild_mbar_fes(run, out_path=run / "one.json", epoch_group=0)
    assert result["mbar_n_states"] == 2


def test_an_epoch_nobody_sampled_gets_no_state(tmp_path: Path) -> None:
    """Snapshots run past the last sample; empty states would be ill-posed."""
    run = _write_run(tmp_path, n_epochs=2)
    bias = TorchOPESBias(ndim=1, kbt=1.0, barrier=5.0, biasfactor=10.0, device="cpu")
    bias._add_kernel(  # noqa: SLF001
        torch.tensor([0.5], dtype=torch.float64),
        torch.tensor([0.6], dtype=torch.float64),
        1.0,
    )
    write_bias_epoch_snapshot(bias, run, epoch_index=9, mc_step=100_000)

    result = rebuild_mbar_fes(run, out_path=run / "mbar.json")
    assert result["mbar_n_states"] == 2 * 2


# --- failure modes --------------------------------------------------------


def test_a_dump_without_a_ladder_is_refused(tmp_path: Path) -> None:
    """Guessing the resolved (gamma, c) from the mode would be a silent error."""
    run = _write_run(tmp_path, with_ladder=False)
    with pytest.raises(ValueError, match="replica_ladder"):
        rebuild_mbar_fes(run, out_path=run / "mbar.json")


def test_an_empty_run_directory_is_refused(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="all_replicas_cv_dump"):
        rebuild_mbar_fes(tmp_path, out_path=tmp_path / "mbar.json")


def test_an_explicit_ladder_overrides_the_dump(tmp_path: Path) -> None:
    run = _write_run(tmp_path, with_ladder=False)
    result = rebuild_mbar_fes(
        run,
        out_path=run / "mbar.json",
        replica_ladder=[_rung(0, 1.0), _rung(1, 1.3)],
    )
    assert result["estimator"] == "mbar"


# --- command line ---------------------------------------------------------


def test_default_output_name_is_the_canonical_one(tmp_path: Path) -> None:
    run = _write_run(tmp_path)
    assert main([str(run)]) == 0
    assert (run / "all_replicas_mbar_fes.json").is_file()


def test_cli_reports_failure_without_raising(tmp_path: Path) -> None:
    assert main([str(tmp_path)]) == 1


def test_parser_exposes_the_epoch_grouping() -> None:
    args = build_parser().parse_args(["run", "--epoch-group", "3"])
    assert args.epoch_group == 3
