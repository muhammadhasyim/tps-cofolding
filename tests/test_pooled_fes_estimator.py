"""Estimator selection in the pooled reweight FES writer.

MBAR is opt-in. Runs already in flight keep the per-replica estimator and the
exact output they had before, and anything that would make MBAR unsound --
a missing ladder, samples predating the persisted statistics -- falls back
rather than guessing.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tps_cofolding.enhanced.opes.bias_epochs import epoch_reweight_inputs, write_bias_epoch_snapshot
from tps_cofolding.tps.samples import ReplicaCVSample
from tps_cofolding.io.landscape_files import write_pooled_reweight_fes
from tps_cofolding.enhanced.opes.bias import TorchOPESBias
from tps_cofolding.enhanced.tempering.path_weight import PathStatSums, joint_tempering_log_weight_from_sums

KAPPA = 0.4
DIM = 4


def _rung(replica_idx: int, c: float) -> dict[str, float]:
    return {
        "replica_idx": replica_idx,
        "gamma": 1.0 / (c * c),
        "c": c,
        "bias_scale": 1.0,
    }


def _rows(replica_idx: int, c: float, n: int, *, seed: int) -> list[ReplicaCVSample]:
    rng = np.random.default_rng(seed)
    var_biased = c * c / (1.0 + KAPPA * c * c)
    eta = rng.normal(0.0, c, size=(n, DIM))
    eta[:, 0] = rng.normal(0.0, np.sqrt(var_biased), size=n)
    return [
        ReplicaCVSample(
            replica_idx=replica_idx,
            mc_step=step,
            cv=(float(vec[0]),),
            explore_bias_kbt=0.5 * KAPPA * float(vec[0]) ** 2,
            log_path_weight=_log_w(vec, c),
            path_eps_quadratic=float(np.dot(vec, vec)),
            path_score_linear=0.0,
            path_score_quadratic=0.0,
            path_noise_dof=float(DIM),
            tempering_mode="noise_tempering_edm",
        )
        for step, vec in enumerate(eta)
    ]


def _log_w(vec: np.ndarray, c: float) -> float:
    return joint_tempering_log_weight_from_sums(
        PathStatSums(float(np.dot(vec, vec)), 0.0, 0.0, float(DIM)),
        score_scale=1.0 / (c * c),
        noise_scale=c,
    )


def _ladder_rows() -> tuple[list[ReplicaCVSample], list[dict[str, float]]]:
    rows = _rows(0, 1.0, 600, seed=1) + _rows(1, 1.3, 600, seed=2)
    return rows, [_rung(0, 1.0), _rung(1, 1.3)]


def _write(tmp_path: Path, rows, **kwargs) -> dict:
    out = tmp_path / "fes.json"
    kwargs.setdefault("tempering_mode", "noise_tempering_edm")
    summary = write_pooled_reweight_fes(
        rows,
        out_path=out,
        cv_index=0,
        kbt=1.0,
        sigma=0.2,
        grid_min=-3.0,
        grid_max=3.0,
        n_bins=40,
        burnin_fraction=0.1,
        **kwargs,
    )
    assert summary is not None
    return summary


# --- the default must not move --------------------------------------------


def test_write_pooled_reweight_fes_accepts_device(tmp_path: Path) -> None:
    rows, _ = _ladder_rows()
    other = tmp_path / "default"
    other.mkdir()
    cpu = _write(tmp_path, rows, device="cpu")
    default = _write(other, rows)
    finite = np.isfinite(cpu["fes_kbt"]) & np.isfinite(default["fes_kbt"])
    np.testing.assert_allclose(cpu["fes_kbt"][finite], default["fes_kbt"][finite], rtol=1.0e-10)


def test_default_estimator_is_per_replica(tmp_path: Path) -> None:
    rows, _ = _ladder_rows()
    summary = _write(tmp_path, rows)
    assert summary["estimator"] == "per_replica"
    assert "mbar_free_energies_kbt" not in summary


def test_default_output_is_unchanged_by_the_new_keys(tmp_path: Path) -> None:
    """Opting out must leave every pre-existing field exactly as it was."""
    rows, ladder = _ladder_rows()
    plain = _write(tmp_path, rows)
    with_ladder = _write(tmp_path, rows, replica_ladder=ladder)
    for key, value in plain.items():
        if key == "estimator":
            continue
        got = with_ladder[key]
        if isinstance(value, np.ndarray):
            np.testing.assert_allclose(got, value)
        else:
            assert got == value


# --- opting in ------------------------------------------------------------


def test_mbar_estimator_records_its_diagnostics(tmp_path: Path) -> None:
    rows, ladder = _ladder_rows()
    summary = _write(tmp_path, rows, estimator="mbar", replica_ladder=ladder)

    assert summary["estimator"] == "mbar"
    assert len(summary["mbar_free_energies_kbt"]) == 2
    assert summary["mbar_n_states"] == 2
    assert 0.0 < summary["mbar_ess_over_n"] <= 1.0
    assert 0.0 <= summary["mbar_overlap_min"] <= 1.0
    assert summary["mbar_converged"] is True


def test_mbar_recovers_the_analytic_free_energy(tmp_path: Path) -> None:
    """``f_c = 0.5 log(1 + kappa c^2)`` for this synthetic ladder."""
    rows, ladder = _ladder_rows()
    summary = _write(tmp_path, rows, estimator="mbar", replica_ladder=ladder)
    expected = 0.5 * np.log1p(KAPPA * np.array([1.0, 1.3]) ** 2)
    np.testing.assert_allclose(
        summary["mbar_free_energies_kbt"], expected - expected[0], atol=0.06,
    )


def test_mbar_and_per_replica_agree_on_a_well_overlapped_ladder(tmp_path: Path) -> None:
    """Different estimators of the same thing, so the surfaces must not diverge."""
    rows, ladder = _ladder_rows()
    per_replica = _write(tmp_path, rows)
    mbar = _write(tmp_path, rows, estimator="mbar", replica_ladder=ladder)
    finite = np.isfinite(per_replica["fes_kbt"]) & np.isfinite(mbar["fes_kbt"])
    difference = np.abs(per_replica["fes_kbt"][finite] - mbar["fes_kbt"][finite])
    assert float(np.max(difference)) < 0.5


def test_the_written_json_is_serializable(tmp_path: Path) -> None:
    rows, ladder = _ladder_rows()
    _write(tmp_path, rows, estimator="mbar", replica_ladder=ladder)
    payload = json.loads((tmp_path / "fes.json").read_text())
    assert payload["estimator"] == "mbar"
    assert isinstance(payload["mbar_free_energies_kbt"], list)


def test_adiabaticity_rides_along(tmp_path: Path) -> None:
    rows, ladder = _ladder_rows()
    report = {"adiabatic_ok": False, "epsilon_max": 3.0, "n_epochs": 4}
    summary = _write(
        tmp_path, rows, estimator="mbar", replica_ladder=ladder, adiabaticity=report,
    )
    assert summary["adiabaticity"] == report


# --- multi-CV dumps against a lower-dimensional bias ----------------------


def _rows_with_wide_cv(
    replica_idx: int, c: float, n: int, *, seed: int,
) -> list[ReplicaCVSample]:
    """Rows whose ``cv`` is six wide, as ``study.fes.dump_cvs`` produces.

    The first two columns are the bias CVs; the rest are dump-only extras.
    """
    rng = np.random.default_rng(seed)
    base = _rows(replica_idx, c, n, seed=seed)
    extras = rng.normal(0.0, 1.0, size=(n, 4))
    return [
        ReplicaCVSample(
            **{
                **row.__dict__,
                "cv": (row.cv[0], 0.3 * row.cv[0], *(float(v) for v in extra)),
            },
        )
        for row, extra in zip(base, extras, strict=True)
    ]


def test_mbar_survives_a_six_cv_dump_with_a_two_dim_bias(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """The MEK1 long-run failure, end to end.

    Six dumped CVs against a two-dimensional bias used to raise inside
    ``batch_evaluate``; ``_mbar_fes_kwargs`` logged it and dropped the epoch
    inputs, so MBAR either fell back or quietly ran single-epoch. The estimator
    must now stay MBAR with no fallback reason and no warning.
    """
    rows = _rows_with_wide_cv(0, 1.0, 400, seed=11) + _rows_with_wide_cv(
        1, 1.3, 400, seed=12,
    )
    ladder = [_rung(0, 1.0), _rung(1, 1.3)]

    root = tmp_path / "run"
    root.mkdir()
    for index, shift in enumerate((0.0, 0.4)):
        bias = TorchOPESBias(
            ndim=2, kbt=1.0, barrier=5.0, biasfactor=10.0, device="cpu",
        )
        bias._add_kernel(  # noqa: SLF001
            torch.tensor([shift, 0.0], dtype=torch.float64),
            torch.tensor([0.5, 0.5], dtype=torch.float64),
            1.0,
        )
        write_bias_epoch_snapshot(bias, root, epoch_index=index, mc_step=200 * index)

    epoch_inputs = epoch_reweight_inputs(rows, root)
    assert "bias_kbt_fn" in epoch_inputs, "test needs >= 2 discovered epochs"

    with caplog.at_level("WARNING"):
        summary = _write(
            tmp_path,
            rows,
            estimator="mbar",
            replica_ladder=ladder,
            **epoch_inputs,
        )

    assert summary["estimator"] == "mbar"
    assert summary.get("estimator_fallback_reason") is None
    assert summary["mbar_n_states"] == 4  # 2 rungs x 2 epochs
    assert np.all(np.isfinite(summary["mbar_free_energies_kbt"]))
    assert not [
        record.getMessage()
        for record in caplog.records
        if "must match" in record.getMessage()
    ]


# --- falling back ---------------------------------------------------------


def test_no_ladder_falls_back_and_says_why(tmp_path: Path) -> None:
    rows, _ = _ladder_rows()
    summary = _write(tmp_path, rows, estimator="mbar")
    assert summary["estimator"] == "per_replica"
    assert "ladder" in summary["estimator_fallback_reason"]


def test_missing_statistics_fall_back_and_name_the_fields(tmp_path: Path) -> None:
    """Runs started before the statistics existed cannot use MBAR at all."""
    rows, ladder = _ladder_rows()
    stripped = [
        ReplicaCVSample(
            **{
                **row.__dict__,
                "path_eps_quadratic": None,
                "path_score_linear": None,
                "path_score_quadratic": None,
                "path_noise_dof": None,
            },
        )
        for row in rows
    ]
    summary = _write(tmp_path, stripped, estimator="mbar", replica_ladder=ladder)
    assert summary["estimator"] == "per_replica"
    assert "path_score_linear" in summary["estimator_fallback_reason"]


def test_a_ladder_missing_a_rung_falls_back(tmp_path: Path) -> None:
    rows, _ = _ladder_rows()
    summary = _write(tmp_path, rows, estimator="mbar", replica_ladder=[_rung(0, 1.0)])
    assert summary["estimator"] == "per_replica"
    assert "replica 1" in summary["estimator_fallback_reason"]


def test_an_unknown_estimator_is_rejected(tmp_path: Path) -> None:
    """A typo in the campaign YAML must not silently pick the default."""
    rows, _ = _ladder_rows()
    with pytest.raises(ValueError, match="estimator"):
        _write(tmp_path, rows, estimator="mbra")


# --- the "opes" estimator: the correct direct SNIS, not equal-rung ---------


def test_opes_estimator_records_its_pooling_policy(tmp_path: Path) -> None:
    rows, ladder = _ladder_rows()
    summary = _write(tmp_path, rows, estimator="opes", replica_ladder=ladder)
    assert summary["estimator"] == "opes"
    # noise_tempering_edm always shares one kernel set across the ladder.
    assert summary["opes_pooling_policy"] == "opes_global"
    assert 0.0 <= summary["opes_ess_over_n"] <= 1.0
    assert summary["opes_n_used"] > 0


def test_opes_estimator_restricts_to_r0_for_per_group_mw(tmp_path: Path) -> None:
    rows = [
        ReplicaCVSample(
            **{**row.__dict__, "tempering_mode": "mw"},
        )
        for row in _ladder_rows()[0]
    ]
    ladder = _ladder_rows()[1]
    summary = _write(
        tmp_path,
        rows,
        estimator="opes",
        replica_ladder=ladder,
        tempering_mode="mw",
        bias_sharing="per_group",
    )
    assert summary["opes_pooling_policy"] == "opes_r0"
    n_r0 = sum(1 for row in rows if row.replica_idx == 0)
    # burn-in trims a bit off the top; allow it without pinning the exact count.
    assert 0 < summary["opes_n_used"] <= n_r0


def test_opes_estimator_shares_global_policy_for_global_mw(tmp_path: Path) -> None:
    rows = [
        ReplicaCVSample(**{**row.__dict__, "tempering_mode": "mw"})
        for row in _ladder_rows()[0]
    ]
    ladder = _ladder_rows()[1]
    summary = _write(
        tmp_path,
        rows,
        estimator="opes",
        replica_ladder=ladder,
        tempering_mode="mw",
        bias_sharing="global",
    )
    assert summary["opes_pooling_policy"] == "opes_global"


# --- epoch states end to end ----------------------------------------------


def test_bias_epochs_multiply_the_state_count(tmp_path: Path) -> None:
    """Two rungs archived over two epochs give four states, plus a verdict."""
    for index, center in enumerate((0.0, 0.05)):
        snapshot = TorchOPESBias(
            ndim=1, kbt=1.0, barrier=5.0, biasfactor=10.0, device="cpu",
        )
        snapshot._add_kernel(  # noqa: SLF001
            torch.tensor([center], dtype=torch.float64),
            torch.tensor([0.5], dtype=torch.float64),
            1.0,
        )
        write_bias_epoch_snapshot(
            snapshot, tmp_path, epoch_index=index, mc_step=300 * index,
        )

    rows, ladder = _ladder_rows()
    summary = _write(
        tmp_path,
        rows,
        estimator="mbar",
        replica_ladder=ladder,
        **epoch_reweight_inputs(rows, tmp_path),
    )
    assert summary["estimator"] == "mbar"
    assert summary["mbar_n_states"] == 4
    assert "adiabatic_ok" in summary["adiabaticity"]


def test_mbar_does_not_need_the_collapsed_path_weight(tmp_path: Path) -> None:
    """It reconstructs each rung's weight from the statistics instead.

    The per-replica ESS comparison does need ``log_path_weight`` and is
    dropped when absent, but that is a lost diagnostic, not a lost surface.
    """
    rows, ladder = _ladder_rows()
    stripped = [
        ReplicaCVSample(**{**row.__dict__, "log_path_weight": None}) for row in rows
    ]
    summary = _write(tmp_path, stripped, estimator="mbar", replica_ladder=ladder)
    assert summary["estimator"] == "mbar"
    assert "ess_over_n_pooled" not in summary


def test_per_replica_still_rejects_a_missing_path_weight(tmp_path: Path) -> None:
    """Under the default estimator that absence is a real data problem."""
    rows, _ = _ladder_rows()
    stripped = [
        ReplicaCVSample(**{**row.__dict__, "log_path_weight": None}) for row in rows
    ]
    with pytest.raises(ValueError, match="log_path_weight"):
        _write(tmp_path, stripped)


def test_a_run_without_snapshots_stays_single_epoch(tmp_path: Path) -> None:
    rows, ladder = _ladder_rows()
    assert epoch_reweight_inputs(rows, tmp_path) == {}
    summary = _write(tmp_path, rows, estimator="mbar", replica_ladder=ladder)
    assert summary["mbar_n_states"] == 2
