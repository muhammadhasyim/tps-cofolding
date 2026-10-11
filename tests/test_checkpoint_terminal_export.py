"""The checkpoint hook's partial terminal-ensemble export must actually run.

For a long time the hook called ``export_oneopes_terminals(ck_root=...)``,
a keyword the exporter never accepted; the TypeError was logged at DEBUG and
no checkpoint ever wrote ``tps_terminal_ensemble.npz``, so cells killed by
TIMEOUT left no ensemble. The hook now goes through
:func:`_checkpoint_terminal_export`, which exports from the in-memory state
instead of re-reading a multi-GB ``state.pt``. These tests call that helper
with the exporter it really uses, so a signature drift fails loudly here.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from tps_cofolding.evaluation.tps.oneopes_checkpoint import OneOPESProgress, OneOPESRunState
from tps_cofolding.evaluation.tps.oneopes_fes import Replica0Sample
from tps_cofolding.evaluation.tps.studies.oneopes import (
    _checkpoint_terminal_export,
    _parse_checkpoint_settings,
)
from tps_cofolding.evaluation.tps.terminal_ensemble_export import (
    TERMINAL_ENSEMBLE_FILENAME,
    export_oneopes_terminals,
    export_oneopes_terminals_from_state,
    terminals_to_coords,
)


def _state(n: int = 3) -> OneOPESRunState:
    gen = torch.Generator().manual_seed(0)
    terminals = [torch.randn(7, 3, generator=gen) for _ in range(n)]
    samples = [
        Replica0Sample(
            mc_step=10 * (i + 1), cv=(0.1 * i, 0.2 * i), explore_bias_kbt=0.5 * i,
            log_path_weight=-0.1 * i, replica_score_scale=1.0, tempering_mode="score",
        )
        for i in range(n)
    ]
    return OneOPESRunState(
        replicas=[],
        completed_round=10 * n,
        exchange_round=0,
        replica0_terminals=terminals,
        replica0_samples=samples,
        all_replica_samples=[],
        progress=OneOPESProgress(
            n_shoot=0, n_shoot_accepted=0, n_exchange=0, n_exchange_accepted=0, per_replica=[],
        ),
    )


def _write_generation(run_root: Path, state: OneOPESRunState, gen: str) -> Path:
    rank = run_root / "checkpoints" / gen / "rank_000"
    rank.mkdir(parents=True)
    (run_root / "checkpoints" / "LATEST").write_text(gen, encoding="utf-8")
    torch.save(
        {
            "schema_version": 2,
            "completed_round": state.completed_round,
            "replica0_terminals": state.replica0_terminals,
            "replica0_samples": [
                {
                    "mc_step": s.mc_step, "cv": list(s.cv), "explore_bias_kbt": s.explore_bias_kbt,
                    "log_path_weight": s.log_path_weight, "replica_score_scale": s.replica_score_scale,
                    "tempering_mode": s.tempering_mode,
                }
                for s in state.replica0_samples
            ],
        },
        rank / "state.pt",
    )
    return run_root / "checkpoints" / gen


def test_hook_helper_writes_partial_ensemble_from_the_live_state(tmp_path: Path) -> None:
    state = _state()
    gen_dir = tmp_path / "checkpoints" / "step_000000000030-abc"
    gen_dir.mkdir(parents=True)
    summary = _checkpoint_terminal_export(
        state, run_root=tmp_path, gen_dir=gen_dir, campaign_yaml=None,
        kbt0=2.5, tempering_mode="score",
    )
    assert summary is not None and summary["n_samples"] == 3 and summary["partial"] is True
    ens = np.load(tmp_path / TERMINAL_ENSEMBLE_FILENAME)
    assert ens["coords"].shape == (3, 7, 3) and ens["coords"].dtype == np.float32
    assert float(ens["partial"]) == 1.0
    assert str(ens["reweight_method"]) in {"opes_on_the_fly", "score_tempering"}
    status = json.loads((tmp_path / "terminal_export_status.json").read_text())
    assert status["generation"] == "step_000000000030-abc"
    assert status["state_path"].endswith("step_000000000030-abc/rank_000/state.pt")
    assert (tmp_path / "samples.parquet").is_file() or (tmp_path / "samples.csv").is_file()


def test_state_export_matches_the_file_export(tmp_path: Path) -> None:
    state = _state()
    run_a, run_b = tmp_path / "a", tmp_path / "b"
    _write_generation(run_a, state, "step_000000000030-abc")
    from_file = export_oneopes_terminals(
        run_a / "checkpoints", output_dir=run_a, kbt0=2.5, tempering_mode="score",
        partial=True, compress=False,
    )
    run_b.mkdir()
    from_state = export_oneopes_terminals_from_state(
        state, checkpoint_dir=run_b / "checkpoints", generation="step_000000000030-abc",
        output_dir=run_b, kbt0=2.5, tempering_mode="score", partial=True, compress=False,
    )
    assert from_state["n_samples"] == from_file["n_samples"] == 3
    assert from_state["n_eff"] == from_file["n_eff"]
    a, b = np.load(run_a / TERMINAL_ENSEMBLE_FILENAME), np.load(run_b / TERMINAL_ENSEMBLE_FILENAME)
    assert sorted(a.files) == sorted(b.files)
    for key in a.files:
        np.testing.assert_array_equal(a[key], b[key])


def test_hook_helper_reports_a_failure_instead_of_hiding_it(tmp_path: Path, caplog) -> None:
    state = _state()
    state.replica0_terminals.pop()  # length mismatch: the exporter raises
    with caplog.at_level("WARNING"):
        out = _checkpoint_terminal_export(
            state, run_root=tmp_path, gen_dir=tmp_path / "checkpoints" / "g",
            campaign_yaml=None, kbt0=2.5, tempering_mode=None,
        )
    assert out is None
    assert any("checkpoint terminal export failed" in r.message for r in caplog.records)
    assert not (tmp_path / TERMINAL_ENSEMBLE_FILENAME).exists()


def test_terminals_to_coords_keeps_float32_when_asked() -> None:
    terminals = [torch.randn(1, 4, 3), torch.randn(1, 4, 3)]
    assert terminals_to_coords(terminals).dtype == np.float64
    coords = terminals_to_coords(terminals, dtype=np.float32)
    assert coords.dtype == np.float32 and coords.shape == (2, 4, 3)


def test_checkpoint_terminal_export_is_a_campaign_knob() -> None:
    assert _parse_checkpoint_settings({}).terminal_export is True
    off = _parse_checkpoint_settings({"study": {"checkpoint": {"terminal_export": False}}})
    assert off.terminal_export is False and off.enabled is True
