"""The progress-report estimator / normalisation switch (``scripts.progress_report.mbar_weights``).

Identities pinned here: the default path reproduces today's SNIS weights; i.i.d.
MBAR is uniform SNIS; one-state OPES MBAR (every selected sample drawn under the
frozen bank) is SNIS with the frozen bias, with the bank rebuilt from the
deposit journal and checked against the live one. The per-walker
normalisation is checked against the limit it should reach: the equal average
of the walkers' conditional means, where pooled weights reach the
``1/Z_r``-weighted mixture.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.progress_report import mbar_weights as mw
from tps_cofolding.evaluation.tps.deposit_journal import DepositRecord, save_deposit_journal_jsonl
from tps_cofolding.evaluation.tps.oneopes_fes import (
    ReplicaCVSample,
    _post_burnin_indices,
    reweight_log_weights_pooled,
)
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias

KBT = 2.4943398


def _manifest(ck: Path, **compat) -> None:
    ck.mkdir(parents=True, exist_ok=True)
    base = {"n_replicas": 1, "exchange_interval": 0, "reshuffle_prob": 0.0}
    (ck / "manifest.json").write_text(json.dumps({"compatibility": {**base, **compat}}))


def _snis(rows):
    return np.asarray(reweight_log_weights_pooled(rows, burnin_fraction=0.0, kbt0=KBT, policy="opes_global"),
                      dtype=np.float64)


def _keep(rows, frac):
    keep = np.zeros(len(rows), dtype=bool)
    keep[_post_burnin_indices(rows, burnin_fraction=frac)] = True
    return keep


def _normalised(lw):
    return lw - np.logaddexp.reduce(lw)


# ------------------------------------------------------------------------------------- switches
def test_choices_and_defaults() -> None:
    assert mw.is_default("snis", "pooled")
    assert not mw.is_default("mbar", "pooled") and not mw.is_default("snis", "per_walker")
    with pytest.raises(ValueError):
        mw.check_choice("wham", "pooled")
    import argparse

    ap = argparse.ArgumentParser()
    mw.add_estimator_args(ap)
    a = ap.parse_args([])
    assert (a.estimator, a.normalization) == ("snis", "pooled")
    a = ap.parse_args(["--estimator", "mbar", "--normalization", "per_walker"])
    assert (a.estimator, a.normalization) == ("mbar", "per_walker")


def _rows(n_walkers=4, n_steps=50, seed=0, bias=True):
    rng = np.random.default_rng(seed)
    out = []
    for step in range(1, n_steps + 1):
        for w in range(n_walkers):
            x = rng.normal(size=2)
            out.append(ReplicaCVSample(replica_idx=0, mc_step=step, cv=(float(x[0]), float(x[1])),
                                       explore_bias_kbt=float(0.5 * x[0] ** 2) if bias else 0.0,
                                       log_path_weight=0.0, tempering_mode="mw", walker_idx=w))
    return out


def test_snis_pooled_through_the_alt_path_is_todays_weights(tmp_path) -> None:
    rows = _rows()
    _manifest(tmp_path / "ck")
    keep = _keep(rows, 0.4)
    cw = mw.alt_weights(rows, method="opes_metad", dump={}, dump_path=tmp_path / "ck" / "dump.json", cell_dir=None,
                        keep=keep, snis_raw=_snis(rows), estimator="snis", normalization="pooled")
    today = np.asarray(reweight_log_weights_pooled(rows, burnin_fraction=0.4, kbt0=KBT, policy="opes_global"))
    np.testing.assert_array_equal(cw.log_w, today)
    assert (cw.estimator_used, cw.normalization_used) == ("snis", "pooled")


def test_iid_mbar_is_uniform_snis(tmp_path) -> None:
    rows = _rows(bias=False)
    _manifest(tmp_path / "ck")
    keep = _keep(rows, 0.4)
    cw = mw.alt_weights(rows, method="iid", dump={}, dump_path=tmp_path / "ck" / "dump.json", cell_dir=None,
                        keep=keep, snis_raw=_snis(rows), estimator="mbar", normalization="pooled")
    assert cw.estimator_used == "mbar"
    np.testing.assert_allclose(np.exp(cw.log_w[keep]), 1.0 / keep.sum(), rtol=1e-12)
    assert np.all(np.isneginf(cw.log_w[~keep]))


def test_per_walker_reaches_the_equal_average_and_pooled_the_inverse_z_mixture(tmp_path) -> None:
    """Walker r's conditional target is N(mu_r, 1); it samples N(mu_r - b, 1) under the bias b x."""
    mus, b, n = (0.0, 1.5), 1.0, 200_000
    rng = np.random.default_rng(4)
    rows = []
    for w, mu in enumerate(mus):
        x = rng.normal(mu - b, 1.0, size=n)
        rows += [ReplicaCVSample(replica_idx=0, mc_step=i + 1, cv=(float(v), 0.0), explore_bias_kbt=float(b * v),
                                 log_path_weight=0.0, tempering_mode="mw", walker_idx=w) for i, v in enumerate(x)]
    _manifest(tmp_path / "ck")
    x = np.array([r.cv[0] for r in rows])
    keep = np.ones(len(rows), dtype=bool)
    out = {}
    for norm in ("pooled", "per_walker"):
        cw = mw.alt_weights(rows, method="opes_metad", dump={}, dump_path=tmp_path / "ck" / "dump.json", cell_dir=None,
                            keep=keep, snis_raw=_snis(rows), estimator="snis", normalization=norm)
        assert cw.normalization_used == norm
        w = np.exp(cw.log_w - cw.log_w.max())
        out[norm] = float(w @ x / w.sum())
    inv_z = np.array([math.exp(b * mu - b * b / 2) for mu in mus])
    assert out["per_walker"] == pytest.approx(np.mean(mus), abs=0.01)
    assert out["pooled"] == pytest.approx(float(inv_z @ np.array(mus) / inv_z.sum()), abs=0.01)
    assert abs(out["pooled"] - out["per_walker"]) > 0.3


def test_per_walker_weights_give_each_walker_equal_mass(tmp_path) -> None:
    rows = _rows(n_walkers=3)
    _manifest(tmp_path / "ck")
    keep = _keep(rows, 0.2)
    cw = mw.alt_weights(rows, method="opes_explore", dump={}, dump_path=tmp_path / "ck" / "dump.json", cell_dir=None,
                        keep=keep, snis_raw=_snis(rows), estimator="snis", normalization="per_walker")
    walker = np.array([r.walker_idx for r in rows])
    for g in range(3):
        assert np.exp(np.logaddexp.reduce(cw.log_w[keep & (walker == g)])) == pytest.approx(1.0 / 3.0)


def test_lineage_is_refused_for_ladders_and_reshuffles(tmp_path) -> None:
    rows = _rows()
    keep = _keep(rows, 0.4)
    cw = mw.alt_weights(rows, method="composite_metad", dump={}, dump_path=tmp_path / "x.json", cell_dir=None,
                        keep=keep, snis_raw=_snis(rows), estimator="snis", normalization="per_walker")
    assert cw.normalization_used == "pooled" and cw.walker is None
    assert "seed lineage not recorded" in cw.info["normalization_note"]
    _manifest(tmp_path / "ck", reshuffle_prob=0.1)
    cw = mw.alt_weights(rows, method="opes_metad", dump={}, dump_path=tmp_path / "ck" / "dump.json", cell_dir=None,
                        keep=keep, snis_raw=_snis(rows), estimator="snis", normalization="per_walker")
    assert cw.normalization_used == "pooled" and "reshuffle" in cw.info["normalization_note"]
    cw = mw.alt_weights(rows, method="opes_metad", dump={}, dump_path=tmp_path / "nomanifest" / "dump.json",
                        cell_dir=None, keep=keep, snis_raw=_snis(rows), estimator="snis", normalization="per_walker")
    assert cw.normalization_used == "pooled" and "manifest" in cw.info["normalization_note"]


# --------------------------------------------------------------------------- an OPES cell, end to end
def _simulate_cell(ck: Path, *, n_walkers=4, n_steps=50, update_until=20, seed=0):
    """A frozen multi-walker OPES run written like a checkpoint: journal, frozen bank, manifest; and its CV rows."""
    rng = np.random.default_rng(seed)
    bank = TorchOPESBias(ndim=2, kbt=KBT, barrier=12.0, biasfactor=6.0, adaptive_sigma=True, adaptive_sigma_stride=4,
                         sigma_min=[0.01, 0.01], recursive_merge=False, num_walkers=n_walkers,
                         update_until=update_until, max_bias_height_kbt=1.0)
    centres = rng.normal(0.0, 0.4, size=(n_walkers, 2))
    x = centres.copy()
    records, rows = [], []
    for step in range(1, n_steps + 1):
        x = centres + 0.6 * (x - centres) + rng.normal(0.0, 0.08, size=x.shape)
        cv = torch.as_tensor(x, dtype=torch.float64)
        seen = (bank.batch_evaluate(cv) / bank.kbt).numpy()  # the journal row: before the round's update
        for w in range(n_walkers):
            records.append(DepositRecord(
                cv=tuple(float(v) for v in x[w]), sigma=(0.0, 0.0), mc_step=step, replica_idx=0, walker_idx=w,
                path_eps_quadratic=None, path_score_linear=None, path_score_quadratic=None, path_noise_dof=None,
                explore_bias_kbt=float(seen[w]), bias_scale=1.0, score_scale=1.0, noise_scale=1.0,
                height_scale_live=1.0, log_path_weight=0.0, source="raw"))
        bank.update_batch(cv, step, walker_ids=list(range(n_walkers)))
        after = (bank.batch_evaluate(cv) / bank.kbt).numpy()  # the CV dump: after it, as the live runs record
        for w in range(n_walkers):
            rows.append(ReplicaCVSample(
                replica_idx=0, mc_step=step, cv=(float(x[w, 0]), float(x[w, 1]), float(rng.normal())),
                explore_bias_kbt=float(after[w]), log_path_weight=0.0, tempering_mode="mw", walker_idx=w,
                frozen_bias_kbt=float(after[w]) if step > update_until else None))
    (ck / "rank_000").mkdir(parents=True, exist_ok=True)
    save_deposit_journal_jsonl(ck / "rank_000" / "deposit_journal.jsonl", records)
    bank.save_state(ck / "frozen_opes_bias.json")
    _manifest(ck)
    return rows


def test_opes_mbar_after_the_freeze_is_snis_with_the_frozen_bias(tmp_path) -> None:
    ck = tmp_path / "cell" / "checkpoints" / "step_50"
    rows = _simulate_cell(ck)
    raw = _snis(rows)
    keep = _keep(rows, 0.5)  # rounds 26..50: every kept sample saw the frozen bank
    for norm in ("pooled", "per_walker"):
        cw = mw.alt_weights(rows, method="opes_metad", dump={}, dump_path=ck / "all_replicas_cv_dump.json",
                            cell_dir=tmp_path / "cell", keep=keep, snis_raw=raw, estimator="mbar", normalization=norm)
        snis = mw.alt_weights(rows, method="opes_metad", dump={}, dump_path=ck / "all_replicas_cv_dump.json",
                              cell_dir=tmp_path / "cell", keep=keep, snis_raw=raw, estimator="snis", normalization=norm)
        assert (cw.estimator_used, cw.normalization_used) == ("mbar", norm)
        np.testing.assert_allclose(_normalised(cw.log_w[keep]), _normalised(snis.log_w[keep]), atol=1e-9)
    check = cw.info["replay_check"]
    assert check["journal_max_abs_err_kbt"] <= 1e-10 and check["n_checked"] == 4 * 20  # rows up to the freeze
    assert check["live_bank_max_abs_err_kbt"] <= 1e-10
    assert check["frozen_samples_max_abs_err_kbt"] <= 1e-10
    assert check["snapshot_samples_n"] > 0
    assert cw.info["last_deposit_round"] == 20 and cw.info["live_bank"] == "frozen_opes_bias.json"


def test_opes_mbar_over_epochs_uses_the_whole_history(tmp_path) -> None:
    ck = tmp_path / "cell" / "checkpoints" / "step_50"
    rows = _simulate_cell(ck)
    keep = np.ones(len(rows), dtype=bool)
    cw = mw.alt_weights(rows, method="opes_metad", dump={}, dump_path=ck / "all_replicas_cv_dump.json",
                        cell_dir=tmp_path / "cell", keep=keep, snis_raw=_snis(rows), estimator="mbar",
                        normalization="pooled", n_epochs=4)
    assert cw.info["mbar"]["converged"]
    assert len(cw.info["mbar"]["n_k"]) == 5 and sum(cw.info["mbar"]["n_k"]) == len(rows)
    assert np.exp(np.logaddexp.reduce(cw.log_w)) == pytest.approx(1.0)
    # a re-solve on a sub-selection (what convergence_basins does at earlier rounds)
    early = np.array([r.mc_step <= 15 for r in rows])
    lw = cw.reweight_at(early)
    assert lw.shape == (int(early.sum()),)
    assert np.exp(np.logaddexp.reduce(lw)) == pytest.approx(1.0)
    e = cw.bin_errors(keep, np.array([int(r.cv[0] > 0) for r in rows]), 2)
    assert np.all(np.isfinite(e["se_analytic"])) and np.all(np.isfinite(e["se_walker"]))


def test_opes_without_a_journal_falls_back_to_snis(tmp_path, caplog) -> None:
    ck = tmp_path / "cell" / "checkpoints" / "step_50"
    rows = _simulate_cell(ck)
    (ck / "rank_000" / "deposit_journal.jsonl").unlink()
    keep = _keep(rows, 0.4)
    raw = _snis(rows)
    cw = mw.alt_weights(rows, method="opes_metad", dump={}, dump_path=ck / "all_replicas_cv_dump.json",
                        cell_dir=tmp_path / "cell", keep=keep, snis_raw=raw, estimator="mbar", normalization="pooled")
    assert cw.estimator_used == "snis"
    assert "no deposit journal" in cw.info["estimator_note"]
    np.testing.assert_array_equal(cw.log_w[keep], raw[keep])


# ------------------------------------------------------------------------------------- bias timing
def test_bias_timing_switches_and_kwargs() -> None:
    import argparse

    assert mw.uses_todays_code("snis", "pooled", "post")
    assert not mw.uses_todays_code("snis", "pooled", "pre")
    with pytest.raises(ValueError):
        mw.uses_todays_code("snis", "pooled", "later")
    ap = argparse.ArgumentParser()
    mw.add_estimator_args(ap)
    assert mw.estimator_kwargs(ap.parse_args([])) == {}
    other = "pre" if mw.DEFAULT_BIAS_TIMING == "post" else "post"
    assert mw.estimator_kwargs(ap.parse_args(["--bias-timing", other, "--estimator", "mbar"])) == {
        "estimator": "mbar", "bias_timing": other}


def test_pre_deposit_rows_take_the_journal_bias_before_the_freeze(tmp_path) -> None:
    ck = tmp_path / "cell" / "checkpoints" / "step_50"
    rows = _simulate_cell(ck)  # dump rows carry the post-deposit bias, the journal the pre-deposit one
    from tps_cofolding.evaluation.tps.deposit_journal import load_deposit_journal_jsonl

    journal = {(r.mc_step, r.replica_idx, r.walker_idx): r.explore_bias_kbt
               for r in load_deposit_journal_jsonl(ck / "rank_000" / "deposit_journal.jsonl")}
    out, info = mw.pre_deposit_rows(rows, ck / "all_replicas_cv_dump.json")
    pre_freeze = [i for i, r in enumerate(rows) if r.mc_step <= 20]
    assert info["n_replaced"] == len(pre_freeze) == 4 * 20 and info["bias_timing_used"] == "pre"
    assert info["n_frozen_kept"] == 4 * 30
    for i in pre_freeze:
        r = rows[i]
        assert out[i].explore_bias_kbt == journal[(r.mc_step, 0, r.walker_idx)]
    moved = [abs(rows[i].explore_bias_kbt - out[i].explore_bias_kbt) for i in pre_freeze if rows[i].mc_step > 1]
    assert max(moved) > 1e-3  # the round's own deposit is gone
    for i, r in enumerate(rows):
        if r.mc_step > 20:
            assert out[i] is r  # frozen rows untouched: pre and post coincide
    # after the burn-in every kept row is frozen: the weights do not change at all
    keep = _keep(rows, 0.5)
    np.testing.assert_array_equal(_snis(out)[keep], _snis(rows)[keep])


def test_pre_deposit_rows_keep_swapped_paths_and_flag_missing_journals(tmp_path) -> None:
    from dataclasses import replace

    ck = tmp_path / "cell" / "checkpoints" / "step_50"
    rows = _simulate_cell(ck)
    swapped = 7  # round 2, walker 3: another path arrived in the slot after the deposit
    rows[swapped] = replace(rows[swapped], cv=(rows[swapped].cv[0] + 0.5,) + tuple(rows[swapped].cv[1:]))
    out, info = mw.pre_deposit_rows(rows, ck / "all_replicas_cv_dump.json")
    assert out[swapped] is rows[swapped] and info["n_swapped_kept_post"] == 1
    assert info["bias_timing_used"] == "mixed"
    (ck / "rank_000" / "deposit_journal.jsonl").unlink()
    out, info = mw.pre_deposit_rows(rows, ck / "all_replicas_cv_dump.json")
    assert info["bias_timing_used"] == "post" and info["n_no_journal"] == 4 * 20
    assert all(a is b for a, b in zip(out, rows))


# ------------------------------------------------------------------------------- walker errors
def test_walker_cluster_errors_match_the_spread_over_repeats() -> None:
    m, n, nb = 30, 80, 4
    est_pooled, est_pw, se_pooled, se_pw = [], [], [], []
    for rep in range(300):
        rng = np.random.default_rng(1000 + rep)
        shift = rng.normal(0.0, 0.3, size=m)  # walker-to-walker (seed) variation
        x = rng.normal(shift[:, None], 1.0, size=(m, n)).ravel()
        walker = np.repeat(np.arange(m), n)
        bins = np.clip(np.floor(x + 2).astype(int), 0, nb - 1)
        w = np.exp(0.2 * x)
        for per_walker, est, se in ((False, est_pooled, se_pooled), (True, est_pw, se_pw)):
            s_abs, s_rel = mw.walker_cluster_errors(w, walker, bins, nb, 1, per_walker=per_walker)
            if per_walker:
                q = np.stack([np.bincount(bins[walker == g], weights=w[walker == g], minlength=nb) / w[walker == g].sum()
                              for g in range(m)]).mean(0)
            else:
                q = np.bincount(bins, weights=w, minlength=nb) / w.sum()
            est.append(-np.log(q[3] / q[1]))
            se.append(s_rel[3])
            assert s_rel[1] == 0.0
    assert np.std(est_pooled, ddof=1) == pytest.approx(np.mean(se_pooled), rel=0.15)
    assert np.std(est_pw, ddof=1) == pytest.approx(np.mean(se_pw), rel=0.15)


def test_final_bank_status_counts_samples_drawn_before_the_freeze(tmp_path) -> None:
    steps = np.arange(1, 101)
    (tmp_path / "occupancy.json").write_text(json.dumps({"frozen": True, "update_until": 40}))
    s = mw.final_bank_status(tmp_path, steps[steps > 20])
    assert s["banks_frozen"] and s["update_until"] == 40
    assert s["share_kept_before_freeze"] == pytest.approx(20 / 80)
    assert mw.final_bank_status(tmp_path, steps[steps > 40])["share_kept_before_freeze"] == 0.0
    (tmp_path / "occupancy.json").write_text(json.dumps({"frozen": False, "update_until": None}))
    assert mw.final_bank_status(tmp_path, steps)["share_kept_before_freeze"] == 1.0
    assert mw.final_bank_status(tmp_path / "missing", steps)["occupancy_found"] is False
