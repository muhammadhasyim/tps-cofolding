"""The ported analysis reproduces what the original analysis scripts return, on the mock runs.

``tests/analysis/reference/`` holds, for every mock run of ``mock_runs.py``, what the original functions returned
(computed once with the research code, which is not part of this repository; these tests do not need it).
The mock runs are deterministic and are made again here, once per session.

Tolerances. Masks, indices, counts, names and every value that is only read from a file must be equal. Weights,
landscapes and errors must agree to ``RTOL = 1e-10`` relative (``ATOL = 1e-12`` for values that are zero); in
practice they are equal to the last bit, since the port keeps the order of the floating-point operations.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from tests.analysis import mock_runs
from tps_cofolding.analysis import (
    bin_edges,
    bootstrap_error,
    burnin_mask,
    cell_kind,
    deposit_journal_path,
    extent_range,
    load_cell,
    mass_range,
    newest_cv_dump,
    newest_state,
    plane_spec,
    pre_deposit_rows,
    read_cv_dump,
    read_deposit_journal,
    read_multithermal_journal,
    round_blocks,
    surface,
)
from tps_cofolding.reweighting.epoch_mbar import ReplayMismatchError

pytestmark = pytest.mark.slow

REFERENCE = Path(__file__).parent / "reference"
RTOL, ATOL = 1e-10, 1e-12
NAMES = tuple(mock_runs.RUNS) + tuple(mock_runs.COPIES)
GENERATION = re.compile(r"(step_\d{12})-[0-9a-f]+")
#: the original scripts' words for the kind of run and for the estimator
KIND = {"iid": "independent", "opes": "opes", "composite": "composite"}
ESTIMATOR = {"uniform": "uniform", "snis_pre": "snis", "snis": "snis", "mbar": "epoch_mbar"}


def reference(name: str) -> tuple[dict, dict]:
    with np.load(REFERENCE / f"{name}.npz") as z:
        arrays = {k: z[k] for k in z.files}
    return arrays, json.loads((REFERENCE / f"{name}.json").read_text())


def scrub(path: Path, run_dir: Path) -> str:
    return GENERATION.sub(r"\1-*", str(Path(path).relative_to(run_dir)))


def scrub_text(text: str, run_dir: Path) -> str:
    return GENERATION.sub(r"\1-*", text.replace(str(run_dir), "<run>"))


def same(got, want) -> None:
    """Equal, entry for entry (``nan`` equals ``nan``)."""
    got, want = np.asarray(got), np.asarray(want)
    assert got.shape == want.shape
    assert np.array_equal(got, want, equal_nan=got.dtype.kind == "f")


def close(got, want) -> None:
    """Equal to ``RTOL`` (``nan`` and infinities in the same places)."""
    np.testing.assert_allclose(np.asarray(got, dtype=float), np.asarray(want, dtype=float), rtol=RTOL, atol=ATOL,
                               equal_nan=True)


def test_reference_covers_every_mock_run() -> None:
    stored = {p.stem for p in REFERENCE.glob("*.json")}
    assert stored == set(NAMES) | {"golden_set"}


@pytest.mark.parametrize("name", mock_runs.GOLDEN)
def test_mock_runs_are_the_golden_runs(runs, name: str) -> None:
    """The runs compared below are the golden runs, digest for digest. If this fails the study itself has changed
    and the references have to be written again from the new runs."""
    from tests.golden import harness

    assert harness.digest(runs[name][0]) == json.loads((harness.EXPECTED / f"{name}.json").read_text())


# ---------------------------------------------------------------------------------------------- readers
@pytest.mark.parametrize("name", NAMES)
def test_readers(runs, name: str) -> None:
    run_dir, yaml_path = runs[name]
    A, J = reference(name)
    want = J["readers"]
    dump_path = newest_cv_dump(run_dir)
    assert scrub(dump_path, run_dir) == want["dump"]
    assert scrub(newest_state(run_dir), run_dir) == want["state"]
    assert cell_kind(yaml_path) == KIND[want["kind"]]

    spec = plane_spec(yaml_path)
    assert list(spec.cv_names) == want["campaign_cv_names"]
    assert list(spec.dump_cvs[:2]) == [want["spec"]["cv_x"], want["spec"]["cv_y"]]
    assert spec.burnin_fraction == want["spec"]["burnin"]
    assert [spec.grid_min[0], spec.grid_max[0]] == want["spec"]["grid_x"]
    assert [spec.grid_min[1], spec.grid_max[1]] == want["spec"]["grid_y"]
    assert list(spec.sigma) == want["spec"]["sigma"] and spec.n_bins[0] == want["spec"]["n_bins"]

    dump = read_cv_dump(dump_path)
    assert list(dump.cv_names) == want["stored_cv_names"]
    assert {str(k): v for k, v in dump.bias_scale.items()} == want["bias_scale_by_replica"]
    assert dump.tempering_mode == want["tempering_mode"] and dump.bias_sharing == want["bias_sharing"]
    rows = dump.arrays()
    assert len(dump.rows) == want["n_rows"]
    same(rows.round, A["rows/round"])
    same(rows.replica, A["rows/replica"])
    same(rows.walker, A["rows/walker"])
    same(rows.cv, A["rows/cv"])
    same(rows.column(dump.cv_names[1]), A["rows/cv"][:, 1])
    for field in ("explore_bias", "frozen_bias", "multithermal_bias", "frozen_total_bias", "log_path_weight"):
        same(getattr(rows, field), A[f"rows/{field}"])

    journal = read_deposit_journal(newest_state(run_dir))
    assert len(journal) == want["n_deposit_records"]
    same([r.mc_step for r in journal], A["journal/round"])
    same([r.replica_idx for r in journal], A["journal/replica"])
    same([r.walker_idx for r in journal], A["journal/walker"])
    same(np.array([r.explore_bias_kbt for r in journal], dtype=float), A["journal/explore_bias"])
    multithermal = read_multithermal_journal(newest_state(run_dir))
    assert len(multithermal) == want["n_multithermal_records"]
    same([r.mc_step for r in multithermal], A["multithermal/round"])
    same([r.replica_idx for r in multithermal], A["multithermal/replica"])


# ------------------------------------------------------------------------------ burn-in and bias timing
@pytest.mark.parametrize("name", NAMES)
def test_burnin_mask(runs, name: str) -> None:
    A, J = reference(name)
    rows = read_cv_dump(newest_cv_dump(runs[name][0])).arrays()
    fraction = J["burnin"]["fraction"]
    mask = burnin_mask(rows.round, rows.replica, fraction)
    same(mask, A["burnin/mask"])
    same(mask, A["burnin/post_burnin_indices_mask"])
    same(burnin_mask(rows.round, rows.replica, fraction, last_round=J["burnin"]["last_round"]), A["burnin/mask"])
    same(burnin_mask(rows.round, rows.replica, fraction, last_round=J["burnin"]["cut_round"]), A["burnin/mask_cut"])


@pytest.mark.parametrize("name", NAMES)
def test_pre_deposit_rows(runs, name: str) -> None:
    A, J = reference(name)
    dump = read_cv_dump(newest_cv_dump(runs[name][0]))
    rows, report = pre_deposit_rows(dump.rows, deposit_journal_path(dump.path))
    same(np.array([r.explore_bias_kbt for r in rows], dtype=float), A["pre/explore_bias"])
    same(np.array([np.nan if r.multithermal_bias_kbt is None else r.multithermal_bias_kbt for r in rows]),
         A["pre/multithermal_bias"])
    want = J["pre"]
    assert report.n_rows == want["n_rows"]
    assert report.n_frozen == want["n_frozen_kept"]
    assert report.n_replaced == want["n_replaced"]
    assert report.n_swapped == want.get("n_swapped_kept_post", 0)
    assert report.n_missing == want.get("n_no_journal_row", want.get("n_no_journal", 0))
    assert report.timing == want["bias_timing_used"]
    assert report.shift_kbt == want.get("post_minus_pre_kbt")


# ----------------------------------------------------------------------------------------- one cell
def check_epoch_mbar(cell, want: dict) -> None:
    """The epochs, the replay check and the solve of an epoch-MBAR cell against the original's report."""
    info = cell.info
    assert info["epoch_rounds"] == want["epoch_rounds"]
    assert info["last_deposit_round"] == want["last_deposit_round"]
    assert len(info["epoch_rounds"]) == want["n_epochs"]
    for key, value in want["replay_check"].items():
        if isinstance(value, float):
            assert info["replay_check"][key] == pytest.approx(value, rel=RTOL, abs=ATOL)
        else:
            assert info["replay_check"][key] == value
    for key in ("epoch_starts", "live_bank", "state_labels"):
        if key in want:
            assert info[key] == want[key]
    solve = want["mbar"] if "n_k" in want.get("mbar", {}) else None
    if solve is not None:  # the ensemble loader's summary; it rounds f_k to four decimals
        assert info["mbar"]["states"] == solve["states"] and info["mbar"]["n_k"] == solve["n_k"]
        assert [round(v, 4) for v in info["mbar"]["f_k"]] == solve["f_k"]
        assert info["mbar"]["converged"] == solve["converged"]
        assert info["mbar"]["ess_fraction"] == pytest.approx(solve["ess_over_n"], rel=RTOL)
        assert cell.ess_fraction == pytest.approx(solve["ess_over_n"], rel=RTOL)


@pytest.mark.parametrize("key", ["ensemble_snis", "ensemble_paper"])
@pytest.mark.parametrize("name", NAMES)
def test_load_cell_as_the_ensemble_loader(runs, name: str, key: str) -> None:
    """``load_cell`` against the loader of the ensemble analysis: the untempered replica, the paper's estimator
    (``ensemble_paper``) or SNIS for every biased run (``ensemble_snis``)."""
    run_dir, yaml_path = runs[name]
    A, J = reference(name)
    want = J[key]
    if key == "ensemble_paper":
        estimator = "paper"
    else:
        estimator = "uniform" if cell_kind(yaml_path) == "independent" else "snis"
    if "error" in want:
        assert want["error"] == "ReplayMismatchError"
        with pytest.raises(ReplayMismatchError) as caught:
            load_cell(run_dir, yaml_path, estimator=estimator, max_replica=0)
        assert str(caught.value) == want["message"]
        return
    cell = load_cell(run_dir, yaml_path, estimator=estimator, max_replica=0)
    assert cell.estimator == ESTIMATOR[want["estimator"]]
    assert cell.n == want["n"] and list(cell.cv_names) == want["names"]
    assert cell.burnin_fraction == want["burnin"]
    assert cell.info["frozen_all_kept"] == want["frozen_all_kept"]
    same(cell.round, A[f"{key}/round"])
    same(cell.walker, A[f"{key}/walker"])
    same(cell.cv, A[f"{key}/cv"])
    close(cell.log_weights, A[f"{key}/log_weights"])
    if cell.estimator != "epoch_mbar":
        same(cell.log_weights, A[f"{key}/log_weights"])  # no solve in between: equal to the last bit
    else:
        check_epoch_mbar(cell, want)
    assert set(np.unique(cell.replica)) == {0}


@pytest.mark.parametrize("key", ["page", "page_post", "page_mbar"])
@pytest.mark.parametrize("name", NAMES)
def test_load_cell_as_the_surface_loader(runs, name: str, key: str) -> None:
    """``load_cell`` against the loader of the surfaces: SNIS with burn-in for every run, samples off the plane
    dropped; with the bias before (``page``) or after (``page_post``) each round's deposit; epoch MBAR on request
    (``page_mbar``)."""
    run_dir, yaml_path = runs[name]
    A, J = reference(name)
    if key not in J:
        assert key == "page_mbar" and cell_kind(yaml_path) != "opes"
        with pytest.raises(ValueError, match="one OPES bias"):
            load_cell(run_dir, yaml_path, estimator="epoch_mbar")
        return
    want = J[key]
    kwargs = {"page": {"estimator": "snis"}, "page_post": {"estimator": "snis", "bias_timing": "post"},
              "page_mbar": {"estimator": "epoch_mbar"}}[key]
    if "error" in want:
        assert want["error"] == "ReplayMismatchError"
        with pytest.raises(ReplayMismatchError) as caught:
            load_cell(run_dir, yaml_path, finite_plane=True, **kwargs)
        assert str(caught.value) == want["message"]
        return
    cell = load_cell(run_dir, yaml_path, finite_plane=True, **kwargs)
    assert cell.n == want["n"] and cell.last_round == want["round"]
    assert list(cell.plane) == [want["cv_x"], want["cv_y"]] and list(cell.cv_names) == want["names"]
    assert cell.estimator == ESTIMATOR[want["estimator_used"] or "snis"]
    same(cell.round, A[f"{key}/step"])
    same(cell.replica, A[f"{key}/rep"])
    same(cell.walker, A[f"{key}/walker"])
    same(cell.on_plane(), A[f"{key}/cv"])
    same(cell.cv, A[f"{key}/cv_all"])
    close(cell.weights, A[f"{key}/w"])
    assert cell.ess_fraction == pytest.approx(want["ess_over_n"], rel=RTOL)
    if want.get("bias_timing_used") is not None:
        assert cell.info["pre_deposit"].timing == want["bias_timing_used"]
    if cell.estimator == "epoch_mbar":
        close(cell.log_weights, A[f"{key}/log_weights_all_rows"][A[f"{key}/ok"]])
        close(cell.info["mbar"]["f_k"], A[f"{key}/f_k"])
        same(cell.info["mbar"]["n_k"], A[f"{key}/n_k"].astype(int))
        assert cell.info["mbar"]["states"] == want["mbar"]["states"]
        assert cell.info["mbar"]["converged"] == want["mbar"]["converged"]
        check_epoch_mbar(cell, want["mbar"])
    else:
        same(cell.weights, A[f"{key}/w"])
        if want.get("estimator_note"):  # epoch MBAR was asked for and could not be had: the reason is the same
            assert scrub_text(cell.info["fallback"], run_dir) == want["estimator_note"]


def test_epoch_mbar_references_exist() -> None:
    """Guard: the comparisons above do reach epoch MBAR, with and without samples under the frozen bias."""
    solved = {name: reference(name)[1]["ensemble_paper"] for name in NAMES}
    by_estimator = {name: got.get("estimator", got.get("error")) for name, got in solved.items()}
    assert by_estimator["opes_explore"] == "mbar" and by_estimator["opes_explore_frozen"] == "mbar"
    assert any("final bank" in s for s in solved["opes_explore_frozen"]["mbar"]["states"])
    assert by_estimator["opes_explore_frozen_early"] == "snis_pre"  # every kept sample under the frozen bias
    assert solved["opes_explore_frozen_early"]["frozen_all_kept"] is True
    assert by_estimator["opes_explore_no_journal"] == "snis"  # asked for, not available: the fallback
    assert "no deposit journal" in reference("opes_explore_no_journal")[1]["page_mbar"]["estimator_note"]


# ------------------------------------------------------------------------------- landscapes and errors
def test_surfaces_and_errors_of_the_golden_set(runs) -> None:
    """Axis ranges, landscapes and bootstrap errors of the five golden runs taken as one target."""
    A, J = reference("golden_set")
    cells = {m: load_cell(*runs[m], estimator="snis", finite_plane=True) for m in mock_runs.GOLDEN}
    assert set(J["cells"]) == set(cells)
    xy = {m: c.on_plane() for m, c in cells.items()}
    w = {m: c.weights for m, c in cells.items()}
    assert {c.plane for c in cells.values()} == {(J["cv_x"], J["cv_y"])}

    low, high = mass_range(list(xy.values()), list(w.values()))
    close([low[0], high[0]], J["view"]["x"])
    close([low[1], high[1]], J["view"]["y"])
    full_low, full_high = extent_range(list(xy.values()))
    close([full_low[0], full_high[0]], J["view_full"]["x"])
    close([full_low[1], full_high[1]], J["view_full"]["y"])

    n_bins = J["n_bins"]
    views = {"": (bin_edges(low[0], high[0], n_bins), bin_edges(low[1], high[1], n_bins), J["cap"]),
             "full/": (bin_edges(full_low[0], full_high[0], n_bins), bin_edges(full_low[1], full_high[1], n_bins),
                       np.inf)}
    for m, cell in cells.items():
        want = J["cells"][m]
        assert cell.n == want["n"] and cell.last_round == want["round"]
        assert cell.ess == pytest.approx(want["ess"], rel=RTOL)
        assert cell.ess_fraction == pytest.approx(want["ess_over_n"], rel=RTOL)
        blocks = round_blocks(cell.round, J["n_blocks"])
        for view, (ex, ey, cap) in views.items():
            s = surface(xy[m], w[m], ex, ey, cap)
            close(s.landscape, A[f"{m}/{view}landscape"])
            close(s.marginal_x, A[f"{m}/{view}marginal_x"])
            assert s.inside == pytest.approx(want["inside_full" if view else "inside"], rel=RTOL)
            rng = np.random.default_rng(want["rng_entropy_full" if view else "rng_entropy"])
            err = bootstrap_error(xy[m], w[m], blocks, ex, ey, rng=rng, n_boot=J["n_boot"])
            close(err.sigma, A[f"{m}/{view}sigma"])
            close(err.sigma_x, A[f"{m}/{view}sigma_x"])
            close(err.n_eff, A[f"{m}/{view}n_eff"])
        assert np.isfinite(A[f"{m}/sigma"]).sum() > 0  # the reference does hold errors to compare with
