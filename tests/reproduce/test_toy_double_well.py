"""The double-well calculations of the paper (``reproduce/toy_double_well``) reproduce their stored numbers.

The scripts of that folder are run as a user runs them: from their folder, in their own interpreter. The stored
records in ``expected/`` come from the runs of the paper. A Markov chain is reproduced decision for decision when
the C library and NumPy give the same ``tanh`` and random streams as there, and the numbers then agree to the
rounding of sums over many samples, for which a relative tolerance of 1e-9 is allowed.

``validation.py`` takes half a minute and runs with the default tests. The two long runs (1.5 h and 1 h on one
core) are marked ``slow`` and run only when ``TPS_TOY_FULL=1``; a finished output folder can be checked without a rerun
by pointing ``TPS_TOY_BUILD`` at it.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
TOY = ROOT / "reproduce" / "toy_double_well"
EXPECTED = TOY / "expected"
RTOL = 1e-9

pytestmark = pytest.mark.skipif(not TOY.is_dir(), reason="reproduce/toy_double_well is not in this tree")

FULL = os.environ.get("TPS_TOY_FULL") == "1" or bool(os.environ.get("TPS_TOY_BUILD"))
full_run = pytest.mark.skipif(not FULL, reason="long run: set TPS_TOY_FULL=1, or TPS_TOY_BUILD to a finished output folder")


def _env() -> dict:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    return env


def _script(name: str, out: Path, *args: str) -> None:
    res = subprocess.run([sys.executable, str(TOY / name), "--output", str(out), *args], cwd=TOY, env=_env(),
                         capture_output=True, text=True)
    assert res.returncode == 0, f"{name} failed:\n{res.stdout[-1500:]}\n{res.stderr[-3000:]}"


def _python(code: str) -> str:
    res = subprocess.run([sys.executable, "-c", code], cwd=TOY, env=_env(), capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-3000:]
    return res.stdout


def _differences(want, got, path: str = "", rtol: float = RTOL) -> list[str]:
    """Every entry of ``want`` that ``got`` does not reproduce (numbers to ``rtol``, everything else exactly)."""
    out: list[str] = []
    if isinstance(want, dict):
        if not isinstance(got, dict):
            return [f"{path}: not a mapping"]
        for key, value in want.items():
            if key not in got:
                out.append(f"{path}/{key}: missing")
            else:
                out += _differences(value, got[key], f"{path}/{key}", rtol)
    elif isinstance(want, list):
        if not isinstance(got, list) or len(got) != len(want):
            return [f"{path}: length"]
        for i, (a, b) in enumerate(zip(want, got)):
            out += _differences(a, b, f"{path}/{i}", rtol)
    elif isinstance(want, float) or isinstance(got, float):
        if not np.isclose(float(got), float(want), rtol=rtol, atol=1e-13):
            out.append(f"{path}: {got!r} != {want!r}")
    elif want != got:
        out.append(f"{path}: {got!r} != {want!r}")
    return out


def _build(tmp_path_factory, script: str, name: str) -> Path:
    """Output folder of a long run: the one named by ``TPS_TOY_BUILD``, else a fresh run."""
    given = os.environ.get("TPS_TOY_BUILD")
    if given and (Path(given) / name).is_file():
        return Path(given)
    out = tmp_path_factory.mktemp("toy_full")
    _script(script, out)
    return out


# ---- core -----------------------------------------------------------------------------------------------------------


def test_compiled_and_numpy_loops_give_the_same_bits() -> None:
    """``generate`` and ``propose`` with numba against their NumPy versions, base and tempered replica."""
    out = _python(
        "import json, numpy as np, core\n"
        "c = json.load(open('config.json')); s, t, nu = core.schedule(c); rng = np.random.default_rng(3)\n"
        "n = 256; x0 = rng.normal(0, s[0], n); z = rng.normal(size=(n, len(t))); z2 = rng.normal(size=z.shape)\n"
        "same = True\n"
        "for m in (0.0, -0.2):\n"
        "    a = core.generate(x0, z, s, t, nu, c['eta'], m); b = core._generate_numpy(x0, z, s, t, nu, c['eta'], m)\n"
        "    same &= all(np.array_equal(u, v) for u, v in zip(a, b))\n"
        "    for k in (0, 5, 70, 140, 199):\n"
        "        for rho in (0.8, 1.0):\n"
        "            pa = core.propose(*a, z2, k, rho, s, t, nu, c['eta'], m)\n"
        "            pb = core._propose_numpy(*a, z2, k, rho, s, t, nu, c['eta'], m)\n"
        "            same &= all(np.array_equal(u, v) for u, v in zip(pa, pb))\n"
        "print(json.dumps(dict(numba=core.HAVE_NUMBA, same=bool(same))))\n"
    )
    result = json.loads(out.strip().splitlines()[-1])
    if not result["numba"]:
        pytest.skip("numba is not installed: only the NumPy loops exist here")
    assert result["same"]


def test_identities_of_the_sampler_hold() -> None:
    """``validation.py --check-only``: score, kept prefix, path weight, exchange ratio."""
    res = subprocess.run([sys.executable, str(TOY / "validation.py"), "--check-only"], cwd=TOY, env=_env(),
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-3000:]
    checks = json.loads(res.stdout)
    assert checks["score_max_abs_error"] < 1e-7 and checks["log_weight_max_abs_error"] < 1e-12
    assert all(checks[k] for k in ("prefix_exact", "replica_replay", "swap_antisymmetry", "deterministic_tail"))


def test_schedule_is_the_one_of_the_package_backend() -> None:
    """The standalone noise levels and the ones the toy backend of the package builds are the same numbers."""
    pytest.importorskip("torch")
    from tps_cofolding.backends.toy import PAPER_SAMPLER, build_double_well

    out = _python(
        "import json, core\n"
        "c = json.load(open('config.json')); s, t, nu = core.schedule(c)\n"
        "print(json.dumps(dict(s=s.tolist(), t=t.tolist(), nu=nu.tolist(), eta=c['eta'])))\n"
    )
    standalone = json.loads(out.strip().splitlines()[-1])
    steps = build_double_well(n_steps=200).core.schedule
    np.testing.assert_array_equal([s.sigma_tm for s in steps], standalone["s"][:-1])
    np.testing.assert_array_equal([s.sigma_t for s in steps], standalone["s"][1:])
    # the package keeps the churn in single precision (0.8 -> 0.800000012), so t and nu agree to 1e-7
    np.testing.assert_allclose([s.t_hat for s in steps], standalone["t"], rtol=1e-7)
    np.testing.assert_allclose([s.noise_var for s in steps], standalone["nu"], rtol=1e-7, atol=0)
    assert [s.noise_var > 0 for s in steps] == [v > 0 for v in standalone["nu"]]
    assert PAPER_SAMPLER.eta == standalone["eta"]


# ---- validation run (half a minute) ---------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def validation(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("toy_validation")
    _script("validation.py", out)
    return out


def test_validation_reproduces_the_stored_table(validation: Path) -> None:
    want = json.loads((EXPECTED / "results.json").read_text())
    got = json.loads((validation / "results.json").read_text())
    # one entry is itself a rounding error of size 1e-15 and differs between NumPy versions
    assert got["tests"].pop("log_weight_max_abs_error") < 1e-12
    want["tests"].pop("log_weight_max_abs_error")
    assert not _differences(want, got)


def test_validation_supports_the_statement_of_the_paper(validation: Path) -> None:
    """Every sampling operation recovers its reference within the block-bootstrap uncertainty."""
    rows = json.loads((validation / "results.json").read_text())["rows"]
    for name in ("conditional", "opes_reweighted", "tempered_reweighted"):
        row = rows[name]
        assert abs(row["basin"] - 0.5) < 3 * row["basin_se"], name
        assert row["cdf_distance"] < row["cdf_bootstrap_interval"][1], name
    # raw samples of the biased and of the tempered sampler are far from the reference, the reweighted ones are not
    assert rows["opes_raw"]["cdf_distance"] > 3 * rows["opes_reweighted"]["cdf_distance"]
    assert abs(rows["tempered_raw"]["second_moment"] - rows["independent"]["second_moment"]) > 0.01
    assert abs(rows["tempered_reweighted"]["second_moment"] - rows["independent"]["second_moment"]) < \
        3 * np.hypot(rows["tempered_reweighted"]["second_moment_se"], rows["independent"]["second_moment_se"])


def test_tempering_statistics_are_the_numbers_of_the_text(validation: Path) -> None:
    want = json.loads((EXPECTED / "tempering_statistics.json").read_text())
    got = json.loads((validation / "tempering_statistics.json").read_text())
    assert not _differences(want, got)
    assert f"{100 * (got['well_sd_ratio'] - 1):.0f}" == "12"  # "widens the wells by 12 %"
    assert f"{got['barrier_fraction_ratio']:.1f}" == "2.5"  # "raises the barrier population 2.5-fold"


def test_independent_paths_of_the_paper_match_the_quadrature_reference(validation: Path) -> None:
    """65,536 independent paths of the standalone sampler against the terminal distribution computed without
    sampling by the toy backend of the package: second moment within 3 standard errors, barrier share within 3
    binomial standard errors."""
    pytest.importorskip("torch")
    from tps_cofolding.backends.toy import PAPER_SAMPLER, DoubleWell, sampler_reference

    reference = sampler_reference(DoubleWell(), PAPER_SAMPLER, 200)
    row = json.loads((validation / "results.json").read_text())["rows"]["independent"]
    assert abs(row["second_moment"] - reference.moment(2)) < 3 * row["second_moment_se"]
    stats = json.loads((validation / "tempering_statistics.json").read_text())
    n, p = stats["independent_samples"], reference.barrier_population()
    assert abs(stats["barrier_fraction"][0] - p) < 3 * np.sqrt(p * (1 - p) / n)


# ---- the two long runs ----------------------------------------------------------------------------------------------


@pytest.mark.slow
@full_run
def test_longer_comparison_reproduces_the_stored_record(tmp_path_factory) -> None:
    """131,072 rounds of TPS and OPES MetaD: the occupancies of the main text and the numbers of Figure 1A-C."""
    out = _build(tmp_path_factory, "longer_comparison.py", "longer_comparison_results.json")
    got = json.loads((out / "longer_comparison_results.json").read_text())
    want = json.loads((EXPECTED / "longer_comparison_results.json").read_text())
    assert not _differences(want, got)
    assert got["paper_numbers"]["ToyLongFlatPercent"] == "8.12"
    assert got["paper_numbers"]["ToyLongTPSPercent"] == "0.106"
    figure = json.loads((out / "figure1_numbers.json").read_text())
    record = json.loads((EXPECTED / "figure1_record.json").read_text())
    assert figure["panels_B_C"]["rounds"] == record["selected_rounds"]
    assert {k: figure["panels_B_C"][k]["early_barrier_count"] for k in ("tps", "opes")} == record["early_barrier_counts"]
    assert not _differences(record["trajectory_panel"], figure["panel_A"])
    assert not _differences(json.loads((EXPECTED / "figure1_numbers.json").read_text()), figure)


@pytest.mark.slow
@full_run
def test_replica_ladder_reproduces_the_stored_record(tmp_path_factory) -> None:
    """Ten replicas with frozen OPES biases, with and without exchange: the record behind Figure 1E,F."""
    out = _build(tmp_path_factory, "replica_ladder_opes.py", "replica_ladder_opes_results.json")
    got = json.loads((out / "replica_ladder_opes_results.json").read_text())
    want = json.loads((EXPECTED / "replica_ladder_opes_results.json").read_text())
    assert not _differences(want, got)
    # with exchange the base replica samples the same biased distribution as without
    for name in ("exchange", "control"):
        assert abs(got[name]["basin_probability"] - got["reference_basin"]) < 3 * got[name]["basin_block_se"]
        assert abs(got[name]["reweighted_basin"] - 0.5) < 3 * got[name]["reweighted_basin_block_se"]
    assert sum(got["round_trips_per_identity"]) > 1000
    assert not _differences(json.loads((EXPECTED / "figure1_ladder_numbers.json").read_text()),
                            json.loads((out / "figure1_ladder_numbers.json").read_text()))
