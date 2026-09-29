"""``scripts/tempering_thermometer.py`` on a synthetic cell.

The cell is written the way a OneOPES checkpoint is laid out, from paths the
Gaussian mock kernel sampled, so the temperatures the script reports have
known answers.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore
from tps_cofolding.backends.boltz.reverse_sde_sampler import TemperingGate
from tps_cofolding.evaluation.tps.boltz_heun_kernel import BoltzHeunKernel
from tps_cofolding.evaluation.tps.loop import batched_suffix_for_replica
from tps_cofolding.evaluation.tps.oneopes_checkpoint import (
    _path_payload_from_replica_path,
)
from tps_cofolding.evaluation.tps.tempering_theory import (
    bandpass_amplitude,
    thermal_drift_multiplier,
)
from tests.mock_boltz_diffusion import GaussianPosteriorMockDiffusion

REPO = Path(__file__).resolve().parents[2]
N_ATOMS = 4
N_STEPS = 8
WALKERS = 400
BETAS = (1.0, 0.8, 0.6)
# The mock has one mode of variance 100, so the theory overlay follows that
# mode; on a real system the default follows a noise-dominated one.
OVERLAY = ["--overlay-mode-variance", "100"]


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location(
        "tempering_thermometer", REPO / "scripts" / "tempering_thermometer.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True, scope="module")
def _single_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def _write_cell(
    root: Path,
    *,
    gate: TemperingGate | None = None,
    record: bool = True,
    thermal: bool = True,
    n_steps: int = N_STEPS,
    direction: str = "drift",
) -> Path:
    core = BoltzSamplerCore(
        GaussianPosteriorMockDiffusion(mode_variance=100.0),
        torch.ones(1, N_ATOMS, dtype=torch.float32),
        {},
        multiplicity=1,
        sampling_solver="stochastic_heun",
    )
    core.build_schedule(n_steps)
    core.tempering_gate = gate
    core.tempering_direction = direction
    kernel = BoltzHeunKernel(core, n_steps=n_steps, schedule_power=0.0)
    torch.manual_seed(11)
    replicas = []
    for group, beta in enumerate(BETAS):
        score_scale = (
            1.0 - bandpass_amplitude(beta)
            if direction == "bandpass"
            else thermal_drift_multiplier(beta)
        )
        batched = kernel.generate_path(batch_size=WALKERS, score_scale=score_scale)
        for walker in range(WALKERS):
            payload = _path_payload_from_replica_path(
                batched_suffix_for_replica(batched, walker),
            )
            if not record:
                payload.pop("step_shell_quadratic")
                payload.pop("step_virial")
            payload["config"] = {
                "kbt": 2.5,
                "bias_scale": 1.0,
                "score_scale": float(score_scale),
                "noise_scale": 1.0,
                "beta_scale": float(beta) if thermal else None,
                "tempering_mode": "score",
                "n_walkers": WALKERS,
            }
            payload["group_idx"] = group
            payload["walker_idx"] = walker
            replicas.append(payload)
    ckpt = root / "checkpoints" / "step_000000000010"
    (ckpt / "rank_000").mkdir(parents=True)
    torch.save({"replicas": replicas, "completed_round": 10}, ckpt / "rank_000" / "state.pt")
    manifest = {
        "completed_round": 10,
        "compatibility": {
            "kernel_integrator": "stochastic_heun",
            "schedule_power": None if gate is not None else 0.0,
            "tilt_placement": "innovation",
            "tempering_gate": None if gate is None else gate.canonical_dict(),
            "tempering_direction": None if direction == "drift" else direction,
        },
    }
    (ckpt / "manifest.json").write_text(json.dumps(manifest))
    return root


def _rung(report: dict, beta: float) -> dict:
    return next(r for r in report["rungs"] if abs(r["beta_scale"] - beta) < 1e-9)


def test_shell_report_reads_each_rung_at_one_over_beta(script, tmp_path) -> None:
    cell = _write_cell(tmp_path / "cell")
    assert script.main(["shell", str(cell), *OVERLAY]) == 0
    report = json.loads((cell / "thermometry" / "shell.json").read_text())
    assert report["kernel_integrator"] == "stochastic_heun"
    assert report["statistic_source"] == {"shell": "recorded", "virial": "recorded"}
    assert [r["beta_scale"] for r in report["rungs"]] == pytest.approx(list(BETAS))
    readings = []
    for beta in BETAS:
        rung = _rung(report, beta)
        assert rung["n_paths"] == WALKERS
        assert rung["target_temperature"] == pytest.approx(1.0 / beta)
        assert rung["virial_temperature"] == pytest.approx(
            rung["theory_virial_temperature"], rel=0.06,
        )
        assert rung["shell_temperature"] == pytest.approx(
            rung["theory_shell_temperature"], rel=0.06,
        )
        assert abs(rung["applied_shift"] - rung["shift"]) < 4 * rung["applied_shift_stderr"]
        readings.append(rung["shell_temperature"])
    assert readings[0] == pytest.approx(1.0)
    assert readings == sorted(readings)


def test_virial_reads_one_over_beta_on_a_fine_schedule(script, tmp_path) -> None:
    """The headline number: absolute, with no reference to the base rung.

    Eight steps are too coarse for it (the base rung itself reads 1.17); the
    overlay in the tests above carries that offset.
    """
    cell = _write_cell(tmp_path / "cell", n_steps=96)
    script.main(["shell", str(cell), "--window", "0.3", "3", *OVERLAY])
    report = json.loads((cell / "thermometry" / "shell.json").read_text())
    for beta in BETAS:
        assert _rung(report, beta)["virial_temperature"] == pytest.approx(
            1.0 / beta, rel=0.05,
        )


def test_shell_report_writes_the_per_step_profiles(script, tmp_path) -> None:
    cell = _write_cell(tmp_path / "cell")
    script.main(["shell", str(cell), *OVERLAY])
    steps = np.load(cell / "thermometry" / "steps.npz")
    assert steps["sigmas"].shape == (N_STEPS + 1,)
    assert steps["virial_temperature"].shape == (len(BETAS), N_STEPS)
    assert steps["shell_temperature"].shape == (len(BETAS), N_STEPS)
    assert steps["beta_scale"].tolist() == pytest.approx(list(BETAS))
    base_row = steps["shell_temperature"][0]
    assert base_row[1:] == pytest.approx(np.ones(N_STEPS - 1))


def test_shell_report_prices_the_ladder(script, tmp_path) -> None:
    cell = _write_cell(tmp_path / "cell")
    script.main(["shell", str(cell), "--beta-hot", "0.6", "--target-kl", "0.5", *OVERLAY])
    report = json.loads((cell / "thermometry" / "shell.json").read_text())
    base = report["base"]
    assert base["path_quadratic"] > 0
    fractions = base["cumulative_quadratic_by_sigma"]
    assert fractions[-1] == pytest.approx(1.0)
    assert fractions == sorted(fractions)
    implied = report["implied_rungs"]
    assert implied["beta_hot"] == 0.6 and implied["target_kl"] == 0.5
    assert implied["thermal_drift"] >= 2


def test_gated_cell_still_reports_the_shell_below_the_floor(script, tmp_path) -> None:
    gate = TemperingGate(kind="band", sigma_off_below=12.0)
    cell = _write_cell(tmp_path / "cell", gate=gate)
    script.main(["shell", str(cell), "--window", "0.1", "3", *OVERLAY])
    report = json.loads((cell / "thermometry" / "shell.json").read_text())
    assert report["tempering_gate"] == gate.canonical_dict()
    steps = np.load(cell / "thermometry" / "steps.npz")
    assert np.isfinite(steps["shell_temperature"]).all()
    assert steps["gate"].tolist()[:4] == [1.0, 1.0, 1.0, 1.0]
    assert steps["gate"].tolist()[-1] == 0.0
    # The mode has rms 10, so a floor at 12 leaves it less than half heated.
    hot = _rung(report, 0.6)
    assert hot["virial_temperature"] == pytest.approx(
        hot["theory_virial_temperature"], rel=0.06,
    )
    assert 1.05 < hot["virial_temperature"] < 1.0 / 0.6 - 0.1


def test_bandpass_cell_is_read_against_the_bandpass_law(script, tmp_path) -> None:
    cell = _write_cell(tmp_path / "cell", direction="bandpass", n_steps=96)
    script.main(["shell", str(cell), "--window", "0.3", "3", *OVERLAY])
    report = json.loads((cell / "thermometry" / "shell.json").read_text())
    assert report["tempering_direction"] == "bandpass"
    for beta in BETAS:
        rung = _rung(report, beta)
        assert rung["shift"] == pytest.approx(-bandpass_amplitude(beta))
        assert rung["target_temperature"] == pytest.approx(1.0 / beta)
        # The mode has rms 10, so below sigma = 3 it is resolved and reads 1/beta.
        assert rung["virial_temperature"] == pytest.approx(1.0 / beta, rel=0.06)
        assert rung["virial_temperature"] == pytest.approx(
            rung["theory_virial_temperature"], rel=0.05,
        )


def test_bandpass_leaves_the_noise_dominated_shell_at_nominal(script, tmp_path) -> None:
    cell = _write_cell(tmp_path / "cell", direction="bandpass", n_steps=96)
    script.main(["shell", str(cell), "--window", "60", "300", *OVERLAY])
    report = json.loads((cell / "thermometry" / "shell.json").read_text())
    hot = _rung(report, 0.6)
    assert hot["shell_temperature"] == pytest.approx(1.0, abs=0.06)
    assert hot["shell_temperature"] == pytest.approx(
        hot["theory_shell_temperature"], rel=0.05,
    )


def test_bandpass_rung_without_a_recorded_beta_is_relabelled_by_amplitude(
    script, tmp_path,
) -> None:
    cell = _write_cell(tmp_path / "cell", direction="bandpass", thermal=False)
    script.main(["shell", str(cell), *OVERLAY])
    report = json.loads((cell / "thermometry" / "shell.json").read_text())
    assert [r["beta_scale"] for r in report["rungs"]] == pytest.approx(list(BETAS))
    assert not any(r["beta_scale_configured"] for r in report["rungs"])


def test_implied_rungs_price_the_tilt_the_cell_ran(script, tmp_path) -> None:
    beta_hot, target = 0.6, 0.05
    flags = ["--beta-hot", str(beta_hot), "--target-kl", str(target), *OVERLAY]
    counts = {}
    for direction in ("drift", "bandpass"):
        cell = _write_cell(tmp_path / direction, direction=direction)
        script.main(["shell", str(cell), *flags])
        report = json.loads((cell / "thermometry" / "shell.json").read_text())
        quadratic = _rung(report, 1.0)["path_quadratic"]
        span = bandpass_amplitude(beta_hot) if direction == "bandpass" else 0.5 * (1 - beta_hot)
        spacing = np.sqrt(2.0 * target / quadratic)
        implied = report["implied_rungs"]
        assert implied["cell_tilt"] == 1 + int(np.ceil(span / spacing - 1e-12))
        assert implied["cell_tilt_quadratic"] == pytest.approx(quadratic)
        counts[direction] = implied
    assert counts["drift"]["cell_tilt"] == counts["drift"]["thermal_drift"]
    # The band-pass direction costs about 1/2 per resolved mode; the drift
    # direction costs ln(tau_max / a), here 5.5, at under half the shift.
    assert counts["bandpass"]["cell_tilt"] < counts["drift"]["cell_tilt"]


def test_older_checkpoints_fall_back_to_the_stored_path(script, tmp_path) -> None:
    cell = _write_cell(tmp_path / "cell", record=False, thermal=False)
    script.main(["shell", str(cell), *OVERLAY])
    report = json.loads((cell / "thermometry" / "shell.json").read_text())
    assert report["statistic_source"] == {
        "shell": "quadratic_over_gate", "virial": "realized_drift",
    }
    # Legacy rungs carry no beta_scale; it is derived from the drift multiplier.
    assert [r["beta_scale"] for r in report["rungs"]] == pytest.approx(list(BETAS))
    assert not any(r["beta_scale_configured"] for r in report["rungs"])
    hot = _rung(report, 0.6)
    assert hot["shell_temperature"] == pytest.approx(
        hot["theory_shell_temperature"], rel=0.06,
    )


def test_structure_report_reads_the_heated_modes(script, tmp_path) -> None:
    cell = _write_cell(tmp_path / "cell", n_steps=96)
    assert script.main(["structure", str(cell), "--n-modes", "6", "--no-align"]) == 0
    report = json.loads((cell / "thermometry" / "structure.json").read_text())
    assert report["base"]["n_structures"] == WALKERS
    hot = next(r for r in report["rungs"] if abs(r["beta_scale"] - 0.6) < 1e-9)
    assert len(hot["softness"]) == 6
    assert np.mean(hot["softness"]) == pytest.approx(100.0, rel=0.15)
    assert np.mean(hot["variance_ratio"]) == pytest.approx(1.0 / 0.6, rel=0.12)


class _BoltzLikeCore:
    def _call_denoiser(self, x, sigma, *, batch_size):
        return x * 0.5 + float(sigma) + float(batch_size)


class _GenericCore:
    def call_denoiser(self, x, sigma):
        return x * 0.25 + float(sigma)


class _Kernel:
    def __init__(self, core) -> None:
        self.core = core


class _Wrapped:
    def __init__(self, core) -> None:
        self.inner = _Kernel(core)


def test_denoiser_is_taken_from_the_kernels_own_core(script) -> None:
    x = torch.ones(3, 2, 3)
    boltz = script.denoiser_from_kernel(_Kernel(_BoltzLikeCore()))
    assert torch.equal(boltz(x, 2.0), x * 0.5 + 2.0 + 3.0)
    generic = script.denoiser_from_kernel(_Wrapped(_GenericCore()))
    assert torch.equal(generic(x, 2.0), x * 0.25 + 2.0)
    with pytest.raises(TypeError, match="sampler core"):
        script.denoiser_from_kernel(object())


def test_missing_checkpoint_is_reported(script, tmp_path) -> None:
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        script.main(["shell", str(tmp_path / "empty")])
