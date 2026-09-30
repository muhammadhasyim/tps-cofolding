"""A pilot cell end to end on CPU.

The generated campaign goes through the study's own kernel builder and round
loop, with the Gaussian mock in place of the Boltz network, and the
thermometer script then reads the checkpoint the study wrote. The mock has
one mode of known variance, so the temperatures have known answers.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore
from tps_cofolding.evaluation.tps.studies.oneopes import run_oneopes_study
from tests.mock_boltz_diffusion import GaussianPosteriorMockDiffusion

REPO = Path(__file__).resolve().parents[1]
N_ATOMS = 4
N_STEPS = 16
N_ROUNDS = 2
WALKERS = 160
MODE_VARIANCE = 100.0
OVERLAY = ["--overlay-mode-variance", f"{MODE_VARIANCE:g}"]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def generator():
    return _load("generate_tempering_pilot_campaigns")


@pytest.fixture(scope="module")
def thermometer():
    return _load("tempering_thermometer")


@pytest.fixture(autouse=True, scope="module")
def _single_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


class _Bundle:
    def __init__(self, core: BoltzSamplerCore) -> None:
        self.core = core
        self.all_atom_topology = None


class _Session:
    """What the Boltz kernel builder reads from an evaluation session."""

    def __init__(self, core: BoltzSamplerCore, n_steps: int) -> None:
        self.bundle = _Bundle(core)
        self.n_sde_steps = n_steps


def _mock_session(*_args, **_kwargs) -> _Session:
    core = BoltzSamplerCore(
        GaussianPosteriorMockDiffusion(mode_variance=MODE_VARIANCE),
        torch.ones(1, N_ATOMS, dtype=torch.float32),
        {},
        multiplicity=1,
        sampling_solver="stochastic_heun",
    )
    core.build_schedule(N_STEPS)
    return _Session(core, N_STEPS)


def _terminal_cvs(n_columns: int):
    def cv_fn(coords: torch.Tensor) -> torch.Tensor:
        flat = coords.reshape(coords.shape[0], -1)
        return flat[:, :n_columns].to(torch.float64)

    return cv_fn


def _small_cell(generator, direction: str, floor: float) -> dict:
    cfg = generator.thermal_cell("chignolin", direction, floor)
    cfg["system"]["diffusion_steps"] = N_STEPS
    cfg["rollout"]["n_sde_steps"] = N_STEPS
    for rung in cfg["replicas"]["configs"]:
        rung["n_walkers"] = WALKERS
    # The mock has no topology to write mmCIF from.
    cfg["study"]["structure_dump"]["formats"] = ["npz"]
    return cfg


def _run(cfg: dict, out: Path) -> dict:
    n_columns = len(cfg["bias"]["cvs"]) + sum(
        1 for name in cfg["study"]["fes"]["dump_cvs"] if name not in cfg["bias"]["cvs"]
    )
    with patch(
        "tps_cofolding.core.inference.boltz_eval_session.build_boltz_eval_session",
        side_effect=_mock_session,
    ):
        # The launcher checkpoints the last round of however many it runs.
        return run_oneopes_study(
            cfg,
            cv_fn=_terminal_cvs(n_columns),
            n_rounds=N_ROUNDS,
            checkpoint_interval=N_ROUNDS,
            output_dir=out,
            device="cpu",
            seed=7,
        )


def _manifest(out: Path, thermometer) -> dict:
    ckpt = thermometer.find_checkpoint(out, None)
    return json.loads((ckpt / "manifest.json").read_text())["compatibility"]


@pytest.mark.parametrize(
    ("direction", "floor"),
    [("drift", 0.0), ("drift", 0.3), ("bandpass", 0.0), ("bandpass", 0.3)],
)
def test_pilot_cell_runs_and_reads_the_planned_temperatures(
    generator, thermometer, tmp_path, direction, floor,
) -> None:
    cfg = _small_cell(generator, direction, floor)
    out = tmp_path / "cell"
    summary = _run(cfg, out)
    # What the run sampled with is in its summary, not only in the manifest.
    assert summary["tempering"] == {
        "tilt_placement": "innovation",
        "tempering_gate": {
            "kind": "band", "sigma_off_below": floor, "sigma_off_above": None,
            "taper_log_width": 0.0,
        },
        "tempering_direction": direction,
        "pcn_noise_frame": "holder",
    }

    compat = _manifest(out, thermometer)
    assert compat["kernel_integrator"] == "stochastic_heun"
    assert compat["tilt_placement"] == "innovation"
    assert compat["tempering_gate"]["sigma_off_below"] == floor
    assert (compat.get("tempering_direction") or "drift") == direction
    assert compat["pcn_noise_frame"] == "holder"

    assert thermometer.main(["shell", str(out), *OVERLAY]) == 0
    report = json.loads((out / "thermometry" / "shell.json").read_text())
    assert report["statistic_source"] == {"shell": "recorded", "virial": "recorded"}
    betas = list(generator.TARGETS["chignolin"])
    assert sorted(r["beta_scale"] for r in report["rungs"]) == pytest.approx(sorted(betas))
    for rung in report["rungs"]:
        assert rung["n_paths"] == WALKERS
        assert rung["target_temperature"] == pytest.approx(1.0 / rung["beta_scale"])
        assert rung["virial_temperature"] == pytest.approx(
            rung["theory_virial_temperature"], rel=0.08,
        )
        assert abs(rung["applied_shift"] - rung["shift"]) < 4 * rung["applied_shift_stderr"]


def test_legacy_control_reads_the_same_temperatures_as_its_thermal_twin(
    generator, thermometer, tmp_path,
) -> None:
    twin = _small_cell(generator, "drift", 0.0)
    control = generator.legacy_control_cell("chignolin")
    control["system"]["diffusion_steps"] = N_STEPS
    control["rollout"]["n_sde_steps"] = N_STEPS
    for rung in control["replicas"]["configs"]:
        rung["n_walkers"] = WALKERS
    control["study"]["structure_dump"]["formats"] = ["npz"]

    readings = {}
    for name, cfg in (("twin", twin), ("control", control)):
        out = tmp_path / name
        _run(cfg, out)
        assert thermometer.main(["shell", str(out), *OVERLAY]) == 0
        report = json.loads((out / "thermometry" / "shell.json").read_text())
        readings[name] = {
            round(r["shift"], 9): r["virial_temperature"] for r in report["rungs"]
        }
    assert readings["control"].keys() == readings["twin"].keys()
    for shift, temperature in readings["twin"].items():
        assert readings["control"][shift] == pytest.approx(temperature, rel=0.08)


def test_a_cell_the_study_wrote_feeds_the_gate_report(generator, thermometer, tmp_path) -> None:
    """Study loop -> thermometer -> gate table, with no file written by hand.

    The mock is nine degrees of freedom of one soft mode, so the structural
    gates have nothing to read and the readings are noisy; what is pinned is
    that every report reaches the gates in the layout they expect.
    """
    report_script = _load("tempering_pilot_report")
    name = generator.cell_name("chignolin", "drift", 0.0)
    root = tmp_path / "pilot"
    _run(_small_cell(generator, "drift", 0.0), root / name)
    assert thermometer.main(["shell", str(root / name), *OVERLAY]) == 0
    assert thermometer.main(["structure", str(root / name), "--n-modes", "6", "--no-align"]) == 0
    structure = json.loads((root / name / "thermometry" / "structure.json").read_text())
    assert structure["structures"] == {"from": "snapshots", "n_rounds": N_ROUNDS}
    assert structure["base"]["n_structures"] == N_ROUNDS * WALKERS

    assert report_script.main([str(root)]) == 0
    report = json.loads((root / "pilot_report.json").read_text())
    cell = next(c for c in report["cells"] if c["name"] == name)
    assert cell["status"] == "evaluated"
    assert (cell["direction"], cell["floor"]) == ("drift", 0.0)
    gates = cell["gates"]
    assert gates["G0"]["passed"] is True
    assert gates["P1"]["passed"] is not None, gates["P1"]["detail"]
    for read in ("G1", "P1", "P2"):
        assert gates[read]["value"] < 0.25, gates[read]["detail"]
    # The model's own thermometer was not run, so these two cannot pass. On
    # nine noisy degrees of freedom they may fail on what was measured.
    for needs_model in ("G1", "P2"):
        gate = gates[needs_model]
        assert gate["passed"] is not True
        if gate["value"] <= gate["bound"]:
            assert gate["passed"] is None
            assert "model.json" in gate["detail"]
    # Four unbonded atoms: no covalent geometry to read.
    assert gates["P3"]["passed"] is None
    assert cell["implied_rungs"] >= 2
    assert report["decision"]["targets_not_run"] == ["mek1_fzc"]
