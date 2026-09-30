"""``scripts/tempering_thermometer.py`` on an Algorithm 18 cell.

The cell is written the way a OneOPES checkpoint is laid out, from paths the
Gaussian mock kernel sampled with ``sampling_solver="af3"``: one base rung, one
noise-knob rung (``c = 1.2`` on the fluctuation-dissipation ladder) and one
tilt-knob rung (``gamma = 0.9``, prefix-velocity direction). The mock is one
harmonic mode of known variance, so the recursion of
:mod:`tps_cofolding.evaluation.tps.tempering_theory` has known answers.
"""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
import sys
from pathlib import Path

import pytest
import torch

from tests.mock_boltz_diffusion import GaussianPosteriorMockDiffusion
from tps_cofolding.backends.af3.params import AF3Params, native_sigma_ladder
from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore
from tps_cofolding.evaluation.tps.boltz_heun_kernel import BoltzHeunKernel
from tps_cofolding.evaluation.tps.loop import batched_suffix_for_replica
from tps_cofolding.evaluation.tps.oneopes_checkpoint import _path_payload_from_replica_path

REPO = Path(__file__).resolve().parents[1]
N_ATOMS = 4
N_STEPS = 48
WALKERS = 300
MODE_VARIANCE = 100.0
NOISE_C = 1.2
TILT_GAMMA = 0.9
T_MAX = 1.2
OVERLAY = ["--overlay-mode-variance", f"{MODE_VARIANCE:g}", "--t-max", f"{T_MAX:g}"]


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


def _diffusion() -> GaussianPosteriorMockDiffusion:
    diffusion = GaussianPosteriorMockDiffusion(mode_variance=MODE_VARIANCE)
    diffusion.gamma_0 = 0.8
    return diffusion


def _write_cell(root: Path, *, direction: str = "prefix_velocity") -> Path:
    diffusion = _diffusion()
    params = AF3Params.from_boltz_diffusion(diffusion)
    core = BoltzSamplerCore(
        diffusion,
        torch.ones(1, N_ATOMS, dtype=torch.float32),
        {},
        multiplicity=1,
        sampling_solver="af3",
        record_tilt_direction=True,
    )
    core.build_schedule(N_STEPS)
    core.tempering_direction = direction
    kernel = BoltzHeunKernel(core, n_steps=N_STEPS, schedule_power=0.0)
    torch.manual_seed(23)
    rungs = (
        # (score_scale, noise_scale, beta_scale, tempering_mode)
        (1.0, 1.0, 1.0, "score"),
        (1.0 / NOISE_C**2, NOISE_C, 1.0 / NOISE_C**2, "thermal"),
        (TILT_GAMMA, 1.0, None, "score"),
    )
    replicas = []
    for group, (score_scale, noise_scale, beta, mode) in enumerate(rungs):
        batched = kernel.generate_path(
            batch_size=WALKERS, score_scale=score_scale, noise_scale=noise_scale,
        )
        for walker in range(WALKERS):
            payload = _path_payload_from_replica_path(
                batched_suffix_for_replica(batched, walker),
            )
            payload["config"] = {
                "kbt": 2.5,
                "bias_scale": 1.0,
                "score_scale": float(score_scale),
                "noise_scale": float(noise_scale),
                "beta_scale": None if beta is None else float(beta),
                "tempering_mode": mode,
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
            "kernel_integrator": "af3",
            "schedule_power": 0.0,
            "sampler_params": params.fingerprint_dict(),
            "tempering_direction": direction,
            "tempering_gate": None,
        },
    }
    (ckpt / "manifest.json").write_text(json.dumps(manifest))
    return root


@pytest.fixture(scope="module")
def cell(script, tmp_path_factory) -> dict:
    root = _write_cell(tmp_path_factory.mktemp("af3") / "cell")
    assert script.main(["shell", str(root), *OVERLAY]) == 0
    return {
        "root": root,
        "report": json.loads((root / "thermometry" / "shell.json").read_text()),
    }


def _row(report: dict, knob: str) -> dict:
    (row,) = [r for r in report["rungs"] if r["knob"] == knob]
    return row


def test_the_report_says_it_is_an_algorithm_18_report(cell) -> None:
    report = cell["report"]
    assert report["sampler"] == "af3"
    assert report["kernel_integrator"] == "af3"
    assert report["tempering_direction"] == "prefix_velocity"
    assert {r["knob"] for r in report["rungs"]} == {"base", "noise", "tilt"}
    assert all(r["sampler"] == "af3" for r in report["rungs"])
    assert len(report["sigma_band_labels"]) == len(report["sigma_bands"])


def test_the_noise_rung_reads_its_noise_scale_and_the_base_reads_one(cell) -> None:
    report = cell["report"]
    noise, base, tilt = _row(report, "noise"), _row(report, "base"), _row(report, "tilt")
    assert noise["noise_scale_target"] == pytest.approx(NOISE_C)
    assert abs(noise["noise_scale_read"] - NOISE_C) <= 3 * noise["noise_scale_read_stderr"]
    assert abs(base["noise_scale_read"] - 1.0) <= 3 * base["noise_scale_read_stderr"]
    assert abs(tilt["noise_scale_read"] - 1.0) <= 3 * tilt["noise_scale_read_stderr"]
    # The standard error follows sqrt(2 D_total)^-1: a few thousand noisy degrees of freedom.
    assert 0.0 < base["noise_scale_read_stderr"] < 0.01
    bands = base["noise_scale_by_band"]
    finite = {k: v for k, v in bands.items() if v is not None}
    assert finite
    for label, value in finite.items():
        assert abs(value - 1.0) <= 3 * base["noise_scale_stderr_by_band"][label], label


def test_the_noise_rung_theory_shell_is_the_variance_ratio_and_its_target_is_one_over_beta(
    cell,
) -> None:
    report = cell["report"]
    noise = _row(report, "noise")
    assert noise["target_temperature"] == pytest.approx(NOISE_C**2)
    assert noise["beta_scale"] == pytest.approx(1.0 / NOISE_C**2)
    steps = report["noisy_steps_by_band"]
    settled = 0
    for idx, value in enumerate(noise["theory_shell_by_band"]):
        if value is None or steps[idx] < 3:
            continue
        assert value == pytest.approx(NOISE_C**2, rel=2e-2), report["sigma_band_labels"][idx]
        settled += 1
    assert settled >= 3
    # Every harmonic mode of the noise knob is at the same relative temperature.
    assert noise["theory_soft_mode_temperature"] == pytest.approx(NOISE_C**2, rel=1e-6)
    assert noise["theory_stiff_mode_temperature"] == pytest.approx(NOISE_C**2, rel=1e-6)


def test_measured_shell_and_virial_follow_the_recursion_in_the_settled_bands(cell) -> None:
    report = cell["report"]
    noise = _row(report, "noise")
    steps = report["noisy_steps_by_band"]
    compared = 0
    for idx, label in enumerate(report["sigma_band_labels"]):
        if steps[idx] < 3:
            continue
        for kind in ("shell", "virial"):
            measured = noise[f"{kind}_ratio_by_band"][label]
            theory = noise[f"theory_{kind}_by_band"][idx]
            if measured is None or theory is None:
                continue
            assert measured == pytest.approx(theory, rel=0.10), (kind, label)
            compared += 1
    assert compared >= 4
    base = _row(report, "base")
    assert base["target_temperature"] == pytest.approx(1.0)


def test_the_tilt_rung_recovers_its_shift(cell) -> None:
    tilt = _row(cell["report"], "tilt")
    assert tilt["shift"] == pytest.approx(TILT_GAMMA - 1.0)
    assert tilt["noise_scale_target"] == pytest.approx(1.0)
    assert abs(tilt["applied_shift"] - (TILT_GAMMA - 1.0)) <= tilt["applied_shift_stderr"] * 3
    assert tilt["applied_shift_stderr"] > 0.0
    # Its target is the recursion's temperature of a soft mode; stiff modes differ.
    assert tilt["target_temperature"] == pytest.approx(tilt["theory_soft_mode_temperature"])
    assert tilt["theory_soft_mode_temperature"] > 1.0
    assert tilt["theory_stiff_mode_temperature"] != pytest.approx(
        tilt["theory_soft_mode_temperature"], rel=1e-3,
    )
    assert tilt["beta_scale"] == pytest.approx(1.0 / tilt["target_temperature"])


def test_implied_rungs_are_priced_per_knob(cell) -> None:
    implied = cell["report"]["implied_rungs"]
    assert isinstance(implied["af3_noise"], int) and implied["af3_noise"] >= 1
    assert isinstance(implied["af3_tilt"], int) and implied["af3_tilt"] >= 2
    assert implied["af3_noise_n_noisy"] > 0
    assert implied["af3_noise_dof"] == pytest.approx(3.0 * N_ATOMS)
    assert implied["af3_noise_t_max"] == pytest.approx(T_MAX)
    # A tilt reaching T_MAX on a soft mode is a small negative shift; it costs sqrt(2 KL / Q) per rung.
    assert -1.0 < implied["af3_tilt_shift"] < 0.0


def test_a_noise_rung_that_was_not_drawn_with_its_scale_is_read_off(script, tmp_path) -> None:
    """Relabel the noise rung as c = 1.3; the read stays at 1.2 and misses by many errors."""
    root = _write_cell(tmp_path / "mislabelled")
    shard = root / "checkpoints" / "step_000000000010" / "rank_000" / "state.pt"
    state = torch.load(shard, weights_only=True)
    for rep in state["replicas"]:
        if abs(rep["config"]["noise_scale"] - NOISE_C) < 1e-9:
            rep["config"]["noise_scale"] = 1.3
    torch.save(state, shard)
    assert script.main(["shell", str(root), *OVERLAY]) == 0
    report = json.loads((root / "thermometry" / "shell.json").read_text())
    noise = _row(report, "noise")
    assert noise["noise_scale_target"] == pytest.approx(1.3)
    assert abs(noise["noise_scale_read"] - 1.3) > 5 * noise["noise_scale_read_stderr"]


def test_the_theory_target_of_a_mode_is_the_relative_temperature(script) -> None:
    from tps_cofolding.evaluation.tps import tempering_theory as theory

    params = AF3Params.from_boltz_diffusion(_diffusion())
    sigmas = [float(s) for s in native_sigma_ladder(params, 32)]
    ctx = script.Af3Context(
        params=params, direction="prefix_velocity", sigmas=sigmas,
        gate=[1.0] * (len(sigmas) - 1),
    )
    for shift, c in ((-0.1, 1.0), (0.0, 1.2)):
        for a in (10.0, 0.01):
            expected = theory.harmonic_mode_temperature(
                sigmas, a, shift=shift, noise_scale=c, gate=ctx.gate,
                direction="prefix_velocity", integrator="af3", params=params,
            ).temperature
            assert script.af3_mode_temperature(ctx, a, shift=shift, noise_scale=c) == pytest.approx(
                expected,
            )
    assert math.isnan(script.af3_mode_temperature(ctx, 0.0, shift=0.0, noise_scale=1.2))


def test_the_tilt_shift_that_reaches_a_temperature_inverts_the_recursion(script) -> None:
    params = AF3Params.from_boltz_diffusion(_diffusion())
    sigmas = [float(s) for s in native_sigma_ladder(params, 32)]
    ctx = script.Af3Context(
        params=params, direction="prefix_velocity", sigmas=sigmas,
        gate=[1.0] * (len(sigmas) - 1),
    )
    shift = script.af3_shift_for_temperature(ctx, 1.2)
    assert -1.0 < shift < 0.0
    assert script.af3_mode_temperature(
        ctx, script.SOFT_MODE, shift=shift, noise_scale=1.0,
    ) == pytest.approx(1.2, rel=1e-6)
    assert script.af3_shift_for_temperature(ctx, 1.0) == 0.0
    assert script.af3_shift_for_temperature(ctx, 1e6) is None


def test_without_t_max_the_ladders_are_priced_to_the_hot_end_the_gates_judge(
    script, cell,
) -> None:
    from tps_cofolding.evaluation.tps.tempering_pilot import BETA_MIN

    assert script.main(["shell", str(cell["root"]), "--overlay-mode-variance", "100"]) == 0
    report = json.loads((cell["root"] / "thermometry" / "shell.json").read_text())
    assert report["implied_rungs"]["af3_noise_t_max"] == pytest.approx(1.0 / BETA_MIN)
    # Restore the module-scoped report the other tests read.
    assert script.main(["shell", str(cell["root"]), *OVERLAY]) == 0


# --- structure, model and the pilot report on the same cell ------------------------


@pytest.fixture(scope="module")
def report_script():
    spec = importlib.util.spec_from_file_location(
        "tempering_pilot_report", REPO / "scripts" / "tempering_pilot_report.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


CELL_NAME = "oneopes_chignolin_pilot_af3_noise_nodir_g0_all"


def _pilot_root(script, cell, tmp_path: Path, *, manifest: bool) -> Path:
    """A pilot root holding the fixture cell under its generated name."""
    root = tmp_path / "pilot"
    shutil.copytree(cell["root"], root / CELL_NAME)
    assert script.main(["shell", str(root / CELL_NAME), *OVERLAY]) == 0
    assert script.main(
        ["structure", str(root / CELL_NAME), "--n-modes", "6", "--no-align"],
    ) == 0
    if manifest:
        record = {
            "name": CELL_NAME, "target": "chignolin", "slug": "chignolin", "knob": "noise",
            "direction": None, "gate": "g0", "levels": [0.9], "yaml": f"x/{CELL_NAME}.yaml",
        }
        (root / "pilot_manifest.json").write_text(json.dumps({"n_rounds": 8, "cells": [record]}))
    return root


def test_structure_rows_carry_the_recursion_temperature_of_each_mode(
    script, cell, tmp_path,
) -> None:
    root = _pilot_root(script, cell, tmp_path, manifest=False)
    structure = json.loads((root / CELL_NAME / "thermometry" / "structure.json").read_text())
    rows = {r["knob"]: r for r in structure["rungs"]}
    assert set(rows) == {"noise", "tilt"}
    noise = rows["noise"]
    assert noise["sampler"] == "af3"
    assert noise["target_temperature"] == pytest.approx(NOISE_C**2)
    assert noise["theory_temperature"] == pytest.approx(
        [NOISE_C**2] * len(noise["softness"]), rel=1e-6,
    )
    assert len(noise["theory_temperature"]) == len(noise["variance_ratio"])
    assert rows["tilt"]["target_temperature"] == pytest.approx(
        rows["tilt"]["theory_soft_mode_temperature"],
    )


@pytest.mark.parametrize("manifest", [True, False])
def test_the_pilot_report_reads_an_af3_cell_from_its_manifest_or_its_name(
    script, report_script, cell, tmp_path, manifest,
) -> None:
    root = _pilot_root(script, cell, tmp_path, manifest=manifest)
    assert report_script.main([str(root)]) == 0
    report = json.loads((root / "pilot_report.json").read_text())
    assert report["sampler"] == "af3"
    (row,) = report["cells"]
    assert row["name"] == CELL_NAME and row["status"] == "evaluated"
    assert (row["target"], row["knob"], row["direction"], row["gate"]) == (
        "chignolin", "noise", None, "g0",
    )
    gates = row["gates"]
    # The recursion and the recorded statistics agree on the mock.
    for name in ("G0", "G1", "P1"):
        assert gates[name]["passed"] is True, gates[name]
    # The model's Stein ratio was not run, so P2 cannot pass; four unbonded atoms have no geometry.
    assert gates["P2"]["passed"] is not True
    assert gates["P3"]["passed"] is None and gates["P3"]["judged"] is True
    assert row["implied_rungs"] == row["p5"]["af3_noise"]
    decision = report["decision"]
    assert decision["knob"] is None and "no cell" in decision["reason"]
    assert decision["targets_not_run"] == []


def test_the_manifest_may_be_a_list_or_a_map_and_names_its_cells_by_yaml(report_script) -> None:
    record = {
        "target": "mek1_fzc", "knob": "tilt", "direction": "pv", "gate": "g3",
        "yaml": "data/x/oneopes_mek1_fzc_pilot_af3_tilt_pv_g3_all.yaml",
    }
    (a,) = report_script.af3_cells_from_manifest([record])
    assert a["name"] == "oneopes_mek1_fzc_pilot_af3_tilt_pv_g3_all"
    assert a["direction"] == "prefix_velocity"
    (b,) = report_script.af3_cells_from_manifest({"cells": {"cellname": record}})
    assert b["name"] == "cellname" and b["target"] == "mek1_fzc"


def test_a_cell_that_ran_another_knob_than_its_record_says_is_refused(report_script) -> None:
    row = {"knob": "noise", "direction": None}
    with pytest.raises(ValueError, match="knob"):
        report_script._check_af3_cell(Path("cell"), row, {"knob": "tilt"})
    row = {"knob": "tilt", "direction": "prefix_velocity"}
    with pytest.raises(ValueError, match="direction"):
        report_script._check_af3_cell(
            Path("cell"), row, {"knob": "tilt", "direction": "pre_noise_score"},
        )
    report_script._check_af3_cell(
        Path("cell"), row, {"knob": "tilt", "direction": "prefix_velocity"},
    )


def test_the_model_subcommand_labels_each_rung_with_its_knob_and_target(
    script, cell, tmp_path, monkeypatch,
) -> None:
    """Stein-ratio rows on the mock denoiser; the kernel builder is replaced by the mock's."""
    from tps_cofolding.evaluation.tps.studies import _kernel_build, oneopes

    core = BoltzSamplerCore(
        _diffusion(), torch.ones(1, N_ATOMS, dtype=torch.float32), {}, multiplicity=1,
        sampling_solver="af3",
    )
    core.build_schedule(N_STEPS)
    kernel = BoltzHeunKernel(core, n_steps=N_STEPS, schedule_power=0.0)
    monkeypatch.setattr(
        _kernel_build, "build_live_kernel_for_backend", lambda *a, **k: (kernel, None),
    )
    monkeypatch.setattr(oneopes, "load_campaign_yaml", lambda path: {"system": {}})
    root = tmp_path / "cell"
    shutil.copytree(cell["root"], root)
    args = [
        "model", str(root), "--yaml", "unused.yaml", "--device", "cpu",
        "--sigma-probe", "3", "10", "--max-samples", "200", "--batch", "100",
    ]
    assert script.main(args) == 0
    report = json.loads((root / "thermometry" / "model.json").read_text())
    rows = {r["knob"]: r for r in report["rungs"]}
    assert set(rows) == {"base", "noise", "tilt"}
    assert rows["base"]["target_temperature"] == pytest.approx(1.0)
    assert rows["noise"]["target_temperature"] == pytest.approx(NOISE_C**2)
    assert rows["noise"]["noise_scale"] == pytest.approx(NOISE_C)
    assert rows["tilt"]["target_temperature"] > 1.0
    for row in rows.values():
        assert [p["sigma_probe"] for p in row["probes"]] == [3.0, 10.0]
        assert all(p["stein_ratio"] is not None for p in row["probes"])
