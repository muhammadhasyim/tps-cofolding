"""WS-H10/H11 bug audit: behavioral tests for evaluation, io, models, opes_postprocess."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import torch

from tps_cofolding.evaluation import posebusters as pb
from tps_cofolding.evaluation.suite import aggregate, report
from tps_cofolding.evaluation.suite.config import BenchmarkCase, ReferenceSpec
from tps_cofolding.evaluation.suite import precision as precision_mod
from tps_cofolding.evaluation import tps_runner
from tps_cofolding.evaluation.tps.studies import _kernel_build
from tps_cofolding.io import atom_naming
from tps_cofolding.models import boltz_extensions, registry
from tps_cofolding.models.self_cond_encoder import SelfConditioningConfig
from tps_cofolding.physics.bias.opes_postprocess import fes_reweight, kernels_io


# --- posebusters.py -----------------------------------------------------------


def test_pass_fraction_from_gpu_row_ignores_non_check_keys() -> None:
    row = {"ligand_rmsd_le_2a": 1.0, "debug_score": 0.0}
    assert pb.pass_fraction_from_gpu_row(row) == pytest.approx(1.0)


def test_pass_fraction_from_gpu_row_empty_returns_zero() -> None:
    assert pb.pass_fraction_from_gpu_row({}) == 0.0


def test_expand_bias_cv_posebusters_gpu_all_expands_sole_token() -> None:
    new_cv, raw_cols, cv_names = pb.expand_bias_cv_posebusters_gpu_all("posebusters_gpu_all")
    assert raw_cols == pb.gpu_check_columns()
    assert cv_names == [pb.cv_name_for_gpu_column(c) for c in raw_cols]
    assert new_cv == ",".join(cv_names)


def test_expand_bias_cv_posebusters_gpu_all_rejects_mixed_tokens() -> None:
    with pytest.raises(ValueError, match="only token"):
        pb.expand_bias_cv_posebusters_gpu_all("posebusters_gpu_all,rmsd")


def test_validate_posebusters_gpu_bias_cv_rejects_pass_fraction_mix() -> None:
    names = ["posebusters_gpu_pass_fraction", "posebusters_gpu__ligand_rmsd_le_2a"]
    with pytest.raises(ValueError, match="cannot be combined"):
        pb.validate_posebusters_gpu_bias_cv_names(names)


def test_cv_name_for_column_sanitizes_special_chars() -> None:
    assert pb.cv_name_for_column("Sanitize Me!") == "posebusters__sanitize_me"


def test_pass_fraction_from_row_counts_only_booleans() -> None:
    row = pd.Series({"a": True, "b": False, "c": 0.5, "d": "yes"})
    assert pb.pass_fraction_from_row(row) == pytest.approx(0.5)


def test_vector_from_gpu_row_preserves_column_order() -> None:
    row = {"ligand_rmsd_le_2a": 1.0, "clash_count_le_4": 0.0}
    cols = ["clash_count_le_4", "ligand_rmsd_le_2a", "missing"]
    out = pb.vector_from_gpu_row(row, cols)
    np.testing.assert_array_equal(out, [0.0, 1.0, np.nan])


# --- suite/aggregate.py -------------------------------------------------------


def test_to_jsonable_converts_numpy_and_path(tmp_path: Path) -> None:
    from tps_cofolding.utils.json_serialize import to_jsonable

    payload = {
        "count": np.int64(3),
        "arr": np.array([1.0, 2.0]),
        "path": tmp_path / "metrics.json",
    }
    out = to_jsonable(payload)
    assert out["count"] == 3
    assert out["arr"] == [1.0, 2.0]
    assert out["path"] == str(tmp_path / "metrics.json")


def test_summarize_by_tier_skips_none_precision() -> None:
    metrics = [
        {"tier": "multistate", "recall": {"success_at_b": 0.5}, "precision": {"per_state_precision": None}},
        {"tier": "multistate", "recall": {"success_at_b": 1.0}, "precision": {"per_state_precision": 0.25}},
    ]
    summary = aggregate.summarize_by_tier(metrics)
    assert summary["multistate"]["recall.success_at_b"] == pytest.approx(0.75)
    assert summary["multistate"]["precision.per_state_precision"] == pytest.approx(0.25)


def test_compare_to_reference_skips_missing_ref_metrics() -> None:
    summary = {"multistate": {"recall.success_at_b": 0.4, "precision.per_state_precision": 0.2}}
    ref = {"multistate": {"recall.success_at_b": 0.5}}
    deltas = aggregate.compare_to_reference(summary, ref)
    assert deltas["multistate"]["recall.success_at_b"] == pytest.approx(-0.1)
    assert "precision.per_state_precision" not in deltas["multistate"]


def test_write_aggregate_report_round_trip(tmp_path: Path) -> None:
    metrics = [
        {
            "case_id": "c1",
            "tier": "multistate",
            "n_terminal_samples": 5,
            "recall": {"success_at_b": 0.6},
            "precision": {"per_state_precision": 0.3},
            "stratification": {"sucos_bin": "low"},
        }
    ]
    out = aggregate.write_aggregate_report(metrics, tmp_path / "aggregate_report.json")
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["n_cases"] == 1
    assert loaded["tier_summary"]["multistate"]["recall.success_at_b"] == pytest.approx(0.6)


# --- suite/report.py ------------------------------------------------------------


def test_compute_case_metrics_expands_2d_terminal_coords(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ref = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
    case = BenchmarkCase(
        id="single",
        tier="multistate",
        references={"A": ReferenceSpec(native_x1_npz="dummy/a.npz")},
        basins={"A": {"rmsd_to_A": (0.0, 0.5)}},
        target_state="A",
        budget={"b": 1},
        thresholds={"tau_rmsd_nm": 0.25},
    )
    monkeypatch.setattr(report._basins, "load_case_references", lambda *_a, **_k: {"A": ref})
    monkeypatch.setattr(
        report._basins,
        "compute_case_cv_values",
        lambda *_a, **_k: {"rmsd_to_A": np.array([0.05], dtype=np.float64)},
    )
    monkeypatch.setattr(
        report._basins,
        "basin_membership",
        lambda *_a, **_k: {"A": np.array([True])},
    )
    metrics = report.compute_case_metrics(case, ref)
    assert metrics["n_terminal_samples"] == 1
    assert metrics["recall"]["success_at_b"] == pytest.approx(1.0)


def test_write_case_metrics_json_serializes_numpy_types(tmp_path: Path) -> None:
    metrics = {
        "case_id": "x",
        "counts": np.array([1, 2], dtype=np.int64),
        "path": tmp_path / "nested",
    }
    out = report.write_case_metrics_json(metrics, tmp_path / "out")
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["counts"] == [1, 2]
    assert loaded["path"] == str(tmp_path / "nested")


def test_compute_case_metrics_pb_valid_uses_rmsd_tau_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ref_a = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    terminal = np.stack([ref_a, ref_a * 1.01, ref_a * 0.99], axis=0)
    case = BenchmarkCase(
        id="pbvalid",
        tier="multistate",
        references={"A": ReferenceSpec(native_x1_npz="dummy/a.npz")},
        basins={"A": {"rmsd_to_A": (0.0, 0.1)}},
        target_state="A",
        budget={"b": 1},
        thresholds={"tau_rmsd_nm": 0.25, "lddt_pli_min": 0.8},
    )
    cv_values = {"rmsd_to_A": np.array([0.05, 0.15, 0.08], dtype=np.float64)}
    basin_masks = {"A": np.array([True, False, True], dtype=bool)}
    monkeypatch.setattr(report._basins, "load_case_references", lambda *_a, **_k: {"A": ref_a})
    monkeypatch.setattr(report._basins, "compute_case_cv_values", lambda *_a, **_k: cv_values)
    monkeypatch.setattr(report._basins, "basin_membership", lambda *_a, **_k: basin_masks)

    captured: dict[str, np.ndarray] = {}
    original_pb_valid = precision_mod.pb_valid_precision

    def _capture(in_basin, pb_valid, lddt, thr=0.8):
        captured["mask"] = np.asarray(in_basin, dtype=bool)
        return original_pb_valid(in_basin, pb_valid, lddt, thr=thr)

    monkeypatch.setattr(report._precision, "pb_valid_precision", _capture)
    report.compute_case_metrics(
        case,
        terminal,
        pb_valid=np.array([True, True, True]),
        lddt_pli=np.full(3, 0.9),
    )
    tau_mask = cv_values["rmsd_to_A"] <= 0.25
    np.testing.assert_array_equal(captured["mask"], tau_mask)


# --- tps_runner.py --------------------------------------------------------------


def test_atomic_write_json_writes_valid_json_atomically(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    tps_runner.atomic_write_json(path, {"step": 3, "ok": True})
    assert path.is_file()
    assert json.loads(path.read_text(encoding="utf-8")) == {"ok": True, "step": 3}
    assert not path.with_suffix(".json.tmp").exists()


def test_write_tps_checkpoint_npz_refuses_all_nonfinite(tmp_path: Path) -> None:
    traj = torch.full((3, 1, 4, 3), float("nan"))
    out = tmp_path / "ckpt.npz"
    assert tps_runner.write_tps_checkpoint_npz(traj, out, mc_step=1) is False
    assert not out.exists()


def test_write_tps_checkpoint_npz_writes_finite_coords(tmp_path: Path) -> None:
    traj = torch.randn(4, 1, 5, 3)
    out = tmp_path / "ckpt.npz"
    assert tps_runner.write_tps_checkpoint_npz(traj, out, mc_step=7) is True
    with np.load(out) as data:
        assert data["coords"].shape == (4, 5, 3)
        assert int(data["mc_step"]) == 7


def test_generate_structures_rejects_non_positive_n_samples() -> None:
    core = MagicMock()
    with pytest.raises(ValueError, match="n_samples must be >= 1"):
        tps_runner.generate_structures(core, 0, torch.device("cpu"))


def test_trajectory_checkpoint_callback_writes_latest(tmp_path: Path) -> None:
    traj = torch.randn(2, 1, 3, 3)
    cb = tps_runner.trajectory_checkpoint_callback(tmp_path)
    cb(5, traj)
    ck_dir = tmp_path / "trajectory_checkpoints"
    assert (ck_dir / "tps_mc_step_00000005.npz").is_file()
    assert (ck_dir / "latest.npz").is_file()


# --- _kernel_build.py -----------------------------------------------------------


def test_resolve_benchmark_normalizes_trypsin_aliases() -> None:
    for alias in ("trypsin", "trypsin_benzamidine", "benzamidine"):
        assert _kernel_build._resolve_benchmark({"system": {"benchmark": alias}}) == "trypsin"


def test_resolve_target_name_strips_study_prefix() -> None:
    cfg = {"name": "oneopes_ubiquitin", "system": {}}
    assert _kernel_build._resolve_target_name(cfg) == "ubiquitin"


def test_resolve_topo_npz_from_study_override() -> None:
    cfg = {"study": {"topo_npz": "custom/topo.npz"}, "system": {}}
    assert _kernel_build._resolve_topo_npz(cfg) == Path("custom/topo.npz")


def test_resolve_topo_npz_from_prep_dir_and_yaml() -> None:
    cfg = {
        "system": {
            "boltz_prep_dir": "cache/prep",
            "boltz_yaml": "targets/demo.yaml",
        }
    }
    got = _kernel_build._resolve_topo_npz(cfg)
    assert got == Path("cache/prep/demo/processed/structures/demo.npz")


def test_resolve_topo_npz_from_data_benchmark_yaml() -> None:
    cfg = {"system": {"boltz_yaml": "data/benchmarks/mdd/demo.yaml"}}
    got = _kernel_build._resolve_topo_npz(cfg)
    assert got == Path("cache/boltz_prep/mdd/demo/processed/structures/demo.npz")


def test_resolve_topo_npz_raises_when_unresolvable() -> None:
    with pytest.raises(ValueError, match="Cannot resolve topo_npz"):
        _kernel_build._resolve_topo_npz({"system": {}, "study": {}})


def test_build_study_cv_fn_torchmd_requires_session_context() -> None:
    from tps_cofolding.physics.bias.factory import BiasConfig

    cfg = {"system": {"benchmark": "torchmd"}}
    bias_cfg = BiasConfig(engine="opes", method="opes", kbt=1.0, pace=100, cvs=["rmsd"])
    with pytest.raises(ValueError, match="requires kernel_context"):
        _kernel_build.build_study_cv_fn_with_context(cfg, bias_cfg)


def test_build_study_energy_fn_none_without_multithermal() -> None:
    from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig, ReplicaExchangeConfig

    rep_cfg = ReplicaExchangeConfig(replicas=(ReplicaConfig(kbt=1.0),))
    assert _kernel_build.build_study_energy_fn({"study": {}, "system": {}}, rep_cfg) is None


def test_build_study_energy_fn_requires_openmm_when_multithermal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib

    from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig, ReplicaExchangeConfig

    rep_cfg = ReplicaExchangeConfig(
        replicas=(ReplicaConfig(kbt=1.0, multithermal_temp_max=400.0),),
    )
    cfg = {
        "study": {"topo_npz": "topo.npz"},
        "system": {},
    }

    def _missing(name: str, *args, **kwargs):
        raise ImportError("no openmm")

    monkeypatch.setattr(importlib, "import_module", _missing)
    with pytest.raises(ValueError, match="requires OpenMM"):
        _kernel_build.build_study_energy_fn(cfg, rep_cfg)


# --- io/atom_naming.py ----------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        (" CA ", False),
        ("HA", True),
        ("1HG", True),
        ("3H", True),
        ("D", True),
        ("NA", False),
        ("MG", False),
    ],
)
def test_is_hydrogen_atom_name(name: str, expected: bool) -> None:
    assert atom_naming.is_hydrogen_atom_name(name) is expected


def test_hydrogen_name_aliases_includes_deuterium_to_protium() -> None:
    assert "H" in atom_naming.hydrogen_name_aliases("D")


def test_hydrogen_name_aliases_numeric_prefix_variants() -> None:
    aliases = atom_naming.hydrogen_name_aliases("2HG")
    assert "2HG" in aliases
    assert "H2HG" in aliases or "2HG" in aliases


def test_heavy_atom_name_aliases_deduplicates() -> None:
    aliases = atom_naming.heavy_atom_name_aliases(" CA ")
    assert aliases[0] == "CA"
    assert len(aliases) == len(set(aliases))


# --- models/boltz_extensions.py & registry.py -----------------------------------


def test_frame_averaged_score_model_raises_on_init() -> None:
    with pytest.raises(RuntimeError, match="not available"):
        boltz_extensions.FrameAveragedScoreModel()


def test_apply_boltz_equivariant_patches_is_noop() -> None:
    boltz_extensions.apply_boltz_equivariant_patches(object(), r_to_q=True)


def test_parse_denoiser_variant_config_accepts_denoiser_variant_key() -> None:
    cfg = registry.parse_denoiser_variant_config({"denoiser_variant": "equiformer"})
    assert cfg.variant == "equiformer"


def test_build_score_model_vanilla_returns_base() -> None:
    base = MagicMock()
    cfg = registry.DenoiserVariantConfig(variant="vanilla")
    assert registry.build_score_model(cfg, base) is base


def test_build_score_model_fa_variant_raises_clear_error() -> None:
    cfg = registry.DenoiserVariantConfig(variant="fa")
    with pytest.raises(ValueError, match="removed"):
        registry.build_score_model(cfg, MagicMock())


def test_resolve_denoiser_variant_prefers_explicit_variant() -> None:
    sys_cfg = {
        "denoiser_variant": "diffdock",
        "boltz_ipa_endpoint": True,
    }
    assert registry.resolve_denoiser_variant(sys_cfg) == "diffdock"


def test_resolve_denoiser_variant_maps_boltz_ipa_endpoint_dict() -> None:
    sys_cfg = {"boltz_ipa_endpoint": {"ipa_depth": 4}}
    got = registry.resolve_denoiser_variant(sys_cfg)
    assert got == {"variant": "ipa", "ipa": {"ipa_depth": 4}}


def test_recover_token_trans_bias_channels_multiplies_layers() -> None:
    linear = SimpleNamespace(out_features=64)
    dc = SimpleNamespace(token_trans_proj_z=[(None, linear), (None, linear), (None, linear)])
    assert registry._recover_token_trans_bias_channels(dc) == 192


def test_apply_token_trans_bias_channel_recovery_keeps_custom_value() -> None:
    dc = SimpleNamespace(token_trans_proj_z=[(None, SimpleNamespace(out_features=64))])
    assert registry._apply_token_trans_bias_channel_recovery(24, dc) == 24


# --- models/self_cond_encoder.py ------------------------------------------------


def test_self_conditioning_config_defaults() -> None:
    cfg = SelfConditioningConfig()
    assert cfg.enabled is False
    assert cfg.dropout == pytest.approx(0.5)


def test_self_conditioning_config_is_frozen() -> None:
    cfg = SelfConditioningConfig(enabled=True)
    with pytest.raises(AttributeError):
        cfg.enabled = False  # type: ignore[misc]


# --- physics/bias/opes_postprocess/fes_reweight.py ------------------------------


def test_fes_reweight_grid_matches_cpu_reference() -> None:
    grid = np.array([[0.0], [1.0], [2.0]], dtype=np.float64)
    samples = np.array([[0.5], [1.5]], dtype=np.float64)
    bias = np.array([0.0, 1.0], dtype=np.float64)
    sigma = np.array([0.5], dtype=np.float64)
    kbt = 2.0
    cpu = fes_reweight.fes_reweight_grid_cpu(grid, samples, bias, sigma, kbt)
    gpu = fes_reweight.fes_reweight_grid(
        torch.tensor(grid),
        torch.tensor(samples),
        torch.tensor(bias),
        torch.tensor(sigma),
        kbt,
    ).numpy()
    np.testing.assert_allclose(cpu, gpu, rtol=1e-5)


def test_fes_reweight_grid_kbt_mintozero() -> None:
    grid = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
    samples = torch.tensor([[0.2], [0.8]], dtype=torch.float64)
    bias = torch.tensor([0.0, 0.0], dtype=torch.float64)
    sigma = torch.tensor([0.3], dtype=torch.float64)
    fes = fes_reweight.fes_reweight_grid_kbt(grid, samples, bias, sigma, mintozero=True)
    assert float(fes.min()) == pytest.approx(0.0)


def test_effective_sample_size_uniform_weights() -> None:
    w = torch.ones(4, dtype=torch.float64)
    assert float(fes_reweight.effective_sample_size(w)) == pytest.approx(4.0)


def test_effective_sample_size_single_weight() -> None:
    w = torch.tensor([1.0], dtype=torch.float64)
    assert float(fes_reweight.effective_sample_size(w)) == pytest.approx(1.0)


# --- physics/bias/opes_postprocess/kernels_io.py --------------------------------


def test_kernels_io_reexports_state_io_symbols() -> None:
    assert kernels_io.dump_plumed_kernels is not None
    assert kernels_io.dump_plumed_state is not None
    assert kernels_io.load_plumed_state is not None
    assert set(kernels_io.__all__) == {"dump_plumed_kernels", "dump_plumed_state", "load_plumed_state"}


def test_kernels_io_dump_plumed_state_round_trip(tmp_path: Path) -> None:
    from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias

    bias = TorchOPESBias(
        ndim=1,
        kbt=1.0,
        barrier=5.0,
        biasfactor=10.0,
        explore=False,
        device="cpu",
        dtype=torch.float64,
    )
    bias.batch_update(torch.tensor([[1.0], [2.0]], dtype=torch.float64), torch.ones(2), base_height=1.0)
    state = bias.state_dict()
    n_kernels = len(state["kernels"])
    out = tmp_path / "state.dat"
    kernels_io.dump_plumed_state(bias, out, cv_names=["cv0"])
    loaded = kernels_io.load_plumed_state(out)
    assert loaded["ndim"] == 1
    assert len(loaded["kernels"]) == n_kernels
    np.testing.assert_allclose(
        loaded["kernels"][0]["center"],
        state["kernels"][0]["center"],
        rtol=1e-5,
    )
