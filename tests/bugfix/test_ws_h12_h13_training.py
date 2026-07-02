"""WS-H12/H13 bug audit: behavioral tests for training modules."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import torch.nn as nn

from tps_cofolding.core.bridge import subtract_com
from tps_cofolding.io.all_atom_topology import AllAtomTopology
from tps_cofolding.training import (
    adapter_types,
    adjoint_symmetry,
    asbs_notation,
    asbs_rollout_steps,
    bm_target_holo,
    bms_precond_stats,
    boltz_sigma_bounds,
    compiled_loss,
    denoiser_distillation,
    energy_safety,
    h_placement_provenance,
)
from tps_cofolding.training.shared.atom_mask import expand_atom_mask


# --- adapter_types.py ---------------------------------------------------------


def test_normalize_control_adapter_type_defaults_empty_to_base_trunk_dual() -> None:
    assert adapter_types.normalize_control_adapter_type(None) == "base_trunk_dual"
    assert adapter_types.normalize_control_adapter_type("  ") == "base_trunk_dual"


def test_normalize_control_adapter_type_rejects_removed_physics_types() -> None:
    with pytest.raises(ValueError, match="removed"):
        adapter_types.normalize_control_adapter_type("physics_moe_v2")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("shared_trunk_dual", True),
        ("phys_trunk_dual", True),
        ("unknown", False),
        (None, False),
    ],
)
def test_is_base_trunk_dual_adapter_type(raw: str | None, expected: bool) -> None:
    assert adapter_types.is_base_trunk_dual_adapter_type(raw) is expected


def test_resolve_trunk_amber_mode_prefers_explicit_yaml_key() -> None:
    cfg = {"trunk_amber_mode": "per_term", "trunk_use_amber": False}
    assert adapter_types.resolve_trunk_amber_mode(cfg) == "per_term"


def test_resolve_trunk_amber_mode_legacy_phys_type_maps_per_term() -> None:
    assert (
        adapter_types.resolve_trunk_amber_mode({"type": "physics_repr_dual"})
        == "per_term"
    )


def test_resolve_trunk_amber_mode_yaml_false_string_disables_amber() -> None:
    """YAML often loads bare false as the string 'false'."""
    assert (
        adapter_types.resolve_trunk_amber_mode({"trunk_use_amber": "false"})
        == "none"
    )


def test_resolve_trunk_amber_mode_rejects_invalid_mode() -> None:
    with pytest.raises(ValueError, match="trunk_amber_mode"):
        adapter_types.resolve_trunk_amber_mode({"trunk_amber_mode": "maybe"})


# --- adjoint_symmetry.py ------------------------------------------------------


def test_adjoint_symmetry_config_enabled() -> None:
    cfg = adjoint_symmetry.AdjointSymmetryConfig(se3_augmentation=True)
    assert cfg.enabled() is True
    assert adjoint_symmetry.AdjointSymmetryConfig().enabled() is False


def test_apply_se3_positions_centers_before_and_after_transform() -> None:
    x = torch.tensor([[[1.0, 0.0, 0.0], [3.0, 0.0, 0.0]]], dtype=torch.float64)
    R = torch.eye(3, dtype=torch.float64).unsqueeze(0)
    t = torch.zeros(1, 1, 3, dtype=torch.float64)
    out = adjoint_symmetry.apply_se3_positions(x, R, t)
    assert out.shape == x.shape
    assert torch.allclose(out.mean(dim=1), torch.zeros(1, 3, dtype=torch.float64), atol=1e-6)


def test_invert_se3_positions_recovers_rotation_without_translation() -> None:
    x = subtract_com(torch.tensor([[[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]]], dtype=torch.float64))
    theta = torch.tensor(torch.pi / 4)
    c, s = torch.cos(theta), torch.sin(theta)
    R = torch.tensor([[[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]], dtype=torch.float64)
    t = torch.zeros(1, 1, 3, dtype=torch.float64)
    x_aug = adjoint_symmetry.apply_se3_positions(x, R, t)
    x_back = adjoint_symmetry.invert_se3_positions(x_aug, R)
    assert torch.allclose(x_back, x, atol=1e-5)


def test_apply_se3_to_forces_rotates_and_masks_padding() -> None:
    forces = torch.ones(1, 2, 3)
    R = torch.tensor([[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]], dtype=torch.float32)
    mask = torch.tensor([[1.0, 0.0]])
    out = adjoint_symmetry.apply_se3_to_forces(forces, R, atom_mask=mask)
    assert torch.allclose(out[0, 0], torch.tensor([-1.0, 1.0, 1.0]))
    assert torch.allclose(out[0, 1], torch.zeros(3))


# --- asbs_notation.py ---------------------------------------------------------


class _ConstSchedule:
    def __init__(self, *, sigma: float, kappa: float) -> None:
        self._sigma = sigma
        self._kappa = kappa

    def sigma_t(self, t: torch.Tensor) -> torch.Tensor:
        del t
        return torch.tensor(self._sigma)

    def kappa_1_given_t(self, t: torch.Tensor) -> torch.Tensor:
        del t
        return torch.tensor(self._kappa)


def test_sigma_over_kappa_1t_scalar_broadcasts_to_b11() -> None:
    sched = _ConstSchedule(sigma=2.0, kappa=4.0)
    gain = asbs_notation.sigma_over_kappa_1t(torch.tensor(0.5), sched)
    assert gain.shape == (1, 1, 1)
    assert gain.item() == pytest.approx(0.5)


def test_sigma_over_kappa_1t_batch_shape() -> None:
    sched = _ConstSchedule(sigma=1.0, kappa=2.0)
    t = torch.tensor([0.1, 0.2, 0.3])
    gain = asbs_notation.sigma_over_kappa_1t(t, sched)
    assert gain.shape == (3, 1, 1)
    assert torch.allclose(gain.reshape(-1), torch.full((3,), 0.5))


# --- asbs_rollout_steps.py ----------------------------------------------------


def test_resolve_n_sde_steps_prefers_rollout_over_sde() -> None:
    assert asbs_rollout_steps.resolve_n_sde_steps({"n_sde_steps": 48}, {"n_sde_steps": 32}) == 48


def test_resolve_n_sde_steps_falls_back_to_sde_then_default() -> None:
    assert asbs_rollout_steps.resolve_n_sde_steps({}, {"n_sde_steps": 32}) == 32
    assert asbs_rollout_steps.resolve_n_sde_steps(None, None) == 64


def test_resolve_n_sde_steps_treats_explicit_none_as_missing() -> None:
    assert (
        asbs_rollout_steps.resolve_n_sde_steps({"n_sde_steps": None}, {"n_sde_steps": 32})
        == 32
    )


# --- bm_target_holo.py --------------------------------------------------------


def test_record_field_reads_mapping_without_dtype() -> None:
    record = {"name": "ALA", "res_idx": 3}
    assert bm_target_holo._record_field(record, "name") == "ALA"
    assert bm_target_holo._record_field(record, "missing", "fallback") == "fallback"


def test_record_field_reads_numpy_structured_record() -> None:
    dt = np.dtype([("name", "U3"), ("res_idx", "i4")])
    record = np.array([("GLY", 5)], dtype=dt)[0]
    assert bm_target_holo._record_field(record, "name") == "GLY"


def test_element_from_atom_name_parses_two_letter_halogens() -> None:
    assert bm_target_holo._element_from_atom_name("CL22") == "CL"
    assert bm_target_holo._atomic_number_from_atom_name("BR1") == 35


def test_parse_pdb_holo_records_uses_first_model_only(tmp_path) -> None:
    pdb = tmp_path / "holo.pdb"
    pdb.write_text(
        "MODEL        1\n"
        "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00  0.00           C\n"
        "ENDMDL\n"
        "MODEL        2\n"
        "ATOM      1  CA  ALA A   1       9.000   9.000   9.000  1.00  0.00           C\n"
        "ENDMDL\n"
    )
    coords = bm_target_holo.parse_pdb_holo_records(pdb)
    assert coords[("A", 1, "ALA", "CA")] == [1.0, 2.0, 3.0]
    assert ("A", 1, "ALA", "CA") in coords
    assert coords[("A", 1, "ALA", "CA")][0] != 9.0


def test_align_holo_to_inventory_handles_residue_number_offset() -> None:
    inv_keys = [
        ("A", 1, "ALA", "CA", True),
        ("A", 2, "GLY", "CA", True),
    ]
    holo_coords = {
        ("A", 10, "ALA", "CA"): [0.0, 0.0, 0.0],
        ("A", 11, "GLY", "CA"): [1.0, 0.0, 0.0],
    }
    aligned = bm_target_holo._align_holo_to_inventory(inv_keys, holo_coords)
    assert aligned[("A", 1)] == ("A", 10)
    assert aligned[("A", 2)] == ("A", 11)


def test_golden_angle_direction_is_unit_vector() -> None:
    d = bm_target_holo._golden_angle_direction(7)
    assert float(np.linalg.norm(d)) == pytest.approx(1.0, abs=1e-8)


def _minimal_all_atom_topo(n_heavy: int = 2) -> AllAtomTopology:
    keys = [("A", 1, "CA"), ("A", 1, "CB")]
    heavy_mask = np.array([True, True], dtype=bool)
    parent = np.array([-1, -1], dtype=np.int64)
    heavy_to_all = np.arange(n_heavy, dtype=np.int64)
    z = np.array([6, 6], dtype=np.int64)
    return AllAtomTopology(
        atom_keys=tuple(keys),
        atomic_numbers=z,
        heavy_atom_mask=heavy_mask,
        parent_heavy_index=parent,
        heavy_to_all_index=heavy_to_all,
    )


def test_scatter_coords_on_bundle_topology_centers_and_pads() -> None:
    topo = _minimal_all_atom_topo()
    coord_by_key = {
        ("A", 1, "CA"): [1.0, 0.0, 0.0],
        ("A", 1, "CB"): [3.0, 0.0, 0.0],
    }
    mask = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    x1, out_mask = bm_target_holo.scatter_coords_on_bundle_topology(
        all_atom_topology=topo,
        coord_by_key=coord_by_key,
        atom_mask=mask,
    )
    assert x1.shape == (1, 4, 3)
    assert torch.allclose(out_mask, mask)
    assert torch.allclose(x1[0, :2].mean(dim=0), torch.zeros(3), atol=1e-5)


def test_scatter_coords_on_bundle_topology_raises_on_missing_atoms() -> None:
    topo = _minimal_all_atom_topo()
    with pytest.raises(ValueError, match="missing coords"):
        bm_target_holo.scatter_coords_on_bundle_topology(
            all_atom_topology=topo,
            coord_by_key={("A", 1, "CA"): [0.0, 0.0, 0.0]},
            atom_mask=torch.ones(1, 4),
        )


# --- bms_precond_stats.py -----------------------------------------------------


def test_bms_precond_config_from_mapping_rejects_invalid_modes() -> None:
    with pytest.raises(ValueError, match="c_skip_mode"):
        bms_precond_stats.BmsPrecondConfig.from_mapping({"c_skip_mode": "bad"})
    with pytest.raises(ValueError, match="c_out_mode"):
        bms_precond_stats.BmsPrecondConfig.from_mapping({"c_out_mode": "bad"})


def test_bms_precond_config_yaml_false_string_disables_estimate_stats() -> None:
    cfg = bms_precond_stats.BmsPrecondConfig.from_mapping({"estimate_stats": "false"})
    assert cfg.estimate_stats is False


def test_bms_precond_stats_tracker_updates_c_xg_ema() -> None:
    cfg = bms_precond_stats.BmsPrecondConfig(c_xg_init=0.0, c_xg_ema_alpha=0.5)
    tracker = bms_precond_stats.BmsPrecondStatsTracker(
        config=cfg,
        n_sigma_bins=2,
        sigma_min=0.03,
        sigma_max=32.0,
    )
    tracker.update_c_xg(1.0)
    assert tracker.c_xg_used() == pytest.approx(0.5)


def test_bms_precond_stats_tracker_c_out_for_sigma_uses_bin_table() -> None:
    cfg = bms_precond_stats.BmsPrecondConfig()
    tracker = bms_precond_stats.BmsPrecondStatsTracker(
        config=cfg,
        n_sigma_bins=2,
        sigma_min=0.03,
        sigma_max=32.0,
    )
    tracker.stats.c_out_ema[:] = torch.tensor([4.0, 16.0])
    sigma = torch.tensor([0.03, 32.0])
    cout = tracker.c_out_for_sigma(sigma)
    assert cout.shape == (2,)
    assert cout[0].item() == pytest.approx(2.0)
    assert cout[1].item() == pytest.approx(4.0)


def test_bms_control_precond_config_resolve_for_head_mode() -> None:
    cfg = bms_precond_stats.BmsControlPrecondConfig.resolve_for_head_mode(
        None,
        karras_head_mode="bm_control",
    )
    assert cfg.precond_variant == "bms"
    assert cfg.training_coeff_source == "batch"


def test_bms_control_precond_stats_tracker_iid_update_and_coeffs() -> None:
    cfg = bms_precond_stats.BmsControlPrecondConfig(
        stat_mode="iid",
        cold_start_n_steps=1,
        ema_alpha=1.0,
    )
    tracker = bms_precond_stats.BmsControlPrecondStatsTracker(config=cfg)
    x_t = torch.tensor([[[1.0, 0.0, 0.0], [3.0, 0.0, 0.0]]], dtype=torch.float32)
    z = torch.tensor([[[0.5, 0.0, 0.0], [1.5, 0.0, 0.0]]], dtype=torch.float32)
    sigma = torch.tensor([1.0])
    tracker.update(x_t, z, sigma)
    coeffs = tracker.coeffs_for_sigma(sigma)
    assert coeffs["c_in"].shape == (1,)
    assert coeffs["c_out"].shape == (1,)
    assert tracker.warm_fraction() == pytest.approx(1.0)


def test_bms_control_precond_config_yaml_false_string_disables_estimate_stats() -> None:
    cfg = bms_precond_stats.BmsControlPrecondConfig.from_mapping({"estimate_stats": "false"})
    assert cfg.estimate_stats is False


# --- boltz_sigma_bounds.py ----------------------------------------------------


def test_boltz_edm_sigma_limits_scales_sigma_data() -> None:
    lo, hi = boltz_sigma_bounds.boltz_edm_sigma_limits(16.0)
    assert lo == pytest.approx(0.032)
    assert hi == pytest.approx(2560.0)


def test_boltz_edm_sigma_limits_rejects_non_positive_sigma_data() -> None:
    with pytest.raises(ValueError, match="sigma_data must be positive"):
        boltz_sigma_bounds.boltz_edm_sigma_limits(0.0)


@pytest.mark.parametrize(
    ("source_cfg", "expected"),
    [
        ({"sigma_max_policy": "boltz_default"}, True),
        ({"sigma_max_policy": "default"}, True),
        ({"sigma_max_policy": "custom"}, False),
        (None, False),
    ],
)
def test_uses_boltz_default_sigma_max(source_cfg: dict | None, expected: bool) -> None:
    assert boltz_sigma_bounds.uses_boltz_default_sigma_max(source_cfg) is expected


def test_resolve_edm_sigma_bounds_swaps_inverted_lo_hi() -> None:
    lo, hi = boltz_sigma_bounds.resolve_edm_sigma_bounds(
        sigma_data=16.0,
        curriculum_lo=100.0,
        curriculum_hi=0.03,
    )
    assert lo == pytest.approx(0.03)
    assert hi == pytest.approx(100.0)


def test_resolve_edm_sigma_bounds_caps_hi_for_boltz_default_policy() -> None:
    _, canon_hi = boltz_sigma_bounds.boltz_edm_sigma_limits(16.0)
    lo, hi = boltz_sigma_bounds.resolve_edm_sigma_bounds(
        sigma_data=16.0,
        curriculum_lo=0.03,
        curriculum_hi=100.0,
        edm_sigma_max=5000.0,
        source_cfg={"sigma_max_policy": "boltz_default"},
        apply_source_max_cap=True,
    )
    assert lo == pytest.approx(0.03)
    assert hi == pytest.approx(min(5000.0, canon_hi))


# --- compiled_loss.py ---------------------------------------------------------


def test_get_compiled_heun_drift_update_matches_heun_formula() -> None:
    heun = compiled_loss.get_compiled_heun_drift_update()
    x_t = torch.tensor([[[1.0, 0.0, 0.0]]])
    a_i = torch.full_like(x_t, 2.0)
    a_pred = torch.full_like(x_t, 4.0)
    dk = torch.full_like(x_t, 0.5)
    out = heun(x_t, a_i, a_pred, dk)
    expected = x_t + 0.5 * (a_i + a_pred) * dk
    assert torch.allclose(out, expected)


def test_head_matching_loss_fast_unmasked_mean() -> None:
    x_hat = torch.zeros(2, 3, 3)
    y_t = torch.ones(2, 3, 3)
    sigma = torch.tensor([1.0, 2.0])
    loss, diag = compiled_loss.head_matching_loss_fast(x_hat, y_t, sigma)
    assert loss.item() == pytest.approx(1.0)
    assert "head_err_rms" in diag


def test_head_matching_loss_fast_bridge_target_path() -> None:
    x_hat = torch.zeros(1, 2, 3)
    y_t = torch.zeros(1, 2, 3)
    x_t = torch.ones(1, 2, 3)
    kappa_1t = torch.tensor([0.5])
    a1 = torch.full((1, 2, 3), 2.0)
    loss, _diag = compiled_loss.head_matching_loss_fast(
        x_hat,
        y_t,
        torch.tensor([1.0]),
        x_t=x_t,
        kappa_1t=kappa_1t,
        a1=a1,
    )
    target = x_t - 0.5 * a1
    assert loss.item() == pytest.approx(target.pow(2).mean().item())


def test_head_matching_loss_fast_respects_atom_mask_and_sample_weights() -> None:
    x_hat = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
    y_t = torch.zeros(1, 2, 3)
    mask = torch.tensor([[1.0, 0.0]])
    weights = torch.tensor([1.0])
    loss, _diag = compiled_loss.head_matching_loss_fast(
        x_hat,
        y_t,
        torch.tensor([1.0]),
        atom_mask=mask,
        sample_weights=weights,
    )
    assert loss.item() == pytest.approx(1.0 / 3.0)


# --- denoiser_distillation.py -------------------------------------------------


def test_maybe_distill_equiformer_loss_returns_none_when_weight_zero() -> None:
    assert (
        denoiser_distillation.maybe_distill_equiformer_loss(
            MagicMock(),
            r_noisy=torch.zeros(1, 4, 3),
            times=torch.zeros(1),
            network_kwargs={},
            weight=0.0,
        )
        is None
    )


def test_snapshot_vanilla_score_model_skips_equiformer_student() -> None:
    class EquiformerDenoiser(nn.Module):
        pass

    equiformer = EquiformerDenoiser()
    boltz_model = SimpleNamespace(
        structure_module=SimpleNamespace(score_model=equiformer),
    )
    with patch.dict(
        "sys.modules",
        {"tps_cofolding.models.equiformer_denoiser": MagicMock(
            EquiformerDenoiser=EquiformerDenoiser,
        )},
    ):
        assert denoiser_distillation.snapshot_vanilla_score_model(boltz_model) is None


def test_maybe_distill_equiformer_loss_weights_mse() -> None:
    class EquiformerDenoiser(nn.Module):
        pass

    student = EquiformerDenoiser()
    teacher = EquiformerDenoiser()
    boltz_model = SimpleNamespace(structure_module=SimpleNamespace(score_model=student))
    r_noisy = torch.randn(2, 4, 3)
    times = torch.tensor([0.5, 0.25])
    nkw = {
        "s_inputs": torch.randn(2, 3, 8),
        "s_trunk": torch.randn(2, 3, 8),
        "feats": {},
        "diffusion_conditioning": {},
    }
    fake_mod = MagicMock(
        EquiformerDenoiser=EquiformerDenoiser,
        distill_step_loss=MagicMock(return_value=torch.tensor(2.0)),
    )
    with patch.dict("sys.modules", {"tps_cofolding.models.equiformer_denoiser": fake_mod}):
        out = denoiser_distillation.maybe_distill_equiformer_loss(
            boltz_model,
            r_noisy=r_noisy,
            times=times,
            network_kwargs=nkw,
            weight=0.5,
            teacher_score_model=teacher,
        )
    fake_mod.distill_step_loss.assert_called_once()
    assert out is not None
    assert out.item() == pytest.approx(1.0)


# --- energy_safety.py ---------------------------------------------------------


def test_sanitize_scalar_oracle_energy_clamps_non_finite() -> None:
    raw = torch.tensor([float("nan"), float("inf"), -float("inf"), 1.0])
    out = energy_safety.sanitize_scalar_oracle_energy(raw)
    assert torch.isfinite(out).all()
    assert out[0].item() == pytest.approx(0.0)
    assert out[1].item() > 0.0


@pytest.mark.parametrize(
    ("msg", "expected"),
    [
        ("coordinates exceed pdb export range", True),
        ("modeller geometry check failed", True),
        ("unexpected failure", False),
    ],
)
def test_is_unscoreable_mlip_error(msg: str, expected: bool) -> None:
    assert energy_safety.is_unscoreable_mlip_error(RuntimeError(msg)) is expected


def test_vdw_radius_from_atomic_numbers_maps_carbon() -> None:
    radii = energy_safety.vdw_radius_from_atomic_numbers([6, 999])
    assert radii[0].item() == pytest.approx(1.70)
    assert radii[1].item() == pytest.approx(energy_safety.DEFAULT_VDW_RADIUS_ANGSTROM)


def test_bessel_envelope_polynomial_endpoints() -> None:
    x = torch.tensor([0.0, 1.0])
    env = energy_safety.bessel_envelope_polynomial(x, p=2)
    assert env[0].item() == pytest.approx(1.0)
    assert env[1].item() == pytest.approx(0.0, abs=1e-6)


def test_vdw_normalized_min_distance_masks_padding() -> None:
    x = torch.tensor([[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.1, 0.0, 0.0]]])
    r_safe = energy_safety.build_r_safe_matrix([6, 6, 6])
    mask = torch.tensor([[1.0, 1.0, 0.0]])
    d_norm = energy_safety.vdw_normalized_min_distance(x, r_safe, atom_mask=mask)
    assert d_norm.shape == (1, 3)
    assert torch.isfinite(d_norm[0, 0])
    assert d_norm[0, 2].item() == pytest.approx(float("inf"))


def test_oracle_nabla_e_returns_zeros_without_energy_fn() -> None:
    x = torch.randn(1, 3, 3)
    out = energy_safety.oracle_nabla_e(x, None)
    assert torch.allclose(out, torch.zeros_like(x))


def test_oracle_nabla_e_label_mode_detaches_output() -> None:
    x = torch.randn(1, 3, 3, requires_grad=True)

    def energy_fn(coords: torch.Tensor) -> torch.Tensor:
        return coords

    out = energy_safety.oracle_nabla_e(x, energy_fn, mode="label")
    assert not out.requires_grad


def test_resolve_oracle_grad_mode_auto_prefers_label_for_non_native() -> None:
    assert (
        energy_safety.resolve_oracle_grad_mode("auto", lambda x: x)
        == "label"
    )


def test_silu_energy_gate_is_near_zero_at_early_times() -> None:
    gate = energy_safety.SiLUEnergyGate(use_shift_net=False, use_shift_atom=False)
    t = torch.tensor([0.01])
    g = gate(t)
    assert g.item() < 0.05


def test_endpoint_trust_gate_reduces_for_large_displacement() -> None:
    x_hat = torch.zeros(1, 2, 3)
    x_t = torch.zeros(1, 2, 3)
    x_hat[0, 0] = torch.tensor([10.0, 0.0, 0.0])
    x_hat[0, 1] = torch.tensor([10.0, 0.0, 0.0])
    trust = energy_safety.endpoint_trust_gate(x_hat, x_t, max_displacement=8.0)
    assert trust.item() == pytest.approx(0.0)


# --- h_placement_provenance.py ------------------------------------------------


def test_h_placement_provenance_as_string_includes_flags() -> None:
    prov = h_placement_provenance.HPlacementProvenance(
        protein_h="openmm",
        ligand_h="holo_or_rdkit",
        polish="lbfgs",
        geometric_repair=True,
        openmm_success=True,
    )
    s = prov.as_string()
    assert "protein=openmm" in s
    assert "geometric_repair=1" in s
    assert "openmm_ok=1" in s


def test_provenance_for_structure_backend_known_and_unknown() -> None:
    assert (
        h_placement_provenance.provenance_for_structure_backend("rcsb_pdb")
        == "openmm_addHydrogens+ccd_gap+optional_lbfgs"
    )
    assert h_placement_provenance.provenance_for_structure_backend("custom").startswith(
        "unknown_backend:",
    )


# --- training/shared/atom_mask.py -------------------------------------------


def test_expand_atom_mask_none_returns_none() -> None:
    assert expand_atom_mask(None, 4) is None


def test_expand_atom_mask_expands_1d_and_singleton_batch() -> None:
    m1 = torch.tensor([1.0, 0.0, 1.0])
    out = expand_atom_mask(m1, 3)
    assert out is not None
    assert out.shape == (3, 3)
    assert torch.allclose(out[0], m1)

    m_batch1 = m1.unsqueeze(0)
    out2 = expand_atom_mask(m_batch1, 2)
    assert out2 is not None
    assert out2.shape == (2, 3)


def test_expand_atom_mask_raises_on_batch_mismatch() -> None:
    with pytest.raises(ValueError, match="incompatible"):
        expand_atom_mask(torch.ones(2, 4), 3)
