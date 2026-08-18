"""WS-H2 bug audit: behavioral tests for untested Boltz runtime modules."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from tps_cofolding.backends.boltz import bridge as boltz_bridge
from tps_cofolding.backends.boltz import collective_variables as cv_mod
from tps_cofolding.backends.boltz import edm_sampler
from tps_cofolding.backends.boltz import network_kwargs as nk_mod
from tps_cofolding.backends.boltz import session as boltz_session
from tps_cofolding.backends.boltz import states as boltz_states
from tps_cofolding.backends.boltz import utils as boltz_utils
from tps_cofolding.backends.boltz.bridge import GPUTensorPool, batched_forward_segments, snapshot_from_gpu
from tps_cofolding.backends.boltz.collective_variables import (
    _normalize_atom_mask_for_compute_cvs,
    compute_cvs,
    compute_simple_cvs,
    make_training_sucos_pocket_qcov_traj_fn,
)
from tps_cofolding.backends.boltz.edm_sampler import boltz_denoised_velocity, heun_velocity_blend
from tps_cofolding.backends.boltz.network_kwargs import boltz_network_kwargs
from tps_cofolding.backends.boltz.session import (
    boltz_prep_run_dir,
    boltz_results_run_dir,
    build_boltz_session,
    write_ref_pdb_from_structure,
)
from tps_cofolding.backends.boltz.snapshot import BoltzSnapshot
from tps_cofolding.backends.boltz.states import check_reactive, make_cv_in_range, make_sigma_in_range
from tps_cofolding.backends.boltz.utils import (
    atomic_numbers_from_boltz_batch,
    build_network_condition_kwargs,
    default_steering_args,
)


# --- bridge.py ----------------------------------------------------------------


def test_gpu_tensor_pool_register_and_clear():
    pool = GPUTensorPool()
    t = torch.ones(2)
    pool.register("a", t)
    pool.register("b", torch.zeros(1))
    assert len(pool.slots) == 2
    assert pool.slots[0][0] == "a"
    pool.clear()
    assert pool.slots == []


def test_snapshot_from_gpu_preserves_metadata():
    coords = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], dtype=torch.float32)
    eps = torch.randn(1, 2, 3)
    rot = torch.eye(3)
    trans = torch.tensor([0.1, 0.2, 0.3])
    snap = snapshot_from_gpu(
        coords,
        step_index=7,
        eps=eps,
        rotation_R=rot,
        translation_t=trans,
        sigma=1.5,
    )
    assert isinstance(snap, BoltzSnapshot)
    assert snap.step_index == 7
    assert snap.sigma == pytest.approx(1.5)
    assert snap.eps_used is eps
    assert snap.rotation_R is rot
    assert snap.translation_t is trans
    torch.testing.assert_close(snap._tensor_coords_gpu, coords)


def test_batched_forward_segments_runs_per_batch_element(mock_boltz_core):
    core = mock_boltz_core
    dev = core.diffusion.device
    starts = torch.stack(
        [
            torch.zeros(4, 3, device=dev),
            torch.ones(4, 3, device=dev),
        ],
        dim=0,
    )
    out = batched_forward_segments(
        core,
        starts,
        start_steps=[0, 1],
        segment_lengths=[2, 1],
    )
    assert len(out) == 2
    traj0, eps0, meta0 = out[0]
    traj1, eps1, meta1 = out[1]
    assert len(traj0) == 3  # start + 2 forward steps
    assert len(eps0) == 2
    assert len(meta0) == 2
    assert len(traj1) == 2  # start + 1 forward step
    assert len(eps1) == 1


def test_batched_forward_segments_batch_mismatch_raises(mock_boltz_core):
    starts = torch.zeros(2, 1, 4, 3)
    with pytest.raises(ValueError, match="Batch dimension mismatch"):
        batched_forward_segments(mock_boltz_core, starts, start_steps=[0], segment_lengths=[1, 1])


# --- edm_sampler.py -----------------------------------------------------------


def test_heun_velocity_blend_alpha_one_is_average():
    d_cur = torch.tensor([1.0, 0.0])
    d_prime = torch.tensor([0.0, 1.0])
    out = heun_velocity_blend(d_cur, d_prime, alpha=1.0)
    torch.testing.assert_close(out, torch.tensor([0.5, 0.5]))


def test_heun_velocity_blend_alpha_half_weights_prime_only():
    d_cur = torch.tensor([10.0])
    d_prime = torch.tensor([2.0])
    out = heun_velocity_blend(d_cur, d_prime, alpha=0.5)
    torch.testing.assert_close(out, d_prime)


def test_heun_velocity_blend_rejects_nonpositive_alpha():
    with pytest.raises(ValueError, match="alpha must be positive"):
        heun_velocity_blend(torch.zeros(1), torch.zeros(1), alpha=0.0)


def test_boltz_denoised_velocity_formula():
    x = torch.tensor([[[4.0, 0.0, 0.0]]], dtype=torch.float32)
    d = torch.tensor([[[1.0, 0.0, 0.0]]], dtype=torch.float32)
    v = boltz_denoised_velocity(x, d, sigma=2.0)
    torch.testing.assert_close(v, torch.tensor([[[1.5, 0.0, 0.0]]]))


def test_boltz_denoised_velocity_clamps_tiny_sigma():
    x = torch.ones(1, 1, 3)
    d = torch.zeros(1, 1, 3)
    v = boltz_denoised_velocity(x, d, sigma=0.0)
    assert torch.isfinite(v).all()


def test_boltz_denoised_velocity_accepts_tensor_sigma(device):
    x = torch.ones(1, 2, 3, device=device)
    d = torch.zeros(1, 2, 3, device=device)
    sig = torch.tensor(4.0, device=device)
    v = boltz_denoised_velocity(x, d, sig)
    assert v.device == x.device
    torch.testing.assert_close(v, x / 4.0)


# --- network_kwargs.py --------------------------------------------------------


def test_boltz_network_kwargs_strips_router_keys():
    raw = {
        "s_trunk": torch.zeros(1),
        "steering_args": {"fk_steering": True},
        "s_atom": torch.zeros(1),
        "x1_hat_prev": torch.zeros(1),
        "z_trunk": torch.zeros(1),
        "relative_position_encoding": torch.zeros(1),
        "mace_node_feats": torch.zeros(1),
    }
    out = boltz_network_kwargs(raw)
    assert "s_trunk" in out
    assert "steering_args" not in out
    assert "s_atom" not in out
    assert "x1_hat_prev" not in out
    assert "z_trunk" not in out
    assert "relative_position_encoding" not in out
    assert "mace_node_feats" not in out


def test_boltz_network_kwargs_keeps_mace_when_requested():
    feats = torch.zeros(1)
    out = boltz_network_kwargs({"mace_node_feats": feats}, include_mace_node_feats=True)
    assert out["mace_node_feats"] is feats


def test_boltz_network_kwargs_none_input_returns_empty():
    assert boltz_network_kwargs(None) == {}


# --- states.py ----------------------------------------------------------------


def test_check_reactive_true_when_a_to_b():
    sigmas = torch.tensor([100.0, 50.0, 0.1])
    assert bool(
        check_reactive(sigmas, sigma_a_range=(4.0, 1e6), sigma_b_range=(0.0, 0.5))
    )


def test_check_reactive_false_when_end_not_in_b():
    sigmas = torch.tensor([100.0, 50.0, 2.0])
    assert not bool(
        check_reactive(sigmas, sigma_a_range=(4.0, 1e6), sigma_b_range=(0.0, 0.5))
    )


def test_check_reactive_false_when_start_not_in_a():
    sigmas = torch.tensor([0.1, 50.0, 0.1])
    assert not bool(
        check_reactive(sigmas, sigma_a_range=(4.0, 1e6), sigma_b_range=(0.0, 0.5))
    )


def test_make_sigma_in_range():
    in_range = make_sigma_in_range(0.0, 1.0)
    assert in_range(0.5) is True
    assert in_range(-0.1) is False
    assert in_range(1.1) is False


def test_make_cv_in_range_predicate():
    cv_fn = lambda c: c[:, 0, 0]
    pred = make_cv_in_range(cv_fn, lo=0.0, hi=1.0)
    inside = torch.tensor([[[0.5, 0.0, 0.0]]])
    outside = torch.tensor([[[2.0, 0.0, 0.0]]])
    assert bool(pred(inside))
    assert not bool(pred(outside))


# --- utils.py -----------------------------------------------------------------


def test_default_steering_args_disables_potentials():
    pytest.importorskip("pytorch_lightning")
    pytest.importorskip("rdkit")
    d = default_steering_args()
    assert d["fk_steering"] is False
    assert d["physical_guidance_update"] is False
    assert d["contact_guidance_update"] is False


def test_build_network_condition_kwargs_uses_bundle_steering_when_present():
    custom = {"fk_steering": True, "physical_guidance_update": True, "contact_guidance_update": True}
    bundle = {
        "s_trunk": torch.zeros(1, 2, 4),
        "s_inputs": torch.zeros(1, 2, 4),
        "feats": {"x": 1},
        "diffusion_conditioning": torch.zeros(1),
        "steering_args": custom,
    }
    out = build_network_condition_kwargs(bundle)
    assert out["steering_args"] is custom


def test_build_network_condition_kwargs_default_steering_only_when_missing():
    pytest.importorskip("pytorch_lightning")
    pytest.importorskip("rdkit")
    bundle = {
        "s_trunk": torch.zeros(1),
        "s_inputs": torch.zeros(1),
        "feats": {},
        "diffusion_conditioning": torch.zeros(1),
    }
    out = build_network_condition_kwargs(bundle)
    assert out["steering_args"]["fk_steering"] is False


def test_build_network_condition_kwargs_propagates_trunk_tensors():
    pytest.importorskip("pytorch_lightning")
    pytest.importorskip("rdkit")
    z = torch.zeros(1, 2, 2, 4)
    rpe = torch.zeros(1, 2, 2, 8)
    bundle = {
        "s_trunk": torch.zeros(1),
        "s_inputs": torch.zeros(1),
        "feats": {},
        "diffusion_conditioning": torch.zeros(1),
        "z_trunk": z,
        "relative_position_encoding": rpe,
    }
    out = build_network_condition_kwargs(bundle)
    assert out["z_trunk"] is z
    assert out["relative_position_encoding"] is rpe


def test_atomic_numbers_from_boltz_batch_one_hot():
    batch = {
        "ref_element": torch.tensor([[[0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0]]]),
        "atom_pad_mask": torch.tensor([[1.0, 1.0, 0.0]]),
    }
    z = atomic_numbers_from_boltz_batch(batch)
    assert z.shape == (3,)
    assert z[0] == 2  # argmax of [0,0,1,0]
    assert z[1] == 1
    assert z[2] == 0  # padded slot zeroed


def test_atomic_numbers_from_boltz_batch_index_vector():
    batch = {
        "ref_element": torch.tensor([[6, 7, 0]]),
        "atom_pad_mask": torch.tensor([[1.0, 1.0, 0.0]]),
    }
    z = atomic_numbers_from_boltz_batch(batch)
    assert z.tolist() == [6, 7, 0]


def test_atomic_numbers_from_boltz_batch_requires_tensor():
    batch = {"ref_element": [6, 7], "atom_pad_mask": torch.ones(1, 2)}
    with pytest.raises(TypeError, match="ref_element"):
        atomic_numbers_from_boltz_batch(batch)


# --- collective_variables.py --------------------------------------------------


def test_normalize_atom_mask_none():
    assert _normalize_atom_mask_for_compute_cvs(None, n_atoms_coords=5, n_struct_topo=3) is None


def test_normalize_atom_mask_1d_full_width():
    mask = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32)
    out = _normalize_atom_mask_for_compute_cvs(mask, n_atoms_coords=4, n_struct_topo=2)
    assert out.shape == (1, 4)
    np.testing.assert_allclose(out[0], mask)


def test_normalize_atom_mask_1d_struct_width_pads():
    mask = np.array([1.0, 0.5], dtype=np.float32)
    out = _normalize_atom_mask_for_compute_cvs(mask, n_atoms_coords=4, n_struct_topo=2)
    assert out.shape == (1, 4)
    np.testing.assert_allclose(out[0, :2], mask)
    assert out[0, 2] == 0.0


def test_normalize_atom_mask_2d_uses_first_row():
    mask = np.array([[1.0, 0.0, 1.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    out = _normalize_atom_mask_for_compute_cvs(mask, n_atoms_coords=3, n_struct_topo=2)
    np.testing.assert_allclose(out[0], mask[0])


def test_normalize_atom_mask_bad_length_raises():
    with pytest.raises(ValueError, match="atom_mask_np"):
        _normalize_atom_mask_for_compute_cvs(
            np.array([1.0, 0.0, 0.5]), n_atoms_coords=5, n_struct_topo=2
        )


def test_compute_simple_cvs_identical_structures_zero_rmsd():
    ref = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    structures = np.stack([ref, ref + 0.5])
    out = compute_simple_cvs(structures, ref)
    assert out["rmsd"][0] == pytest.approx(0.0, abs=1e-5)
    assert out["rmsd"][1] > 0.0
    assert out["ligand_rmsd"].tolist() == [0.0, 0.0]
    assert out["ligand_pocket_dist"].tolist() == [0.0, 0.0]
    assert len(out["rg"]) == 2


def test_compute_cvs_delegates_with_topo(monkeypatch, tmp_path):
    ref = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    structures = np.stack([ref, ref + np.array([0.2, 0.0, 0.0])])
    topo = tmp_path / "topo.npz"
    topo.write_bytes(b"stub")

    monkeypatch.setattr(
        "tps_cofolding.io.boltz_npz_export.load_topo",
        lambda p: (SimpleNamespace(), 2),
    )

    class _FakeIndexer:
        def __init__(self, structure, ref_np, pocket_radius):
            self.pocket_radius = pocket_radius

    monkeypatch.setattr(cv_mod, "PoseCVIndexer", _FakeIndexer)
    monkeypatch.setattr(cv_mod, "ligand_pose_rmsd", lambda snap, idx: torch.tensor(1.0))
    monkeypatch.setattr(cv_mod, "ligand_pocket_distance", lambda snap, idx: torch.tensor(2.0))

    out = compute_cvs(structures, ref, atom_mask_np=None, topo_npz=topo, pocket_radius=7.5)
    assert set(out.keys()) == {
        "rmsd",
        "rg",
        "contact_order",
        "clash_count",
        "ligand_rmsd",
        "ligand_pocket_dist",
    }
    assert out["ligand_rmsd"].tolist() == [1.0, 1.0]
    assert out["ligand_pocket_dist"].tolist() == [2.0, 2.0]


def test_make_training_sucos_pocket_qcov_traj_fn(monkeypatch):
    coords_np = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)

    class _Scorer:
        last = None

        def score_coords(self, coords, structure, n):
            _Scorer.last = (coords.copy(), n)
            return 0.75

    snap = BoltzSnapshot.from_gpu_batch(torch.zeros(1, 4, 3), step_index=3)
    traj = [snap]

    monkeypatch.setattr(
        "tps_cofolding.backends.boltz.snapshot.snapshot_frame_numpy_copy",
        lambda s: coords_np if s is snap else np.zeros((4, 3)),
    )

    fn = make_training_sucos_pocket_qcov_traj_fn(_Scorer(), structure=object(), n_struct=2)
    assert fn(traj) == pytest.approx(0.75)
    assert _Scorer.last[1] == 2
    assert _Scorer.last[0].shape == (2, 3)


def test_collective_variables_reexports_geometric_symbols():
    assert hasattr(cv_mod, "rmsd_to_reference")
    assert hasattr(cv_mod, "PoseCVIndexer")
    assert "compute_cvs" in cv_mod.__all__


# --- session.py ---------------------------------------------------------------


def test_boltz_prep_run_dir():
    root = Path("/work/root")
    assert boltz_prep_run_dir(root, "peptide") == Path("/work/root/boltz_prep_peptide")


def test_boltz_results_run_dir():
    root = Path("/work/root")
    assert boltz_results_run_dir(root, "peptide") == Path("/work/root/boltz_results_peptide")


@dataclass
class _FakeStructureForPdb:
    atoms: Any
    residues: Any
    interfaces: Any
    coords: Any


def test_write_ref_pdb_from_structure(tmp_path, monkeypatch):
    pytest.importorskip("mashumaro")
    pytest.importorskip("rdkit")
    from boltz.data.types import Coords, Interface

    fc = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    atoms = np.zeros(2, dtype=[("coords", "f4", 3), ("is_present", "?")])
    atoms["coords"] = fc
    residues = np.zeros(1, dtype=[("is_present", "?")])
    structure = _FakeStructureForPdb(
        atoms=atoms,
        residues=residues,
        interfaces=np.array([], dtype=Interface),
        coords=np.array([(x,) for x in fc], dtype=Coords),
    )
    captured: dict[str, Any] = {}

    def _fake_to_pdb(s, plddts=None, boltz2=False):
        captured["n_atoms"] = len(s.atoms)
        captured["boltz2"] = boltz2
        return "HEADER\nEND\n"

    monkeypatch.setattr("boltz.data.write.pdb.to_pdb", _fake_to_pdb)
    out_pdb = tmp_path / "sub" / "ref.pdb"
    write_ref_pdb_from_structure(structure, n_struct=2, out_pdb=out_pdb)
    assert out_pdb.is_file()
    assert "END" in out_pdb.read_text()
    assert captured["n_atoms"] == 2
    assert captured["boltz2"] is True


def test_build_boltz_session_empty_manifest_raises(tmp_path, monkeypatch, device):
    pytest.importorskip("pytorch_lightning")
    pytest.importorskip("rdkit")
    yaml_path = tmp_path / "input.yaml"
    yaml_path.write_text("version: 1\nsequences: []\n")
    cache = tmp_path / "cache"
    run_dir = tmp_path / "run"

    monkeypatch.setattr("boltz.main.download_boltz2", lambda c: None)
    monkeypatch.setattr("boltz.main.check_inputs", lambda p: [{"id": "x"}])
    monkeypatch.setattr("boltz.main.process_inputs", lambda **kw: None)

    class _Manifest:
        records: list[Any] = []

        @classmethod
        def load(cls, path):
            return cls()

    monkeypatch.setattr("boltz.data.types.Manifest", _Manifest)

    with pytest.raises(RuntimeError, match="No records in manifest"):
        build_boltz_session(
            yaml_path=yaml_path,
            cache=cache,
            boltz_run_dir=run_dir,
            device=device,
            diffusion_steps=2,
            recycling_steps=0,
            kernels=False,
        )


# --- module import surface ----------------------------------------------------


def test_boltz_runtime_modules_export_public_api():
    assert "GPUTensorPool" in boltz_bridge.__dict__
    assert "heun_velocity_blend" in edm_sampler.__all__
    assert "boltz_network_kwargs" in nk_mod.__all__
    assert boltz_session.DEFAULT_BOLTZ_CKPT_NAME == "boltz2_conf.ckpt"
    assert "check_reactive" in boltz_states.__all__
    assert "build_network_condition_kwargs" in dir(boltz_utils)
