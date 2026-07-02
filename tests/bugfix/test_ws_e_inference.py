"""Workstream E bugfix tests: inference.py (bugs 2, 3, 5)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tps_cofolding.backends.boltz import inference as inf
from tps_cofolding.backends.boltz.inference import (
    BoltzInferenceBundle,
    _move_container_tensors_to_cpu,
    apply_all_atom_extension,
    offload_boltz_inference_bundle_cuda,
    predict_sample_atom_coords_numpy,
)


# --- Bug 2: offload actually moves tensors to CPU (reassigns results) ----------


def test_move_container_tensors_reassigns_nested(requires_cuda):
    dev = requires_cuda
    d = {
        "a": torch.ones(2, device=dev),
        "feats": {"b": torch.ones(3, device=dev)},
        "lst": [torch.ones(1, device=dev)],
    }
    _move_container_tensors_to_cpu(d)
    assert d["a"].device.type == "cpu"
    assert d["feats"]["b"].device.type == "cpu"
    assert d["lst"][0].device.type == "cpu"


def test_offload_moves_bundle_tensors_to_cpu(requires_cuda):
    dev = requires_cuda
    bundle = BoltzInferenceBundle(
        model=None,
        core=None,
        atom_mask=torch.ones(1, 4, device=dev),
        network_kwargs={"w": torch.ones(2, device=dev), "feats": {"q": torch.ones(2, device=dev)}},
        batch={"c": torch.ones(2, device=dev)},
        processed_dir=Path("."),
        boltz_run_dir=Path("."),
        topo_npz=None,
    )
    offload_boltz_inference_bundle_cuda(bundle, cuda_empty_cache=False)
    assert bundle.atom_mask.device.type == "cpu"
    assert bundle.network_kwargs["w"].device.type == "cpu"
    assert bundle.network_kwargs["feats"]["q"].device.type == "cpu"
    assert bundle.batch["c"].device.type == "cpu"


def test_offload_cpu_bundle_is_noop_and_safe():
    bundle = BoltzInferenceBundle(
        model=None,
        core=None,
        atom_mask=torch.ones(1, 4),
        network_kwargs={"w": torch.ones(2)},
        batch={"c": torch.ones(2)},
        processed_dir=Path("."),
        boltz_run_dir=Path("."),
        topo_npz=None,
    )
    offload_boltz_inference_bundle_cuda(bundle, cuda_empty_cache=False)
    assert bundle.atom_mask.device.type == "cpu"


# --- Bug 5: predict_sample_atom_coords_numpy batch selection ------------------


class _FakeModel:
    predict_args = {
        "recycling_steps": 1,
        "sampling_steps": 1,
        "diffusion_samples": 1,
        "max_parallel_samples": None,
    }

    def __init__(self):
        self.seen_batch = None

    def eval(self):
        return self

    def __call__(self, batch, **kwargs):
        self.seen_batch = batch
        n = batch["atom_pad_mask"].shape[1]
        return {"sample_atom_coords": torch.zeros(1, n, 3)}


def _bundle_with(model, *, batch, heavy_batch, all_atom_topology):
    return BoltzInferenceBundle(
        model=model,
        core=None,
        atom_mask=torch.ones(1, 4),
        network_kwargs={},
        batch=batch,
        processed_dir=Path("."),
        boltz_run_dir=Path("."),
        topo_npz=None,
        all_atom_topology=all_atom_topology,
        heavy_batch=heavy_batch,
    )


def test_predict_uses_bundle_batch_for_all_atom():
    model = _FakeModel()
    all_atom_batch = {"atom_pad_mask": torch.ones(1, 6)}
    heavy_batch = {"atom_pad_mask": torch.ones(1, 4)}
    bundle = _bundle_with(
        model, batch=all_atom_batch, heavy_batch=heavy_batch, all_atom_topology=object()
    )
    out = predict_sample_atom_coords_numpy(bundle)
    assert model.seen_batch is all_atom_batch
    assert out.shape == (6, 3)


def test_predict_uses_heavy_batch_for_non_all_atom():
    model = _FakeModel()
    heavy_batch = {"atom_pad_mask": torch.ones(1, 4)}
    bundle = _bundle_with(
        model, batch=heavy_batch, heavy_batch=heavy_batch, all_atom_topology=None
    )
    out = predict_sample_atom_coords_numpy(bundle)
    assert model.seen_batch is heavy_batch
    assert out.shape == (4, 3)


# --- Bug 3: apply_all_atom_extension forwards sampling_solver -----------------


class _FakeCore:
    def __init__(self, diffusion, atom_mask, network_kwargs, **kwargs):
        self.diffusion = diffusion
        self.atom_mask = atom_mask
        self.network_kwargs = network_kwargs
        self.kwargs = kwargs
        self.multiplicity = kwargs.get("multiplicity", 1)
        self.quotient_space_sampling = kwargs.get("quotient_space_sampling", False)
        self.inference_dtype = kwargs.get("inference_dtype")
        self.compile_model = kwargs.get("compile_model", False)
        self.compile_mode = kwargs.get("compile_mode", "reduce-overhead")
        self.sampling_solver = kwargs.get("sampling_solver", "euler")
        self._schedule = None
        self._num_sampling_steps = None


class _FakeTopo:
    def __init__(self, n=4):
        self.heavy_atom_mask = np.ones(n, dtype=bool)
        self.n_heavy = n
        self.n_h = 0
        self.n_all = n


def test_apply_all_atom_extension_forwards_sampling_solver(monkeypatch):
    # ``apply_all_atom_extension`` imports the OpenMM physics stack internally;
    # skip cleanly when that (separately-owned) package is not present.
    pytest.importorskip("tps_cofolding.physics.openmm.boltz_omm_mapping")

    src_core = _FakeCore(
        diffusion=object(),
        atom_mask=torch.ones(1, 4),
        network_kwargs={"feats": {}},
        multiplicity=1,
        quotient_space_sampling=False,
        sampling_solver="heun",
    )
    src_core._schedule = ["sched"]
    src_core._num_sampling_steps = 3

    bundle = BoltzInferenceBundle(
        model=object(),
        core=src_core,
        atom_mask=torch.ones(1, 4),
        network_kwargs={"feats": {}},
        batch={"atom_pad_mask": torch.ones(1, 4)},
        processed_dir=None,
        boltz_run_dir=Path("."),
        topo_npz=Path("target.npz"),
    )

    aa_topo = _FakeTopo(4)
    monkeypatch.setattr(
        "tps_cofolding.io.boltz_npz_export.load_topo", lambda p: (object(), 1)
    )
    monkeypatch.setattr(
        "tps_cofolding.io.ligand_h_inventory.resolve_mol_dirs_for_bundle",
        lambda b: [],
    )
    monkeypatch.setattr(
        "tps_cofolding.io.all_atom_topology.build_all_atom_topology",
        lambda *a, **k: aa_topo,
    )
    monkeypatch.setattr(
        "tps_cofolding.io.all_atom_topology.validate_heavy_inventory",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(
        "tps_cofolding.io.all_atom_topology._resolve_reference_coords_for_inventory",
        lambda *a, **k: np.zeros((4, 3)),
    )
    monkeypatch.setattr(
        "tps_cofolding.backends.boltz.all_atom_batch.expand_boltz_batch_for_all_atom",
        lambda *a, **k: {"atom_pad_mask": torch.ones(1, 4)},
    )
    monkeypatch.setattr(
        "tps_cofolding.backends.boltz.all_atom_batch.expand_network_kwargs_for_all_atom",
        lambda *a, **k: {"feats": {}},
    )
    monkeypatch.setattr(
        "tps_cofolding.backends.boltz.boltz2_trunk.recompute_diffusion_conditioning_for_all_atom",
        lambda *a, **k: {"feats": {}},
    )
    monkeypatch.setattr(
        "tps_cofolding.physics.openmm.boltz_omm_mapping.log_all_atom_topology_counts",
        lambda *a, **k: None,
    )

    out = apply_all_atom_extension(bundle, device=torch.device("cpu"))
    assert isinstance(out.core, _FakeCore)
    assert out.core.sampling_solver == "heun"
