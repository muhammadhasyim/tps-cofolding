"""Workstream E bugfix tests: inference.py (bug 3)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tps_cofolding.backends.boltz2.inference import BoltzInferenceBundle, apply_all_atom_extension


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
    pytest.importorskip("tps_cofolding.backends.boltz2.all_atom_batch")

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
        "tps_cofolding.backends.boltz2.all_atom_batch.expand_boltz_batch_for_all_atom",
        lambda *a, **k: {"atom_pad_mask": torch.ones(1, 4)},
    )
    monkeypatch.setattr(
        "tps_cofolding.backends.boltz2.all_atom_batch.expand_network_kwargs_for_all_atom",
        lambda *a, **k: {"feats": {}},
    )
    monkeypatch.setattr(
        "tps_cofolding.backends.boltz2.trunk.recompute_diffusion_conditioning_for_all_atom",
        lambda *a, **k: {"feats": {}},
    )
    monkeypatch.setattr(
        "tps_cofolding.backends.boltz2.all_atom_batch.log_all_atom_topology_counts",
        lambda *a, **k: None,
    )

    out = apply_all_atom_extension(bundle, device=torch.device("cpu"))
    assert isinstance(out.core, _FakeCore)
    assert out.core.sampling_solver == "heun"
