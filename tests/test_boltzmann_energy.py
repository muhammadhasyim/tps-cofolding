"""Boltzmann energy backend and diagnostics tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tps_cofolding.backends.base import CofoldBackendCapability
from tps_cofolding.evaluation.tps.boltzmann import effective_sample_size, summarize_reweight_diagnostics
from tps_cofolding.evaluation.tps.backend_setup import (
    assign_amaro_bead_types_from_boltz_feats,
    build_boltzmann_energy_fn,
    default_energy_artifact_path,
    resolve_cli_backend,
)
from tps_cofolding.physics.forcefield import build_energy_fn, resolve_energy_backend
from tps_cofolding.physics.forcefield.bead_types import (
    assign_amaro_bead_types,
    amaro_bead_type_from_element_hcount,
)
from tps_cofolding.physics.forcefield.amber_gb import build_amber_gb_energy_fn
from tps_cofolding.paths import repo_root


def test_amaro_bead_type_mapping() -> None:
    assert amaro_bead_type_from_element_hcount("C", 0) == 1
    assert amaro_bead_type_from_element_hcount("N", 1) == 6
    assignment = assign_amaro_bead_types(
        elements=np.array(["N", "CA", "C", "O", "CB"]),
        atom_names=np.array(["N", "CA", "C", "O", "CB"]),
        resnames=np.array(["ALA"] * 5),
    )
    assert assignment.heavy_mask.all()
    assert assignment.z[0] == 6  # NH1
    assert assignment.z[2] == 1  # CH0 (C backbone)
    assert assignment.z[3] == 9  # OH0


def test_resolve_energy_backend_auto_dispatch() -> None:
    boltz_all = CofoldBackendCapability(name="boltz2", n_atoms=10, has_explicit_hydrogens=True)
    boltz_heavy = CofoldBackendCapability(name="boltz2", n_atoms=10, has_explicit_hydrogens=False)
    decaf = CofoldBackendCapability(name="decaf_boltz1", n_atoms=10, has_explicit_hydrogens=False)
    assert resolve_energy_backend("auto", boltz_all) == "gb99dms"
    assert resolve_energy_backend("auto", boltz_heavy) == "amaro"
    assert resolve_energy_backend("auto", decaf) == "amaro"
    assert resolve_energy_backend("amaro", boltz_all) == "amaro"
    assert resolve_energy_backend("none", boltz_heavy) is None


def test_resolve_cli_backend_aliases() -> None:
    assert resolve_cli_backend(backend="boltz2") == "boltz2"
    assert resolve_cli_backend(kernel="boltz") == "boltz2"


def test_effective_sample_size_uniform_and_peaked() -> None:
    w = np.ones(10)
    assert effective_sample_size(w) == pytest.approx(10.0)
    peaked = np.array([1.0, 0.0, 0.0, 0.0])
    assert effective_sample_size(peaked) == pytest.approx(1.0)


def test_summarize_reweight_diagnostics() -> None:
    w = np.array([1.0, 2.0, 3.0])
    e = np.array([0.0, 1.0, 2.0])
    diag = summarize_reweight_diagnostics(w, energies_kj_mol=e, amaro_uncalibrated=True)
    assert diag["n_eff"] > 0
    assert diag["amaro_uncalibrated_absolute"] is True
    assert "U_mean_kJ_mol" in diag


@pytest.mark.parametrize("target", ["chignolin", "trpcage"])
def test_amber_gb_energy_finite_on_random_coords(target: str) -> None:
    artifact = default_energy_artifact_path(target, "amber_gb", repo=repo_root())
    if not artifact.is_file():
        pytest.skip(f"missing artifact {artifact}")
    from tps_cofolding.physics.torchmd_amber.params import TorchAmberGBParams

    params = TorchAmberGBParams.load(artifact)
    n_atoms = int(params.n_boltz)
    energy_fn = build_amber_gb_energy_fn(artifact, backend="amber_gb", device="cpu")
    coords = torch.randn(1, n_atoms, 3)
    u = energy_fn(coords)
    assert u.shape == (1,)
    assert torch.isfinite(u).all()


def test_assign_amaro_bead_types_from_boltz_feats_masks_padding() -> None:
    """Padded atom slots must not be scored as heavy AMARO atoms.

    Regression for a bug where Boltz's zero-padded ``ref_element`` slots
    (argmax index 0 -> empty-string element) were classified as heavy atoms
    with an invalid AMARO bead type, feeding an out-of-range embedding index
    into the AMARO TensorNet model and producing NaN energies on ~roughly a
    quarter of a 200-step Boltz-2 trajectory.
    """
    # 3 real atoms (N, C, O) followed by 2 padded slots (ref_element index 0).
    ref_element = torch.zeros(1, 5, 19)
    ref_element[0, 0, 7] = 1.0  # N
    ref_element[0, 1, 6] = 1.0  # C
    ref_element[0, 2, 8] = 1.0  # O
    # slots 3, 4 stay all-zero -> argmax index 0 ("" placeholder)
    atom_pad_mask = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0]])

    assignment = assign_amaro_bead_types_from_boltz_feats(
        {"ref_element": ref_element, "atom_pad_mask": atom_pad_mask}
    )
    assert assignment.heavy_mask.tolist() == [True, True, True, False, False]
    assert int(assignment.heavy_mask.sum()) == 3


def test_build_boltzmann_energy_none() -> None:
    cap = CofoldBackendCapability(name="boltz2", n_atoms=1, has_explicit_hydrogens=True)
    fn, meta = build_boltzmann_energy_fn(cap, energy_backend="none")
    assert fn is None
    assert meta["energy_backend_resolved"] is None
