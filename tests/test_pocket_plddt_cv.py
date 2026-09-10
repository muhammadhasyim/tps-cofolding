"""Pocket-mean pLDDT CV: same pocket mask as ligand_contacts, logits aggregation."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from boltz.model.layers.confidence_utils import compute_aggregated_metric

from tps_cofolding.backends.boltz.constants import NONPOLYMER_MOL_TYPE, PROTEIN_MOL_TYPE
from tps_cofolding.backends.boltz.cv_factory import (
    SINGLE_CV_NAMES,
    cv_names_require_differentiable_for_fkc,
    cv_names_require_topo_npz,
)
from tps_cofolding.backends.boltz.cv_pose import build_pose_cv_indexer, make_pocket_plddt_cv
from tps_cofolding.paths import repo_root
from scripts.generate_stochastic_heun_dense_yamls import (
    derive_tube_mw_pocket_plddt_campaign,
    load_dense_campaign,
)

N_BINS = 10


def _make_test_structure(ref_coords: np.ndarray, *, n_protein_ca: int = 4):
    n_atoms = ref_coords.shape[0]
    n_ligand = max(0, n_atoms - n_protein_ca)
    atoms = [{"name": "CA" if i < n_protein_ca else "C1"} for i in range(n_atoms)]
    prot_chain = {
        "mol_type": PROTEIN_MOL_TYPE,
        "atom_idx": 0,
        "atom_num": n_protein_ca,
        "res_idx": 0,
        "res_num": n_protein_ca,
    }
    lig_chain = {
        "mol_type": NONPOLYMER_MOL_TYPE,
        "atom_idx": n_protein_ca,
        "atom_num": n_ligand,
        "res_idx": n_protein_ca,
        "res_num": 1,
    }
    residues = [{"atom_idx": i, "atom_num": 1} for i in range(n_protein_ca)]
    if n_ligand > 0:
        residues.append({"atom_idx": n_protein_ca, "atom_num": n_ligand})
    return SimpleNamespace(chains=[prot_chain, lig_chain], atoms=atoms, residues=residues)


def _ref_pose() -> np.ndarray:
    return np.array(
        [
            [0.0, 0.0, 0.0],
            [3.8, 0.0, 0.0],
            [7.6, 0.0, 0.0],
            [11.4, 0.0, 0.0],
            [12.0, 1.0, 0.5],
            [13.0, 0.5, -0.5],
        ],
        dtype=np.float64,
    )


def _one_hot_logits(n_atoms: int, bin_index: int, *, batch: int = 1) -> torch.Tensor:
    logits = torch.full((batch, n_atoms, N_BINS), -20.0)
    logits[:, :, int(bin_index)] = 20.0
    return logits


class _FakeConfidence:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits
        self.n_calls = 0
        self.seen: dict[str, object] | None = None
        self.seen_multiplicities: list[int] = []
        self.token_level_confidence = False

    def __call__(self, **kwargs):
        self.n_calls += 1
        self.seen = kwargs
        self.seen_multiplicities.append(int(kwargs["multiplicity"]))
        x = kwargs["x_pred"]
        batch = int(x.shape[0])
        if self.logits.shape[0] == 1 and batch > 1:
            logits = self.logits.expand(batch, -1, -1)
        else:
            logits = self.logits[:batch]
        return {"plddt_logits": logits}


class _OomAboveFakeConfidence(_FakeConfidence):
    """Raise CUDA OOM when the requested batch exceeds ``max_ok``."""

    def __init__(self, logits: torch.Tensor, *, max_ok: int) -> None:
        super().__init__(logits)
        self.max_ok = int(max_ok)

    def __call__(self, **kwargs):
        batch = int(kwargs["x_pred"].shape[0])
        if batch > self.max_ok:
            self.n_calls += 1
            self.seen = kwargs
            self.seen_multiplicities.append(int(kwargs["multiplicity"]))
            raise RuntimeError("CUDA out of memory")
        return super().__call__(**kwargs)


def _network_kwargs(n_atoms: int) -> dict[str, object]:
    eye = torch.eye(n_atoms)
    return {
        "s_inputs": torch.zeros(1, n_atoms, 4),
        "s": torch.zeros(1, n_atoms, 4),
        "z": torch.zeros(1, n_atoms, n_atoms, 4),
        "feats": {
            "atom_pad_mask": torch.ones(1, n_atoms),
            "atom_to_token": eye.unsqueeze(0),
        },
        "pred_distogram_logits": torch.zeros(1, n_atoms, n_atoms, 8),
        "multiplicity": 1,
    }


def test_pocket_plddt_mask_matches_ligand_contacts_indexer() -> None:
    ref = _ref_pose()
    indexer = build_pose_cv_indexer(ref, structure=_make_test_structure(ref))
    assert indexer.pocket_heavy_idx.size > 0
    module = _FakeConfidence(_one_hot_logits(ref.shape[0], 0))
    cv = make_pocket_plddt_cv(
        "pocket_plddt",
        indexer,
        confidence_module=module,
        network_kwargs=_network_kwargs(ref.shape[0]),
    )
    assert np.array_equal(cv.pocket_heavy_idx, indexer.pocket_heavy_idx)


def test_pocket_plddt_mean_from_logits_matches_analytic() -> None:
    ref = _ref_pose()
    indexer = build_pose_cv_indexer(ref, structure=_make_test_structure(ref))
    pocket = indexer.pocket_heavy_idx
    n = ref.shape[0]
    logits = torch.full((1, n, N_BINS), -20.0)
    logits[:, pocket, 9] = 20.0
    off = [i for i in range(n) if i not in set(pocket.tolist())]
    if off:
        logits[:, off, 0] = 20.0
    module = _FakeConfidence(logits)
    cv = make_pocket_plddt_cv(
        "pocket_plddt",
        indexer,
        confidence_module=module,
        network_kwargs=_network_kwargs(n),
    )
    value = cv(torch.as_tensor(ref, dtype=torch.float32))
    expected = float(compute_aggregated_metric(logits)[0, pocket].mean() * 100.0)
    assert float(value) == pytest.approx(expected, abs=1e-4)
    assert module.n_calls == 1


def test_pocket_plddt_batched_coords_one_confidence_forward() -> None:
    ref = _ref_pose()
    indexer = build_pose_cv_indexer(ref, structure=_make_test_structure(ref))
    n = ref.shape[0]
    module = _FakeConfidence(_one_hot_logits(n, 5))
    cv = make_pocket_plddt_cv(
        "pocket_plddt",
        indexer,
        confidence_module=module,
        network_kwargs=_network_kwargs(n),
    )
    batch = torch.as_tensor(ref, dtype=torch.float32).unsqueeze(0).expand(3, -1, -1).contiguous()
    out = cv(batch)
    assert tuple(out.shape) == (3,)
    assert module.n_calls == 1
    assert module.seen is not None
    assert int(module.seen["multiplicity"]) == 3
    assert tuple(module.seen["x_pred"].shape) == (3, n, 3)


def test_pocket_plddt_chunks_large_batch() -> None:
    ref = _ref_pose()
    indexer = build_pose_cv_indexer(ref, structure=_make_test_structure(ref))
    n = ref.shape[0]
    module = _FakeConfidence(_one_hot_logits(n, 5))
    cv = make_pocket_plddt_cv(
        "pocket_plddt",
        indexer,
        confidence_module=module,
        network_kwargs=_network_kwargs(n),
        confidence_chunk_size=8,
    )
    batch = (
        torch.as_tensor(ref, dtype=torch.float32)
        .unsqueeze(0)
        .expand(37, -1, -1)
        .contiguous()
    )
    out = cv(batch)
    assert tuple(out.shape) == (37,)
    assert module.n_calls == 5
    assert module.seen_multiplicities == [8, 8, 8, 8, 5]


def test_pocket_plddt_chunk_matches_serial() -> None:
    ref = _ref_pose()
    indexer = build_pose_cv_indexer(ref, structure=_make_test_structure(ref))
    n = ref.shape[0]
    logits = _one_hot_logits(n, 7)
    chunked_module = _FakeConfidence(logits)
    serial_module = _FakeConfidence(logits.clone())
    kwargs = _network_kwargs(n)
    chunked_cv = make_pocket_plddt_cv(
        "pocket_plddt",
        indexer,
        confidence_module=chunked_module,
        network_kwargs=kwargs,
        confidence_chunk_size=4,
    )
    serial_cv = make_pocket_plddt_cv(
        "pocket_plddt",
        indexer,
        confidence_module=serial_module,
        network_kwargs=kwargs,
        confidence_chunk_size=1,
    )
    batch = (
        torch.as_tensor(ref, dtype=torch.float32)
        .unsqueeze(0)
        .expand(10, -1, -1)
        .contiguous()
    )
    chunked = chunked_cv(batch)
    serial = torch.stack([serial_cv(batch[i]) for i in range(10)], dim=0)
    torch.testing.assert_close(chunked, serial)
    assert chunked_module.n_calls == 3
    assert serial_module.n_calls == 10


def test_pocket_plddt_oom_halves_chunk_size() -> None:
    ref = _ref_pose()
    indexer = build_pose_cv_indexer(ref, structure=_make_test_structure(ref))
    n = ref.shape[0]
    module = _OomAboveFakeConfidence(_one_hot_logits(n, 3), max_ok=4)
    cv = make_pocket_plddt_cv(
        "pocket_plddt",
        indexer,
        confidence_module=module,
        network_kwargs=_network_kwargs(n),
        confidence_chunk_size=8,
    )
    batch = (
        torch.as_tensor(ref, dtype=torch.float32)
        .unsqueeze(0)
        .expand(10, -1, -1)
        .contiguous()
    )
    out = cv(batch)
    assert tuple(out.shape) == (10,)
    assert 8 in module.seen_multiplicities
    assert all(m <= 4 for m in module.seen_multiplicities if m != 8)
    assert module.n_calls >= 3


def test_pocket_plddt_registered_as_factory_cv() -> None:
    assert "pocket_plddt" in SINGLE_CV_NAMES
    assert cv_names_require_topo_npz(["pocket_plddt"])
    assert cv_names_require_differentiable_for_fkc(["pocket_plddt"]) == ["pocket_plddt"]


@pytest.mark.parametrize("system", ["mek1", "1a9u"])
def test_derive_tube_mw_pocket_plddt_is_3d(system: str) -> None:
    root = repo_root()
    dense = load_dense_campaign(root=root, system=system)
    derived = derive_tube_mw_pocket_plddt_campaign(dense, system=system, base_walkers=10)
    assert derived["name"].endswith("_tube_mw_pocket_plddt")
    assert derived["bias"]["cvs"] == [
        "ligand_pocket_dist",
        "ligand_contacts",
        "pocket_plddt",
    ]
    sigma = derived["bias"]["params"]["sigma"]
    sigma_min = derived["bias"]["params"]["sigma_min"]
    assert len(sigma) == 3
    assert len(sigma_min) == 3
    assert sigma[2] == pytest.approx(4.0)
    assert sigma_min[2] == pytest.approx(1.5)
    assert derived["replicas"]["mode"] == "mw"
    assert derived["replicas"]["bias_sharing"] == "per_group"
    assert derived["replicas"]["exchange_interval"] == 1
    assert int(derived["replicas"]["configs"][0]["n_walkers"]) == 10
    assert derived["study"]["tube_prob"] == pytest.approx(1.0)
    assert derived["study"]["tube"]["alpha"] == pytest.approx(0.0)
    assert derived["bias"]["pace"] == 10
    assert derived["study"]["fes"]["bias_epoch_stride"] == 50
    dump = derived["study"]["fes"]["dump_cvs"]
    assert dump[:3] == [
        "ligand_pocket_dist",
        "ligand_contacts",
        "pocket_plddt",
    ]
    assert "ligand_rmsd" in dump
    planes = {tuple(p["cvs"]) for p in derived["study"]["fes"]["model_fes"]["profiles_2d"]}
    assert ("ligand_pocket_dist", "ligand_contacts") in planes
    assert ("ligand_pocket_dist", "pocket_plddt") in planes
    assert ("ligand_contacts", "pocket_plddt") in planes


def test_derive_tube_mw_pocket_plddt_forwards_explicit_global_sharing() -> None:
    root = repo_root()
    dense = load_dense_campaign(root=root, system="mek1")
    derived = derive_tube_mw_pocket_plddt_campaign(
        dense, system="mek1", base_walkers=10, bias_sharing="global",
    )
    assert derived["replicas"]["bias_sharing"] == "global"
