"""Unit tests for accelerated Boltz-2 ConfidenceModule evaluation, live CVs, sparse scoring, and structure exports."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("boltz")

from tps_cofolding.analysis.confidence_report import analyze_cell, ensemble_rmsf
from tps_cofolding.backends.boltz2.confidence import (
    BOLTZ_CONFIDENCE_CV_NAMES,
    SharedConfidenceBatchEvaluator,
    SparseConfidenceCollector,
    atom_plddt_from_confidence_output,
    project_live_coords_to_heavy,
    rescore_terminal_ensemble,
    score_confidence_batch,
)
from tps_cofolding.backends.boltz2.confidence_accel import (
    CachedConfidenceRunner,
    is_boltz_confidence_module,
)
from tps_cofolding.campaign.config import CampaignConfig
from tps_cofolding.cvs.batch import collecting_samples
from tps_cofolding.cvs.confidence import make_boltz_confidence_cv_functions


def _build_synthetic_confidence_module(
    *,
    n_tok: int = 8,
    n_atoms: int = 16,
    token_s: int = 16,
    token_z: int = 16,
    seed: int = 7,
):
    from boltz.model.modules.confidencev2 import ConfidenceModule

    torch.manual_seed(seed)
    cm = ConfidenceModule(
        token_s=token_s,
        token_z=token_z,
        pairformer_args={
            "num_blocks": 2,
            "num_heads": 4,
            "dropout": 0.0,
            "pairwise_head_width": 4,
            "pairwise_num_heads": 2,
            "post_layer_norm": False,
            "activation_checkpointing": False,
        },
        num_dist_bins=64,
        token_level_confidence=True,
        max_dist=22,
        add_s_to_z_prod=True,
        add_s_input_to_s=True,
        add_z_input_to_z=False,
        confidence_args={
            "num_plddt_bins": 50,
            "num_pde_bins": 64,
            "num_pae_bins": 64,
        },
    ).eval()

    # Two chains: tokens 0..3 protein (8 atoms, 2 atoms/tok), tokens 4..6 nonpolymer ligand (3 atoms, 1 atom/tok), token 7 pad (5 pad atoms).
    tok_pad = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 0]], dtype=torch.float32)
    atom_pad = torch.ones((1, n_atoms), dtype=torch.float32)
    atom_pad[0, 11:] = 0.0

    a2t = torch.zeros((1, n_atoms, n_tok), dtype=torch.float32)
    for t_prot in range(4):
        a2t[0, 2 * t_prot, t_prot] = 1.0
        a2t[0, 2 * t_prot + 1, t_prot] = 1.0
    for k_lig in range(3):
        a2t[0, 8 + k_lig, 4 + k_lig] = 1.0
    for a_pad in range(11, n_atoms):
        a2t[0, a_pad, 7] = 1.0

    t2r = torch.zeros((1, n_tok, n_atoms), dtype=torch.float32)
    for t_prot in range(4):
        t2r[0, t_prot, 2 * t_prot] = 1.0
    for k_lig in range(3):
        t2r[0, 4 + k_lig, 8 + k_lig] = 1.0
    t2r[0, 7, 11] = 1.0
    r_set = t2r[:, :7, :]

    asym_id = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]], dtype=torch.long)
    mol_type = torch.tensor([[0, 0, 0, 0, 3, 3, 3, 3]], dtype=torch.long)
    frames_idx = torch.zeros((1, 1, n_tok, 3), dtype=torch.long)
    for t in range(4):
        base = 2 * t
        frames_idx[0, 0, t] = torch.tensor([base, base + 1, min(base + 2, 10)])
    for k_lig in range(3):
        frames_idx[0, 0, 4 + k_lig] = torch.tensor([8, 9, 10])
    frames_idx[0, 0, 7] = torch.tensor([11, 12, 13])
    frame_resolved = torch.ones((1, 1, n_tok), dtype=torch.bool)
    frame_resolved[0, 0, -1] = False

    feats = {
        "token_pad_mask": tok_pad,
        "atom_pad_mask": atom_pad,
        "atom_to_token": a2t,
        "token_to_rep_atom": t2r,
        "r_set_to_rep_atom": r_set,
        "asym_id": asym_id,
        "mol_type": mol_type,
        "frames_idx": frames_idx,
        "frame_resolved_mask": frame_resolved,
        "atom_resolved_mask": atom_pad.bool(),
        "pdb_id": ["synthetic_test"],
    }

    gen = torch.Generator().manual_seed(seed + 1)
    s_inputs = torch.randn((1, n_tok, token_s), generator=gen, dtype=torch.float32)
    s_trunk = torch.randn((1, n_tok, token_s), generator=gen, dtype=torch.float32)
    z_trunk = torch.randn((1, n_tok, n_tok, token_z), generator=gen, dtype=torch.float32)
    pred_dist_logits = torch.randn((1, n_tok, n_tok, 64), generator=gen, dtype=torch.float32)
    pdistogram = pred_dist_logits.unsqueeze(-2)

    net_kw = {
        "s_inputs": s_inputs,
        "s": s_trunk,
        "s_trunk": s_trunk,
        "z": z_trunk,
        "z_trunk": z_trunk,
        "pdistogram": pdistogram,
        "pred_distogram_logits": pred_dist_logits,
        "feats": feats,
    }
    return cm, feats, net_kw


def test_cached_confidence_runner_matches_stock_boltz_module() -> None:
    cm, feats, net_kw = _build_synthetic_confidence_module()
    assert is_boltz_confidence_module(cm)

    gen = torch.Generator().manual_seed(99)
    x_pred = torch.randn((3, 16, 3), generator=gen, dtype=torch.float32) * 4.0

    with torch.inference_mode():
        ref = cm(
            s_inputs=net_kw["s_inputs"],
            s=net_kw["s"],
            z=net_kw["z"],
            x_pred=x_pred,
            feats=feats,
            pred_distogram_logits=net_kw["pred_distogram_logits"],
            multiplicity=3,
        )

    runner = CachedConfidenceRunner(
        cm,
        s_inputs=net_kw["s_inputs"],
        s=net_kw["s"],
        z=net_kw["z"],
        feats=feats,
        pred_distogram_logits=net_kw["pred_distogram_logits"],
        autocast_dtype="none",
        use_sdpa=True,
    )
    fast_all = runner(x_pred, heads="all")
    for key in (
        "plddt",
        "complex_plddt",
        "complex_iplddt",
        "complex_pde",
        "complex_ipde",
        "pae",
        "pde",
        "ptm",
        "iptm",
        "ligand_iptm",
        "protein_iptm",
    ):
        torch.testing.assert_close(fast_all[key], ref[key], rtol=1e-4, atol=1e-4)

    expected_cscore = 0.8 * fast_all["complex_plddt"] + 0.2 * fast_all["iptm"]
    torch.testing.assert_close(fast_all["confidence_score"], expected_cscore, rtol=1e-5, atol=1e-5)

    fast_plddt = runner(x_pred, heads="plddt")
    assert set(fast_plddt.keys()) == {"plddt_logits", "plddt", "complex_plddt", "complex_iplddt"}
    torch.testing.assert_close(fast_plddt["plddt"], ref["plddt"], rtol=1e-4, atol=1e-4)

    fast_res = runner(x_pred, heads="plddt_resolved")
    assert "resolved_logits" in fast_res
    torch.testing.assert_close(fast_res["resolved_logits"], ref["resolved_logits"], rtol=1e-4, atol=1e-4)


def test_project_live_coords_to_heavy_supports_all_atom_and_heavy_layouts() -> None:
    heavy_to_all = np.array([0, 2, 5, 7], dtype=np.int64)
    bundle = SimpleNamespace(
        all_atom_topology=SimpleNamespace(heavy_to_all_index=heavy_to_all),
        heavy_batch={"atom_pad_mask": torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0, 0.0]])},
    )
    all_atom_coords = torch.arange(2 * 10 * 3, dtype=torch.float32).reshape(2, 10, 3)
    projected = project_live_coords_to_heavy(all_atom_coords, bundle=bundle)
    assert projected.shape == (2, 6, 3)
    torch.testing.assert_close(projected[:, :4, :], all_atom_coords[:, heavy_to_all, :])
    assert float(projected[:, 4:, :].abs().sum().item()) == 0.0

    # Already heavy-width input passes straight through without double-indexing.
    heavy_coords = torch.randn((2, 6, 3), dtype=torch.float32)
    torch.testing.assert_close(project_live_coords_to_heavy(heavy_coords, bundle=bundle), heavy_coords)


def test_shared_confidence_cv_functions_cache_forward_and_handle_nan_and_collect_only() -> None:
    cm, feats, net_kw = _build_synthetic_confidence_module()
    heavy_to_all = np.arange(0, 28, 2, dtype=np.int64)  # 14 real heavy atoms inside a 32-slot all-atom tensor
    # Map all 16 heavy slots (14 real + 2 pad) cleanly:
    heavy_to_all_16 = np.concatenate([heavy_to_all, np.array([28, 29], dtype=np.int64)])
    model = SimpleNamespace(confidence_module=cm, parameters=cm.parameters)
    bundle = SimpleNamespace(
        model=model,
        heavy_batch=feats,
        network_kwargs=net_kw,
        all_atom_topology=SimpleNamespace(heavy_to_all_index=heavy_to_all_16),
        topo_npz=None,
        reference_coords_angstrom=None,
    )
    session = SimpleNamespace(bundle=bundle, recycling_steps=1)

    evaluator = SharedConfidenceBatchEvaluator(
        cm,
        network_kwargs=net_kw,
        bundle=bundle,
        pocket_heavy_idx=np.array([0, 1, 2, 3], dtype=np.int64),
        autocast_dtype="none",
    )
    wanted = ("pocket_plddt", "ligand_plddt", "iptm", "confidence_score", "resolved_fraction")
    fns = make_boltz_confidence_cv_functions(session, wanted, evaluator=evaluator)
    assert set(fns.keys()) == set(wanted)
    assert set(wanted) <= set(BOLTZ_CONFIDENCE_CV_NAMES)

    calls = 0
    orig_eval = evaluator.evaluate

    def _counted_eval(coords: torch.Tensor, *, need):
        nonlocal calls
        calls += 1
        return orig_eval(coords, need=need)

    evaluator.evaluate = _counted_eval  # type: ignore[method-assign]

    coords = torch.randn((4, 32, 3), dtype=torch.float32)
    coords[2, 0, 0] = float("nan")
    outputs = {name: fn(coords) for name, fn in fns.items()}
    assert calls == 1, "all 5 confidence CVs must share a single ConfidenceModule batch forward"
    for name, val in outputs.items():
        assert val.shape == (4,) and val.dtype == torch.float64, name
        assert torch.isfinite(val[0]) and torch.isfinite(val[1]) and torch.isfinite(val[3])
        assert torch.isnan(val[2])

    # collect_only=True skips model evaluation outside collecting_samples().
    collect_fns = make_boltz_confidence_cv_functions(
        session, ("pocket_plddt",), evaluator=evaluator, collect_only=True,
    )
    outside = collect_fns["pocket_plddt"](coords[:2])
    assert torch.isnan(outside).all()
    assert calls == 1
    with collecting_samples():
        inside = collect_fns["pocket_plddt"](coords[:2])
    assert torch.isfinite(inside).all()
    assert calls == 2


def test_sparse_confidence_collector_and_rescore_terminal_ensemble(tmp_path: Path) -> None:
    cm, feats, net_kw = _build_synthetic_confidence_module()
    model = SimpleNamespace(confidence_module=cm, parameters=cm.parameters)
    bundle = SimpleNamespace(model=model, heavy_batch=feats, network_kwargs=net_kw, all_atom_topology=None)

    collector = SparseConfidenceCollector(model=model, network_kwargs=net_kw, interval=2, bundle=bundle)
    frame = torch.randn((16, 3), dtype=torch.float32)
    assert collector.maybe_score(frame) is None
    hit = collector.maybe_score(frame)
    assert hit is not None
    assert {"mean_plddt", "complex_plddt", "iptm", "ligand_iptm", "confidence_score"} <= set(hit.keys())

    # Verify CampaignConfig accepts sparse_confidence_interval > 0 and rejects < 0.
    raw_cfg = {
        "name": "conf_cfg_test",
        "bias": {"engine": "torch", "method": "none", "kbt": 2.5, "pace": 1, "cvs": ["well"]},
        "replicas": {"configs": [{"kbt": 2.5}]},
        "study": {"sparse_confidence_interval": 5},
    }
    parsed = CampaignConfig.from_dict(raw_cfg)
    assert parsed.study.sparse_confidence_interval == 5
    with pytest.raises(ValueError, match="sparse_confidence_interval"):
        CampaignConfig.from_dict({**raw_cfg, "study": {"sparse_confidence_interval": -1}})

    # Verify rescore_terminal_ensemble writes all confidence arrays + PAE/PDE + normalized weights.
    ens_npz = tmp_path / "tps_terminal_ensemble.npz"
    np.savez(
        ens_npz,
        coords=np.random.default_rng(3).normal(size=(3, 16, 3)).astype(np.float32),
        weights=np.array([2.0, 3.0, 5.0], dtype=np.float64),
    )
    out_npz = rescore_terminal_ensemble(
        ens_npz,
        tmp_path / "confidence.npz",
        model=model,
        network_kwargs=net_kw,
        bundle=bundle,
        batch_size=2,
        include_pae=True,
        include_pde=True,
        autocast_dtype="none",
    )
    with np.load(out_npz, allow_pickle=False) as z:
        assert z["plddt"].shape == (3, 16)
        assert z["residue_plddt"].shape == (3, 8)
        assert z["pae"].shape == (3, 8, 8)
        assert z["pde"].shape == (3, 8, 8)
        assert z["confidence_score"].shape == (3,)
        assert np.allclose(z["weights"], np.array([0.2, 0.3, 0.5]))

    # Verify confidence_report.analyze_cell and ensemble_rmsf run cleanly without scikit-learn.
    coords_rmsf = np.random.default_rng(11).normal(size=(4, 6, 3)).astype(np.float64)
    rmsf = ensemble_rmsf(coords_rmsf, weights=np.array([0.25, 0.25, 0.25, 0.25]))
    assert rmsf.shape == (6,) and np.all(rmsf >= 0.0)

    cell_dir = tmp_path / "cell"
    cell_dir.mkdir()
    np.savez(
        cell_dir / "tps_terminal_ensemble.npz",
        coords=np.random.default_rng(4).normal(size=(3, 16, 3)).astype(np.float32),
        weights=np.ones(3, dtype=np.float64) / 3.0,
        sample_cvs=np.column_stack([np.linspace(1.0, 4.0, 3), np.linspace(0.2, 0.8, 3)]).astype(np.float32),
        cv_names=np.array(["ligand_rmsd", "rg"]),
    )
    import shutil
    shutil.copyfile(out_npz, cell_dir / "confidence.npz")
    report = analyze_cell(cell_dir, confidence_npz=cell_dir / "confidence.npz")
    assert report.markdown_path.is_file()
    assert "spearman_plddt_minus_rmsf" in report.q1


def test_atom_plddt_and_pdb_bfactor_export() -> None:
    from tps_cofolding.io.structure_text import boltz_all_atom_to_pdb_string

    @dataclass
    class _FakeAllAtomTopo:
        n_all: int = 2
        atom_keys: tuple = (("A", 1, "CA"), ("A", 1, "CB"))
        atomic_numbers: tuple = (6, 6)
        residue_names: dict | None = None
        bonds: tuple = ((0, 1),)

    topo = _FakeAllAtomTopo(residue_names={("A", 1): "ALA"})
    pdb_text = boltz_all_atom_to_pdb_string(
        topo,
        np.array([[1.0, 2.0, 3.0], [2.5, 2.0, 3.0]], dtype=np.float32),
        atom_bfactors=np.array([87.45, 92.10], dtype=np.float32),
    )
    assert "87.45" in pdb_text
    assert "92.10" in pdb_text

    cm, feats, net_kw = _build_synthetic_confidence_module()
    model = SimpleNamespace(confidence_module=cm, parameters=cm.parameters)
    scores = score_confidence_batch(
        model,
        net_kw,
        torch.randn((2, 16, 3), dtype=torch.float32),
        batch_size=2,
        autocast_dtype="none",
    )
    assert len(scores) == 2
    atom_t, tok_t = atom_plddt_from_confidence_output(
        {"plddt": torch.full((1, 8), 0.75)},
        feats,
        token_level_confidence=True,
    )
    assert tok_t.shape == (1, 8)
    assert torch.isnan(atom_t[0, -1])
    assert float(atom_t[0, 0].item()) == pytest.approx(0.75)
