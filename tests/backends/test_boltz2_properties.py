"""Unit tests for Boltz-2 AffinityModule, trunk distogram/embeddings/B-factor, potentials, and score CLI."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from typer.testing import CliRunner

pytest.importorskip("boltz")

from tps_cofolding.backends.boltz2.affinity import (
    BOLTZ_AFFINITY_CV_NAMES,
    CachedAffinityRunner,
    rescore_affinity_ensemble,
    summarize_ensemble_affinity,
)
from tps_cofolding.backends.boltz2.properties import (
    BOLTZ_POTENTIAL_CV_NAMES,
    BoltzPotentialEvaluator,
    compute_predicted_bfactor,
    compute_trunk_distogram_summary,
    evaluate_boltz2_potentials,
    make_boltz_potential_cv_functions,
    normalize_boltz_method,
    save_trunk_embeddings_npz,
)
from tps_cofolding.campaign.config import CampaignConfig, SystemConfig
from tps_cofolding.cli.main import app
from tps_cofolding.cvs.affinity import SharedAffinityBatchEvaluator, make_boltz_affinity_cv_functions


def _build_synthetic_affinity_modules(
    *,
    n_tok: int = 6,
    n_atoms: int = 12,
    token_s: int = 16,
    token_z: int = 16,
    seed: int = 19,
):
    from boltz.model.modules.affinity import AffinityModule

    def _one(s: int) -> AffinityModule:
        torch.manual_seed(s)
        return AffinityModule(
            token_s=token_s,
            token_z=token_z,
            pairformer_args={
                "num_blocks": 2,
                "dropout": 0.0,
                "pairwise_head_width": 4,
                "pairwise_num_heads": 2,
                "post_layer_norm": False,
                "activation_checkpointing": False,
            },
            transformer_args={
                "token_s": token_s,
                "num_blocks": 1,
                "num_heads": 2,
                "activation_checkpointing": False,
            },
            num_dist_bins=64,
            max_dist=22,
        ).eval()

    m1 = _one(seed)
    m2 = _one(seed + 1)

    tok_pad = torch.tensor([[1, 1, 1, 1, 1, 0]], dtype=torch.float32)
    mol_type = torch.tensor([[0, 0, 0, 3, 3, 3]], dtype=torch.long)
    aff_tok_mask = torch.tensor([[0, 0, 0, 1, 1, 0]], dtype=torch.float32)
    atom_pad = torch.ones((1, n_atoms), dtype=torch.float32)
    atom_pad[0, -2:] = 0.0

    t2r = torch.zeros((1, n_tok, n_atoms), dtype=torch.float32)
    for t in range(n_tok):
        t2r[0, t, min(2 * t, n_atoms - 1)] = 1.0

    feats = {
        "token_pad_mask": tok_pad,
        "mol_type": mol_type,
        "affinity_token_mask": aff_tok_mask,
        "atom_pad_mask": atom_pad,
        "token_to_rep_atom": t2r,
        "affinity_mw": [380.0],
    }

    gen = torch.Generator().manual_seed(seed + 5)
    s_inputs = torch.randn((1, n_tok, token_s), generator=gen, dtype=torch.float32)
    z_trunk = torch.randn((1, n_tok, n_tok, token_z), generator=gen, dtype=torch.float32)
    return (m1, m2), feats, s_inputs, z_trunk


def test_cached_affinity_runner_matches_stock_boltz2_ensemble_and_mw_correction(tmp_path: Path) -> None:
    (m1, m2), feats, s_inputs, z_trunk = _build_synthetic_affinity_modules()
    gen = torch.Generator().manual_seed(42)
    x_poses = torch.randn((4, 12, 3), generator=gen, dtype=torch.float32) * 3.0

    pad_tok = feats["token_pad_mask"][0].bool()
    rec_mask = (feats["mol_type"][0] == 0) & pad_tok
    lig_mask = feats["affinity_token_mask"][0].bool() & pad_tok
    cross = (
        (lig_mask[:, None] & rec_mask[None, :])
        | (rec_mask[:, None] & lig_mask[None, :])
        | (lig_mask[:, None] & lig_mask[None, :])
    )
    z_aff = z_trunk * cross[None, :, :, None]

    with torch.inference_mode():
        ref1 = m1(s_inputs=s_inputs, z=z_aff, x_pred=x_poses, feats=feats, multiplicity=4)
        ref2 = m2(s_inputs=s_inputs, z=z_aff, x_pred=x_poses, feats=feats, multiplicity=4)
        p1 = torch.sigmoid(ref1["affinity_logits_binary"]).reshape(4)
        p2 = torch.sigmoid(ref2["affinity_logits_binary"]).reshape(4)
        v1 = ref1["affinity_pred_value"].reshape(4)
        v2 = ref2["affinity_pred_value"].reshape(4)
        want_val = 0.5 * (v1 + v2)
        want_prob = 0.5 * (p1 + p2)

    runner = CachedAffinityRunner(
        (m1, m2),
        s_inputs=s_inputs,
        z_trunk=z_trunk,
        feats=feats,
        affinity_mw_correction=False,
        autocast_dtype="none",
    )
    got = runner.forward_tensors(x_poses, batch_size=2)
    torch.testing.assert_close(got["affinity_pred_value"], want_val, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(got["affinity_probability_binary"], want_prob, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(got["pic50"], 6.0 - want_val, rtol=1e-5, atol=1e-5)

    # Check MW correction formula: 1.03525938 * y - 0.59992683 * MW^0.3 + 2.83288489.
    runner_mw = CachedAffinityRunner(
        (m1, m2),
        s_inputs=s_inputs,
        z_trunk=z_trunk,
        feats=feats,
        affinity_mw_correction=True,
        autocast_dtype="none",
    )
    got_mw = runner_mw.forward_tensors(x_poses, batch_size=4)
    want_mw = 1.03525938 * want_val - 0.59992683 * (380.0 ** 0.3) + 2.83288489
    torch.testing.assert_close(got_mw["affinity_pred_value"], want_mw, rtol=1e-4, atol=1e-4)

    # Check Ka-effective ensemble reweighting and rescore_affinity_ensemble.
    ens_npz = tmp_path / "tps_terminal_ensemble.npz"
    np.savez(
        ens_npz,
        coords=x_poses.numpy(),
        weights=np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float64),
    )
    aff_npz, summary = rescore_affinity_ensemble(
        ens_npz,
        tmp_path / "affinity.npz",
        runner=runner,
        batch_size=2,
    )
    assert aff_npz.is_file()
    assert summary.n_frames == 4
    # Jensen's inequality on convex 10^{-y}: effective Ka-averaged log10(IC50) <= arithmetic mean log10(IC50).
    assert summary.effective_kd_log10_ic50_uM <= summary.mean_log10_ic50_uM + 1e-12

    # Check SharedAffinityBatchEvaluator and CV factory.
    evaluator = SharedAffinityBatchEvaluator(runner, batch_size=4)
    cv_fns = make_boltz_affinity_cv_functions(None, BOLTZ_AFFINITY_CV_NAMES, evaluator=evaluator)
    assert set(cv_fns.keys()) == set(BOLTZ_AFFINITY_CV_NAMES)
    assert cv_fns["boltz_affinity"](x_poses).shape == (4,)
    assert cv_fns["boltz_binder_prob"](x_poses[0]).shape == ()


def test_summarize_ensemble_affinity_boltzmann_dominance() -> None:
    from tps_cofolding.backends.boltz2.affinity import AffinityFrameScores

    # One tight-binding state (1 nM -> y = -3) and one weak decoy (100 uM -> y = +2), equal weights 0.5 / 0.5:
    # <Ka> = 0.5 * 10^3 + 0.5 * 10^-2 = 500.005 uM^-1 -> y_eff = -log10(500.005) ~ -2.699 (2 nM),
    # whereas arithmetic mean y is -0.5.
    s_tight = AffinityFrameScores(-3.0, 9.0, -12.27, 0.95)
    s_weak = AffinityFrameScores(2.0, 4.0, -5.45, 0.10)
    summary = summarize_ensemble_affinity([s_tight, s_weak], weights=[0.5, 0.5])
    assert summary.mean_log10_ic50_uM == pytest.approx(-0.5)
    assert summary.effective_kd_log10_ic50_uM == pytest.approx(-np.log10(500.005), rel=1e-6)


def test_trunk_distogram_bfactor_and_embeddings_export(tmp_path: Path) -> None:
    from boltz.model.modules.trunkv2 import BFactorModule, DistogramModule

    torch.manual_seed(12)
    dist_mod = DistogramModule(token_z=8, num_bins=64, num_distograms=1).eval()
    bfac_mod = BFactorModule(token_s=8, num_bins=50).eval()
    model = SimpleNamespace(
        distogram_module=dist_mod,
        bfactor_module=bfac_mod,
        predict_bfactor=True,
    )

    s_trunk = torch.randn((1, 5, 8), dtype=torch.float32)
    z_trunk = torch.randn((1, 5, 5, 8), dtype=torch.float32)
    feats = {"token_pad_mask": torch.tensor([[1, 1, 1, 1, 0]], dtype=torch.float32)}

    d_summary = compute_trunk_distogram_summary(model, feats, z=z_trunk, contact_cutoff_angstrom=8.0)
    assert d_summary.probabilities.shape == (5, 5, 64)
    assert np.allclose(d_summary.probabilities.sum(axis=-1), 1.0, atol=1e-5)
    assert np.all((d_summary.contact_probability >= 0.0) & (d_summary.contact_probability <= 1.0 + 1e-6))
    assert np.all(d_summary.entropy_nats >= 0.0)
    assert d_summary.token_pad_mask.tolist() == [True, True, True, True, False]

    pbf = compute_predicted_bfactor(model, s_trunk)
    assert pbf is not None and pbf.shape == (5,)

    emb_npz = save_trunk_embeddings_npz(
        tmp_path / "embeddings.npz",
        network_kwargs={"s_trunk": s_trunk, "z_trunk": z_trunk, "s_inputs": s_trunk},
        model=model,
        feats=feats,
        include_distogram=True,
    )
    with np.load(emb_npz, allow_pickle=False) as z:
        assert z["s"].shape == (1, 5, 8)
        assert z["z"].shape == (1, 5, 5, 8)
        assert z["expected_token_distance"].shape == (5, 5)
        assert z["token_contact_probability"].shape == (5, 5)
        assert z["predicted_bfactor"].shape == (5,)


def test_boltz2_analytical_potentials_detect_vdw_clashes_and_connection_stretch() -> None:
    from boltz.data import const

    # 4 atoms across 2 chains (atoms 0,1 in chain 0; atoms 2,3 in chain 1), carbon element (atomic num 6).
    n_atoms = 4
    ref_el = torch.zeros((1, n_atoms, const.num_elements), dtype=torch.float32)
    ref_el[0, :, 6] = 1.0  # Carbon VdW radius = 1.7 A
    a2t = torch.eye(n_atoms, dtype=torch.float32).unsqueeze(0)
    asym_id = torch.tensor([[0, 0, 1, 1]], dtype=torch.long)
    atom_pad = torch.ones((1, n_atoms), dtype=torch.float32)

    feats = {
        "atom_to_token": a2t,
        "asym_id": asym_id,
        "atom_pad_mask": atom_pad,
        "ref_element": ref_el,
        "connected_chain_index": torch.zeros((1, 2, 0), dtype=torch.long),
        "connected_atom_index": torch.tensor([[[1], [2]]], dtype=torch.long),
        "symmetric_chain_index": torch.zeros((1, 2, 0), dtype=torch.long),
    }

    # Frame 0: well-separated inter-chain atoms within connection buffer (2.0 A -> distance 1.95 A? Wait:
    # Carbon+Carbon VdW lower bound with buffer 0.225 is (1.7+1.7)*(1-0.225) = 2.635 A.
    # Let's place connected pair (1, 2) at 1.9 A for connection OK, and far apart (10 A) in Frame 1 to trigger connection stretch,
    # while Frame 2 places non-connected inter-chain atoms (0, 3) at 0.2 A to trigger sharp VdW clash!)
    coords = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [4.9, 0.0, 0.0], [8.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [15.0, 0.0, 0.0], [18.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.1, 0.0, 0.0], [0.1, 0.0, 0.0]],
        ],
        dtype=torch.float32,
    )
    res = evaluate_boltz2_potentials(coords, feats)
    assert set(BOLTZ_POTENTIAL_CV_NAMES) <= set(res.keys())
    # Frame 1 has zero inter-chain VdW overlap (chains >12 A apart) and large connection violation (12 A > 2.0 A).
    assert float(res["boltz_vdw_overlap"][1]) == pytest.approx(0.0, abs=1e-6)
    assert float(res["boltz_geom_violation"][1]) > 9.0
    # Frame 2 has severe inter-chain VdW overlap.
    assert float(res["boltz_vdw_overlap"][2]) > float(res["boltz_vdw_overlap"][0]) + 2.0

    ev = BoltzPotentialEvaluator(feats)
    cv_fns = make_boltz_potential_cv_functions(None, BOLTZ_POTENTIAL_CV_NAMES, evaluator=ev)
    assert float(cv_fns["boltz_geom_violation"](coords[1]).item()) > 9.0
    assert cv_fns["boltz_vdw_overlap"](coords).shape == (3,)


def test_boltz_method_validation_and_score_cli_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert normalize_boltz_method("X-RAY DIFFRACTION") == "x-ray diffraction"
    assert normalize_boltz_method("md") == "md"
    assert normalize_boltz_method(None) is None
    with pytest.raises(ValueError, match="Unsupported Boltz-2 experimental method"):
        normalize_boltz_method("cryo-teleportation")

    sys_cfg = SystemConfig.from_dict({"boltz_method": "Solution NMR", "boltz_use_potentials": True})
    assert sys_cfg.boltz_method == "solution nmr"
    assert sys_cfg.boltz_use_potentials is True

    bad_campaign = {
        "name": "bad_method",
        "system": {"boltz_method": "invalid_method"},
        "bias": {"engine": "torch", "method": "none", "kbt": 2.5, "pace": 1, "cvs": ["well"]},
        "replicas": {"configs": [{"kbt": 2.5}]},
    }
    with pytest.raises(ValueError, match="Unsupported Boltz-2 experimental method"):
        CampaignConfig.from_dict(bad_campaign)

    # Test tps-cofolding score --help and full command execution with mocked session.
    runner = CliRunner()
    help_res = runner.invoke(
        app,
        ["score", "--help"],
        terminal_width=200,
        env={"NO_COLOR": "1", "TERM": "dumb"},
    )
    assert help_res.exit_code == 0, help_res.output
    help_text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", help_res.output)
    for flag in ("--affinity", "--distogram", "--embeddings", "--potentials", "--write-mmcif-top"):
        assert flag in help_text, flag

    from tests.backends.test_boltz2_confidence import _build_synthetic_confidence_module

    cm, feats, net_kw = _build_synthetic_confidence_module()
    from boltz.data import const

    feats_with_pot = dict(feats)
    ref_el = torch.zeros((1, 16, const.num_elements), dtype=torch.float32)
    ref_el[0, :, 6] = 1.0
    feats_with_pot["ref_element"] = ref_el
    feats_with_pot["connected_chain_index"] = torch.zeros((1, 2, 0), dtype=torch.long)
    feats_with_pot["connected_atom_index"] = torch.zeros((1, 2, 0), dtype=torch.long)
    feats_with_pot["symmetric_chain_index"] = torch.zeros((1, 2, 0), dtype=torch.long)
    net_kw_pot = {**net_kw, "feats": feats_with_pot}

    class _DummyModel(nn.Module):
        def __init__(self, cmod: nn.Module) -> None:
            super().__init__()
            self.confidence_module = cmod

    dummy_model = _DummyModel(cm).eval()
    dummy_bundle = SimpleNamespace(
        model=dummy_model,
        heavy_batch=feats_with_pot,
        batch=feats_with_pot,
        network_kwargs=net_kw_pot,
        all_atom_topology=None,
        topo_npz=None,
    )
    dummy_session = SimpleNamespace(
        bundle=dummy_bundle,
        recycling_steps=1,
        device=torch.device("cpu"),
    )
    monkeypatch.setattr(
        "tps_cofolding.backends.boltz2.session.build_boltz2_session",
        lambda *args, **kwargs: dummy_session,
    )

    run_dir = tmp_path / "run_out"
    run_dir.mkdir()
    np.savez(
        run_dir / "tps_terminal_ensemble.npz",
        coords=np.random.default_rng(21).normal(size=(3, 16, 3)).astype(np.float32),
        weights=np.array([0.2, 0.3, 0.5], dtype=np.float64),
    )
    boltz_yaml = tmp_path / "target.yaml"
    boltz_yaml.write_text("version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: ACDEFGHIK\n")

    res = runner.invoke(
        app,
        [
            "score",
            str(run_dir),
            str(boltz_yaml),
            "--batch-size",
            "2",
            "--distogram",
            "--embeddings",
            "--potentials",
            "--method",
            "x-ray diffraction",
            "--device",
            "cpu",
        ],
    )
    assert res.exit_code == 0, res.output
    score_dir = run_dir / "boltz_scores"
    for fname in ("confidence.npz", "embeddings.npz", "distogram.npz", "potentials.npz", "score_summary.json"):
        assert (score_dir / fname).is_file(), fname
    summary = json.loads((score_dir / "score_summary.json").read_text())
    assert summary["confidence"]["n_frames"] == 3
    assert "boltz_vdw_overlap" in summary["potentials"]
