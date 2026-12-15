"""Bit-exact / machine-precision validation for ``CachedConfidenceRunner`` and batched rescoring."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from boltz.model.modules.confidencev2 import ConfidenceModule

from tps_cofolding.backends.boltz.confidence_accel import (
    CachedConfidenceRunner,
    is_boltz_confidence_module,
)
from tps_cofolding.backends.boltz.constants import NONPOLYMER_MOL_TYPE, PROTEIN_MOL_TYPE
from tps_cofolding.backends.boltz.cv_pose import build_pose_cv_indexer, make_pocket_plddt_cv
from tps_cofolding.evaluation.confidence_rescore import score_confidence_batch


def _build_real_confidence_case(
    *,
    device: torch.device,
    token_level: bool = True,
    sep_heads: bool = True,
    batch: int = 3,
):
    torch.manual_seed(123)
    n_prot_tok = 16
    n_lig = 5
    n_tok = n_prot_tok + n_lig
    n_prot_atoms = 32
    n_atom = n_prot_atoms + n_lig
    ts, tz = 16, 8

    pf_args = dict(
        num_blocks=2,
        num_heads=4,
        dropout=0.0,
        pairwise_head_width=4,
        pairwise_num_heads=2,
        post_layer_norm=False,
        activation_checkpointing=False,
        no_update_s=False,
    )
    conf_args = dict(
        num_plddt_bins=50,
        num_pde_bins=64,
        num_pae_bins=64,
        use_separate_heads=sep_heads,
    )
    cm = ConfidenceModule(
        ts,
        tz,
        pf_args,
        num_dist_bins=64,
        token_level_confidence=token_level,
        max_dist=22,
        add_s_to_z_prod=True,
        add_s_input_to_s=True,
        add_z_input_to_z=False,
        confidence_args=conf_args,
    ).to(device).eval()
    with torch.no_grad():
        for p in cm.parameters():
            if p.abs().max() == 0:
                p.normal_(0.0, 0.05)

    s_inputs = torch.randn(1, n_tok, ts, device=device)
    s = torch.randn(1, n_tok, ts, device=device)
    z = torch.randn(1, n_tok, n_tok, tz, device=device)
    pred_dist = torch.randn(1, n_tok, n_tok, 64, device=device)
    x_pred = torch.randn(batch, n_atom, 3, device=device) * 8.0

    # Two protein chains (A: 8 tokens / 16 atoms, B: 8 tokens / 16 atoms) + 1 ligand chain (C: 5 atoms)
    prot_a2t = torch.arange(n_prot_tok, device=device).repeat_interleave(2)
    lig_a2t = torch.arange(n_prot_tok, n_tok, device=device)
    a2t_idx = torch.cat([prot_a2t, lig_a2t])
    atom_to_tok = torch.zeros(1, n_atom, n_tok, device=device)
    atom_to_tok[0, torch.arange(n_atom, device=device), a2t_idx] = 1.0

    prot_rep = torch.arange(0, n_prot_atoms, 2, device=device)
    lig_rep = torch.arange(n_prot_atoms, n_atom, device=device)
    rep_idx = torch.cat([prot_rep, lig_rep])
    tok_to_rep = torch.zeros(1, n_tok, n_atom, device=device)
    tok_to_rep[0, torch.arange(n_tok, device=device), rep_idx] = 1.0

    asym_id = torch.zeros(1, n_tok, dtype=torch.long, device=device)
    asym_id[0, 8:n_prot_tok] = 1
    asym_id[0, n_prot_tok:] = 2
    mol_type = torch.zeros(1, n_tok, dtype=torch.long, device=device)
    mol_type[0, n_prot_tok:] = NONPOLYMER_MOL_TYPE
    frames_idx = torch.stack(
        [rep_idx.clamp(min=1) - 1, rep_idx, rep_idx.clamp(max=n_atom - 2) + 1],
        dim=-1,
    ).unsqueeze(0)
    feats = {
        "token_to_rep_atom": tok_to_rep,
        "atom_to_token": atom_to_tok,
        "token_pad_mask": torch.ones(1, n_tok, device=device),
        "atom_pad_mask": torch.ones(1, n_atom, device=device),
        "asym_id": asym_id,
        "mol_type": mol_type,
        "frames_idx": frames_idx,
        "pdb_id": ["test"],
    }
    return cm, s_inputs, s, z, pred_dist, x_pred, feats


@pytest.mark.parametrize("token_level", [True, False])
@pytest.mark.parametrize("sep_heads", [True, False])
@pytest.mark.parametrize("use_sdpa", [False, True])
def test_cached_confidence_runner_matches_stock_every_metric(
    token_level: bool,
    sep_heads: bool,
    use_sdpa: bool,
) -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cm, s_inputs, s, z, pred_dist, x_pred, feats = _build_real_confidence_case(
        device=dev, token_level=token_level, sep_heads=sep_heads, batch=3,
    )
    assert is_boltz_confidence_module(cm)

    with torch.inference_mode():
        ref = cm(s_inputs, s, z, x_pred, feats, pred_dist, multiplicity=3)

    runner = CachedConfidenceRunner(
        cm,
        s_inputs=s_inputs,
        s=s,
        z=z,
        feats=feats,
        pred_distogram_logits=pred_dist,
        use_sdpa=use_sdpa,
        autocast_dtype=None,
    )
    got = runner(x_pred, heads="all")

    for key in (
        "plddt",
        "complex_plddt",
        "complex_iplddt",
        "pde",
        "complex_pde",
        "complex_ipde",
        "pae",
        "ptm",
        "iptm",
        "ligand_iptm",
        "protein_iptm",
        "plddt_logits",
        "pde_logits",
        "pae_logits",
        "resolved_logits",
    ):
        tol = 5e-5 if key in ("pde", "pae", "pde_logits", "pae_logits") else 1e-5
        torch.testing.assert_close(got[key], ref[key], atol=tol, rtol=tol, msg=key)

    assert set(got["pair_chains_iptm"].keys()) == set(ref["pair_chains_iptm"].keys())
    for c1 in ref["pair_chains_iptm"]:
        assert set(got["pair_chains_iptm"][c1].keys()) == set(ref["pair_chains_iptm"][c1].keys())
        for c2 in ref["pair_chains_iptm"][c1]:
            torch.testing.assert_close(
                got["pair_chains_iptm"][c1][c2],
                ref["pair_chains_iptm"][c1][c2],
                atol=1e-5,
                rtol=1e-5,
                msg=f"pair_chains_iptm[{c1}][{c2}]",
            )

    # heads="plddt" must match heads="all" plddt identically
    got_plddt = runner(x_pred, heads="plddt")
    torch.testing.assert_close(got_plddt["plddt"], got["plddt"], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(got_plddt["plddt_logits"], got["plddt_logits"], atol=1e-6, rtol=1e-6)
    assert "pae" not in got_plddt and "ptm" not in got_plddt


def test_score_confidence_batch_matches_serial_on_real_module() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cm, s_inputs, s, z, pred_dist, x_pred, feats = _build_real_confidence_case(
        device=dev, token_level=True, sep_heads=True, batch=4,
    )
    model = SimpleNamespace(confidence_module=cm, parameters=cm.parameters)
    nk = {
        "s_inputs": s_inputs,
        "s": s,
        "z": z,
        "feats": feats,
        "pred_distogram_logits": pred_dist,
    }
    batched = score_confidence_batch(model, nk, x_pred.cpu(), batch_size=4)
    serial = score_confidence_batch(model, nk, x_pred.cpu(), batch_size=1)
    assert len(batched) == len(serial) == 4
    for b_res, s_res in zip(batched, serial, strict=True):
        np.testing.assert_allclose(b_res.atom_plddt, s_res.atom_plddt, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(b_res.residue_plddt, s_res.residue_plddt, atol=1e-5, rtol=1e-5)
        assert b_res.mean_plddt == pytest.approx(s_res.mean_plddt, abs=1e-5)
        assert b_res.iptm == pytest.approx(s_res.iptm, abs=1e-5)
        assert b_res.ligand_iptm == pytest.approx(s_res.ligand_iptm, abs=1e-5)
        assert b_res.complex_plddt == pytest.approx(s_res.complex_plddt, abs=1e-5)
        assert b_res.clash_count == pytest.approx(s_res.clash_count, abs=1e-5)


def test_make_pocket_plddt_cv_uses_cached_runner_and_matches_stock() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cm, s_inputs, s, z, pred_dist, x_pred, feats = _build_real_confidence_case(
        device=dev, token_level=True, sep_heads=True, batch=3,
    )
    n_atom = int(x_pred.shape[1])
    n_prot = 32
    ref_coords = x_pred[0].detach().cpu().numpy().astype(np.float64)
    # Put ligand near protein atoms so pocket_heavy_idx is non-empty
    ref_coords[n_prot:] = ref_coords[: n_atom - n_prot] + 2.5
    atoms = [{"name": "CA" if i % 2 == 0 else "CB"} if i < n_prot else {"name": f"C{i}"} for i in range(n_atom)]
    struct = SimpleNamespace(
        chains=[
            {"mol_type": PROTEIN_MOL_TYPE, "atom_idx": 0, "atom_num": n_prot, "res_idx": 0, "res_num": 16},
            {"mol_type": NONPOLYMER_MOL_TYPE, "atom_idx": n_prot, "atom_num": n_atom - n_prot, "res_idx": 16, "res_num": 1},
        ],
        atoms=atoms,
        residues=[{"atom_idx": 2 * i, "atom_num": 2} for i in range(16)] + [{"atom_idx": n_prot, "atom_num": n_atom - n_prot}],
    )
    indexer = build_pose_cv_indexer(ref_coords, structure=struct)
    assert indexer.pocket_heavy_idx.size > 0
    nk = {
        "s_inputs": s_inputs,
        "s": s,
        "z": z,
        "feats": feats,
        "pred_distogram_logits": pred_dist,
    }
    cv_fn = make_pocket_plddt_cv("pocket_plddt", indexer, confidence_module=cm, network_kwargs=nk)
    got = cv_fn(x_pred)

    with torch.inference_mode():
        out = cm(s_inputs, s, z, x_pred, feats, pred_dist, multiplicity=3)
    from boltz.model.layers.confidence_utils import compute_aggregated_metric

    tok_plddt = compute_aggregated_metric(out["plddt_logits"]) * 100.0
    a2t_idx = feats["atom_to_token"][0].argmax(dim=-1)
    atom_plddt = tok_plddt[:, a2t_idx]
    pocket_t = torch.as_tensor(indexer.pocket_heavy_idx, dtype=torch.long, device=dev)
    want = atom_plddt[:, pocket_t].mean(dim=-1)
    torch.testing.assert_close(got, want, atol=1e-3, rtol=1e-4)
