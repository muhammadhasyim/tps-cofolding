"""Accelerated exact runner for Boltz-2 ``ConfidenceModule`` (pLDDT, pTM, ipTM, PDE, PAE).

Keeps the exact mathematical definitions of Boltz-2 Algorithm 31 while removing
redundant per-call work when scoring many coordinate frames against a frozen trunk:

1. **Frozen trunk precomputation**: ``s_inputs_norm``, ``s_norm + s_input_to_s``,
   ``z_norm + rel_pos + token_bonds + contact_conditioning + s_to_z + s_to_z_prod``,
   ``pred_distogram_prob``, ``prob_contact``, and all static chain/ligand/pad masks
   are computed once per trunk instead of on every batch or frame.
2. **Zero-copy distogram embedding**: replaces dense ``bmm(token_to_rep_atom, x_pred)``
   with a direct atom-index gather when ``token_to_rep_atom`` is one-hot, and replaces
   ``(d[..., None] > boundaries).sum(-1)`` with exact ``torch.bucketize(..., right=False)``.
3. **4-D flattened SDPA for ``TriangleAttention``**: avoids materializing the
   ``(B, N, H, N, N)`` attention matrix in HBM.
4. **Lazy head dispatch**: ``heads="plddt"`` skips PAE/PDE/pTM/ipTM completely, and
   ``heads="plddt_resolved"`` evaluates only ``plddt`` and ``resolved_logits``.
5. **Single-softmax, zero-sync ``ConfidenceHeads`` / ``compute_ptms`` / ``compute_frame_pred``**:
   shares one ``softmax(pae_logits)`` between PAE and pTM/ipTM, uses fused ``probs @ bounds``,
   computes ``z + z.transpose(1, 2)`` once, precomputes nonpolymer chain slices with
   ``cdist`` + ``topk(k=3)``, and replaces the ``C x C`` Python loop in ``compute_ptms``
   with one ``(B, N, N) @ (N, C)`` matmul.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import os
from typing import Any, Iterator, Mapping

import torch
import torch.nn.functional as F

__all__ = [
    "CachedConfidenceRunner",
    "is_boltz_confidence_module",
    "resolve_confidence_autocast_dtype",
]


def is_boltz_confidence_module(module: Any) -> bool:
    """True when ``module`` is a real Boltz-2 ``ConfidenceModule`` (not a test mock)."""
    return (
        module is not None
        and hasattr(module, "pairformer_stack")
        and hasattr(module, "confidence_heads")
        and hasattr(module, "dist_bin_pairwise_embed")
        and hasattr(module, "boundaries")
        and hasattr(module, "s_inputs_norm")
        and hasattr(module, "z_norm")
    )


def resolve_confidence_autocast_dtype(
    explicit: torch.dtype | str | None = None,
) -> torch.dtype | None:
    """Resolve optional autocast dtype (default ``None`` = exact fp32).

    Set ``TPS_CONFIDENCE_AUTOCAST_DTYPE=bf16`` (or pass ``torch.bfloat16``) to
    match Boltz-2's official ``bf16-mixed`` inference precision.
    """
    raw = explicit
    if raw is None:
        env = os.environ.get("TPS_CONFIDENCE_AUTOCAST_DTYPE", "").strip().lower()
        if not env or env in ("none", "off", "fp32", "float32"):
            return None
        raw = env
    if isinstance(raw, torch.dtype):
        return None if raw is torch.float32 else raw
    key = str(raw).strip().lower()
    if key in ("", "none", "off", "fp32", "float32"):
        return None
    if key in ("bf16", "bfloat16"):
        return torch.bfloat16
    if key in ("fp16", "float16", "half"):
        return torch.float16
    raise ValueError(f"Unsupported confidence autocast dtype: {raw!r}")


def _sdpa_triangle_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    biases: list[torch.Tensor],
) -> torch.Tensor:
    """Drop-in replacement for Boltz ``_attention`` using fused 4-D SDPA.

    Boltz pre-scales ``query`` by ``1 / sqrt(c_hidden)`` in ``_prep_qkv``, so
    we pass ``scale=1.0`` to ``F.scaled_dot_product_attention``.
    """
    bias = biases[0]
    for b in biases[1:]:
        bias = bias + b
    orig_shape = query.shape
    h, q_len, d = orig_shape[-3], orig_shape[-2], orig_shape[-1]
    k_len = key.shape[-2]
    lead = orig_shape[:-3]
    b_flat = 1
    for s in lead:
        b_flat *= int(s)
    q4 = query.reshape(b_flat, h, q_len, d)
    k4 = key.reshape(b_flat, h, k_len, d)
    v4 = value.reshape(b_flat, h, k_len, d)
    b4 = bias.expand(*lead, h, q_len, k_len).reshape(b_flat, h, q_len, k_len)
    if b4.dtype != q4.dtype:
        b4 = b4.to(dtype=q4.dtype)
    out4 = F.scaled_dot_product_attention(q4, k4, v4, attn_mask=b4, scale=1.0)
    return out4.reshape(orig_shape)


@contextmanager
def _scoped_sdpa_triangle_attention(enabled: bool) -> Iterator[None]:
    if not enabled:
        yield
        return
    from boltz.model.layers.triangular_attention import primitives as tri_prim  # noqa: PLC0415

    orig = tri_prim._attention
    tri_prim._attention = _sdpa_triangle_attention
    try:
        yield
    finally:
        tri_prim._attention = orig


@dataclass(frozen=True)
class _NonpolymerChainSlice:
    token_start: int
    atom_start: int
    num_atoms: int
    atom_indices: torch.Tensor  # (num_atoms,) long
    resolved_pair_inf: torch.Tensor  # (1, num_atoms, num_atoms) float32 with 0 / +inf


class CachedConfidenceRunner:
    """Precomputed-trunk fast evaluator wrapping a Boltz-2 ``ConfidenceModule``."""

    def __init__(
        self,
        confidence_module: Any,
        *,
        s_inputs: torch.Tensor,
        s: torch.Tensor,
        z: torch.Tensor,
        feats: Mapping[str, Any],
        pred_distogram_logits: torch.Tensor,
        use_sdpa: bool = True,
        autocast_dtype: torch.dtype | str | None = None,
        use_kernels: bool = False,
    ) -> None:
        from boltz.data import const  # noqa: PLC0415
        from boltz.model.layers.confidence_utils import tm_function  # noqa: PLC0415

        self.cm = confidence_module
        self.feats = feats
        self.use_sdpa = bool(use_sdpa)
        self.autocast_dtype = resolve_confidence_autocast_dtype(autocast_dtype)
        self.use_kernels = bool(use_kernels)
        self.token_level_confidence = bool(getattr(confidence_module, "token_level_confidence", True))
        self.return_latent_feats = bool(getattr(confidence_module, "return_latent_feats", False))

        with torch.inference_mode():
            # 1. Precompute frozen trunk projections (lines 156-188 of confidencev2.py).
            si = confidence_module.s_inputs_norm(s_inputs.detach())
            s_cur = s.detach()
            if not getattr(confidence_module, "no_update_s", False):
                s_cur = confidence_module.s_norm(s_cur)
            if getattr(confidence_module, "add_s_input_to_s", False):
                s_cur = s_cur + confidence_module.s_input_to_s(si)
            self.s_base = s_cur.contiguous()

            z_cur = confidence_module.z_norm(z.detach())
            if getattr(confidence_module, "add_z_input_to_z", False):
                z_cur = z_cur + confidence_module.rel_pos(feats)
                z_cur = z_cur + confidence_module.token_bonds(feats["token_bonds"].float())
                if getattr(confidence_module, "bond_type_feature", False):
                    z_cur = z_cur + confidence_module.token_bonds_type(feats["type_bonds"].long())
                z_cur = z_cur + confidence_module.contact_conditioning(feats)
            z_cur = (
                z_cur
                + confidence_module.s_to_z(si)[:, :, None, :]
                + confidence_module.s_to_z_transpose(si)[:, None, :, :]
            )
            if getattr(confidence_module, "add_s_to_z_prod", False):
                z_cur = z_cur + confidence_module.s_to_z_prod_out(
                    confidence_module.s_to_z_prod_in1(si)[:, :, None, :]
                    * confidence_module.s_to_z_prod_in2(si)[:, None, :, :]
                )
            self.z_base = z_cur.contiguous()

            dev = self.z_base.device
            self.device = dev

            # 2. One-hot token_to_rep_atom fast gather index.
            t2r = feats["token_to_rep_atom"].detach()
            self._t2r_fallback: torch.Tensor | None = None
            self.rep_atom_idx: torch.Tensor | None = None
            if t2r.dim() == 3 and int(t2r.shape[0]) == 1:
                t2r0 = t2r[0].float()
                row_sums = t2r0.sum(dim=-1)
                row_maxs = t2r0.max(dim=-1).values
                if bool(torch.allclose(row_sums, torch.ones_like(row_sums)) and torch.allclose(row_maxs, torch.ones_like(row_maxs))):
                    self.rep_atom_idx = t2r0.argmax(dim=-1).to(device=dev, dtype=torch.long)
            if self.rep_atom_idx is None:
                self._t2r_fallback = t2r.to(device=dev, dtype=torch.float32)

            # 3. Static token/pair/chain masks.
            tok_pad = feats["token_pad_mask"].detach().to(device=dev)
            self.token_pad_mask = tok_pad  # (1, N_tok)
            self.pair_mask = tok_pad[:, :, None] * tok_pad[:, None, :]  # (1, N_tok, N_tok)
            n_tok = int(tok_pad.shape[1])
            self.n_tok = n_tok

            asym_id = feats["asym_id"].detach().to(device=dev)
            self.asym_id = asym_id  # (1, N_tok)
            self.is_same_chain = asym_id.unsqueeze(-1) == asym_id.unsqueeze(-2)  # (1, N, N) bool
            self.is_different_chain = ~self.is_same_chain
            self.is_same_chain_f = self.is_same_chain.float()
            self.is_different_chain_f = self.is_different_chain.float()

            mol_type = feats["mol_type"].detach().to(device=dev)
            self.is_ligand_token = (mol_type == const.chain_type_ids["NONPOLYMER"]).float()
            self.is_protein_token = (mol_type == const.chain_type_ids["PROTEIN"]).float()

            # 4. Precomputed PDE contact weights from frozen pred_distogram_logits.
            dist_prob = F.softmax(pred_distogram_logits.detach().to(device=dev), dim=-1)
            prob_contact = dist_prob[..., :20].sum(dim=-1)  # (1, N, N)
            eye = torch.eye(n_tok, device=dev, dtype=tok_pad.dtype).unsqueeze(0)
            tok_pad_pair = tok_pad.unsqueeze(-1) * tok_pad.unsqueeze(-2) * (1.0 - eye)
            self.pde_pair_mask = (tok_pad_pair * prob_contact).contiguous()
            self.pde_pair_mask_sum = self.pde_pair_mask.sum(dim=(1, 2))
            self.pde_interface_pair_mask = (self.pde_pair_mask * self.is_different_chain_f).contiguous()
            self.pde_interface_pair_mask_sum = self.pde_interface_pair_mask.sum(dim=(1, 2)) + 1e-5

            # 5. Bin centers for pLDDT, PDE, PAE, and pTM expectation.
            heads = confidence_module.confidence_heads
            n_plddt = int(heads.to_plddt_logits.out_features)
            if not self.token_level_confidence:
                n_plddt //= int(heads.max_num_atoms_per_token)
            if getattr(heads, "use_separate_heads", False):
                n_pde = int(heads.to_pde_intra_logits.out_features)
                n_pae = int(heads.to_pae_intra_logits.out_features)
            else:
                n_pde = int(heads.to_pde_logits.out_features)
                n_pae = int(heads.to_pae_logits.out_features)

            def _bounds(n_bins: int, end: float) -> torch.Tensor:
                bw = end / n_bins
                return torch.arange(0.5 * bw, end, bw, device=dev, dtype=torch.float32)

            self.plddt_bounds = _bounds(n_plddt, 1.0)
            self.pde_bounds = _bounds(n_pde, 32.0)
            self.pae_bounds = _bounds(n_pae, 32.0)
            n_res = tok_pad.sum(dim=-1, keepdim=True)  # (1, 1)
            self.tm_bounds = tm_function(self.pae_bounds.unsqueeze(0), n_res).squeeze(0).to(dtype=torch.float32)

            # 6. Precomputed static masks for pTM, ipTM, ligand_ipTM, protein_ipTM, chain_pair_iptm.
            self.base_ptm_col = tok_pad[0]  # (N,)
            self.base_iptm_pair = self.is_different_chain_f[0] * tok_pad[0, None, :] * tok_pad[0, :, None]
            self.base_lig_iptm_pair = self.base_iptm_pair * (
                self.is_ligand_token[0, :, None] * self.is_protein_token[0, None, :]
                + self.is_protein_token[0, :, None] * self.is_ligand_token[0, None, :]
            )
            self.base_prot_iptm_pair = self.base_iptm_pair * (
                self.is_protein_token[0, :, None] * self.is_protein_token[0, None, :]
            )
            self.asym_ids_list: list[int] = [int(v) for v in torch.unique(asym_id[0]).detach().cpu().tolist()]
            chain_cols = [((asym_id[0] == cid).float() * tok_pad[0]) for cid in self.asym_ids_list]
            self.chain_onehot_T = torch.stack(chain_cols, dim=-1).contiguous()  # (N, C)
            self.chain_row_masks = torch.stack(chain_cols, dim=0).contiguous()  # (C, N)

            # 7. Precomputed static nonpolymer chain slices for compute_frame_pred (zero runtime syncs).
            self.frames_idx_true = (
                feats["frames_idx"].detach().to(device=dev).reshape(1, n_tok, 3)
            )
            atom_to_tok = feats["atom_to_token"].detach().to(device=dev, dtype=torch.float32)
            atom_pad = feats["atom_pad_mask"].detach().to(device=dev)
            asym_id_atom = torch.bmm(atom_to_tok, asym_id.unsqueeze(-1).float()).squeeze(-1)  # (1, N_atom)
            self.nonpolymer_slices: list[_NonpolymerChainSlice] = []
            tok_cursor = 0
            atom_cursor = 0
            for cid in self.asym_ids_list:
                m_tok = (asym_id[0] == cid) * tok_pad[0]
                m_atom = (asym_id_atom[0] == cid) * atom_pad[0]
                n_t = int(m_tok.sum().item())
                n_a = int(m_atom.sum().item())
                if (
                    tok_cursor < n_tok
                    and int(mol_type[0, tok_cursor].item()) == const.chain_type_ids["NONPOLYMER"]
                    and n_a >= 3
                ):
                    atom_bool = m_atom.bool()
                    atom_idx = torch.nonzero(atom_bool, as_tuple=False).squeeze(-1)
                    ap_c = atom_pad[0, atom_idx]
                    res_pair = 1.0 - (ap_c[None, :] * ap_c[:, None]).to(torch.float32)
                    res_pair = torch.where(res_pair == 1.0, torch.tensor(float("inf"), device=dev), res_pair)
                    self.nonpolymer_slices.append(
                        _NonpolymerChainSlice(
                            token_start=tok_cursor,
                            atom_start=atom_cursor,
                            num_atoms=n_a,
                            atom_indices=atom_idx,
                            resolved_pair_inf=res_pair.unsqueeze(0),
                        ),
                    )
                tok_cursor += n_t
                atom_cursor += n_a

            # 8. Atom-level pLDDT precomputations if token_level_confidence=False.
            self.atom_pad_mask = atom_pad
            self.atom_to_token_idx = atom_to_tok[0].argmax(dim=-1).to(device=dev, dtype=torch.long)
            if not self.token_level_confidence:
                max_a = int(heads.max_num_atoms_per_token)
                ar = torch.arange(max_a, device=dev).reshape(1, 1, -1)
                self._atom_sel_mask = (atom_to_tok.sum(1).unsqueeze(-1) > ar).squeeze(0)  # (N_tok, 23)
                self._atom_pad_tail = int(atom_pad.shape[1] - atom_pad.sum().item())
                atom_type = torch.bmm(atom_to_tok, mol_type.float().unsqueeze(-1)).squeeze(-1)
                self._is_ligand_atom = (atom_type == const.chain_type_ids["NONPOLYMER"]).float()
                self._atom_diff_chain = (asym_id_atom.unsqueeze(-1) != asym_id_atom.unsqueeze(-2)).float()

    def _compute_collinear_mask_fast(self, x_pred: torch.Tensor) -> torch.Tensor:
        """Zero-sync vectorized analogue of ``compute_frame_pred(..., inference=True)``."""
        from boltz.model.layers.confidence_utils import compute_collinear_mask  # noqa: PLC0415

        b = int(x_pred.shape[0])
        frames_idx = self.frames_idx_true.expand(b, -1, -1).clone()
        for sl in self.nonpolymer_slices:
            coords_c = x_pred[:, sl.atom_indices, :]  # (B, n_a, 3)
            dist_mat = torch.cdist(coords_c, coords_c)
            top3 = torch.topk(dist_mat + sl.resolved_pair_inf, k=3, dim=2, largest=False, sorted=True).indices
            frames = torch.stack((top3[:, :, 1], top3[:, :, 0], top3[:, :, 2]), dim=2) + sl.atom_start
            if sl.token_start + sl.num_atoms <= self.n_tok:
                frames_idx[:, sl.token_start : sl.token_start + sl.num_atoms, :] = frames

        batch_idx = torch.arange(b, device=x_pred.device)[:, None, None]
        frames_expanded = x_pred[batch_idx, frames_idx].reshape(-1, 3, 3)
        mask_col = compute_collinear_mask(
            frames_expanded[:, 1] - frames_expanded[:, 0],
            frames_expanded[:, 1] - frames_expanded[:, 2],
        ).reshape(b, self.n_tok)
        return mask_col * self.token_pad_mask

    def _compute_ptms_fast(
        self,
        tm_expected: torch.Tensor,
        x_pred: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[int, dict[int, torch.Tensor]]]:
        """Zero-sync vectorized analogue of ``compute_ptms`` sharing precomputed ``tm_expected``."""
        maski = self._compute_collinear_mask_fast(x_pred).to(dtype=tm_expected.dtype)  # (B, N)
        tok_pad = self.token_pad_mask.to(dtype=tm_expected.dtype)  # (1, N)
        row_gate = maski * tok_pad  # (B, N)

        col_sum_ptm = self.base_ptm_col.to(dtype=tm_expected.dtype)  # (N,)
        num_ptm = (tm_expected * col_sum_ptm[None, None, :]).sum(dim=-1) * row_gate
        den_ptm = row_gate * col_sum_ptm.sum() + 1e-5
        ptm = (num_ptm / den_ptm).max(dim=1).values

        def _masked_ptm(base_pair: torch.Tensor) -> torch.Tensor:
            bp = base_pair.to(dtype=tm_expected.dtype)  # (N, N)
            num = (tm_expected * bp.unsqueeze(0)).sum(dim=-1) * maski
            den = maski * bp.sum(dim=-1).unsqueeze(0) + 1e-5
            return (num / den).max(dim=1).values

        iptm = _masked_ptm(self.base_iptm_pair)
        ligand_iptm = _masked_ptm(self.base_lig_iptm_pair)
        protein_iptm = _masked_ptm(self.base_prot_iptm_pair)

        onehot_T = self.chain_onehot_T.to(dtype=tm_expected.dtype)  # (N, C)
        row_sums_by_c2 = torch.matmul(tm_expected, onehot_T)  # (B, N, C)
        c2_counts = onehot_T.sum(dim=0)  # (C,)
        chain_rows = self.chain_row_masks.to(dtype=tm_expected.dtype)  # (C, N)
        row_g = maski.unsqueeze(1) * chain_rows.unsqueeze(0)  # (B, C1, N)
        num_cc = row_g.unsqueeze(-1) * row_sums_by_c2.unsqueeze(1)  # (B, C1, N, C2)
        den_cc = row_g.unsqueeze(-1) * c2_counts.view(1, 1, 1, -1) + 1e-5
        mat_cc = (num_cc / den_cc).max(dim=2).values  # (B, C1, C2)

        chain_pair_iptm: dict[int, dict[int, torch.Tensor]] = {}
        for i1, cid1 in enumerate(self.asym_ids_list):
            inner: dict[int, torch.Tensor] = {}
            for i2, cid2 in enumerate(self.asym_ids_list):
                inner[cid2] = mat_cc[:, i2, i1]
            chain_pair_iptm[cid1] = inner

        return ptm, iptm, ligand_iptm, protein_iptm, chain_pair_iptm

    def _compute_complex_plddt_and_iplddt(
        self,
        plddt: torch.Tensor,
        x_pred: torch.Tensor,
        d: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ligand_weight = 20.0
        non_interface_weight = 1.0
        interface_weight = 10.0
        if self.token_level_confidence:
            tok_pad = self.token_pad_mask.to(dtype=plddt.dtype)
            complex_plddt = (plddt * tok_pad).sum(dim=-1) / tok_pad.sum(dim=-1)
            is_contact = (d < 8).to(dtype=plddt.dtype)
            is_lig = self.is_ligand_token.to(dtype=plddt.dtype)
            diff_c = self.is_different_chain_f.to(dtype=plddt.dtype)
            token_interface_mask = torch.max(
                is_contact * diff_c * (1.0 - is_lig).unsqueeze(-1),
                dim=-1,
            ).values
            token_non_interface_mask = (1.0 - token_interface_mask) * (1.0 - is_lig)
            iplddt_weight = (
                is_lig * ligand_weight
                + token_interface_mask * interface_weight
                + token_non_interface_mask * non_interface_weight
            )
            complex_iplddt = (plddt * tok_pad * iplddt_weight).sum(dim=-1) / (tok_pad * iplddt_weight).sum(dim=-1)
            return complex_plddt, complex_iplddt

        atom_pad = self.atom_pad_mask.to(dtype=plddt.dtype)
        complex_plddt = (plddt * atom_pad).sum(dim=-1) / atom_pad.sum(dim=-1)
        d_atom = torch.cdist(x_pred, x_pred)
        is_contact = (d_atom < 8).to(dtype=plddt.dtype)
        is_lig_a = self._is_ligand_atom.to(dtype=plddt.dtype)
        atom_interface_mask = torch.max(
            is_contact * self._atom_diff_chain.to(dtype=plddt.dtype) * (1.0 - is_lig_a).unsqueeze(-1),
            dim=-1,
        ).values
        atom_non_interface_mask = (1.0 - atom_interface_mask) * (1.0 - is_lig_a)
        iplddt_weight = (
            is_lig_a * ligand_weight
            + atom_interface_mask * interface_weight
            + atom_non_interface_mask * non_interface_weight
        )
        complex_iplddt = (plddt * atom_pad * iplddt_weight).sum(dim=-1) / (atom_pad * iplddt_weight).sum(dim=-1)
        return complex_plddt, complex_iplddt

    def _run_plddt_only(
        self,
        s_out: torch.Tensor,
        x_pred: torch.Tensor,
        d: torch.Tensor,
        *,
        include_resolved: bool = False,
    ) -> dict[str, torch.Tensor]:
        heads = self.cm.confidence_heads
        b, n, _ = s_out.shape
        plddt_logits = heads.to_plddt_logits(s_out)
        resolved_logits = heads.to_resolved_logits(s_out) if include_resolved else None
        if not self.token_level_confidence:
            plddt_logits = plddt_logits.reshape(b, n, heads.max_num_atoms_per_token, -1)
            plddt_logits = plddt_logits[:, self._atom_sel_mask]
            plddt_logits = F.pad(plddt_logits, (0, 0, 0, self._atom_pad_tail), value=0)
            if resolved_logits is not None:
                resolved_logits = resolved_logits.reshape(b, n, heads.max_num_atoms_per_token, 2)
                resolved_logits = resolved_logits[:, self._atom_sel_mask]
                resolved_logits = F.pad(resolved_logits, (0, 0, 0, self._atom_pad_tail), value=0)
        probs = F.softmax(plddt_logits, dim=-1)
        plddt = torch.matmul(probs, self.plddt_bounds.to(dtype=probs.dtype))
        complex_plddt, complex_iplddt = self._compute_complex_plddt_and_iplddt(plddt, x_pred, d)
        out: dict[str, torch.Tensor] = {
            "plddt_logits": plddt_logits,
            "plddt": plddt,
            "complex_plddt": complex_plddt,
            "complex_iplddt": complex_iplddt,
        }
        if resolved_logits is not None:
            out["resolved_logits"] = resolved_logits
        return out

    def _run_all_heads(
        self,
        s_out: torch.Tensor,
        z_out: torch.Tensor,
        x_pred: torch.Tensor,
        d: torch.Tensor,
    ) -> dict[str, Any]:
        heads = self.cm.confidence_heads
        b = int(s_out.shape[0])

        if getattr(heads, "use_separate_heads", False):
            same_f = self.is_same_chain_f.unsqueeze(-1).to(dtype=z_out.dtype)
            diff_f = self.is_different_chain_f.unsqueeze(-1).to(dtype=z_out.dtype)
            pae_logits = (
                heads.to_pae_inter_logits(z_out) * diff_f
                + heads.to_pae_intra_logits(z_out) * same_f
            )
            z_sym = z_out + z_out.transpose(1, 2)
            pde_logits = (
                heads.to_pde_inter_logits(z_sym) * diff_f
                + heads.to_pde_intra_logits(z_sym) * same_f
            )
        else:
            pae_logits = heads.to_pae_logits(z_out)
            pde_logits = heads.to_pde_logits(z_out + z_out.transpose(1, 2))

        resolved_logits = heads.to_resolved_logits(s_out)
        plddt_logits = heads.to_plddt_logits(s_out)

        if not self.token_level_confidence:
            n = int(s_out.shape[1])
            resolved_logits = resolved_logits.reshape(b, n, heads.max_num_atoms_per_token, 2)
            resolved_logits = resolved_logits[:, self._atom_sel_mask]
            resolved_logits = F.pad(resolved_logits, (0, 0, 0, self._atom_pad_tail), value=0)
            plddt_logits = plddt_logits.reshape(b, n, heads.max_num_atoms_per_token, -1)
            plddt_logits = plddt_logits[:, self._atom_sel_mask]
            plddt_logits = F.pad(plddt_logits, (0, 0, 0, self._atom_pad_tail), value=0)

        plddt_probs = F.softmax(plddt_logits, dim=-1)
        plddt = torch.matmul(plddt_probs, self.plddt_bounds.to(dtype=plddt_probs.dtype))
        complex_plddt, complex_iplddt = self._compute_complex_plddt_and_iplddt(plddt, x_pred, d)

        pde_probs = F.softmax(pde_logits, dim=-1)
        pde = torch.matmul(pde_probs, self.pde_bounds.to(dtype=pde_probs.dtype))
        pm = self.pde_pair_mask.to(dtype=pde.dtype)
        ipm = self.pde_interface_pair_mask.to(dtype=pde.dtype)
        complex_pde = (pde * pm).sum(dim=(1, 2)) / self.pde_pair_mask_sum.to(dtype=pde.dtype)
        complex_ipde = (pde * ipm).sum(dim=(1, 2)) / self.pde_interface_pair_mask_sum.to(dtype=pde.dtype)

        pae_probs = F.softmax(pae_logits, dim=-1)
        pae = torch.matmul(pae_probs, self.pae_bounds.to(dtype=pae_probs.dtype))
        tm_expected = torch.matmul(pae_probs, self.tm_bounds.to(dtype=pae_probs.dtype))

        out_dict: dict[str, Any] = {
            "pde_logits": pde_logits,
            "plddt_logits": plddt_logits,
            "resolved_logits": resolved_logits,
            "pde": pde,
            "plddt": plddt,
            "complex_plddt": complex_plddt,
            "complex_iplddt": complex_iplddt,
            "complex_pde": complex_pde,
            "complex_ipde": complex_ipde,
            "pae_logits": pae_logits,
            "pae": pae,
        }
        ptm, iptm, ligand_iptm, protein_iptm, pair_chains_iptm = self._compute_ptms_fast(
            tm_expected, x_pred,
        )
        out_dict["ptm"] = ptm
        out_dict["iptm"] = iptm
        out_dict["ligand_iptm"] = ligand_iptm
        out_dict["protein_iptm"] = protein_iptm
        out_dict["pair_chains_iptm"] = pair_chains_iptm
        confidence_score = 0.8 * complex_plddt + 0.2 * torch.where(
            torch.isclose(iptm, torch.zeros_like(iptm)),
            ptm,
            iptm,
        )
        out_dict["confidence_score"] = confidence_score
        return out_dict

    def __call__(
        self,
        x_pred: torch.Tensor,
        *,
        heads: str = "all",
    ) -> dict[str, Any]:
        """Run cached confidence prediction on ``x_pred`` of shape ``(B, N_atom, 3)``."""
        if x_pred.dim() == 4:
            b, m, n, _ = x_pred.shape
            x_pred = x_pred.reshape(b * m, n, -1)
        elif x_pred.dim() == 2:
            x_pred = x_pred.unsqueeze(0)
        b = int(x_pred.shape[0])
        x_pred = x_pred.detach().to(device=self.device, dtype=torch.float32)

        with torch.inference_mode():
            if self.rep_atom_idx is not None:
                x_repr = x_pred[:, self.rep_atom_idx, :]
            else:
                assert self._t2r_fallback is not None
                x_repr = torch.bmm(self._t2r_fallback.expand(b, -1, -1), x_pred)
            d = torch.cdist(x_repr, x_repr)
            dist_idx = torch.bucketize(d, self.cm.boundaries, right=False)
            z_in = self.z_base + self.cm.dist_bin_pairwise_embed(dist_idx)
            s_in = self.s_base.expand(b, -1, -1).contiguous()
            mask = self.token_pad_mask.expand(b, -1)
            pair_mask = self.pair_mask.expand(b, -1, -1)

            use_autocast = self.autocast_dtype is not None and self.device.type == "cuda"
            with (
                _scoped_sdpa_triangle_attention(self.use_sdpa),
                torch.amp.autocast("cuda", dtype=self.autocast_dtype, enabled=use_autocast),
            ):
                s_out, z_out = self.cm.pairformer_stack(
                    s_in, z_in, mask=mask, pair_mask=pair_mask, use_kernels=self.use_kernels,
                )

            out_dict: dict[str, Any] = {}
            if self.return_latent_feats:
                out_dict["s_conf"] = s_out
                out_dict["z_conf"] = z_out

            if heads == "plddt":
                out_dict.update(self._run_plddt_only(s_out, x_pred, d, include_resolved=False))
            elif heads == "plddt_resolved":
                out_dict.update(self._run_plddt_only(s_out, x_pred, d, include_resolved=True))
            elif heads == "all":
                out_dict.update(self._run_all_heads(s_out, z_out, x_pred, d))
            else:
                raise ValueError(f"heads must be 'all', 'plddt', or 'plddt_resolved'; got {heads!r}")
            return out_dict
