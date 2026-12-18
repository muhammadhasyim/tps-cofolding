"""Runtime GPU acceleration for Boltz-2 ``AtomDiffusion`` / ``DiffusionModule``.

Eliminates redundant ``repeat_interleave(multiplicity, 0)`` HBM copies across all
30 denoiser transformer layers, evaluates walker-identical ``(t_hat, s_trunk,
s_inputs, c)`` conditioning projections at batch ``1`` with native broadcast,
replaces dense ``(B, N_atom, N_tok)`` FP32 ``atom_to_token`` ``bmm`` calls with
1-D integer gather/scatter, and dispatches fused 4-D / 5-D
``F.scaled_dot_product_attention`` in the active inference dtype (BF16).

Designed to trace as a single graph with zero Dynamo graph breaks under
``torch.compile(..., mode="reduce-overhead")``.
"""

from __future__ import annotations

import math
import os
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = [
    "AcceleratedPreconditionedDenoiser",
    "boltz_diffusion_accel_enabled",
    "boltz_diffusion_sdpa_enabled",
    "prepare_accelerated_forward_kwargs",
]


def _env_flag(name: str, *, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    return default


def boltz_diffusion_accel_enabled() -> bool:
    """Whether ``DiffusionModule`` broadcast + sparse gather/scatter acceleration is active."""
    return _env_flag("TPS_BOLTZ_DIFFUSION_ACCEL", default=True)


def boltz_diffusion_sdpa_enabled() -> bool:
    """Whether ``AttentionPairBias`` uses fused ``F.scaled_dot_product_attention`` in active dtype."""
    return _env_flag("TPS_BOLTZ_DIFFUSION_SDPA", default=True)


def is_boltz2_diffusion_module(score_model: Any) -> bool:
    """Return True when ``score_model`` is a Boltz-2 ``DiffusionModule`` instance."""
    return (
        score_model is not None
        and score_model.__class__.__name__ == "DiffusionModule"
        and all(
            hasattr(score_model, attr)
            for attr in (
                "single_conditioner",
                "atom_attention_encoder",
                "s_to_a_linear",
                "token_transformer",
                "a_norm",
                "atom_attention_decoder",
            )
        )
    )


@torch.no_grad()
def prepare_accelerated_forward_kwargs(
    score_model: Any,
    forward_kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Precompute static sparse ``atom_to_token`` and pair-attention biases once per session.

    All returned extra entries are plain ``torch.Tensor`` values stored inside shallow
    copies of ``feats`` and ``diffusion_conditioning`` so ``torch._dynamo`` compiles
    them as static graph inputs without Python dict cache lookups.
    """
    if not is_boltz2_diffusion_module(score_model):
        return forward_kwargs
    feats_orig = forward_kwargs.get("feats")
    dc_orig = forward_kwargs.get("diffusion_conditioning")
    if not isinstance(feats_orig, dict) or not isinstance(dc_orig, dict):
        return forward_kwargs
    if "atom_to_token" not in feats_orig or "token_pad_mask" not in feats_orig:
        return forward_kwargs

    feats = dict(feats_orig)
    dc = dict(dc_orig)

    # 1. Sparse 1-D token->atom index + deterministic padded gather-reduce table for atom->token.
    # Avoids CUDA index_add_ atomicAdd so torch.use_deterministic_algorithms(True) (checkpoint.exact=True)
    # runs deterministically at full speed.
    a2t = feats["atom_to_token"]  # [1, M, N]
    a2t_f = a2t[0].float()  # [M, N]
    n_tok_n = int(a2t_f.shape[1])
    atom_row_sum = a2t_f.sum(dim=-1)  # [M]
    valid_atom = (atom_row_sum > 0.5).to(dtype=torch.float32).view(1, -1, 1).contiguous()
    token_idx = a2t_f.argmax(dim=-1).to(dtype=torch.long).contiguous()
    a2t_cpu = a2t_f.detach().cpu()
    inv_cnt_cpu = 1.0 / (a2t_cpu.sum(dim=0) + 1e-6)  # [N]
    nnz_per_tok = (a2t_cpu != 0.0).sum(dim=0)
    k_max = max(1, int(nnz_per_tok.max().item()) if n_tok_n > 0 else 1)
    gather_idx_cpu = torch.zeros((n_tok_n, k_max), dtype=torch.long)
    gather_w_cpu = torch.zeros((1, n_tok_n, k_max, 1), dtype=torch.float32)
    for t_i in range(n_tok_n):
        atoms_of_t = torch.nonzero(a2t_cpu[:, t_i] != 0.0, as_tuple=False).view(-1)
        c_t = int(atoms_of_t.numel())
        if c_t > 0:
            gather_idx_cpu[t_i, :c_t] = atoms_of_t
            gather_w_cpu[0, t_i, :c_t, 0] = a2t_cpu[atoms_of_t, t_i] * float(inv_cnt_cpu[t_i].item())
    feats["_tps_atom_to_token_idx"] = token_idx
    feats["_tps_atom_valid"] = valid_atom
    feats["_tps_tok_gather_flat_idx"] = gather_idx_cpu.reshape(-1).to(device=a2t.device).contiguous()
    feats["_tps_tok_gather_weight"] = gather_w_cpu.to(device=a2t.device).contiguous()

    # 2. Precompute static token-level pair-bias + key-padding mask: [1, L_tok, H_tok, N, N].
    tok_trans = score_model.token_transformer
    tok_mask = feats["token_pad_mask"].float()  # [1, N]
    tok_bias_raw = dc["token_trans_bias"].float()  # [1, N, N, L_tok * H_tok]
    b0, n_tok, m_tok, d_tot = tok_bias_raw.shape
    n_tok_layers = len(tok_trans.layers)
    tok_bias_layered = tok_bias_raw.view(b0, n_tok, m_tok, n_tok_layers, d_tot // n_tok_layers)
    tok_attn_biases: list[Tensor] = []
    for idx, layer in enumerate(tok_trans.layers):
        attn_mod = layer.pair_bias_attn
        proj = attn_mod.proj_z(tok_bias_layered[:, :, :, idx])  # [1, H, N, N]
        key_pad = (1.0 - tok_mask[:, None, None, :]) * (-float(attn_mod.inf))
        tok_attn_biases.append((proj + key_pad).contiguous())
    dc["_tps_token_attn_bias"] = torch.stack(tok_attn_biases, dim=1).contiguous()  # [1, L_tok, H, N, N]

    # 3. Precompute static windowed atom-encoder and atom-decoder attention biases: [1, L, NW, H, W, K].
    atom_mask = feats["atom_pad_mask"].bool().float()  # [1, M]
    to_keys = dc["to_keys"]
    for bias_key, out_key, atom_tr in (
        ("atom_enc_bias", "_tps_atom_enc_attn_bias", score_model.atom_attention_encoder.atom_encoder),
        ("atom_dec_bias", "_tps_atom_dec_attn_bias", score_model.atom_attention_decoder.atom_decoder),
    ):
        w_q = int(atom_tr.attn_window_queries)
        w_k = int(atom_tr.attn_window_keys)
        nw = int(atom_mask.shape[1]) // w_q
        key_mask = to_keys(atom_mask.unsqueeze(-1)).squeeze(-1).view(1, nw, w_k)  # [1, NW, K]
        raw_ab = dc[bias_key].float().view(1, nw, w_q, w_k, -1)
        n_layers = len(atom_tr.diffusion_transformer.layers)
        ab_layered = raw_ab.view(1, nw, w_q, w_k, n_layers, raw_ab.shape[-1] // n_layers)
        layer_biases: list[Tensor] = []
        for idx, layer in enumerate(atom_tr.diffusion_transformer.layers):
            attn_mod = layer.pair_bias_attn
            # proj_z rearranges "b ... h -> b h ..."; apply per window on [NW, W, K, H] -> [1, NW, H, W, K]
            proj_w = attn_mod.proj_z(ab_layered[0, :, :, :, idx]).unsqueeze(0)  # [1, NW, H, W, K]
            k_pad = (1.0 - key_mask[:, :, None, None, :]) * (-float(attn_mod.inf))
            layer_biases.append((proj_w + k_pad).contiguous())
        dc[out_key] = torch.stack(layer_biases, dim=1).contiguous()  # [1, L, NW, H, W, K]

    out = dict(forward_kwargs)
    out["feats"] = feats
    out["diffusion_conditioning"] = dc
    return out


def _pair_bias_attention_4d(
    attn_mod: Any,
    s: Tensor,
    k_in: Tensor,
    attn_bias: Tensor,
    *,
    use_sdpa: bool,
) -> Tensor:
    """Token-level ``AttentionPairBias`` with broadcast ``(1, H, N, N)`` precomputed bias."""
    b_sz, seq_q, _ = s.shape
    seq_k = k_in.shape[1]
    h = int(attn_mod.num_heads)
    d = int(attn_mod.head_dim)

    q = attn_mod.proj_q(s).view(b_sz, seq_q, h, d).transpose(1, 2)  # [B, H, N, D]
    k = attn_mod.proj_k(k_in).view(b_sz, seq_k, h, d).transpose(1, 2)  # [B, H, N, D]
    v = attn_mod.proj_v(k_in).view(b_sz, seq_k, h, d).transpose(1, 2)  # [B, H, N, D]
    g = attn_mod.proj_g(s).sigmoid()

    if use_sdpa:
        mask_cast = attn_bias.to(dtype=q.dtype)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask_cast)
    else:
        scale = 1.0 / math.sqrt(d)
        with torch.autocast("cuda", enabled=False):
            scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * scale + attn_bias.float()
            probs = torch.softmax(scores, dim=-1)
            o = torch.matmul(probs, v.float()).to(dtype=v.dtype)

    o_flat = o.transpose(1, 2).reshape(b_sz, seq_q, int(attn_mod.c_s))
    return attn_mod.proj_o(g * o_flat)


def _pair_bias_attention_5d_windowed(
    attn_mod: Any,
    s: Tensor,
    k_in: Tensor,
    attn_bias: Tensor,
    *,
    use_sdpa: bool,
) -> Tensor:
    """Windowed atom ``AttentionPairBias`` on ``(B, NW, W, C)`` with ``(1, NW, H, W, K)`` bias."""
    b_sz, nw, w_q, _ = s.shape
    w_k = k_in.shape[2]
    h = int(attn_mod.num_heads)
    d = int(attn_mod.head_dim)

    q = attn_mod.proj_q(s).view(b_sz, nw, w_q, h, d).transpose(2, 3)  # [B, NW, H, W, D]
    k = attn_mod.proj_k(k_in).view(b_sz, nw, w_k, h, d).transpose(2, 3)  # [B, NW, H, K, D]
    v = attn_mod.proj_v(k_in).view(b_sz, nw, w_k, h, d).transpose(2, 3)  # [B, NW, H, K, D]
    g = attn_mod.proj_g(s).sigmoid()

    if use_sdpa:
        mask_cast = attn_bias.to(dtype=q.dtype)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask_cast)
    else:
        scale = 1.0 / math.sqrt(d)
        with torch.autocast("cuda", enabled=False):
            scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * scale + attn_bias.float()
            probs = torch.softmax(scores, dim=-1)
            o = torch.matmul(probs, v.float()).to(dtype=v.dtype)

    o_flat = o.transpose(2, 3).reshape(b_sz, nw, w_q, int(attn_mod.c_s))
    return attn_mod.proj_o(g * o_flat)


def _run_atom_transformer_broadcast(
    atom_tr: Any,
    q: Tensor,
    c_1: Tensor,
    precomputed_attn_bias: Tensor,
    to_keys: Any,
    *,
    use_sdpa: bool,
) -> Tensor:
    """Execute ``AtomTransformer`` keeping ``c_1`` at batch ``1`` and ``attn_bias`` unexpanded."""
    w_q = int(atom_tr.attn_window_queries)
    w_k = int(atom_tr.attn_window_keys)
    b_sz, n_atoms, d_s = q.shape
    nw = n_atoms // w_q

    a = q.view(b_sz, nw, w_q, d_s)
    s_cond = c_1.view(1, nw, w_q, -1)  # [1, NW, W, D_cond] broadcasts across all AdaLN/gate ops

    for idx, layer in enumerate(atom_tr.diffusion_transformer.layers):
        b = layer.adaln(a, s_cond)  # [B, NW, W, D]
        k_in = to_keys(b.reshape(b_sz, nw * w_q, d_s)).view(b_sz, nw, w_k, d_s)
        b = _pair_bias_attention_5d_windowed(
            layer.pair_bias_attn,
            b,
            k_in,
            precomputed_attn_bias[:, idx],  # [1, NW, H, W, K]
            use_sdpa=use_sdpa,
        )
        b = layer.output_projection(s_cond) * b
        a = a + b
        a = a + layer.transition(a, s_cond)
        a = layer.post_lnorm(a)

    return a.reshape(b_sz, nw * w_q, d_s)


class AcceleratedPreconditionedDenoiser(nn.Module):
    """Drop-in wrapper for ``AtomDiffusion.preconditioned_network_forward``."""

    def __init__(self, diffusion: Any, *, use_sdpa: bool = True) -> None:
        super().__init__()
        self.diffusion = diffusion
        self.use_sdpa = bool(use_sdpa)

    def forward(
        self,
        noised_atom_coords: Tensor,
        sigma: Tensor | float,
        network_condition_kwargs: dict[str, Any],
        *,
        uniform_sigma: bool = False,
    ) -> Tensor:
        diff = self.diffusion
        sm = diff.score_model
        batch = int(noised_atom_coords.shape[0])
        device = noised_atom_coords.device

        if isinstance(sigma, (int, float)):
            sigma_1 = torch.full((1,), float(sigma), device=device, dtype=noised_atom_coords.dtype)
            padded_sigma = sigma_1.view(1, 1, 1)
            times_cond = diff.c_noise(sigma_1)
            cond_batch_one = True
        else:
            padded_sigma = sigma.view(batch, 1, 1)
            if uniform_sigma:
                s1 = sigma[:1]
                times_cond = diff.c_noise(s1)
                cond_batch_one = True
            else:
                times_cond = diff.c_noise(sigma)
                cond_batch_one = batch == 1

        r_noisy = diff.c_in(padded_sigma) * noised_atom_coords

        s_inputs = network_condition_kwargs["s_inputs"]
        s_trunk = network_condition_kwargs["s_trunk"]
        feats = network_condition_kwargs["feats"]
        dc = network_condition_kwargs["diffusion_conditioning"]

        if cond_batch_one:
            s_cond, _ = sm.single_conditioner(times_cond, s_trunk, s_inputs)  # [1, N_tok, 2*ts]
        else:
            s_cond, _ = sm.single_conditioner(
                times_cond,
                s_trunk.repeat_interleave(batch, 0),
                s_inputs.repeat_interleave(batch, 0),
            )

        # --- AtomAttentionEncoder (broadcast q_init & c_1 + sparse atom->token) ---
        enc = sm.atom_attention_encoder
        q_init = dc["q"].float()  # [1, M, atom_s]
        c_1 = dc["c"].float()  # [1, M, atom_s]
        to_keys = dc["to_keys"]

        q = q_init + enc.r_to_q_trans(r_noisy)  # [B, M, atom_s] via broadcast
        q = _run_atom_transformer_broadcast(
            enc.atom_encoder,
            q,
            c_1,
            dc["_tps_atom_enc_attn_bias"],
            to_keys,
            use_sdpa=self.use_sdpa,
        )

        token_idx = feats["_tps_atom_to_token_idx"]
        valid_atom = feats["_tps_atom_valid"]
        tok_gather_idx = feats["_tps_tok_gather_flat_idx"]
        tok_gather_w = feats["_tps_tok_gather_weight"]  # [1, N_tok, K_max, 1]
        n_tok = int(tok_gather_w.shape[1])
        k_max = int(tok_gather_w.shape[2])

        with torch.autocast("cuda", enabled=False):
            q_to_a = enc.atom_to_token_trans(q).float() * valid_atom  # [B, M, 2*ts]
            gathered = q_to_a.index_select(1, tok_gather_idx).view(
                batch, n_tok, k_max, q_to_a.shape[-1],
            )
            a = (gathered * tok_gather_w).sum(dim=2).to(dtype=q.dtype)

        # --- Token DiffusionTransformer (broadcast s_cond + precomputed pair bias) ---
        a = a + sm.s_to_a_linear(s_cond)
        tok_biases = dc["_tps_token_attn_bias"]  # [1, L_tok, H, N, N]
        for idx, layer in enumerate(sm.token_transformer.layers):
            b = layer.adaln(a, s_cond)
            b = _pair_bias_attention_4d(
                layer.pair_bias_attn,
                b,
                b,
                tok_biases[:, idx],
                use_sdpa=self.use_sdpa,
            )
            b = layer.output_projection(s_cond) * b
            a = a + b
            a = a + layer.transition(a, s_cond)
            a = layer.post_lnorm(a)
        a = sm.a_norm(a)

        # --- AtomAttentionDecoder (sparse token->atom gather + broadcast c_1) ---
        dec = sm.atom_attention_decoder
        with torch.autocast("cuda", enabled=False):
            a_to_q_tok = dec.a_to_q_trans(a.float())  # [B, N_tok, atom_s]
            a_to_q = a_to_q_tok.index_select(1, token_idx) * valid_atom
        q = q + a_to_q.to(dtype=q.dtype)

        q = _run_atom_transformer_broadcast(
            dec.atom_decoder,
            q,
            c_1,
            dc["_tps_atom_dec_attn_bias"],
            to_keys,
            use_sdpa=self.use_sdpa,
        )
        r_update = dec.atom_feat_to_atom_pos_update(q)

        return (
            diff.c_skip(padded_sigma) * noised_atom_coords
            + diff.c_out(padded_sigma) * r_update
        )
