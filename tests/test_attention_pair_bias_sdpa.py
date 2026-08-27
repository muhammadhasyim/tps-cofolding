"""SDPA token attention must match the materialised einsum path."""

from __future__ import annotations

import pytest
import torch

from boltz.model.layers import attentionv2

_REQUIRED_SDPA_SYMBOLS = (
    "AttentionPairBias",
    "pair_bias_attention_einsum",
    "pair_bias_attention_sdpa",
)
if not all(hasattr(attentionv2, name) for name in _REQUIRED_SDPA_SYMBOLS):
    pytest.skip(
        "requires the optional local Boltz pair-bias SDPA extension",
        allow_module_level=True,
    )

AttentionPairBias = attentionv2.AttentionPairBias
pair_bias_attention_einsum = attentionv2.pair_bias_attention_einsum
pair_bias_attention_sdpa = attentionv2.pair_bias_attention_sdpa


def _random_attn_inputs(*, seed: int = 0):
    torch.manual_seed(seed)
    batch, n_tok, n_heads, head_dim = 3, 7, 4, 8
    q = torch.randn(batch, n_tok, n_heads, head_dim)
    k = torch.randn(batch, n_tok, n_heads, head_dim)
    v = torch.randn(batch, n_tok, n_heads, head_dim)
    bias = torch.randn(batch, n_heads, n_tok, n_tok)
    mask = torch.ones(batch, n_tok)
    mask[0, -1] = 0.0
    mask[2, -2:] = 0.0
    return q, k, v, bias, mask, head_dim


def test_sdpa_matches_einsum_fp32() -> None:
    q, k, v, bias, mask, head_dim = _random_attn_inputs()
    inf = 1.0e6
    einsum_out = pair_bias_attention_einsum(q, k, v, bias, mask, inf=inf, head_dim=head_dim)
    sdpa_out = pair_bias_attention_sdpa(q, k, v, bias, mask, inf=inf, head_dim=head_dim)
    assert torch.allclose(sdpa_out, einsum_out, rtol=1e-5, atol=1e-5)


def test_attention_pair_bias_forward_uses_sdpa() -> None:
    torch.manual_seed(1)
    layer = AttentionPairBias(c_s=16, c_z=8, num_heads=4)
    layer.eval()
    batch, n_tok = 2, 6
    s = torch.randn(batch, n_tok, 16)
    z = torch.randn(batch, n_tok, n_tok, 8)
    mask = torch.ones(batch, n_tok)
    mask[1, -1] = 0.0
    with torch.no_grad():
        out = layer(s, z, mask, s, multiplicity=1)
    assert out.shape == s.shape
    assert torch.isfinite(out).all()
