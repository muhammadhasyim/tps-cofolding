"""Per-trunk cache of the OF3p diffusion module's step-independent work.

OpenFold3's ``DiffusionModule.forward`` rebuilds, on every call, everything it
derives from the trunk: the conditioned pair representation (relpos concat,
LayerNorm, linear and two SwiGLU transitions over ``N_token^2`` pairs), the
pair-attention bias of each of the 24 token blocks, the atom single/pair
conditioning of the atom encoder, and the pair bias of each of the 3 + 3 atom
blocks. None of it depends on the noise level ``t`` or the coordinates, so for
a fixed trunk it is the same tensor on every one of the ``walkers x steps``
calls a TPS round makes. Boltz-2 computes the equivalent once per trunk
(``model.diffusion_conditioning`` in
:mod:`tps_cofolding.backends.boltz.boltz2_trunk`); this module does the same
for OF3p.

:class:`CachedOF3pDiffusion` builds those tensors once with OpenFold3's own
layer methods (``DiffusionConditioning.forward``,
``AttentionPairBias._prep_bias``, ``AtomAttentionEncoder.get_atom_reps``,
``CrossAttentionPairBias._prep_block_inputs``), keeps them as buffers, and
re-runs only the ``t``/``x``-dependent part of ``DiffusionModule.forward`` per
call. It shares the wrapped module's weights. Everything trunk-derived is kept
at sample width 1 and broadcast against the ``m`` walkers, exactly as
OpenFold3's own sampler lays the tensors out.

``openfold3`` is imported lazily so this module stays importable in
environments without it.
"""

from __future__ import annotations

import logging
from typing import Any

import torch
from torch import nn

logger = logging.getLogger(__name__)

__all__ = ["CachedOF3pDiffusion"]


class CachedOF3pDiffusion(nn.Module):
    """``DiffusionModule.forward`` with the trunk-only work computed once.

    Parameters
    ----------
    diffusion_module :
        OpenFold3 ``DiffusionModule`` (shared, not copied).
    conditioning :
        :class:`~tps_cofolding.backends.of3p.sampler_core.OF3pConditioning`
        with ``batch``, ``s_inputs``, ``s`` and ``z`` at sample width 1.

    Notes
    -----
    The cache is only valid for the exact conditioning tensors it was built
    from; :meth:`matches` checks object identity so a cloned or perturbed
    conditioning falls back to the uncached module instead of silently reusing
    stale biases. Built under ``no_grad`` in full float32 regardless of the
    caller's matmul precision.
    """

    def __init__(self, diffusion_module: nn.Module, conditioning: Any) -> None:
        super().__init__()
        from openfold3.core.utils.atom_attention_block_utils import (
            convert_single_rep_to_blocks,
        )
        from openfold3.core.utils.atomize_utils import (
            aggregate_atom_feat_to_tokens,
            broadcast_token_feat_to_atoms,
        )

        self._convert_single_rep_to_blocks = convert_single_rep_to_blocks
        self._aggregate_atom_feat_to_tokens = aggregate_atom_feat_to_tokens
        self.dm = diffusion_module

        batch = conditioning.batch
        self._src = (batch, conditioning.s_inputs, conditioning.s, conditioning.z)
        for name, tensor in (
            ("s_inputs", conditioning.s_inputs),
            ("s", conditioning.s),
            ("z", conditioning.z),
            ("batch.token_mask", batch["token_mask"]),
        ):
            if int(tensor.shape[1]) != 1:
                raise ValueError(
                    f"conditioning {name} must have sample width 1; got "
                    f"shape {tuple(tensor.shape)}",
                )

        dm = diffusion_module
        if dm.diffusion_transformer.use_cross_attention:
            raise ValueError("token diffusion transformer must not be blocked")
        for transformer in (dm.atom_attn_enc.atom_transformer,
                            dm.atom_attn_dec.atom_transformer):
            if not transformer.use_cross_attention:
                raise ValueError("atom transformers must use blocked attention")

        self.register_buffer("token_mask", batch["token_mask"], persistent=False)
        self.register_buffer("atom_mask", batch["atom_mask"], persistent=False)
        self.register_buffer(
            "atom_to_token_index", batch["atom_to_token_index"], persistent=False,
        )

        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            with torch.no_grad():
                self._build(batch, conditioning, broadcast_token_feat_to_atoms)
        finally:
            torch.set_float32_matmul_precision(previous)

        n_bytes = sum(b.numel() * b.element_size() for b in self.buffers())
        logger.info(
            "OF3p diffusion cache built: %d token blocks, %d+%d atom blocks, "
            "%.1f MB of buffers",
            len(dm.diffusion_transformer.blocks),
            len(dm.atom_attn_enc.atom_transformer.blocks),
            len(dm.atom_attn_dec.atom_transformer.blocks),
            n_bytes / 2**20,
        )

    # --- build --------------------------------------------------------------

    def _build(
        self,
        batch: dict[str, Any],
        conditioning: Any,
        broadcast_token_feat_to_atoms: Any,
    ) -> None:
        dm = self.dm
        dc = dm.diffusion_conditioning
        token_mask = self.token_mask
        atom_mask = self.atom_mask
        si_input, si_trunk = conditioning.s_inputs, conditioning.s

        # Conditioned pair representation. DiffusionConditioning.forward also
        # builds the t-dependent single branch; only its zij is kept.
        t_stub = token_mask.new_ones(token_mask.shape[:-1])
        _, zij = dc(
            batch=batch,
            t=t_stub,
            si_input=si_input,
            si_trunk=si_trunk,
            zij_trunk=conditioning.z,
            use_conditioning=True,
            chunk_size=None,
        )
        # The t-independent half of the single conditioning.
        si_base = dc.linear_s(dc.layer_norm_s(torch.cat([si_trunk, si_input], dim=-1)))
        self.register_buffer("si_base", si_base, persistent=False)

        # Token transformer: mask bias and pair bias per block.
        a_stub = zij.new_zeros((*token_mask.shape, 1))
        for i, block in enumerate(dm.diffusion_transformer.blocks):
            mask_bias, pair_bias = block.attention_pair_bias._prep_bias(
                a=a_stub, z=zij, mask=token_mask,
            )
            self.register_buffer(f"tok_mask_bias_{i}", mask_bias, persistent=False)
            self.register_buffer(f"tok_pair_bias_{i}", pair_bias, persistent=False)

        # Atom encoder conditioning. get_atom_reps with a dummy rl runs the
        # noisy-position embedder; its ql (the only x-dependent output) is
        # discarded and recomputed per call as cl + linear_r(rl).
        enc = dm.atom_attn_enc
        rl_stub = atom_mask.new_zeros((*atom_mask.shape, 3))
        _, cl, plm = enc.get_atom_reps(batch, rl_stub, si_trunk, zij)
        self.register_buffer("cl", cl, persistent=False)

        for prefix, transformer in (
            ("enc", enc.atom_transformer),
            ("dec", dm.atom_attn_dec.atom_transformer),
        ):
            z_ln = transformer.layer_norm_z(plm)
            shapes = set()
            for i, block in enumerate(transformer.blocks):
                cap = block.attention_pair_bias
                shapes.add((cap.n_query, cap.n_key))
                _, _, (mask_bias, pair_bias) = cap._prep_block_inputs(
                    a=cl, z=z_ln, mask=atom_mask,
                )
                self.register_buffer(
                    f"{prefix}_mask_bias_{i}", mask_bias, persistent=False,
                )
                self.register_buffer(
                    f"{prefix}_pair_bias_{i}", pair_bias, persistent=False,
                )
            if len(shapes) != 1:
                raise ValueError(f"{prefix} atom blocks disagree on n_query/n_key")
            n_query, n_key = shapes.pop()
            s_q, s_k, _ = self._convert_single_rep_to_blocks(
                ql=cl, n_query=n_query, n_key=n_key, atom_mask=atom_mask,
            )
            self.register_buffer(f"{prefix}_s_q", s_q, persistent=False)
            self.register_buffer(f"{prefix}_s_k", s_k, persistent=False)

        self._build_token_to_atom_index(batch, broadcast_token_feat_to_atoms)

    def _build_token_to_atom_index(
        self, batch: dict[str, Any], broadcast_token_feat_to_atoms: Any,
    ) -> None:
        """Replace the decoder's token->atom broadcast with a gather.

        ``broadcast_token_feat_to_atoms`` sizes its output with
        ``torch.max(...).int()`` and a tensor-valued ``repeat_interleave``: a
        host sync and a data-dependent shape on every call, which also splits
        a compiled graph. The mapping is fixed per trunk, so it is recovered
        here by broadcasting token ids through the original function; an index
        of ``N_token`` points at an appended zero row (atoms the original
        leaves at zero).
        """
        token_mask = self.token_mask
        n_token = int(token_mask.shape[-1])
        ids = torch.arange(
            1, n_token + 1, device=token_mask.device, dtype=torch.float32,
        ).reshape(1, 1, n_token, 1)
        probe = broadcast_token_feat_to_atoms(
            token_mask=token_mask,
            num_atoms_per_token=batch["num_atoms_per_token"],
            token_feat=ids,
            token_dim=-2,
        )
        n_atom = int(self.atom_mask.shape[-1])
        if tuple(probe.shape) != (1, 1, n_atom, 1):
            raise ValueError(
                f"token->atom broadcast produced shape {tuple(probe.shape)}; "
                f"expected (1, 1, {n_atom}, 1)",
            )
        index = probe.reshape(-1).round().long() - 1
        index = torch.where(index < 0, torch.full_like(index, n_token), index)
        self.register_buffer("token_to_atom_index", index, persistent=False)

    # --- identity -----------------------------------------------------------

    def matches(self, conditioning: Any) -> bool:
        """Whether ``conditioning`` is the one this cache was built from."""
        batch, s_inputs, s, z = self._src
        return (
            conditioning.batch is batch
            and conditioning.s_inputs is s_inputs
            and conditioning.s is s
            and conditioning.z is z
        )

    # --- per-call path ------------------------------------------------------

    def _token_to_atoms(self, token_feat: torch.Tensor) -> torch.Tensor:
        pad = token_feat.new_zeros((*token_feat.shape[:-2], 1, token_feat.shape[-1]))
        padded = torch.cat([token_feat, pad], dim=-2)
        return padded.index_select(-2, self.token_to_atom_index)

    def _token_stack(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        use_high_precision_attention: bool,
        _mask_trans: bool,
    ) -> torch.Tensor:
        """``DiffusionTransformer`` (token level) with cached pair biases."""
        mask = self.token_mask
        trans_mask = mask if _mask_trans else None
        for i, block in enumerate(self.dm.diffusion_transformer.blocks):
            apb = block.attention_pair_bias
            if apb.use_ada_layer_norm:
                a_ln = apb.layer_norm_a(a, s)
            else:
                a_ln = apb.layer_norm_a(a)
            biases = [
                getattr(self, f"tok_mask_bias_{i}"),
                getattr(self, f"tok_pair_bias_{i}"),
            ]
            out = apb.mha(
                q_x=a_ln,
                kv_x=a_ln,
                biases=biases,
                use_high_precision=use_high_precision_attention,
            )
            if apb.use_ada_layer_norm:
                out = apb.sigmoid(apb.linear_ada_out(s)) * out
            a = a + out
            a = a + block.conditioned_transition(a=a, s=s, mask=trans_mask)
        return a

    def _atom_stack(
        self,
        prefix: str,
        transformer: nn.Module,
        a: torch.Tensor,
        use_high_precision_attention: bool,
    ) -> torch.Tensor:
        """Blocked atom ``DiffusionTransformer`` with cached pair biases.

        ``s`` is the atom conditioning ``cl`` in both the encoder and the
        decoder, so its blocked form is cached too. ``_mask_trans`` is left at
        OpenFold3's default (True), as the encoder and decoder call it.
        """
        s = self.cl
        s_q = getattr(self, f"{prefix}_s_q")
        s_k = getattr(self, f"{prefix}_s_k")
        mask = self.atom_mask
        batch_dims = a.shape[:-2]
        for i, block in enumerate(transformer.blocks):
            cap = block.attention_pair_bias
            n_atom, n_dim = a.shape[-2:]
            a_q, a_k, _ = self._convert_single_rep_to_blocks(
                ql=a, n_query=cap.n_query, n_key=cap.n_key, atom_mask=mask,
            )
            if cap.use_ada_layer_norm:
                a_q = cap.layer_norm_a_q(a_q, s_q)
                a_k = cap.layer_norm_a_k(a_k, s_k)
            else:
                a_q = cap.layer_norm_a_q(a_q)
                a_k = cap.layer_norm_a_k(a_k)
            biases = [
                getattr(self, f"{prefix}_mask_bias_{i}"),
                getattr(self, f"{prefix}_pair_bias_{i}"),
            ]
            out = cap.mha(
                q_x=a_q,
                kv_x=a_k,
                biases=biases,
                use_high_precision=use_high_precision_attention,
            )
            out = out.reshape((*batch_dims, -1, n_dim))[..., :n_atom, :]
            if cap.use_ada_layer_norm:
                out = cap.sigmoid(cap.linear_ada_out(s)) * out
            a = a + out
            a = a + block.conditioned_transition(a=a, s=s, mask=mask)
        return a

    def forward(
        self,
        *,
        xl_noisy: torch.Tensor,
        t: torch.Tensor,
        use_high_precision_attention: bool = False,
        _mask_trans: bool = True,
    ) -> torch.Tensor:
        """Denoise ``xl_noisy`` ``[1, m, N_atom, 3]`` at noise level ``t``.

        ``t`` is ``[1, m]`` or ``[1, 1]`` (shared by every walker). Mirrors
        ``DiffusionModule.forward`` line for line apart from the cached terms.
        """
        dm = self.dm
        dc = dm.diffusion_conditioning
        token_mask = self.token_mask
        atom_mask = self.atom_mask

        # Single conditioning: the t-dependent half of DiffusionConditioning.
        n = 0.25 * torch.log(t / dc.sigma_data)
        n = dc.fourier_emb(n.unsqueeze(-1))
        si = self.si_base + dc.linear_n(dc.layer_norm_n(n)).unsqueeze(-2)
        for layer in dc.transition_s:
            si = si + layer(si, mask=token_mask, chunk_size=None)

        xl_noisy = xl_noisy * atom_mask[..., None]
        rl_noisy = xl_noisy / torch.sqrt(t[..., None, None] ** 2 + dm.sigma_data**2)

        # Atom attention encoder.
        enc = dm.atom_attn_enc
        ql = self.cl + enc.noisy_position_embedder.linear_r(rl_noisy)
        ql = self._atom_stack(
            "enc", enc.atom_transformer, ql, use_high_precision_attention,
        )
        ql = ql * atom_mask.unsqueeze(-1)
        ai = self._aggregate_atom_feat_to_tokens(
            token_mask, self.atom_to_token_index, atom_mask, enc.linear_q(ql), -2, "mean",
        )

        ai = ai + dm.linear_s(dm.layer_norm_s(si))
        ai = self._token_stack(ai, si, use_high_precision_attention, _mask_trans)
        ai = dm.layer_norm_a(ai)

        # Atom attention decoder.
        dec = dm.atom_attn_dec
        ql = ql + self._token_to_atoms(dec.linear_q_in(ai))
        ql = self._atom_stack(
            "dec", dec.atom_transformer, ql, use_high_precision_attention,
        )
        rl_update = dec.linear_q_out(dec.layer_norm(ql))

        xl_out = (
            dm.sigma_data**2
            / (dm.sigma_data**2 + t[..., None, None] ** 2)
            * xl_noisy
            + dm.sigma_data
            * t[..., None, None]
            / torch.sqrt(dm.sigma_data**2 + t[..., None, None] ** 2)
            * rl_update
        )
        return xl_out
