"""Denoiser variant registry and factory."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import torch
from torch import Tensor, nn

from tps_cofolding.models.boltz_extensions import (
    FrameAveragedScoreModel,
    FaMethod,
    apply_boltz_equivariant_patches,
)

logger = logging.getLogger(__name__)

# Default max frames per batched inner forward for se3-weighted-all (VRAM).
_DEFAULT_WEIGHTED_ALL_INNER_CHUNK = 32

DenoiserVariantName = Literal["vanilla", "fa", "equiformer", "ipa", "diffdock"]

_DENOISER_VARIANTS = frozenset({"vanilla", "fa", "equiformer", "ipa", "diffdock"})


def _validate_denoiser_variant(variant: Any) -> DenoiserVariantName:
    if not isinstance(variant, str) or not variant.strip():
        raise ValueError(f"denoiser variant must be a non-empty string, got {variant!r}")
    if variant not in _DENOISER_VARIANTS:
        raise ValueError(f"Unknown denoiser variant: {variant!r}")
    return variant  # type: ignore[return-value]


class ScoreModelLike(Protocol):
    """Matches ``DiffusionModule.forward`` signature."""

    def forward(
        self,
        s_inputs: Tensor,
        s_trunk: Tensor,
        r_noisy: Tensor,
        times: Tensor,
        feats: dict[str, Any],
        diffusion_conditioning: dict[str, Any],
        multiplicity: int = 1,
    ) -> Tensor: ...


@dataclass
class EquivariantBoltzPatches:
    """Optional patch flags for Boltz encoder layers (Tier 2 / 3)."""

    r_to_q: bool = False
    ref_pos_invariant: bool = False
    ref_pos_invariant_residual: bool = False


@dataclass
class IPADenoiserConfig:
    """Configuration for the AF2-IPA score model (tps_cofolding.models.ipa_denoiser).

    ``token_s`` / ``atom_s`` / window sizes are recovered from the loaded Boltz-2
    model and need not be specified here.
    """

    ipa_mode: str = "full"
    ipa_granularity: str = "atom"
    ipa_depth: int = 6
    ipa_heads: int = 8
    ipa_scalar_key_dim: int = 16
    ipa_scalar_value_dim: int = 16
    ipa_point_key_dim: int = 4
    ipa_point_value_dim: int = 4
    equivariant_frames: bool = True
    equivariant_readout: bool = True
    readout_hidden: int = 128
    ipa_block: str = "vendored"
    flash_c_hidden: int = 16
    flash_c_z: int = 128
    flash_z_factor_rank: int = 2
    flash_no_qk_points: int = 4
    flash_no_v_points: int = 4
    flash_use_flash_attn: bool = True
    flash_attn_dtype: str = "bf16"
    warmstart_scalar_from_boltz: bool = True
    sigma_data: float = 16.0


@dataclass
class DiffDockDenoiserConfig:
    """Configuration for the DiffDock score model (tps_cofolding.models.diffdock_denoiser).

    ``token_s`` / ``atom_s`` are recovered from the loaded Boltz-2 model and need
    not be specified here.
    """

    ns: int = 32
    nv: int = 8
    num_layers: int = 4
    sh_lmax: int = 2
    max_radius: float = 6.0
    max_neighbors: int = 32
    num_radial_basis: int = 32
    dropout: float = 0.0
    batch_norm: bool = True
    warmstart_scalar_from_boltz: bool = True
    sigma_data: float = 16.0
    dim_fourier: int = 256
    pair_bias_heads: int | None = None
    token_trans_bias_channels: int = 12


@dataclass
class DenoiserVariantConfig:
    """Configuration for ``build_score_model``."""

    variant: DenoiserVariantName = "vanilla"
    fa_method: FaMethod = "se3-weighted"
    wf_num_average: int = 1
    co_rotate_ref_pos: bool = False
    detach_frames: bool = False
    weighted_all_inner_chunk: int = _DEFAULT_WEIGHTED_ALL_INNER_CHUNK
    equivariant_boltz_patches: "EquivariantBoltzPatches | None" = None
    equiformer: "EquiformerDenoiserConfig | None" = None
    ipa: "IPADenoiserConfig | None" = None
    diffdock: "DiffDockDenoiserConfig | None" = None


@dataclass
class EquiformerDenoiserConfig:
    lmax: int = 2
    mmax: int = 2
    num_channels: int = 32
    num_layers: int = 4
    max_radius: float = 6.0
    max_neighbors: int = 64
    num_heads: int = 4
    attn_alpha_channels: int = 32
    attn_value_channels: int = 16
    ffn_hidden_channels: int = 64
    num_radial_basis: int = 32
    norm_type: str = "merge_layer_norm"
    warmstart_scalar_from_boltz: bool = True
    sigma_data: float = 16.0
    dim_fourier: int = 256
    conditioning_transition_layers: int = 2
    pair_bias_heads: int | None = None
    token_trans_bias_channels: int = 12



def apply_score_model_variant(
    boltz_model: Any,
    cfg: DenoiserVariantConfig | DenoiserVariantName | None,
    *,
    base_score_model: nn.Module | None = None,
) -> nn.Module:
    """Replace ``structure_module.score_model`` on a loaded Boltz2 module."""
    full_cfg = parse_denoiser_variant_config(cfg)
    variant = full_cfg.variant

    structure = boltz_model.structure_module
    if base_score_model is None:
        base_score_model = structure.score_model

    new_score = build_score_model(full_cfg, base_score_model, boltz_model=boltz_model)
    structure.score_model = new_score
    ebp = full_cfg.equivariant_boltz_patches
    if ebp is not None and boltz_model is not None:
        apply_boltz_equivariant_patches(
            boltz_model,
            r_to_q=ebp.r_to_q,
            ref_pos_invariant=ebp.ref_pos_invariant,
            ref_pos_invariant_residual=ebp.ref_pos_invariant_residual,
        )
    logger.info("Boltz score_model variant=%s (%s)", variant, type(new_score).__name__)
    return new_score


def build_score_model(
    cfg: DenoiserVariantConfig,
    base_score_model: nn.Module,
    *,
    boltz_model: Any = None,
) -> nn.Module:
    """Factory for denoiser score networks."""
    if cfg.variant == "vanilla":
        return base_score_model
    if cfg.variant == "fa":
        raise ValueError(
            "denoiser variant 'fa' was removed in the endpoint-only refactor. "
            "Use variant 'vanilla' (optionally with co_rotate_ref_pos) or migrate "
            "to equiformer/ipa/diffdock."
        )
    if cfg.variant == "equiformer":
        return _build_equiformer_score_model(
            cfg.equiformer or EquiformerDenoiserConfig(),
            base_score_model,
            boltz_model,
        )
    if cfg.variant == "ipa":
        return _build_ipa_score_model(
            cfg.ipa or IPADenoiserConfig(), base_score_model, boltz_model
        )
    if cfg.variant == "diffdock":
        return _build_diffdock_score_model(
            cfg.diffdock or DiffDockDenoiserConfig(), base_score_model, boltz_model
        )
    raise ValueError(f"Unknown denoiser variant: {cfg.variant!r}")


def _build_ipa_score_model(
    ipa_cfg: "IPADenoiserConfig",
    base_score_model: nn.Module,
    boltz_model: Any,
) -> nn.Module:
    """Build an :class:`IPADiffusionModule`, recovering dims from the loaded model.

    The IPA trunk is fresh, but ``single_conditioner`` may be warm-started from the
    Boltz teacher when ``warmstart_scalar_from_boltz`` is enabled.
    """
    import logging

    from tps_cofolding.models.ipa_denoiser import IPADiffusionModule, warmstart_scalar_from_boltz

    logger = logging.getLogger(__name__)

    if boltz_model is None:
        raise ValueError("IPA denoiser variant requires boltz_model for dim recovery.")
    structure = boltz_model.structure_module
    base = base_score_model
    token_s = int(structure.token_s)
    # atom_s from the encoder's atom->token projection (LinearNoBias(atom_s, 2*token_s)).
    atom_s = int(base.atom_attention_encoder.atom_to_token_trans[0].weight.shape[1])

    module = IPADiffusionModule(
        token_s=token_s,
        atom_s=atom_s,
        atoms_per_window_queries=int(base.atoms_per_window_queries),
        atoms_per_window_keys=int(base.atoms_per_window_keys),
        sigma_data=float(ipa_cfg.sigma_data or base.sigma_data),
        ipa_mode=ipa_cfg.ipa_mode,
        ipa_granularity=ipa_cfg.ipa_granularity,
        ipa_depth=ipa_cfg.ipa_depth,
        ipa_heads=ipa_cfg.ipa_heads,
        ipa_scalar_key_dim=ipa_cfg.ipa_scalar_key_dim,
        ipa_scalar_value_dim=ipa_cfg.ipa_scalar_value_dim,
        ipa_point_key_dim=ipa_cfg.ipa_point_key_dim,
        ipa_point_value_dim=ipa_cfg.ipa_point_value_dim,
        equivariant_frames=ipa_cfg.equivariant_frames,
        equivariant_readout=ipa_cfg.equivariant_readout,
        readout_hidden=ipa_cfg.readout_hidden,
        ipa_block=ipa_cfg.ipa_block,
        flash_c_hidden=ipa_cfg.flash_c_hidden,
        flash_c_z=ipa_cfg.flash_c_z,
        flash_z_factor_rank=ipa_cfg.flash_z_factor_rank,
        flash_no_qk_points=ipa_cfg.flash_no_qk_points,
        flash_no_v_points=ipa_cfg.flash_no_v_points,
        flash_use_flash_attn=ipa_cfg.flash_use_flash_attn,
        flash_attn_dtype=ipa_cfg.flash_attn_dtype,
    )
    if ipa_cfg.warmstart_scalar_from_boltz:
        names = warmstart_scalar_from_boltz(module, base_score_model)
        if names:
            logger.info("IPA warm-started: %s", names)
    ref = next(base.parameters())
    return module.to(device=ref.device, dtype=ref.dtype)


def _recover_token_trans_bias_channels(diffusion_conditioning: Any) -> int | None:
    """Infer ``token_trans_bias`` width from Boltz ``DiffusionConditioning``."""
    ttp = getattr(diffusion_conditioning, "token_trans_proj_z", None)
    if ttp is None or len(ttp) == 0:
        return None
    first_linear = ttp[0][1]
    return len(ttp) * int(first_linear.out_features)


def _apply_token_trans_bias_channel_recovery(
    cfg_channels: int,
    diffusion_conditioning: Any,
) -> int:
    if cfg_channels != 12:
        return cfg_channels
    recovered = _recover_token_trans_bias_channels(diffusion_conditioning)
    return recovered if recovered is not None else cfg_channels


def _build_equiformer_score_model(
    eq_cfg: "EquiformerDenoiserConfig",
    base_score_model: nn.Module,
    boltz_model: Any,
) -> nn.Module:
    """Build :class:`EquiformerDenoiser`, recovering trunk dims from Boltz-2."""
    from tps_cofolding.models.equiformer_denoiser import build_equiformer_denoiser

    if boltz_model is None:
        raise ValueError("Equiformer denoiser variant requires boltz_model for dim recovery.")
    structure = boltz_model.structure_module
    base = base_score_model
    token_s = int(structure.token_s)
    atom_s = int(base.atom_attention_encoder.atom_to_token_trans[0].weight.shape[1])

    dc = getattr(boltz_model, "diffusion_conditioning", None)
    if dc is not None:
        eq_cfg.token_trans_bias_channels = _apply_token_trans_bias_channel_recovery(
            eq_cfg.token_trans_bias_channels,
            dc,
        )

    module = build_equiformer_denoiser(
        eq_cfg,
        token_s=token_s,
        atom_s=atom_s,
        teacher_score_model=base_score_model,
    )
    ref = next(base.parameters())
    return module.to(device=ref.device, dtype=ref.dtype)


def _build_diffdock_score_model(
    diffdock_cfg: "DiffDockDenoiserConfig",
    base_score_model: nn.Module,
    boltz_model: Any,
) -> nn.Module:
    """Build a :class:`DiffDockDenoiser`, recovering dims from the loaded model.

    No weights are transferred wholesale from the Boltz-2 ``DiffusionModule`` --
    the DiffDock score model is a fresh equivariant architecture, optionally
    warm-started on its scalar channels from the teacher.  Required trunk-coupled
    dims (``token_s``, ``atom_s``) are read off the loaded model so the
    conditioning tensors line up.
    """
    from tps_cofolding.models.diffdock_denoiser import build_diffdock_denoiser

    if boltz_model is None:
        raise ValueError("DiffDock denoiser variant requires boltz_model for dim recovery.")
    structure = boltz_model.structure_module
    base = base_score_model
    token_s = int(structure.token_s)
    # atom_s from the encoder's atom->token projection (LinearNoBias(atom_s, 2*token_s)).
    atom_s = int(base.atom_attention_encoder.atom_to_token_trans[0].weight.shape[1])

    # Recover token_trans_bias_channels from the loaded Boltz model so the edge
    # pair projection layers are correctly sized without LazyLinear.
    dc = getattr(boltz_model, "diffusion_conditioning", None)
    if dc is not None:
        diffdock_cfg.token_trans_bias_channels = _apply_token_trans_bias_channel_recovery(
            diffdock_cfg.token_trans_bias_channels,
            dc,
        )

    module = build_diffdock_denoiser(
        diffdock_cfg,
        token_s=token_s,
        atom_s=atom_s,
        teacher_score_model=base_score_model,
    )
    ref = next(base.parameters())
    return module.to(device=ref.device, dtype=ref.dtype)


def parse_denoiser_variant_config(
    raw: str | dict[str, Any] | DenoiserVariantConfig | None,
) -> DenoiserVariantConfig:
    """Parse YAML / CLI config into :class:`DenoiserVariantConfig`."""
    if raw is None:
        return DenoiserVariantConfig()
    if isinstance(raw, DenoiserVariantConfig):
        return raw
    if isinstance(raw, str):
        return DenoiserVariantConfig(variant=_validate_denoiser_variant(raw))
    if isinstance(raw, dict):
        variant = _validate_denoiser_variant(
            raw.get("variant", raw.get("denoiser_variant", "vanilla"))
        )
        fa_method = raw.get("fa_method", "se3-weighted")
        wf_num_average = int(raw.get("wf_num_average", 1))
        co_rotate_ref_pos = bool(raw.get("co_rotate_ref_pos", False))
        detach_frames = bool(raw.get("detach_frames", False))
        weighted_all_inner_chunk = int(
            raw.get("weighted_all_inner_chunk", _DEFAULT_WEIGHTED_ALL_INNER_CHUNK)
        )
        ebp_raw = raw.get("equivariant_boltz_patches")
        ebp_cfg = None
        if ebp_raw:
            ebp_cfg = EquivariantBoltzPatches(**ebp_raw) if isinstance(ebp_raw, dict) else ebp_raw
        eq_raw = raw.get("equiformer")
        eq_cfg = None
        if eq_raw:
            eq_cfg = EquiformerDenoiserConfig(**eq_raw) if isinstance(eq_raw, dict) else eq_raw
        ipa_raw = raw.get("ipa")
        ipa_cfg = None
        if ipa_raw:
            ipa_cfg = IPADenoiserConfig(**ipa_raw) if isinstance(ipa_raw, dict) else ipa_raw
        diffdock_raw = raw.get("diffdock")
        diffdock_cfg = None
        if diffdock_raw:
            diffdock_cfg = (
                DiffDockDenoiserConfig(**diffdock_raw)
                if isinstance(diffdock_raw, dict)
                else diffdock_raw
            )
        return DenoiserVariantConfig(
            variant=variant,
            fa_method=fa_method,
            wf_num_average=wf_num_average,
            co_rotate_ref_pos=co_rotate_ref_pos,
            detach_frames=detach_frames,
            weighted_all_inner_chunk=weighted_all_inner_chunk,
            equivariant_boltz_patches=ebp_cfg,
            equiformer=eq_cfg,
            ipa=ipa_cfg,
            diffdock=diffdock_cfg,
        )
    raise TypeError(f"Cannot parse denoiser config from {type(raw)}")


def resolve_denoiser_variant(sys_cfg: dict[str, Any]) -> Any:
    """Resolve the denoiser-variant spec from a ``system`` config block.

    An explicit ``denoiser_variant`` wins; otherwise ``boltz_ipa_endpoint`` selects
    the AF2-IPA score model.  ``boltz_ipa_endpoint`` may be ``True`` (IPA defaults)
    or a dict of :class:`IPADenoiserConfig` fields.
    """
    explicit = sys_cfg.get("denoiser_variant")
    if explicit is not None:
        return explicit
    ipa = sys_cfg.get("boltz_ipa_endpoint")
    if not ipa:
        return None
    if ipa is True:
        ipa_args: dict[str, Any] = {}
    elif isinstance(ipa, dict):
        ipa_args = dict(ipa)
    else:
        raise ValueError(
            "boltz_ipa_endpoint must be true or a dict of IPA config fields, "
            f"got {type(ipa).__name__}"
        )
    return {"variant": "ipa", "ipa": ipa_args}
