"""LoRA adapters for Boltz-2 trunk and diffusion score model."""

from __future__ import annotations

import dataclasses
import logging
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

logger = logging.getLogger(__name__)

DEFAULT_DENOISER_LORA_EXCLUDE: tuple[str, ...] = (
    "atom_feat_to_atom_pos_update",
    "r_to_q_trans",
)

# Pairformer + conditioning path (ImmuneFold-style trunk scope). Excludes the
# diffusion score network and auxiliary prediction heads.
_BOLTZ_TRUNK_LORA_SUBMODULE_NAMES: tuple[str, ...] = (
    "input_embedder",
    "s_init",
    "z_init_1",
    "z_init_2",
    "rel_pos",
    "token_bonds",
    "token_bonds_type",
    "contact_conditioning",
    "s_recycle",
    "s_norm",
    "z_recycle",
    "z_norm",
    "template_module",
    "msa_module",
    "pairformer_module",
    "diffusion_conditioning",
)


@dataclasses.dataclass
class LoRAConfig:
    """Configuration for LoRA injection on one Boltz submodule tree."""

    enabled: bool = False
    rank: int = 16
    alpha: float = 16.0
    dropout: float = 0.0
    exclude_name_substrings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "rank": self.rank,
            "alpha": self.alpha,
            "dropout": self.dropout,
            "exclude_name_substrings": list(self.exclude_name_substrings),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> LoRAConfig:
        if not raw:
            return cls()
        exclude = raw.get("exclude_name_substrings", ())
        return cls(
            enabled=bool(raw.get("enabled", False)),
            rank=int(raw.get("rank", 16)),
            alpha=float(raw.get("alpha", 16.0)),
            dropout=float(raw.get("dropout", 0.0)),
            exclude_name_substrings=tuple(str(x) for x in exclude),
        )


@dataclasses.dataclass
class BoltzLoRASettings:
    """Resolved LoRA settings for trunk and/or denoiser."""

    denoiser: LoRAConfig | None = None
    trunk: LoRAConfig | None = None

    @property
    def any_enabled(self) -> bool:
        return bool(
            (self.denoiser is not None and self.denoiser.enabled)
            or (self.trunk is not None and self.trunk.enabled)
        )

    def to_checkpoint_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.denoiser is not None and self.denoiser.enabled:
            out["denoiser"] = self.denoiser.to_dict()
        if self.trunk is not None and self.trunk.enabled:
            out["trunk"] = self.trunk.to_dict()
        return out

    @classmethod
    def from_bm_cfg(cls, bm_cfg: dict[str, Any] | None) -> BoltzLoRASettings:
        if not bm_cfg:
            return cls()
        alpha = float(bm_cfg.get("lora_alpha", 16.0))
        dropout = float(bm_cfg.get("lora_dropout", 0.0))
        denoiser = None
        trunk = None
        if bool(bm_cfg.get("lora_boltz_denoiser", False)):
            denoiser = LoRAConfig(
                enabled=True,
                rank=int(bm_cfg.get("lora_rank", 16)),
                alpha=alpha,
                dropout=dropout,
                exclude_name_substrings=DEFAULT_DENOISER_LORA_EXCLUDE,
            )
        if bool(bm_cfg.get("lora_boltz_trunk", False)):
            trunk_rank = bm_cfg.get("lora_trunk_rank", bm_cfg.get("lora_rank", 8))
            trunk = LoRAConfig(
                enabled=True,
                rank=int(trunk_rank),
                alpha=alpha,
                dropout=dropout,
            )
        return cls(denoiser=denoiser, trunk=trunk)

    @classmethod
    def from_checkpoint_dict(cls, raw: dict[str, Any] | None) -> BoltzLoRASettings:
        if not raw:
            return cls()
        if "denoiser" in raw or "trunk" in raw:
            denoiser_raw = raw.get("denoiser")
            trunk_raw = raw.get("trunk")
            denoiser = LoRAConfig.from_dict(denoiser_raw) if denoiser_raw else None
            trunk = LoRAConfig.from_dict(trunk_raw) if trunk_raw else None
            if denoiser is not None and not denoiser.enabled:
                denoiser = None
            if trunk is not None and not trunk.enabled:
                trunk = None
            return cls(denoiser=denoiser, trunk=trunk)
        if raw.get("enabled"):
            return cls(denoiser=LoRAConfig.from_dict(raw))
        return cls()


@dataclasses.dataclass
class LoRAApplyReport:
    n_replaced: int
    n_skipped: int
    replaced_names: list[str]


class LoRALinear(nn.Module):
    """Low-rank adapter wrapper around a frozen ``nn.Linear``."""

    def __init__(
        self,
        linear: nn.Linear,
        *,
        rank: int,
        alpha: float,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        self.linear = linear
        self.rank = rank
        self.scaling = alpha / rank
        self.in_features = linear.in_features
        self.out_features = linear.out_features

        self.lora_A = nn.Parameter(
            torch.empty(linear.in_features, rank, device=linear.weight.device, dtype=linear.weight.dtype)
        )
        self.lora_B = nn.Parameter(
            torch.empty(rank, linear.out_features, device=linear.weight.device, dtype=linear.weight.dtype)
        )
        if dropout > 0.0:
            self.lora_dropout = nn.Dropout(p=dropout)
        else:
            self.lora_dropout = nn.Identity()

        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)
        nn.init.zeros_(self.lora_B)

        self.linear.weight.requires_grad_(False)
        if self.linear.bias is not None:
            self.linear.bias.requires_grad_(False)

    @property
    def weight(self) -> torch.Tensor:
        return self.linear.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.linear.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = F.linear(x, self.linear.weight, self.linear.bias)
        lora_out = self.lora_dropout(x) @ self.lora_A @ self.lora_B
        return result + lora_out * self.scaling


def _name_excluded(qualified_name: str, exclude: tuple[str, ...]) -> bool:
    return any(sub in qualified_name for sub in exclude)


def apply_lora_to_module(
    root: nn.Module,
    cfg: LoRAConfig,
    *,
    scope_label: str,
) -> LoRAApplyReport:
    """Replace eligible ``nn.Linear`` layers under *root* with :class:`LoRALinear`."""
    if not cfg.enabled:
        return LoRAApplyReport(n_replaced=0, n_skipped=0, replaced_names=[])

    replaced_names: list[str] = []
    n_skipped = 0

    def _replace_in(parent: nn.Module, prefix: str) -> None:
        nonlocal n_skipped
        for name, child in list(parent.named_children()):
            qname = f"{prefix}.{name}" if prefix else name
            if isinstance(child, LoRALinear):
                continue
            if isinstance(child, nn.Linear):
                if _name_excluded(qname, cfg.exclude_name_substrings):
                    n_skipped += 1
                    continue
                setattr(
                    parent,
                    name,
                    LoRALinear(
                        child,
                        rank=cfg.rank,
                        alpha=cfg.alpha,
                        dropout=cfg.dropout,
                    ),
                )
                replaced_names.append(qname)
                continue
            if isinstance(child, nn.Sequential):
                for idx, seq_child in enumerate(child):
                    seq_qname = f"{qname}.{idx}"
                    if isinstance(seq_child, nn.Linear):
                        if _name_excluded(seq_qname, cfg.exclude_name_substrings):
                            n_skipped += 1
                            continue
                        child[idx] = LoRALinear(
                            seq_child,
                            rank=cfg.rank,
                            alpha=cfg.alpha,
                            dropout=cfg.dropout,
                        )
                        replaced_names.append(seq_qname)
                    elif len(list(seq_child.children())) > 0:
                        _replace_in(seq_child, seq_qname)
                continue
            _replace_in(child, qname)

    _replace_in(root, "")
    freeze_lora_module_base(root)

    report = LoRAApplyReport(
        n_replaced=len(replaced_names),
        n_skipped=n_skipped,
        replaced_names=replaced_names,
    )
    logger.info(
        "Applied LoRA to %s: replaced=%d skipped=%d rank=%d alpha=%.3g",
        scope_label,
        report.n_replaced,
        report.n_skipped,
        cfg.rank,
        cfg.alpha,
    )
    return report


def apply_lora_to_score_model(score_model: nn.Module, cfg: LoRAConfig) -> LoRAApplyReport:
    """Replace eligible ``nn.Linear`` layers in *score_model* with :class:`LoRALinear`."""
    effective = cfg
    if cfg.enabled:
        exclude = tuple(
            dict.fromkeys((*cfg.exclude_name_substrings, *DEFAULT_DENOISER_LORA_EXCLUDE))
        )
        effective = dataclasses.replace(cfg, exclude_name_substrings=exclude)
    report = apply_lora_to_module(score_model, effective, scope_label="score_model")
    if cfg.enabled and report.n_replaced == 0:
        raise ValueError("LoRA enabled for score_model but no nn.Linear layers were wrapped.")
    return report


def freeze_lora_module_base(module: nn.Module) -> None:
    """Freeze every parameter except LoRA adapters under *module*."""
    for p in module.parameters():
        p.requires_grad_(False)
    for p in lora_parameters(module):
        p.requires_grad_(True)


def freeze_score_model_base(score_model: nn.Module) -> None:
    """Freeze every parameter except LoRA adapters in *score_model*."""
    freeze_lora_module_base(score_model)


def lora_parameters(module: nn.Module) -> list[nn.Parameter]:
    """Return trainable LoRA adapter parameters under *module*."""
    params: list[nn.Parameter] = []
    seen: set[int] = set()
    for sub in module.modules():
        if isinstance(sub, LoRALinear):
            for p in (sub.lora_A, sub.lora_B):
                pid = id(p)
                if pid not in seen:
                    seen.add(pid)
                    params.append(p)
    return params


def module_has_lora(module: nn.Module) -> bool:
    """True when *module* contains at least one :class:`LoRALinear`."""
    return any(isinstance(m, LoRALinear) for m in module.modules())


def score_model_has_lora(score_model: nn.Module) -> bool:
    return module_has_lora(score_model)


def get_score_model(boltz_model: Any) -> nn.Module | None:
    """Resolve ``structure_module.score_model`` from a Boltz2 module."""
    structure = getattr(boltz_model, "structure_module", None)
    if structure is None:
        return None
    return getattr(structure, "score_model", None)


def get_trunk_submodules(boltz_model: Any) -> list[tuple[str, nn.Module]]:
    """Return named trunk submodules eligible for LoRA."""
    out: list[tuple[str, nn.Module]] = []
    for name in _BOLTZ_TRUNK_LORA_SUBMODULE_NAMES:
        sub = getattr(boltz_model, name, None)
        if sub is not None:
            out.append((name, sub))
    return out


def trunk_lora_parameters(boltz_model: Any) -> list[nn.Parameter]:
    """Collect LoRA params from all trunk submodules."""
    params: list[nn.Parameter] = []
    seen: set[int] = set()
    for _name, sub in get_trunk_submodules(boltz_model):
        for p in lora_parameters(sub):
            pid = id(p)
            if pid not in seen:
                seen.add(pid)
                params.append(p)
    return params


def apply_lora_to_trunk(boltz_model: Any, cfg: LoRAConfig) -> LoRAApplyReport:
    """Apply LoRA to Boltz-2 trunk submodules (pairformer, MSA, embedder, ...)."""
    if not cfg.enabled:
        return LoRAApplyReport(n_replaced=0, n_skipped=0, replaced_names=[])

    total = LoRAApplyReport(n_replaced=0, n_skipped=0, replaced_names=[])
    for name, sub in get_trunk_submodules(boltz_model):
        if module_has_lora(sub):
            freeze_lora_module_base(sub)
            continue
        report = apply_lora_to_module(sub, cfg, scope_label=name)
        total.n_replaced += report.n_replaced
        total.n_skipped += report.n_skipped
        total.replaced_names.extend(f"{name}.{n}" for n in report.replaced_names)

    if total.n_replaced == 0:
        raise ValueError("lora_boltz_trunk=True but no nn.Linear layers were wrapped in trunk.")
    logger.info(
        "Boltz trunk LoRA total: replaced=%d skipped=%d",
        total.n_replaced,
        total.n_skipped,
    )
    return total


def freeze_boltz_trunk_for_lora(boltz_model: Any) -> None:
    """Freeze trunk submodules, leaving only LoRA adapter weights trainable."""
    for _name, sub in get_trunk_submodules(boltz_model):
        if module_has_lora(sub):
            freeze_lora_module_base(sub)
        else:
            for p in sub.parameters():
                p.requires_grad_(False)


def maybe_apply_boltz2_lora(
    boltz_model: Any,
    bm_cfg: dict[str, Any] | None,
    *,
    sys_cfg: dict[str, Any] | None = None,
) -> BoltzLoRASettings | None:
    """Apply trunk and/or denoiser LoRA from bridge-matching YAML flags."""
    settings = BoltzLoRASettings.from_bm_cfg(bm_cfg)
    if not settings.any_enabled:
        return None

    if sys_cfg is not None and bool(sys_cfg.get("boltz_compile", False)):
        raise ValueError(
            "Boltz LoRA training is incompatible with boltz_compile=True; "
            "disable boltz_compile for LoRA training."
        )

    if settings.trunk is not None:
        apply_lora_to_trunk(boltz_model, settings.trunk)

    if settings.denoiser is not None:
        score_model = get_score_model(boltz_model)
        if score_model is None:
            raise ValueError(
                "lora_boltz_denoiser=True requires boltz_model.structure_module.score_model."
            )
        if score_model_has_lora(score_model):
            logger.info("score_model already has LoRA wrappers; skipping re-apply.")
            freeze_score_model_base(score_model)
        else:
            apply_lora_to_score_model(score_model, settings.denoiser)

    return settings


def maybe_apply_boltz2_denoiser_lora(
    boltz_model: Any,
    bm_cfg: dict[str, Any] | None,
    *,
    sys_cfg: dict[str, Any] | None = None,
) -> LoRAConfig | None:
    """Backward-compatible wrapper; prefer :func:`maybe_apply_boltz2_lora`."""
    settings = maybe_apply_boltz2_lora(boltz_model, bm_cfg, sys_cfg=sys_cfg)
    if settings is None or settings.denoiser is None:
        return None
    return settings.denoiser


def maybe_reapply_lora_from_checkpoint(
    boltz_model: Any,
    lora_config: dict[str, Any] | None,
) -> BoltzLoRASettings | None:
    """Re-wrap trunk/score_model with LoRA before loading a checkpoint state dict."""
    settings = BoltzLoRASettings.from_checkpoint_dict(lora_config)
    if not settings.any_enabled:
        return None

    if settings.trunk is not None:
        subs = get_trunk_submodules(boltz_model)
        if subs and not any(module_has_lora(sub) for _n, sub in subs):
            apply_lora_to_trunk(boltz_model, settings.trunk)
        else:
            freeze_boltz_trunk_for_lora(boltz_model)

    if settings.denoiser is not None:
        score_model = get_score_model(boltz_model)
        if score_model is None:
            raise ValueError("Cannot reapply denoiser LoRA: boltz_model has no score_model.")
        if not score_model_has_lora(score_model):
            apply_lora_to_score_model(score_model, settings.denoiser)
        else:
            freeze_score_model_base(score_model)

    return settings


def lora_config_from_trainer_cfg(cfg: Any) -> dict[str, Any] | None:
    """Build checkpoint metadata dict from a trainer config dataclass."""
    settings = BoltzLoRASettings(
        denoiser=LoRAConfig(
            enabled=True,
            rank=int(getattr(cfg, "lora_rank", 16)),
            alpha=float(getattr(cfg, "lora_alpha", 16.0)),
            dropout=float(getattr(cfg, "lora_dropout", 0.0)),
            exclude_name_substrings=DEFAULT_DENOISER_LORA_EXCLUDE,
        )
        if getattr(cfg, "lora_boltz_denoiser", False)
        else None,
        trunk=LoRAConfig(
            enabled=True,
            rank=int(getattr(cfg, "lora_trunk_rank", getattr(cfg, "lora_rank", 8))),
            alpha=float(getattr(cfg, "lora_alpha", 16.0)),
            dropout=float(getattr(cfg, "lora_dropout", 0.0)),
        )
        if getattr(cfg, "lora_boltz_trunk", False)
        else None,
    )
    if not settings.any_enabled:
        return None
    return settings.to_checkpoint_dict()


def load_boltz_model_state_dict(
    boltz_model: nn.Module,
    state_dict: dict[str, torch.Tensor],
    *,
    strict: bool = False,
) -> tuple[list[str], list[str]]:
    """Load Boltz weights, remapping plain Linear keys onto LoRA wrappers when needed.

    Keys with shape mismatches are skipped so phase handoffs can tolerate
    architecture or topology drift between checkpoint and live model.
    """
    model_sd = boltz_model.state_dict()
    remapped = dict(state_dict)
    if any(isinstance(m, LoRALinear) for m in boltz_model.modules()):
        for name, module in boltz_model.named_modules():
            if not isinstance(module, LoRALinear):
                continue
            for base_suffix, target_suffix in (
                (".weight", ".linear.weight"),
                (".bias", ".linear.bias"),
            ):
                base_key = f"{name}{base_suffix}"
                target_key = f"{name}{target_suffix}"
                if base_key in remapped and target_key in model_sd:
                    remapped[target_key] = remapped.pop(base_key)

    filtered: dict[str, torch.Tensor] = {}
    skipped_unknown: list[str] = []
    skipped_shape: list[str] = []
    for k, v in remapped.items():
        if k not in model_sd:
            skipped_unknown.append(k)
        elif v.shape != model_sd[k].shape:
            skipped_shape.append(
                f"{k} (checkpoint {tuple(v.shape)} vs model {tuple(model_sd[k].shape)})"
            )
        else:
            filtered[k] = v

    if skipped_unknown:
        logger.warning(
            "load_boltz_model_state_dict: %d checkpoint keys not present in model "
            "and skipped: %s%s",
            len(skipped_unknown),
            ", ".join(skipped_unknown[:10]),
            " ..." if len(skipped_unknown) > 10 else "",
        )
    if skipped_shape:
        logger.warning(
            "load_boltz_model_state_dict: %d checkpoint keys skipped due to shape "
            "mismatch: %s%s",
            len(skipped_shape),
            "; ".join(skipped_shape[:10]),
            " ..." if len(skipped_shape) > 10 else "",
        )

    missing, unexpected = boltz_model.load_state_dict(filtered, strict=strict)
    if missing:
        logger.warning(
            "load_boltz_model_state_dict: %d model keys had no checkpoint value "
            "(left at initialization): %s%s",
            len(missing),
            ", ".join(missing[:10]),
            " ..." if len(missing) > 10 else "",
        )
    if unexpected:
        logger.warning(
            "load_boltz_model_state_dict: %d unexpected keys in filtered state "
            "dict: %s%s",
            len(unexpected),
            ", ".join(unexpected[:10]),
            " ..." if len(unexpected) > 10 else "",
        )
    return missing, unexpected
