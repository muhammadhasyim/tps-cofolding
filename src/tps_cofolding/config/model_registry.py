"""Registry of cofolding / perturbation-as-model ids for the TPS matrix.

Ready models (Phase 1) share the Boltz-2 chassis with a pre-trunk perturbation.
Non-ready models (DeCAF, Protenix, OF3p) fail fast at launch until their
score-tempering kernels and session loaders are wired.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tps_cofolding.paths import repo_root

__all__ = [
    "ModelSpec",
    "READY_MODEL_IDS",
    "all_model_ids",
    "default_confornet_ckpt",
    "ensure_default_confornet_ckpt",
    "get_model",
    "pf0708_confornet_ckpt",
    "require_ready_model",
]


@dataclass(frozen=True)
class ModelSpec:
    """One entry in the perturbation-as-model axis."""

    model_id: str
    backend: str
    conditioning_id: str
    ready: bool
    description: str
    confornet_ckpt: Path | None = None
    allow_confornet_identity: bool = False
    pixi_env: str = "default"

    def launch_kwargs(self) -> dict[str, Any]:
        """Kwargs for ``build_live_boltz_score_tempering_kernel`` / study CLI."""
        out: dict[str, Any] = {"model_id": self.model_id}
        if self.confornet_ckpt is not None:
            out["confornet_ckpt"] = str(self.confornet_ckpt)
        if self.allow_confornet_identity:
            out["allow_confornet_identity"] = True
        return out


def pf0708_confornet_ckpt(index: int = 0) -> Path:
    """PF0708 seed-0 step-20 diversity checkpoint after the outputs inventory move.

    The diversity objective trains a pair: ``confornet_0`` steers OpenFold3 to the outward-facing state of PF0708
    and ``confornet_1`` to the inward-facing state, so a two-state prediction needs both networks.
    """
    return (
        repo_root()
        / "outputs"
        / "campaigns"
        / "membrane"
        / "membrane_paper_colabfold_dist"
        / "PF0708"
        / "diversity"
        / "membrane"
        / "PF0708"
        / "seed_0"
        / f"PF0708_step_20_confornet_{index}.pt"
    )


def default_confornet_ckpt() -> Path:
    """Default channel-affine checkpoint for the ConforNetPhi Boltz chassis."""
    return repo_root() / "cache" / "confornet_phi" / "default_affine_c128.pt"


def ensure_default_confornet_ckpt(*, channels: int = 128) -> Path:
    """Write a mild non-identity channel affine if the default ckpt is missing.

    ``weight = 0.95``, ``bias = 0`` — enough that trunk ``z`` changes vs vanilla
    while remaining numerically stable for score-tempering.
    """
    path = default_confornet_ckpt()
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    import torch

    state = {
        "weight": torch.full((int(channels),), 0.95, dtype=torch.float32),
        "bias": torch.zeros(int(channels), dtype=torch.float32),
    }
    torch.save(state, path)
    return path


def _build_registry() -> dict[str, ModelSpec]:
    confornet_ckpt = default_confornet_ckpt()
    return {
        "boltz2": ModelSpec(
            model_id="boltz2",
            backend="boltz2",
            conditioning_id="full_msa",
            ready=True,
            description="Vanilla Boltz-2 (full MSA)",
            pixi_env="default",
        ),
        "shallow_msa_8": ModelSpec(
            model_id="shallow_msa_8",
            backend="boltz2",
            conditioning_id="shallow_msa_8",
            ready=True,
            description="Boltz-2 with MSA depth capped at 8 rows (pre-trunk)",
            pixi_env="default",
        ),
        "afsample3_p0.2": ModelSpec(
            model_id="afsample3_p0.2",
            backend="boltz2",
            conditioning_id="afsample3_p0.2_s0",
            ready=True,
            description="Boltz-2 with AFsample3-style MSA column masking p=0.2",
            pixi_env="default",
        ),
        "confornet_phi": ModelSpec(
            model_id="confornet_phi",
            backend="boltz2",
            conditioning_id="confornet_phi",
            ready=True,
            description="Boltz-2 with ConforNet channel affine on z (pre-Pairformer)",
            confornet_ckpt=confornet_ckpt,
            pixi_env="default",
        ),
        "decaf": ModelSpec(
            model_id="decaf",
            backend="decaf_boltz1",
            conditioning_id="full_msa",
            ready=True,
            description="DeCAF-Boltz1 score-tempering (pixi -e decaf)",
            pixi_env="decaf",
        ),
        "protenix": ModelSpec(
            model_id="protenix",
            backend="protenix",
            conditioning_id="full_msa",
            ready=True,
            description="Protenix score-tempering (pixi -e protenix; JSON input)",
            pixi_env="protenix",
        ),
        "of3p": ModelSpec(
            model_id="of3p",
            backend="of3p",
            conditioning_id="full_msa",
            ready=True,
            description="OF3p score-tempering (pixi -e of3p; query JSON)",
            pixi_env="of3p",
        ),
        "of3p_confornet_tm0287v2": ModelSpec(
            model_id="of3p_confornet_tm0287v2",
            backend="of3p",
            conditioning_id="of3p_confornet_tm0287v2",
            ready=True,
            description=(
                "OF3p with the real trained ConforNets affine "
                "(TM_0287v2 -> 6QV1_B outward-open transfer), full W (128x128) + b "
                "on the pair channel before the Pairformer"
            ),
            confornet_ckpt=(
                repo_root()
                / "third_party"
                / "confornets"
                / "repo"
                / "toy_assets"
                / "toy_benchmark"
                / "confornet"
                / "TM_0287v2_6QV1_B.pt"
            ),
            pixi_env="of3p",
        ),
        "of3p_confornet_pf0708": ModelSpec(
            model_id="of3p_confornet_pf0708",
            backend="of3p",
            conditioning_id="of3p_confornet_pf0708",
            ready=True,
            description=(
                "OF3p with the PF0708 ConforNet affine "
                "(seed_0 step-20 balanced-diversity checkpoint), full W "
                "(128x128) + b on the pair channel before the Pairformer"
            ),
            confornet_ckpt=pf0708_confornet_ckpt(),
            pixi_env="of3p",
        ),
        "of3p_confornet_pf0708_1": ModelSpec(
            model_id="of3p_confornet_pf0708_1",
            backend="of3p",
            conditioning_id="of3p_confornet_pf0708_1",
            ready=True,
            description=(
                "OF3p with the second network of the PF0708 ConforNet pair (seed_0 step-20 confornet_1, "
                "the inward-facing steer); full W (128x128) + b on the pair channel before the Pairformer"
            ),
            confornet_ckpt=pf0708_confornet_ckpt(1),
            pixi_env="of3p",
        ),
    }


MODEL_REGISTRY: dict[str, ModelSpec] = _build_registry()
READY_MODEL_IDS: tuple[str, ...] = tuple(
    mid for mid, spec in MODEL_REGISTRY.items() if spec.ready
)


def all_model_ids() -> tuple[str, ...]:
    return tuple(MODEL_REGISTRY.keys())


def get_model(model_id: str) -> ModelSpec:
    key = str(model_id).strip().lower()
    if key not in MODEL_REGISTRY:
        raise KeyError(
            f"unknown model_id={model_id!r}; known={list(MODEL_REGISTRY)}"
        )
    return MODEL_REGISTRY[key]


def require_ready_model(model_id: str) -> ModelSpec:
    """Return a ready model or raise with a clear Phase-2 message."""
    spec = get_model(model_id)
    if not spec.ready:
        raise RuntimeError(
            f"model_id={model_id!r} is registered but not ready for TPS-OPES-PT "
            f"launch ({spec.description}). Use one of {list(READY_MODEL_IDS)}."
        )
    if spec.model_id == "confornet_phi":
        ensure_default_confornet_ckpt()
        return ModelSpec(
            model_id=spec.model_id,
            backend=spec.backend,
            conditioning_id=spec.conditioning_id,
            ready=spec.ready,
            description=spec.description,
            confornet_ckpt=ensure_default_confornet_ckpt(),
            allow_confornet_identity=False,
            pixi_env=spec.pixi_env,
        )
    return spec
