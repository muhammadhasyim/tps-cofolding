"""DeCAF-Boltz1 eval session builder (checkpoint + trunk + sampler core)."""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tps_cofolding.backends.base import CofoldBackendCapability
from tps_cofolding.backends.decaf.boltz1_trunk import boltz1_trunk_to_network_kwargs
from tps_cofolding.backends.decaf.kernel import DeCAFEvalSession
from tps_cofolding.backends.decaf.sampler_core import DeCAFConditioning, DeCAFSamplerCore
from tps_cofolding.paths import repo_root

logger = logging.getLogger(__name__)

__all__ = [
    "DecafEvalSession",
    "build_decaf_session",
    "default_decaf_checkpoint_path",
    "ensure_decaf_boltz_path",
]

DEFAULT_DECAF_CKPT_NAME = "decaf_ckpt.ckpt"
DEFAULT_DECAF_HF_REPO = "genesisml/decaf"


def ensure_decaf_boltz_path() -> Path:
    """Prepend vendored DeCAF Boltz-1 fork to ``sys.path``."""
    decaf_src = repo_root() / "third_party" / "decaf" / "src"
    if not decaf_src.is_dir():
        raise FileNotFoundError(f"DeCAF submodule missing: {decaf_src}")
    decaf_str = str(decaf_src.resolve())
    if decaf_str not in sys.path:
        sys.path.insert(0, decaf_str)
    return decaf_src


def default_decaf_checkpoint_path(cache: Path | None = None) -> Path:
    root = cache if cache is not None else repo_root() / ".cache" / "decaf"
    return root / DEFAULT_DECAF_CKPT_NAME


def download_decaf_checkpoint(
    *,
    cache_dir: Path | str | None = None,
    repo_id: str = DEFAULT_DECAF_HF_REPO,
) -> Path:
    """Download ``decaf_ckpt.ckpt`` from Hugging Face."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError("huggingface_hub required to download DeCAF checkpoint") from exc

    root = Path(cache_dir) if cache_dir is not None else repo_root() / ".cache" / "decaf"
    root.mkdir(parents=True, exist_ok=True)
    path = hf_hub_download(
        repo_id=repo_id,
        filename=DEFAULT_DECAF_CKPT_NAME,
        local_dir=str(root),
    )
    return Path(path)


@dataclass
class DecafEvalSession:
    """Eval session wrapper compatible with TPS eval drivers."""

    cfg: dict[str, Any]
    yaml_path: Path
    session: DeCAFEvalSession
    model: Any
    feats: dict[str, torch.Tensor]
    network_condition_kwargs: dict[str, Any]
    device: torch.device
    n_atoms: int
    n_sde_steps: int
    cache: Path | None = None
    backend_atom_keys: list[tuple[str, int, str]] | None = None
    boltz_atom_keys: list[tuple[str, int, str]] | None = None
    use_reverse_sde: bool = False

    @property
    def bundle(self) -> Any:
        """Minimal bundle-like object for CV helpers expecting ``bundle.core``."""
        return self

    @property
    def core(self) -> DeCAFSamplerCore:
        return self.session.core

    @property
    def n_real(self) -> int:
        return self.n_atoms

    @property
    def atom_mask(self) -> torch.Tensor | None:
        return self.feats.get("atom_pad_mask")


# Feat keys retained for DeCAF score-model atom/token encoders after the
# Boltz1 trunk has already consumed MSA / profile tensors.
_SCORE_MODEL_FEAT_DROP_PREFIXES = ("msa",)
_SCORE_MODEL_FEAT_DROP_KEYS = frozenset(
    {
        "profile",
        "deletion_mean",
        "deletion_value",
        "msa_paired",
        "template_mask",
        "template_restype",
        "template_frame_rot",
        "template_frame_t",
        "template_cb",
        "template_ca",
        "template_frame_mask",
    }
)


def _slim_feats_for_score_model(feats: dict[str, Any]) -> dict[str, Any]:
    """Drop trunk-only / MSA tensors so they do not occupy GPU during sampling."""
    slim: dict[str, Any] = {}
    for key, value in feats.items():
        if key in _SCORE_MODEL_FEAT_DROP_KEYS:
            continue
        if any(key == prefix or key.startswith(f"{prefix}_") for prefix in _SCORE_MODEL_FEAT_DROP_PREFIXES):
            continue
        slim[key] = value
    return slim


def _release_trunk_modules_to_cpu(model: Any) -> None:
    """Keep only ``decaf_head`` on GPU after trunk conditioning is finished."""
    for name, module in model.named_children():
        if name == "decaf_head":
            continue
        try:
            module.to("cpu")
        except Exception:  # noqa: BLE001
            logger.debug("Could not move module %s to CPU", name, exc_info=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _ensure_ccd_pkl(cache: Path) -> Path:
    """Ensure ``ccd.pkl`` exists, reusing Boltz cache when available."""
    ccd_path = cache / "ccd.pkl"
    if ccd_path.is_file():
        return ccd_path
    boltz_ccd = repo_root() / ".cache" / "boltz" / "ccd.pkl"
    if boltz_ccd.is_file():
        cache.mkdir(parents=True, exist_ok=True)
        import shutil

        shutil.copy2(boltz_ccd, ccd_path)
        return ccd_path
    from boltz.main import download_boltz1

    download_boltz1(cache)
    return ccd_path


def build_decaf_session(
    *,
    yaml_path: Path,
    cache: Path,
    boltz_run_dir: Path,
    device: torch.device,
    checkpoint: Path | str | None = None,
    recycling_steps: int = 3,
    num_sampling_steps: int = 10,
    multiplicity: int = 1,
    use_msa_server: bool = False,
    download_if_missing: bool = True,
) -> DecafEvalSession:
    """Preprocess YAML, load DeCAF Boltz1 checkpoint, build :class:`DeCAFSamplerCore`."""
    from tps_cofolding.utils.runtime_env import configure_runtime_defaults

    configure_runtime_defaults()
    ensure_decaf_boltz_path()
    from boltz.data.module.inference import BoltzInferenceDataModule
    from boltz.main import (
        BoltzSteeringParams,
        check_inputs,
        process_inputs,
        _detect_decaf_checkpoint,
    )
    from boltz.model.models.boltz1 import Boltz1

    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(checkpoint) if checkpoint is not None else default_decaf_checkpoint_path(cache)
    if not ckpt_path.is_file():
        if not download_if_missing:
            raise FileNotFoundError(f"DeCAF checkpoint not found: {ckpt_path}")
        ckpt_path = download_decaf_checkpoint(cache_dir=cache)

    ccd_path = _ensure_ccd_pkl(cache)
    data = check_inputs(Path(yaml_path))
    if not data:
        raise RuntimeError(f"no valid inputs in {yaml_path}")
    mol_dir = cache / "mols"
    mol_dir.mkdir(parents=True, exist_ok=True)
    boltz_run_dir = Path(boltz_run_dir)
    processed_dir = boltz_run_dir / "processed"
    structures_dir = processed_dir / "structures"
    if structures_dir.is_dir():
        for npz_path in structures_dir.glob("*.npz"):
            files = set(np.load(npz_path).files)
            if "connections" not in files:
                import shutil

                logger.warning(
                    "DeCAF prep at %s has Boltz-2 structure %s; wiping processed/",
                    boltz_run_dir,
                    npz_path.name,
                )
                shutil.rmtree(processed_dir)
                break
    process_inputs(
        data=data,
        out_dir=boltz_run_dir,
        ccd_path=ccd_path,
        mol_dir=mol_dir,
        use_msa_server=use_msa_server,
        msa_server_url="https://api.colabfold.com" if use_msa_server else "",
        msa_pairing_strategy="greedy",
        boltz2=False,
    )
    from boltz.data.types import Manifest

    manifest = Manifest.load(boltz_run_dir / "processed" / "manifest.json")
    processed_dir = boltz_run_dir / "processed"
    data_module = BoltzInferenceDataModule(
        manifest=manifest,
        target_dir=processed_dir / "structures",
        msa_dir=processed_dir / "msa",
        num_workers=0,
        constraints_dir=(
            processed_dir / "constraints"
            if (processed_dir / "constraints").exists()
            else None
        ),
    )
    batch = next(iter(data_module.predict_dataloader()))
    batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    feats = batch

    decaf_args = _detect_decaf_checkpoint(ckpt_path)
    if decaf_args is None:
        raise ValueError(f"checkpoint is not a DeCAF model: {ckpt_path}")
    # Large systems (EF-Tu / kinase / PLI) need activation checkpointing.
    decaf_args = dict(decaf_args)
    decaf_args.setdefault("activation_checkpointing", True)
    decaf_args.setdefault("offload_to_cpu", False)

    steering_args = BoltzSteeringParams()
    model = Boltz1.load_from_checkpoint(
        str(ckpt_path),
        strict=False,
        map_location="cpu",
        ema=False,
        predict_args={
            "recycling_steps": recycling_steps,
            "sampling_steps": num_sampling_steps,
            "diffusion_samples": multiplicity,
        },
        steering_args=steering_args.__dict__,
        decaf_args=decaf_args,
    )
    model = model.to(device)
    model.eval()
    # Teacher is frozen for distillation; ensure no accidental grad buffers.
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    if model.decaf_head is None:
        raise RuntimeError("loaded checkpoint has no decaf_head")

    nck = boltz1_trunk_to_network_kwargs(
        model,
        feats,
        recycling_steps=recycling_steps,
        multiplicity=multiplicity,
    )
    # Large systems (~350–450 residues) OOM on H200 when the Boltz1 trunk,
    # MSA feats, and score-model autograd graph coexist on GPU. Trunk is done;
    # keep only score-model inputs + decaf_head on device.
    nck["feats"] = _slim_feats_for_score_model(dict(nck["feats"]))
    feats = nck["feats"]
    _release_trunk_modules_to_cpu(model)
    n_atoms = int(feats["atom_pad_mask"].shape[-1])
    atom_keys = _atom_keys_from_decaf_structure(boltz_run_dir, n_atoms=n_atoms)
    core = DeCAFSamplerCore(
        decaf_module=model.decaf_head,
        conditioning=DeCAFConditioning(network_condition_kwargs=nck),
        multiplicity=multiplicity,
        num_sampling_steps=num_sampling_steps,
        use_sde=True,
    )
    core.diffusion.device = device  # type: ignore[attr-defined]
    cap = CofoldBackendCapability(
        name="decaf_boltz1",
        n_atoms=n_atoms,
        has_explicit_hydrogens=False,
    )
    decaf_session = DeCAFEvalSession(
        core=core,
        capability=cap,
        n_atoms=n_atoms,
        backend_atom_keys=atom_keys,
        boltz_atom_keys=atom_keys,
        use_reverse_sde=True,
    )
    return DecafEvalSession(
        cfg={"use_reverse_sde": True},
        yaml_path=Path(yaml_path),
        session=decaf_session,
        model=model,
        feats=feats,
        network_condition_kwargs=nck,
        device=device,
        n_atoms=n_atoms,
        n_sde_steps=num_sampling_steps,
        cache=cache,
        backend_atom_keys=atom_keys,
        boltz_atom_keys=atom_keys,
        use_reverse_sde=True,
    )


def _atom_keys_from_decaf_structure(
    boltz_run_dir: Path,
    *,
    n_atoms: int,
) -> list[tuple[str, int, str]]:
    """Derive Boltz-style atom keys from the DeCAF-preprocessed StructureV2."""
    from tps_cofolding.io.all_atom_topology import boltz_atom_keys_from_structure

    structures_dir = Path(boltz_run_dir) / "processed" / "structures"
    candidates = sorted(structures_dir.glob("*.npz")) if structures_dir.is_dir() else []
    if not candidates:
        # Fall back to positional placeholder keys — still unique per slot so a
        # remap against a matching Boltz inventory can be attempted later.
        return [("A", i + 1, f"X{i}") for i in range(n_atoms)]
    try:
        from boltz.data.types import Structure

        structure = Structure.load(candidates[0])
        keys = boltz_atom_keys_from_structure(structure)
        if len(keys) == n_atoms:
            return keys
        # Padded inventory: extend with synthetic pad keys.
        out = list(keys)
        while len(out) < n_atoms:
            out.append(("PAD", len(out) + 1, "X"))
        return out[:n_atoms]
    except Exception:  # noqa: BLE001
        return [("A", i + 1, f"X{i}") for i in range(n_atoms)]
