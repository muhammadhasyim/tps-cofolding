"""Protenix trunk + diffusion conditioning adapter.

Loads a Protenix checkpoint, featurizes a JSON input, runs Pairformer, and
returns ``(denoise_net, ProtenixConditioning, n_atoms, atom_keys)``.
"""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
from typing import Any, Callable

import torch

from tps_cofolding.backends.cache_paths import (
    DEFAULT_PROTENIX_MODEL_NAME,
    default_protenix_checkpoint,
    default_protenix_root,
)
from tps_cofolding.backends.protenix.sampler_core import ProtenixConditioning

logger = logging.getLogger(__name__)

__all__ = [
    "atom_keys_from_protenix_atom_array",
    "apply_protenix_repo_cache_paths",
    "default_protenix_checkpoint",
    "load_protenix_trunk_and_conditioning",
]


def apply_protenix_repo_cache_paths(configs: Any, *, root: Path | None = None) -> None:
    """Point Protenix data/checkpoint paths at ``{repo}/.cache/protenix``.

    Vendored Protenix configs default to ``$PROTENIX_ROOT_DIR`` or ``$HOME``;
    our session builder never relies on that env var.
    """
    root = Path(root) if root is not None else default_protenix_root()
    common = root / "common"
    configs.load_checkpoint_dir = str(root / "checkpoint")
    data = configs.data
    data.ccd_components_file = str(common / "components.cif")
    data.ccd_components_rdkit_mol_file = str(common / "components.cif.rdkit_mol.pkl")
    data.obsolete_release_data_csv = str(common / "obsolete_release_date.csv")
    data.pdb_cluster_file = str(common / "clusters-by-entity-40.txt")
    template = getattr(data, "template", None)
    if template is not None:
        if hasattr(template, "release_dates_path"):
            template.release_dates_path = str(common / "release_date_cache.json")
        if hasattr(template, "obsolete_pdbs_path"):
            template.obsolete_pdbs_path = str(common / "obsolete_to_successor.json")



def atom_keys_from_protenix_atom_array(
    atom_array: Any,
) -> list[tuple[str, int, str]]:
    """Extract ``(chain_id, res_id, atom_name)`` from a biotite AtomArray."""
    keys: list[tuple[str, int, str]] = []
    for i in range(len(atom_array)):
        chain = str(getattr(atom_array, "chain_id", ["A"] * len(atom_array))[i])
        res_id = int(getattr(atom_array, "res_id", range(1, len(atom_array) + 1))[i])
        name = str(atom_array.atom_name[i]).strip().upper()
        keys.append((chain, res_id, name))
    return keys


def load_protenix_trunk_and_conditioning(
    *,
    input_json: Path,
    checkpoint: Path | None,
    device: str,
    num_sampling_steps: int = 32,
    cfg: dict[str, Any] | None = None,
) -> tuple[
    Callable[..., torch.Tensor],
    ProtenixConditioning,
    int,
    list[tuple[str, int, str]],
]:
    """Return ``(denoise_net, conditioning, n_atoms, atom_keys)``."""
    try:
        from configs.configs_base import configs as configs_base
        from configs.configs_data import data_configs
        from configs.configs_inference import inference_configs
        from configs.configs_model_type import model_configs
        from ml_collections.config_dict import ConfigDict
        from protenix.config.config import parse_configs
        from protenix.data.inference.infer_dataloader import InferenceDataset
        from protenix.model.protenix import Protenix, update_input_feature_dict
        from protenix.utils.torch_utils import autocasting_disable_decorator, to_device
        from runner.inference import download_inference_cache, update_gpu_compatible_configs
    except ImportError as exc:
        raise ImportError(
            "Protenix trunk loading requires the protenix package. "
            "Install with: pixi run -e protenix bootstrap-protenix"
        ) from exc

    cfg = dict(cfg or {})
    input_json = Path(input_json)
    if not input_json.is_file():
        raise FileNotFoundError(f"Protenix input not found: {input_json}")
    if input_json.suffix.lower() in {".yaml", ".yml"}:
        raise NotImplementedError(
            "Protenix session builder accepts Protenix JSON inputs only; "
            f"got YAML {input_json}. Convert via a Protenix JSON exporter first."
        )

    model_name = str(cfg.get("model_name", DEFAULT_PROTENIX_MODEL_NAME))
    ckpt_path = Path(checkpoint) if checkpoint is not None else default_protenix_checkpoint(
        model_name=model_name
    )
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Protenix checkpoint not found: {ckpt_path}. "
            "Run: pixi run fetch-model-weights --stacks protenix"
        )

    configs = parse_configs(
        {**configs_base, "data": data_configs, **inference_configs},
        fill_required_with_null=True,
    )
    configs.update(ConfigDict(model_configs[model_name]))
    configs.model_name = model_name
    configs.input_json_path = str(input_json)
    apply_protenix_repo_cache_paths(configs, root=default_protenix_root())
    # Keep checkpoint dir aligned with the resolved .pt (CLI --checkpoint may relocate).
    configs.load_checkpoint_dir = str(ckpt_path.parent)
    configs.sample_diffusion.N_step = int(num_sampling_steps)
    configs = update_gpu_compatible_configs(configs)
    if bool(cfg.get("download_cache", True)):
        download_inference_cache(configs)


    dev = torch.device(device)
    model = Protenix(configs).to(dev)
    # PyTorch 2.6+ may require weights_only=False for Namespace-bearing ckpts.
    try:
        from argparse import Namespace

        torch.serialization.add_safe_globals([Namespace])
    except Exception:  # noqa: BLE001
        pass
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    if next(iter(state)).startswith("module."):
        state = {k[len("module.") :]: v for k, v in state.items()}
    model.load_state_dict(state, strict=bool(getattr(configs, "load_strict", True)))
    model.eval()

    sample = json.loads(input_json.read_text(encoding="utf-8"))
    if not isinstance(sample, list):
        sample = [sample]
    data, atom_array, _err = InferenceDataset(configs=configs).process_one(sample[0])
    if _err:
        logger.warning("Protenix featurization warning: %s", _err)
    feat = copy.deepcopy(data["input_feature_dict"])
    feat = model.relative_position_encoding.generate_relp(feat)
    feat = update_input_feature_dict(feat)
    feat = to_device(feat, dev)

    from contextlib import nullcontext

    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if dev.type == "cuda"
        else nullcontext()
    )
    with torch.no_grad(), amp_ctx:
        s_inputs, s_trunk, z_trunk = model.get_pairformer_output(
            feat,
            N_cycle=configs.model.N_cycle,
            inplace_safe=True,
            chunk_size=configs.infer_setting.chunk_size,
        )
        no_amp = autocasting_disable_decorator(configs.skip_amp.sample_diffusion)
        pair_z = no_amp(model.diffusion_module.diffusion_conditioning.prepare_cache)(
            feat["relp"], z_trunk, False
        )
        p_lm, c_l = no_amp(model.diffusion_module.atom_attention_encoder.prepare_cache)(
            ref_pos=feat["ref_pos"],
            ref_charge=feat["ref_charge"],
            ref_mask=feat["ref_mask"],
            ref_element=feat["ref_element"],
            ref_atom_name_chars=feat["ref_atom_name_chars"],
            atom_to_token_idx=feat["atom_to_token_idx"],
            d_lm=feat["d_lm"],
            v_lm=feat["v_lm"],
            pad_info=feat["pad_info"],
            r_l=True,
            z=pair_z,
            inplace_safe=False,
        )

    z_for_denoise = None if configs.enable_diffusion_shared_vars_cache else z_trunk
    diffusion_mod = model.diffusion_module
    chunk = configs.infer_setting.chunk_size
    enable_fusion = bool(getattr(configs, "enable_efficient_fusion", False))

    def denoise_net(**kwargs: Any) -> torch.Tensor:
        with torch.no_grad():
            # Copy+pop so z_trunk cannot be bound twice via explicit kw + **kwargs
            # through Protenix's autocasting_disable_decorator wrapper.
            call_kwargs = dict(kwargs)
            z_arg = call_kwargs.pop("z_trunk", z_for_denoise)
            call_kwargs.pop("chunk_size", None)
            call_kwargs.pop("inplace_safe", None)
            call_kwargs.pop("enable_efficient_fusion", None)
            return no_amp(diffusion_mod.forward)(
                chunk_size=chunk,
                inplace_safe=True,
                enable_efficient_fusion=enable_fusion,
                z_trunk=z_arg,
                **call_kwargs,
            )

    n_atoms = int(feat["atom_to_token_idx"].shape[0])
    atom_keys = atom_keys_from_protenix_atom_array(atom_array)
    sd = configs.sample_diffusion
    cond = ProtenixConditioning(
        input_feature_dict=feat,
        s_inputs=s_inputs,
        s_trunk=s_trunk,
        z_trunk=z_trunk,
        pair_z=pair_z,
        p_lm=p_lm,
        c_l=c_l,
        gamma0=float(sd.gamma0),
        gamma_min=float(sd.gamma_min),
        noise_scale_lambda=float(sd.noise_scale_lambda),
        step_scale_eta=float(sd.step_scale_eta),
    )
    # Expose schedule knobs for ProtenixSamplerCore.build_schedule overrides.
    cond.schedule_s_max = float(getattr(sd, "s_max", 160.0))  # type: ignore[attr-defined]
    cond.schedule_s_min = float(getattr(sd, "s_min", 4e-4))  # type: ignore[attr-defined]
    cond.schedule_sigma_data = float(getattr(sd, "sigma_data", 16.0))  # type: ignore[attr-defined]
    cond.schedule_rho = float(getattr(sd, "rho", 7.0))  # type: ignore[attr-defined]

    logger.info(
        "Loaded Protenix trunk from %s (n_atoms=%d, model=%s)",
        ckpt_path,
        n_atoms,
        model_name,
    )
    return denoise_net, cond, n_atoms, atom_keys
