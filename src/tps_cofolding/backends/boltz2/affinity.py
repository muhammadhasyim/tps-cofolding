"""Pose-conditioned Boltz-2 binding affinity evaluation (``boltz2_aff.ckpt``)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from tps_cofolding.backends.boltz2.confidence import (
    heavy_feats_for_bundle,
    project_live_coords_to_heavy,
)
from tps_cofolding.backends.boltz2.confidence_accel import (
    _scoped_sdpa_triangle_attention,
    resolve_confidence_autocast_dtype,
)

logger = logging.getLogger(__name__)

__all__ = [
    "BOLTZ_AFFINITY_CV_NAMES",
    "AffinityEnsembleSummary",
    "AffinityFrameScores",
    "CachedAffinityRunner",
    "ensure_boltz2_affinity_assets",
    "rescore_affinity_ensemble",
    "summarize_ensemble_affinity",
]

BOLTZ_AFFINITY_CV_NAMES: tuple[str, ...] = (
    "boltz_affinity",
    "boltz_binder_prob",
)

# Boltz-2 affinity molecular-weight linear calibration (boltz/model/models/boltz2.py).
_MW_MODEL_COEF = 1.03525938
_MW_COEF = -0.59992683
_MW_BIAS = 2.83288489

# RT * ln(10) in kcal/mol at T = 298.15 K (R = 1.98720425864083e-3 kcal/(mol*K)).
_RT_LN10_KCAL_298K = 1.98720425864083e-3 * 298.15 * math.log(10.0)


@dataclass(frozen=True)
class AffinityFrameScores:
    """Per-pose Boltz-2 binding affinity predictions.

    ``affinity_pred_value`` is in ``log10(IC50 / uM)`` (lower means tighter binding);
    ``pic50 = 6 - affinity_pred_value`` is ``-log10(IC50 / M)`` (higher means tighter);
    ``delta_g_kcal_mol = RT * ln(10) * (affinity_pred_value - 6)`` at 298.15 K.
    """

    affinity_pred_value: float
    pic50: float
    delta_g_kcal_mol: float
    affinity_probability_binary: float
    affinity_pred_value1: float | None = None
    affinity_probability_binary1: float | None = None
    affinity_pred_value2: float | None = None
    affinity_probability_binary2: float | None = None


@dataclass(frozen=True)
class AffinityEnsembleSummary:
    """Thermodynamic summary of pose-conditioned Boltz-2 affinity over a weighted ensemble."""

    n_frames: int
    mean_log10_ic50_uM: float
    effective_kd_log10_ic50_uM: float
    mean_pic50: float
    effective_pic50: float
    mean_delta_g_kcal_mol: float
    effective_delta_g_kcal_mol: float
    mean_binder_probability: float
    affinity_mw_correction: bool
    binder_mw: float | None


def ensure_boltz2_affinity_assets(cache: Path) -> Path:
    """Ensure ``boltz2_aff.ckpt`` is present in ``cache`` and return its path."""
    cache = Path(cache).expanduser()
    ckpt = cache / "boltz2_aff.ckpt"
    if ckpt.is_file():
        return ckpt
    from boltz.main import download_boltz2  # noqa: PLC0415

    cache.mkdir(parents=True, exist_ok=True)
    download_boltz2(cache)
    if not ckpt.is_file():
        raise FileNotFoundError(
            f"Boltz-2 affinity checkpoint not found at {ckpt}; run boltz download or place boltz2_aff.ckpt in {cache}",
        )
    return ckpt


def _is_boltz_affinity_module(mod: Any) -> bool:
    required = (
        "boundaries",
        "dist_bin_pairwise_embed",
        "s_to_z_prod_in1",
        "s_to_z_prod_in2",
        "z_norm",
        "z_linear",
        "pairwise_conditioner",
        "pairformer_stack",
        "affinity_heads",
    )
    return all(hasattr(mod, name) for name in required)


class _SingleAffinityHeadCache:
    """Pre-projected frozen-trunk caches for one ``AffinityModule`` head."""

    def __init__(
        self,
        module: Any,
        *,
        s_inputs: torch.Tensor,
        z_affinity: torch.Tensor,
        feats: Mapping[str, Any],
    ) -> None:
        self.mod = module
        self.device = s_inputs.device
        with torch.inference_mode():
            s_in = s_inputs.detach()
            z_in = z_affinity.detach()
            self.z_base = (
                module.z_linear(module.z_norm(z_in))
                + module.s_to_z_prod_in1(s_in)[:, :, None, :]
                + module.s_to_z_prod_in2(s_in)[:, None, :, :]
            ).contiguous()

            t2r = feats["token_to_rep_atom"].to(device=self.device, dtype=torch.float32)
            row_sums = t2r[0].sum(dim=-1)
            row_max = t2r[0].max(dim=-1).values
            self._one_hot_rep = bool(
                torch.all((row_sums - 1.0).abs() < 1e-5)
                and torch.all((row_max - 1.0).abs() < 1e-5)
            )
            self.rep_atom_idx = t2r[0].argmax(dim=-1).to(dtype=torch.long)
            self.token_to_rep_atom_1 = t2r[:1]

            pad_tok = feats["token_pad_mask"][:1].to(device=self.device).bool()
            rec_mask = (feats["mol_type"][:1].to(device=self.device) == 0) & pad_tok
            lig_mask = feats["affinity_token_mask"][:1].to(device=self.device).bool() & pad_tok
            cross = (
                (lig_mask[:, :, None] & rec_mask[:, None, :])
                | (rec_mask[:, :, None] & lig_mask[:, None, :])
                | (lig_mask[:, :, None] & lig_mask[:, None, :])
            )
            self.cross_pair_mask = cross.to(dtype=torch.float32)
            n_tok = int(pad_tok.shape[1])
            off_diag = 1.0 - torch.eye(n_tok, device=self.device, dtype=torch.float32).unsqueeze(0)
            self.head_cross_mask = (self.cross_pair_mask * off_diag).unsqueeze(-1)
            self.head_denom = self.head_cross_mask.sum(dim=(1, 2)) + 1e-7

    def __call__(
        self,
        x_crop: torch.Tensor,
        *,
        use_sdpa: bool = True,
        use_kernels: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(pred_value, prob_binary)`` each of shape ``(B,)``."""
        mod = self.mod
        b_size = int(x_crop.shape[0])
        if self._one_hot_rep:
            x_repr = x_crop.index_select(1, self.rep_atom_idx)
        else:
            x_repr = torch.bmm(self.token_to_rep_atom_1.expand(b_size, -1, -1), x_crop)
        d = torch.cdist(x_repr, x_repr)
        dist_idx = torch.bucketize(d, mod.boundaries, right=False)
        distogram = mod.dist_bin_pairwise_embed(dist_idx)
        z_base_b = self.z_base.expand(b_size, -1, -1, -1)
        z = z_base_b + mod.pairwise_conditioner(z_trunk=z_base_b, token_rel_pos_feats=distogram)
        pair_mask_b = self.cross_pair_mask.expand(b_size, -1, -1)
        with _scoped_sdpa_triangle_attention(use_sdpa and not use_kernels):
            z = mod.pairformer_stack(z, pair_mask=pair_mask_b, use_kernels=use_kernels)

        heads = mod.affinity_heads
        g = (z * self.head_cross_mask).sum(dim=(1, 2)) / self.head_denom
        g = heads.affinity_out_mlp(g)
        pred_val = heads.to_affinity_pred_value(g).reshape(b_size)
        pred_score = heads.to_affinity_pred_score(g).reshape(b_size, 1)
        logits_bin = heads.to_affinity_logits_binary(pred_score).reshape(b_size)
        prob_bin = torch.sigmoid(logits_bin)
        return pred_val, prob_bin


def _resolve_affinity_binder_and_mw(
    record: Any,
    structure: Any,
    molecules: Mapping[str, Any],
    *,
    binder_chain: str | int | None = None,
) -> Any:
    """Ensure ``record.affinity`` is populated, auto-selecting the primary nonpolymer ligand if absent."""
    from boltz.data import const  # noqa: PLC0415
    from boltz.data.types import AffinityInfo  # noqa: PLC0415

    if getattr(record, "affinity", None) is not None and binder_chain is None:
        return record

    nonpoly_id = const.chain_type_ids["NONPOLYMER"]
    chosen = None
    if binder_chain is not None:
        target_str = str(binder_chain).strip()
        for ch in record.chains:
            if str(ch.chain_name) == target_str or str(ch.chain_id) == target_str:
                chosen = ch
                break
        if chosen is None:
            avail = [(ch.chain_id, ch.chain_name) for ch in record.chains]
            raise ValueError(f"binder_chain={binder_chain!r} not found in record chains {avail}")
    else:
        candidates = [ch for ch in record.chains if int(ch.mol_type) == int(nonpoly_id) and bool(ch.valid)]
        if not candidates:
            raise ValueError(
                "Boltz-2 affinity prediction requires at least one nonpolymer ligand chain in the target",
            )
        chosen = max(candidates, key=lambda ch: int(ch.num_atoms))

    if int(chosen.mol_type) != int(nonpoly_id):
        raise ValueError(
            f"Boltz-2 affinity binder chain {chosen.chain_name!r} must be a nonpolymer ligand (got mol_type={chosen.mol_type})",
        )

    st_chain = structure.chains[int(chosen.chain_id)]
    res_slice = structure.residues[int(st_chain["res_idx"]) : int(st_chain["res_idx"] + st_chain["res_num"])]
    mw_total = 0.0
    from rdkit.Chem import Descriptors  # noqa: PLC0415

    for res in res_slice:
        rname = str(res["name"])
        mol = molecules.get(rname)
        if mol is not None:
            mw_total += float(Descriptors.MolWt(mol))
    if mw_total <= 0.0:
        mw_total = float(max(1, int(chosen.num_atoms)) * 12.0)
    return replace(record, affinity=AffinityInfo(chain_id=int(chosen.chain_id), mw=mw_total))


def _inject_pose_coords_into_structure(
    structure: Any,
    pose_heavy_coords: np.ndarray | None,
) -> Any:
    """Return a copy of ``StructureV2`` with ``pose_heavy_coords`` written into atom/coord tables."""
    if pose_heavy_coords is None:
        return structure
    coords = np.asarray(pose_heavy_coords, dtype=np.float32)
    if coords.ndim == 3:
        coords = coords[0]
    n_atoms = int(len(structure.atoms))
    if int(coords.shape[0]) < n_atoms:
        return structure
    xy = coords[:n_atoms]
    if not np.isfinite(xy).all():
        return structure
    atoms_copy = structure.atoms.copy()
    atoms_copy["coords"] = xy
    coords_copy = structure.coords.copy()
    if len(coords_copy) >= n_atoms:
        coords_copy["coords"][:n_atoms] = xy
    return replace(structure, atoms=atoms_copy, coords=coords_copy)


class CachedAffinityRunner:
    """Fast pose-conditioned Boltz-2 binding affinity evaluator over frozen 5-recycle trunk features."""

    def __init__(
        self,
        affinity_modules: Sequence[Any],
        *,
        s_inputs: torch.Tensor,
        z_trunk: torch.Tensor,
        feats: Mapping[str, Any],
        bundle: Any | None = None,
        full_heavy_to_crop_atom_idx: torch.Tensor | np.ndarray | None = None,
        affinity_mw_correction: bool = False,
        binder_mw: float | None = None,
        autocast_dtype: torch.dtype | str | None = "none",
        use_sdpa: bool = True,
        use_kernels: bool = False,
    ) -> None:
        if not affinity_modules:
            raise ValueError("affinity_modules must contain 1 or 2 AffinityModule instances")
        self.modules = tuple(affinity_modules)
        self.bundle = bundle
        self.feats = feats
        self.device = s_inputs.device
        self.affinity_mw_correction = bool(affinity_mw_correction)
        self.use_sdpa = bool(use_sdpa)
        self.use_kernels = bool(use_kernels)
        self.autocast_dtype = resolve_confidence_autocast_dtype(autocast_dtype)

        if binder_mw is not None:
            self.binder_mw: float | None = float(binder_mw)
        elif "affinity_mw" in feats:
            raw_mw = feats["affinity_mw"]
            if isinstance(raw_mw, (list, tuple)):
                self.binder_mw = float(raw_mw[0])
            elif isinstance(raw_mw, torch.Tensor):
                self.binder_mw = float(raw_mw.reshape(-1)[0].detach().cpu().item())
            else:
                self.binder_mw = float(raw_mw)
        else:
            self.binder_mw = None

        self.crop_atom_pad_len = int(feats["atom_pad_mask"].shape[1])
        if full_heavy_to_crop_atom_idx is not None:
            self.full_heavy_to_crop_idx: torch.Tensor | None = torch.as_tensor(
                full_heavy_to_crop_atom_idx, dtype=torch.long, device=self.device,
            )
        else:
            self.full_heavy_to_crop_idx = None

        with torch.inference_mode():
            pad_tok = feats["token_pad_mask"][0].to(device=self.device).bool()
            rec_mask = (feats["mol_type"][0].to(device=self.device) == 0) & pad_tok
            lig_mask = feats["affinity_token_mask"][0].to(device=self.device).bool() & pad_tok
            cross_pair = (
                (lig_mask[:, None] & rec_mask[None, :])
                | (rec_mask[:, None] & lig_mask[None, :])
                | (lig_mask[:, None] & lig_mask[None, :])
            )
            self.z_affinity = (z_trunk.detach().to(self.device) * cross_pair[None, :, :, None]).contiguous()
            self.s_inputs = s_inputs.detach().to(self.device).contiguous()

        self._fast_heads: tuple[_SingleAffinityHeadCache, ...] | None = (
            tuple(
                _SingleAffinityHeadCache(
                    m,
                    s_inputs=self.s_inputs,
                    z_affinity=self.z_affinity,
                    feats=feats,
                )
                for m in self.modules
            )
            if all(_is_boltz_affinity_module(m) for m in self.modules)
            else None
        )

    @classmethod
    def from_boltz_session(
        cls,
        session_or_bundle: Any,
        *,
        affinity_checkpoint: Path | str | None = None,
        binder_chain: str | int | None = None,
        affinity_mw_correction: bool = False,
        crop_reference_coords: np.ndarray | torch.Tensor | None = None,
        recycling_steps: int = 5,
        device: torch.device | str | None = None,
        use_kernels: bool = False,
    ) -> "CachedAffinityRunner":
        """Build a pose-conditioned :class:`CachedAffinityRunner` from a live Boltz session or bundle."""
        from boltz.data import const  # noqa: PLC0415
        from boltz.data.crop.affinity import AffinityCropper  # noqa: PLC0415
        from boltz.data.feature.featurizerv2 import Boltz2Featurizer  # noqa: PLC0415
        from boltz.data.module.inferencev2 import collate, load_input  # noqa: PLC0415
        from boltz.data.mol import load_canonicals, load_molecules  # noqa: PLC0415
        from boltz.data.tokenize.boltz2 import Boltz2Tokenizer  # noqa: PLC0415
        from boltz.data.types import Manifest  # noqa: PLC0415
        from boltz.main import (  # noqa: PLC0415
            Boltz2DiffusionParams,
            BoltzSteeringParams,
            MSAModuleArgs,
            PairformerArgsV2,
        )
        from boltz.model.models.boltz2 import Boltz2  # noqa: PLC0415
        from tps_cofolding.backends.boltz2.cache_dir import boltz_cache_dir  # noqa: PLC0415
        from tps_cofolding.backends.boltz2.trunk import (  # noqa: PLC0415
            boltz2_trunk_to_network_kwargs,
            transfer_inference_batch_to_device,
        )

        bundle = getattr(session_or_bundle, "bundle", session_or_bundle)
        processed_dir = Path(bundle.processed_dir)
        cache_dir = boltz_cache_dir(getattr(bundle, "cache_dir", None))
        mol_dir = cache_dir / "mols"
        if device is None:
            dev_attr = getattr(session_or_bundle, "device", None)
            if dev_attr is not None:
                target_dev = torch.device(dev_attr)
            else:
                target_dev = next(bundle.model.parameters()).device
        else:
            target_dev = torch.device(device)

        manifest = Manifest.load(processed_dir / "manifest.json")
        if not manifest.records:
            raise RuntimeError(f"No records in Boltz manifest under {processed_dir}")
        record = manifest.records[0]

        input_data = load_input(
            record=record,
            target_dir=processed_dir / "structures",
            msa_dir=processed_dir / "msa",
            constraints_dir=(processed_dir / "constraints") if (processed_dir / "constraints").exists() else None,
            template_dir=(processed_dir / "templates") if (processed_dir / "templates").exists() else None,
            extra_mols_dir=(processed_dir / "mols") if (processed_dir / "mols").exists() else None,
            affinity=False,
        )

        molecules: dict[str, Any] = {}
        molecules.update(load_canonicals(mol_dir))
        molecules.update(input_data.extra_mols)
        res_names = {str(r["name"]) for r in input_data.structure.residues} - set(molecules.keys())
        if res_names:
            molecules.update(load_molecules(mol_dir, res_names))

        record_aff = _resolve_affinity_binder_and_mw(
            record,
            input_data.structure,
            molecules,
            binder_chain=binder_chain,
        )

        pose_ref: np.ndarray | None = None
        if crop_reference_coords is not None:
            ref_t = torch.as_tensor(crop_reference_coords, dtype=torch.float32)
            heavy_feats = heavy_feats_for_bundle(bundle, getattr(bundle, "network_kwargs", None))
            pose_ref = project_live_coords_to_heavy(ref_t, bundle=bundle, heavy_feats=heavy_feats)[0].cpu().numpy()
        elif getattr(bundle, "reference_coords_angstrom", None) is not None:
            ref_t = torch.as_tensor(np.asarray(bundle.reference_coords_angstrom, dtype=np.float32))
            heavy_feats = heavy_feats_for_bundle(bundle, getattr(bundle, "network_kwargs", None))
            pose_ref = project_live_coords_to_heavy(ref_t, bundle=bundle, heavy_feats=heavy_feats)[0].cpu().numpy()

        struct_for_crop = _inject_pose_coords_into_structure(input_data.structure, pose_ref)
        input_for_aff = replace(input_data, structure=struct_for_crop, record=record_aff)

        tokenizer = Boltz2Tokenizer()
        uncropped_tok = tokenizer.tokenize(input_for_aff)
        uncropped_struct_to_slot: dict[int, int] = {}
        slot_cursor = 0
        for tok in uncropped_tok.tokens:
            for a_idx in range(int(tok["atom_idx"]), int(tok["atom_idx"] + tok["atom_num"])):
                uncropped_struct_to_slot[a_idx] = slot_cursor
                slot_cursor += 1

        cropped_tok = AffinityCropper().crop(uncropped_tok, max_tokens=256, max_atoms=2048)
        crop_to_full_slots: list[int] = []
        for tok in cropped_tok.tokens:
            for a_idx in range(int(tok["atom_idx"]), int(tok["atom_idx"] + tok["atom_num"])):
                crop_to_full_slots.append(uncropped_struct_to_slot[a_idx])

        options = record_aff.inference_options
        pocket_c = None if options is None else options.pocket_constraints
        contact_c = None if options is None else options.contact_constraints
        raw_feats = Boltz2Featurizer().process(
            cropped_tok,
            molecules=molecules,
            random=np.random.default_rng(42),
            training=False,
            max_atoms=None,
            max_tokens=None,
            max_seqs=const.max_msa_seqs,
            pad_to_max_seqs=False,
            single_sequence_prop=0.0,
            compute_frames=True,
            inference_pocket_constraints=pocket_c,
            inference_contact_constraints=contact_c,
            compute_constraint_features=True,
            override_method="other",
            compute_affinity=True,
        )
        raw_feats["record"] = record_aff
        feats_aff = transfer_inference_batch_to_device(collate([raw_feats]), target_dev)

        ckpt_path = (
            Path(affinity_checkpoint).expanduser()
            if affinity_checkpoint is not None
            else ensure_boltz2_affinity_assets(cache_dir)
        )
        predict_aff_args = {
            "recycling_steps": int(recycling_steps),
            "sampling_steps": 1,
            "diffusion_samples": 1,
            "max_parallel_samples": 1,
            "write_confidence_summary": False,
            "write_full_pae": False,
            "write_full_pde": False,
        }
        steering = BoltzSteeringParams()
        steering.fk_steering = False
        steering.physical_guidance_update = False
        steering.contact_guidance_update = False
        aff_model = Boltz2.load_from_checkpoint(
            str(ckpt_path),
            strict=True,
            predict_args=predict_aff_args,
            map_location="cpu",
            diffusion_process_args=asdict(Boltz2DiffusionParams()),
            ema=False,
            use_kernels=use_kernels,
            pairformer_args=asdict(PairformerArgsV2()),
            msa_args=asdict(
                MSAModuleArgs(
                    subsample_msa=True,
                    num_subsampled_msa=1024,
                    use_paired_feature=True,
                )
            ),
            steering_args=asdict(steering),
            affinity_mw_correction=bool(affinity_mw_correction),
        )
        aff_model.eval()
        aff_model.to(target_dev)

        with torch.inference_mode():
            _, net_kw = boltz2_trunk_to_network_kwargs(
                aff_model,
                feats_aff,
                recycling_steps=int(recycling_steps),
            )
            z_trunk = net_kw.get("z", net_kw.get("z_trunk")).detach()
            s_inputs_aff = aff_model.input_embedder(feats_aff, affinity=True).detach()

        if getattr(aff_model, "affinity_ensemble", False):
            heads = (aff_model.affinity_module1, aff_model.affinity_module2)
        else:
            heads = (aff_model.affinity_module,)
        for h in heads:
            h.eval()

        # Drop the heavy 5-recycle trunk/diffusion weights so only the lightweight affinity head(s) remain resident.
        del aff_model

        return cls(
            heads,
            s_inputs=s_inputs_aff,
            z_trunk=z_trunk,
            feats=feats_aff,
            bundle=bundle,
            full_heavy_to_crop_atom_idx=np.asarray(crop_to_full_slots, dtype=np.int64),
            affinity_mw_correction=affinity_mw_correction,
            binder_mw=float(record_aff.affinity.mw),
            use_kernels=use_kernels,
        )

    def _project_to_cropped_heavy(self, coords: torch.Tensor) -> torch.Tensor:
        """Project live coordinates ``(N, 3)`` or ``(B, N, 3)`` to cropped affinity heavy atoms ``(B, N_crop_pad, 3)``."""
        heavy_feats = (
            heavy_feats_for_bundle(self.bundle, getattr(self.bundle, "network_kwargs", None))
            if self.bundle is not None
            else self.feats
        )
        x_heavy = project_live_coords_to_heavy(
            coords, bundle=self.bundle, heavy_feats=heavy_feats,
        ).to(device=self.device, dtype=torch.float32)

        if self.full_heavy_to_crop_idx is not None:
            x_crop = x_heavy.index_select(1, self.full_heavy_to_crop_idx)
        else:
            x_crop = x_heavy

        if int(x_crop.shape[1]) < self.crop_atom_pad_len:
            x_crop = F.pad(x_crop, (0, 0, 0, self.crop_atom_pad_len - int(x_crop.shape[1])))
        elif int(x_crop.shape[1]) > self.crop_atom_pad_len:
            x_crop = x_crop[:, : self.crop_atom_pad_len, :]
        return x_crop.contiguous()

    def forward_tensors(
        self,
        coords: torch.Tensor,
        *,
        batch_size: int = 16,
    ) -> dict[str, torch.Tensor]:
        """Evaluate affinity tensors over ``(N, 3)`` or ``(B, N, 3)`` poses."""
        x_crop_all = self._project_to_cropped_heavy(coords)
        n_total = int(x_crop_all.shape[0])
        step = max(1, int(batch_size))

        val1_parts: list[torch.Tensor] = []
        prob1_parts: list[torch.Tensor] = []
        val2_parts: list[torch.Tensor] = []
        prob2_parts: list[torch.Tensor] = []

        use_amp = self.autocast_dtype is not None and self.device.type in ("cuda", "cpu")
        with torch.inference_mode():
            for start in range(0, n_total, step):
                chunk = x_crop_all[start : start + step]
                b_chunk = int(chunk.shape[0])
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=self.autocast_dtype or torch.float32,
                    enabled=use_amp,
                ):
                    if self._fast_heads is not None:
                        v1, p1 = self._fast_heads[0](
                            chunk, use_sdpa=self.use_sdpa, use_kernels=self.use_kernels,
                        )
                        val1_parts.append(v1.float())
                        prob1_parts.append(p1.float())
                        if len(self._fast_heads) > 1:
                            v2, p2 = self._fast_heads[1](
                                chunk, use_sdpa=self.use_sdpa, use_kernels=self.use_kernels,
                            )
                            val2_parts.append(v2.float())
                            prob2_parts.append(p2.float())
                    else:
                        out1 = self.modules[0](
                            s_inputs=self.s_inputs,
                            z=self.z_affinity,
                            x_pred=chunk,
                            feats=self.feats,
                            multiplicity=b_chunk,
                            use_kernels=self.use_kernels,
                        )
                        val1_parts.append(out1["affinity_pred_value"].reshape(b_chunk).float())
                        prob1_parts.append(
                            torch.sigmoid(out1["affinity_logits_binary"]).reshape(b_chunk).float(),
                        )
                        if len(self.modules) > 1:
                            out2 = self.modules[1](
                                s_inputs=self.s_inputs,
                                z=self.z_affinity,
                                x_pred=chunk,
                                feats=self.feats,
                                multiplicity=b_chunk,
                                use_kernels=self.use_kernels,
                            )
                            val2_parts.append(out2["affinity_pred_value"].reshape(b_chunk).float())
                            prob2_parts.append(
                                torch.sigmoid(out2["affinity_logits_binary"]).reshape(b_chunk).float(),
                            )

        val1 = torch.cat(val1_parts, dim=0)
        prob1 = torch.cat(prob1_parts, dim=0)
        if val2_parts:
            val2 = torch.cat(val2_parts, dim=0)
            prob2 = torch.cat(prob2_parts, dim=0)
            pred_val = 0.5 * (val1 + val2)
            prob_bin = 0.5 * (prob1 + prob2)
        else:
            val2 = None
            prob2 = None
            pred_val = val1
            prob_bin = prob1

        if self.affinity_mw_correction and self.binder_mw is not None:
            pred_val = _MW_MODEL_COEF * pred_val + _MW_COEF * (self.binder_mw ** 0.3) + _MW_BIAS

        pic50 = 6.0 - pred_val
        delta_g = _RT_LN10_KCAL_298K * (pred_val - 6.0)
        result: dict[str, torch.Tensor] = {
            "affinity_pred_value": pred_val,
            "pic50": pic50,
            "delta_g_kcal_mol": delta_g,
            "affinity_probability_binary": prob_bin,
        }
        if val2 is not None and prob2 is not None:
            result["affinity_pred_value1"] = val1
            result["affinity_probability_binary1"] = prob1
            result["affinity_pred_value2"] = val2
            result["affinity_probability_binary2"] = prob2
        return result

    def score_batch(
        self,
        coords: torch.Tensor | np.ndarray,
        *,
        batch_size: int = 16,
    ) -> list[AffinityFrameScores]:
        """Score a batch of poses ``(S, N, 3)`` and return structured :class:`AffinityFrameScores`."""
        x_t = torch.as_tensor(coords, dtype=torch.float32)
        if x_t.dim() == 2:
            x_t = x_t.unsqueeze(0)
        raw = self.forward_tensors(x_t, batch_size=batch_size)
        pred_np = raw["affinity_pred_value"].detach().cpu().numpy().astype(np.float64)
        pic50_np = raw["pic50"].detach().cpu().numpy().astype(np.float64)
        dg_np = raw["delta_g_kcal_mol"].detach().cpu().numpy().astype(np.float64)
        prob_np = raw["affinity_probability_binary"].detach().cpu().numpy().astype(np.float64)
        has_ens = "affinity_pred_value1" in raw
        v1_np = raw["affinity_pred_value1"].detach().cpu().numpy().astype(np.float64) if has_ens else None
        p1_np = raw["affinity_probability_binary1"].detach().cpu().numpy().astype(np.float64) if has_ens else None
        v2_np = raw["affinity_pred_value2"].detach().cpu().numpy().astype(np.float64) if has_ens else None
        p2_np = raw["affinity_probability_binary2"].detach().cpu().numpy().astype(np.float64) if has_ens else None

        scores: list[AffinityFrameScores] = []
        for i in range(int(pred_np.shape[0])):
            scores.append(
                AffinityFrameScores(
                    affinity_pred_value=float(pred_np[i]),
                    pic50=float(pic50_np[i]),
                    delta_g_kcal_mol=float(dg_np[i]),
                    affinity_probability_binary=float(prob_np[i]),
                    affinity_pred_value1=None if v1_np is None else float(v1_np[i]),
                    affinity_probability_binary1=None if p1_np is None else float(p1_np[i]),
                    affinity_pred_value2=None if v2_np is None else float(v2_np[i]),
                    affinity_probability_binary2=None if p2_np is None else float(p2_np[i]),
                )
            )
        return scores


def summarize_ensemble_affinity(
    scores: Sequence[AffinityFrameScores],
    *,
    weights: np.ndarray | Sequence[float] | None = None,
    affinity_mw_correction: bool = False,
    binder_mw: float | None = None,
) -> AffinityEnsembleSummary:
    """Compute linear and Boltzmann/Ka-effective weighted affinity across an ensemble of poses.

    Because association equilibrium constants add across microstates (``K_a,eff = <K_a>_w``
    with ``K_a = 1 / K_d ~ 10^{-y}`` where ``y = log10(IC50 / uM)``), the effective macroscopic
    affinity of a multi-pose ensemble is ``y_eff = -log10(<10^{-y}>_w)``, corresponding to
    ``Delta G_eff = -RT ln <exp(-Delta G / RT)>_w``.
    """
    n = len(scores)
    if n == 0:
        nan = float("nan")
        return AffinityEnsembleSummary(
            n_frames=0,
            mean_log10_ic50_uM=nan,
            effective_kd_log10_ic50_uM=nan,
            mean_pic50=nan,
            effective_pic50=nan,
            mean_delta_g_kcal_mol=nan,
            effective_delta_g_kcal_mol=nan,
            mean_binder_probability=nan,
            affinity_mw_correction=bool(affinity_mw_correction),
            binder_mw=binder_mw,
        )

    y = np.asarray([s.affinity_pred_value for s in scores], dtype=np.float64)
    p = np.asarray([s.affinity_probability_binary for s in scores], dtype=np.float64)
    if weights is None:
        w = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        w_raw = np.asarray(weights, dtype=np.float64).reshape(-1)
        if w_raw.shape[0] != n:
            raise ValueError(f"weights length {w_raw.shape[0]} != scores length {n}")
        w_pos = np.clip(np.nan_to_num(w_raw, nan=0.0, posinf=0.0, neginf=0.0), a_min=0.0, a_max=None)
        w_sum = float(w_pos.sum())
        w = (w_pos / w_sum) if w_sum > 0.0 else np.full(n, 1.0 / n, dtype=np.float64)

    mean_y = float(np.sum(w * y))
    mean_prob = float(np.sum(w * p))

    # Numerically stable log10(<10^{-y}>_w) via log-sum-exp in base e.
    ln10 = math.log(10.0)
    exponents = -ln10 * y
    max_exp = float(np.max(exponents))
    ka_sum = float(np.sum(w * np.exp(exponents - max_exp)))
    eff_y = -(max_exp + math.log(max(ka_sum, 1e-300))) / ln10

    return AffinityEnsembleSummary(
        n_frames=n,
        mean_log10_ic50_uM=mean_y,
        effective_kd_log10_ic50_uM=eff_y,
        mean_pic50=6.0 - mean_y,
        effective_pic50=6.0 - eff_y,
        mean_delta_g_kcal_mol=_RT_LN10_KCAL_298K * (mean_y - 6.0),
        effective_delta_g_kcal_mol=_RT_LN10_KCAL_298K * (eff_y - 6.0),
        mean_binder_probability=mean_prob,
        affinity_mw_correction=bool(affinity_mw_correction),
        binder_mw=binder_mw,
    )


def rescore_affinity_ensemble(
    ensemble_npz: Path,
    output_npz: Path,
    *,
    runner: CachedAffinityRunner,
    batch_size: int = 16,
    max_frames: int | None = None,
    stride: int = 1,
) -> tuple[Path, AffinityEnsembleSummary]:
    """Score a coordinate archive (``tps_terminal_ensemble.npz``) with ``boltz2_aff.ckpt``."""
    data = np.load(ensemble_npz, allow_pickle=False)
    coords = np.asarray(data["coords"], dtype=np.float32)
    weights = np.asarray(data["weights"], dtype=np.float64) if "weights" in data else None
    if max_frames is not None:
        coords = coords[: int(max_frames)]
        if weights is not None:
            weights = weights[: int(max_frames)]
    if int(stride) > 1:
        coords = coords[:: int(stride)]
        if weights is not None:
            weights = weights[:: int(stride)]

    scores = runner.score_batch(coords, batch_size=batch_size)
    summary = summarize_ensemble_affinity(
        scores,
        weights=weights,
        affinity_mw_correction=runner.affinity_mw_correction,
        binder_mw=runner.binder_mw,
    )

    output_npz = Path(output_npz)
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "affinity_pred_value": np.asarray([s.affinity_pred_value for s in scores], dtype=np.float32),
        "pic50": np.asarray([s.pic50 for s in scores], dtype=np.float32),
        "delta_g_kcal_mol": np.asarray([s.delta_g_kcal_mol for s in scores], dtype=np.float32),
        "affinity_probability_binary": np.asarray(
            [s.affinity_probability_binary for s in scores], dtype=np.float32,
        ),
    }
    if scores and scores[0].affinity_pred_value1 is not None:
        payload["affinity_pred_value1"] = np.asarray(
            [float(s.affinity_pred_value1 or 0.0) for s in scores], dtype=np.float32,
        )
        payload["affinity_probability_binary1"] = np.asarray(
            [float(s.affinity_probability_binary1 or 0.0) for s in scores], dtype=np.float32,
        )
        payload["affinity_pred_value2"] = np.asarray(
            [float(s.affinity_pred_value2 or 0.0) for s in scores], dtype=np.float32,
        )
        payload["affinity_probability_binary2"] = np.asarray(
            [float(s.affinity_probability_binary2 or 0.0) for s in scores], dtype=np.float32,
        )
    if weights is not None and weights.size == len(scores):
        w_sum = float(np.sum(weights))
        if w_sum > 0.0:
            payload["weights"] = (weights / w_sum).astype(np.float64)
    np.savez_compressed(output_npz, **payload)
    return output_npz, summary
