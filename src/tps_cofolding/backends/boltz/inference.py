"""Shared Boltz-2 inference session construction for sampling and evaluation scripts.

Centralizes preprocessing, checkpoint loading, :class:`~tps_cofolding.backends.boltz.gpu_core.BoltzSamplerCore`
construction, and schedule building for Boltz-2 rollouts and campaign tooling.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from tps_cofolding.backends.boltz.glycans import install_glycan_parsing


def _move_container_tensors_to_cpu(obj: Any) -> None:
    """Recursively replace CUDA tensors in mutable containers with CPU copies.

    Reassigns each migrated tensor back into its dict key / list index so the
    original CUDA storage can be freed.  Tuples are immutable and are traversed
    for nested mutable containers but their direct tensor elements cannot be
    swapped out.
    """
    if isinstance(obj, dict):
        for k, v in list(obj.items()):
            if isinstance(v, torch.Tensor):
                if v.is_cuda:
                    obj[k] = v.detach().cpu()
            elif isinstance(v, (dict, list, tuple)):
                _move_container_tensors_to_cpu(v)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            if isinstance(v, torch.Tensor):
                if v.is_cuda:
                    obj[i] = v.detach().cpu()
            elif isinstance(v, (dict, list, tuple)):
                _move_container_tensors_to_cpu(v)
    elif isinstance(obj, tuple):
        for v in obj:
            if isinstance(v, (dict, list, tuple)):
                _move_container_tensors_to_cpu(v)


def offload_boltz_inference_bundle_cuda(
    bundle: Any,
    *,
    cuda_empty_cache: bool = True,
    move_model_to_cpu: bool = True,
) -> None:
    """Move a cached bundle off CUDA after LRU eviction (frees VRAM for the next protein).

    The primary weight memory lives on ``bundle.model``.  Remaining tensors in
    ``network_kwargs`` / ``batch`` are dropped when callers release the bundle;
    triggering ``gc.collect()`` after ``model.cpu()`` helps reclaim those sooner.

    When a single shared Boltz ``nn.Module`` is referenced by every cached bundle
    (multi-target pool), pass ``move_model_to_cpu=False`` so eviction only drops
    conditioning tensors / batch handles without migrating shared weights off GPU.
    """

    import gc as _gc  # noqa: PLC0415

    model = getattr(bundle, "model", None)
    if move_model_to_cpu and model is not None:
        cpu_m = getattr(model, "cpu", None)
        if callable(cpu_m):
            cpu_m()

    # ``Tensor.cpu()`` returns a *new* host tensor and never mutates in place, so
    # the migrated tensor has to be written back to whatever container holds it,
    # otherwise the CUDA tensor stays live and the VRAM is never released.
    atom_mask = getattr(bundle, "atom_mask", None)
    if isinstance(atom_mask, torch.Tensor) and atom_mask.is_cuda:
        # ``BoltzInferenceBundle`` is a frozen dataclass; bypass the frozen guard.
        object.__setattr__(bundle, "atom_mask", atom_mask.detach().cpu())

    # Best-effort: shrink kwargs/batch-held CUDA tensors referenced only by this bundle.
    nk = getattr(bundle, "network_kwargs", None)
    if isinstance(nk, dict):
        _move_container_tensors_to_cpu(nk)
    bt = getattr(bundle, "batch", None)
    if isinstance(bt, dict):
        _move_container_tensors_to_cpu(bt)

    core = getattr(bundle, "core", None)
    if core is not None:
        nk2 = getattr(core, "network_kwargs", None)
        if isinstance(nk2, dict) and nk2 is not nk:
            _move_container_tensors_to_cpu(nk2)

    _gc.collect()
    if cuda_empty_cache and torch.cuda.is_available():
        torch.cuda.empty_cache()


@dataclass(frozen=True)
class BoltzInferenceBundle:
    """Everything needed to run Boltz-2 diffusion sampling and related workflows."""

    model: Any
    core: Any  # BoltzSamplerCore
    atom_mask: Any
    network_kwargs: dict[str, Any]
    batch: Any
    processed_dir: Path
    boltz_run_dir: Path
    topo_npz: Path | None
    all_atom_topology: Any | None = field(default=None)
    heavy_atom_mask: Any | None = field(default=None)
    heavy_batch: Any | None = field(default=None)
    reference_coords_angstrom: Any | None = field(default=None)


def _boltz_prep_manifest_ready(
    boltz_run_dir: Path,
    *,
    boltz_all_atom: bool = False,
) -> bool:
    """Return True when prep exists and matches the requested all-atom mode."""
    from tps_cofolding.backends.boltz.boltz_prep_validation import boltz_prep_cache_ready

    return boltz_prep_cache_ready(boltz_run_dir, boltz_all_atom=boltz_all_atom)


def _ensure_boltz_all_atom_env() -> None:
    """Set ``BOLTZ_ALL_ATOM`` before upstream ``process_inputs``."""
    import os

    os.environ["BOLTZ_ALL_ATOM"] = "1"


def _finalize_boltz_prep(
    boltz_run_dir: Path,
    *,
    boltz_all_atom: bool = False,
) -> None:
    """Write mode stamp and validate ligand mol/structure parity."""
    from tps_cofolding.backends.boltz.boltz_prep_validation import (
        validate_boltz_prep_all_atom_consistency,
        write_all_atom_mode_stamp,
    )

    processed_dir = boltz_run_dir / "processed"
    write_all_atom_mode_stamp(processed_dir, boltz_all_atom=boltz_all_atom)
    validate_boltz_prep_all_atom_consistency(processed_dir, all_atom=boltz_all_atom)


def run_boltz_prep_for_yaml(
    yaml_path: Path,
    *,
    cache: Path,
    boltz_prep_dir: Path,
    use_msa_server: bool = False,
    msa_server_url: str = "https://api.colabfold.com",
    force: bool = False,
    boltz_all_atom: bool = False,
) -> Path:
    """Preprocess one Boltz YAML into ``boltz_prep_dir/boltz_prep_<stem>/``.

    Returns the run directory.  Skips ``process_inputs`` when a stamped all-atom
    cache already exists unless ``force=True``.
    """
    from boltz.main import check_inputs, download_boltz2, process_inputs

    cache.mkdir(parents=True, exist_ok=True)
    mol_dir = cache / "mols"
    download_boltz2(cache)

    boltz_run_dir = boltz_prep_dir / f"boltz_prep_{yaml_path.stem}"
    boltz_run_dir.mkdir(parents=True, exist_ok=True)

    ready = not force and _boltz_prep_manifest_ready(
        boltz_run_dir,
        boltz_all_atom=boltz_all_atom,
    )
    if not ready:
        if boltz_all_atom:
            _ensure_boltz_all_atom_env()
        install_glycan_parsing()
        data_list = check_inputs(yaml_path)
        process_inputs(
            data=data_list,
            out_dir=boltz_run_dir,
            ccd_path=cache / "ccd.pkl",
            mol_dir=mol_dir,
            msa_server_url=msa_server_url,
            msa_pairing_strategy="greedy",
            use_msa_server=use_msa_server,
            boltz2=True,
            preprocessing_threads=1,
        )
    _finalize_boltz_prep(boltz_run_dir, boltz_all_atom=boltz_all_atom)
    return boltz_run_dir


def quotient_space_sampling_for_checkpoint(checkpoint_path: Path | None) -> bool:
    """Whether Boltz sampling should use quotient-space ODE updates (horizontal projection).

    When a fine-tuned checkpoint was produced with true-quotient loss
    (``loss_type`` is ``true-quotient`` in ``training_summary.json``),
    inference must match training (see arXiv:2604.21809); otherwise use Boltz default
    sampling (no quotient projection in the Euler step).

    Reads ``training_summary.json`` beside ``checkpoint_path`` when present.
    If missing, falls back to directory-name heuristics (e.g. ``sft_true-quotient``).

    Parameters
    ----------
    checkpoint_path:
        Path to a ``.pt`` state dict (e.g. ``boltz2_finetuned_final.pt``) or ``None`` for baseline inference.

    Returns
    -------
    bool
        ``True`` only for true-quotient–trained checkpoints.
    """
    if checkpoint_path is None:
        return False
    ckpt = Path(checkpoint_path).expanduser().resolve()
    summary_path = ckpt.parent / "training_summary.json"
    if summary_path.is_file():
        with open(summary_path, encoding="utf-8") as f:
            payload = json.load(f)
        cfg = payload.get("config") or {}
        if "quotient_space_sampling" in cfg:
            return bool(cfg["quotient_space_sampling"])
        lt = cfg.get("loss_type")
        if lt is not None:
            return str(lt) == "true-quotient"
    parent = ckpt.parent.name
    return "true-quotient" in parent


def predict_sample_atom_coords_numpy(bundle: BoltzInferenceBundle):
    """Run one Boltz-2 structure sample and return coordinates for all real atoms.

    Processed ``structures/*.npz`` topology bundles often store placeholder zeros
    in the ``coords`` arrays.  This helper runs the loaded Boltz-2 model once
    (using ``predict_args`` from the bundle) and returns a physical pose in
    Boltz atom order.

    Returns
    -------
    numpy.ndarray
        Shape ``(n_atoms, 3)``, dtype ``float32``, coordinates in ångströms.
    """
    import numpy as np

    model = bundle.model
    # All-atom bundles carry two batches: ``batch`` is the H+heavy expanded batch
    # (matching ``core`` / ``atom_mask`` / ``network_kwargs``) and ``heavy_batch``
    # is the pre-expansion heavy-only batch retained for reference geometry.
    # The returned pose must be consistent with the (all-atom) bundle the caller
    # holds, so use ``bundle.batch`` for all-atom bundles.  Only fall back to
    # ``heavy_batch`` for non-all-atom bundles, where ``batch`` and
    # ``heavy_batch`` are the same object (or ``heavy_batch`` is ``None``).
    if getattr(bundle, "all_atom_topology", None) is not None:
        batch = bundle.batch
    else:
        batch = getattr(bundle, "heavy_batch", None) or bundle.batch
    pa = model.predict_args
    model.eval()
    with torch.inference_mode():
        out = model(
            batch,
            recycling_steps=pa["recycling_steps"],
            num_sampling_steps=pa["sampling_steps"],
            diffusion_samples=pa["diffusion_samples"],
            max_parallel_samples=pa["max_parallel_samples"],
            run_confidence_sequentially=True,
        )
    coords_b = out["sample_atom_coords"]
    mask = batch["atom_pad_mask"][0].bool()
    xyz = coords_b[0, mask].float().cpu().numpy()
    return np.asarray(xyz, dtype=np.float32)


def build_boltz_inference_session(
    *,
    yaml_path: Path,
    cache: Path,
    boltz_prep_dir: Path,
    device: torch.device,
    diffusion_steps: int,
    recycling_steps: int = 3,
    kernels: bool = False,
    quotient_space_sampling: bool = False,
    activation_checkpointing: bool = False,
    inference_dtype: "torch.dtype | None" = None,
    compile_model: bool = False,
    compile_mode: str = "reduce-overhead",
    compile_batch_pad: int | None = None,
    use_msa_server: bool = False,
    msa_server_url: str = "https://api.colabfold.com",
    boltz_prep_disk_max_entries: int = 0,
    denoiser_variant: str | dict[str, Any] | None = None,
    sampling_solver: str = "euler",
    boltz_all_atom: bool = False,
    extend_all_atom: bool | None = None,
    multiplicity: int = 1,
    feats_perturbation: Any | None = None,
    z_affine_fn: Any | None = None,
) -> BoltzInferenceBundle:
    """Load Boltz-2 from checkpoint, preprocess ``yaml_path``, and build a :class:`BoltzSamplerCore`.

    Default ``recycling_steps=3`` and the caller's ``diffusion_steps`` (passed as
    model ``sampling_steps``) match the official ``boltz predict`` CLI defaults
    documented in the upstream ``docs/prediction.md`` (``--recycling_steps 3``,
    ``--sampling_steps 200``).  ``step_scale`` and other diffusion hyperparameters
    follow ``Boltz2DiffusionParams`` from the Boltz checkpoint.

    Parameters
    ----------
    quotient_space_sampling:
        If True, reverse-diffusion steps project velocities through :math:`P_x`
        in the mask-centered shape frame. This removes rotational vertical
        motion while retaining Boltz's random translation as an auxiliary draw
        in the TPS extended state.
        If False, use Boltz default updates (same as pretrained inference).
    activation_checkpointing:
        If True, enable activation (gradient) checkpointing in the Boltz-2 trunk
        (Pairformer) and MSA modules.  This trades recomputation for lower peak
        VRAM during training-mode forward passes.  Note: Boltz-2 guards
        checkpointing with ``self.training``, so it only activates when the
        module is in training mode.  Rollout and trunk feature extraction use
        ``eval()`` mode, so checkpointing has no effect there.  This flag is
        provided for future use cases where the Boltz trunk is run with gradients.
    inference_dtype:
        When set to ``torch.bfloat16`` (recommended) or ``torch.float16``, the
        200-step denoising loop runs each ``preconditioned_network_forward`` call
        inside ``torch.autocast``.  This roughly halves the activation memory
        on the Boltz GPU during rollout, allowing larger ``n_structures_per_round``
        or freeing headroom for a vectorised ``multiplicity`` batch.
        The trunk feature extraction (``boltz2_trunk_to_network_kwargs``) is
        unaffected and remains in the model's native precision.
        ``None`` (default) uses no autocast, matching the original behaviour.
    compile_model:
        When ``True``, wrap ``diffusion.preconditioned_network_forward`` with
        ``torch.compile(mode="reduce-overhead")``.  Amortises kernel-launch
        overhead over the 200 denoising steps.  Requires a warm-up pass on the
        first rollout; subsequent rollouts are faster.  See :class:`BoltzSamplerCore`.
    use_msa_server:
        When ``True``, pass ``use_msa_server=True`` to upstream ``process_inputs`` so
        Boltz can fetch MSAs from the ColabFold / mmseqs2 server (see Boltz
        ``docs/prediction.md``).  Requires network access on the preprocessing
        step.  **Important:** if the Boltz YAML sets ``msa: empty`` on a protein,
        that chain still runs in single-sequence mode; omit ``msa`` or point to
        a ``.a3m`` file to use evolutionary information.
    msa_server_url:
        ColabFold API base URL passed to ``process_inputs`` (Boltz default matches
        the ``boltz predict --msa_server_url`` default).
    """
    from dataclasses import asdict

    from boltz.data.module.inferencev2 import Boltz2InferenceDataModule
    from boltz.data.types import Manifest
    from boltz.main import (
        Boltz2DiffusionParams,
        BoltzSteeringParams,
        MSAModuleArgs,
        PairformerArgsV2,
        check_inputs,
        download_boltz2,
        process_inputs,
    )
    from boltz.model.models.boltz2 import Boltz2

    from tps_cofolding.backends.boltz.boltz2_trunk import boltz2_trunk_to_network_kwargs
    from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore

    dist = getattr(torch, "distributed", None)
    dist_ready = (
        dist is not None
        and dist.is_available()
        and dist.is_initialized()
    )
    rank = dist.get_rank() if dist_ready else 0

    cache.mkdir(parents=True, exist_ok=True)
    mol_dir = cache / "mols"
    if rank == 0:
        download_boltz2(cache)
    if dist_ready:
        dist.barrier()

    from tps_cofolding.backends.boltz.prep_disk_cache import apply_prep_disk_lru  # noqa: PLC0415

    if rank == 0:
        apply_prep_disk_lru(boltz_prep_dir, yaml_path.stem, boltz_prep_disk_max_entries)

    boltz_run_dir = boltz_prep_dir / f"boltz_prep_{yaml_path.stem}"
    boltz_run_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = boltz_run_dir / "processed" / "manifest.json"
    need_preprocess = not _boltz_prep_manifest_ready(
        boltz_run_dir,
        boltz_all_atom=boltz_all_atom,
    )
    if rank == 0 and need_preprocess:
        if boltz_all_atom:
            _ensure_boltz_all_atom_env()
        install_glycan_parsing()
        data_list = check_inputs(yaml_path)
        if use_msa_server:
            import logging as _logging  # noqa: PLC0415

            _logging.getLogger(__name__).info(
                "Boltz preprocessing: use_msa_server=True (MSA via %s). "
                "Ensure proteins do not use msa: empty if you want ColabFold MSAs.",
                msa_server_url,
            )
        process_inputs(
            data=data_list,
            out_dir=boltz_run_dir,
            ccd_path=cache / "ccd.pkl",
            mol_dir=mol_dir,
            msa_server_url=msa_server_url,
            msa_pairing_strategy="greedy",
            use_msa_server=use_msa_server,
            boltz2=True,
            preprocessing_threads=1,
        )
        _finalize_boltz_prep(boltz_run_dir, boltz_all_atom=boltz_all_atom)
    if dist_ready:
        dist.barrier()

    manifest = Manifest.load(manifest_path)
    if not manifest.records:
        raise RuntimeError("No records in manifest after preprocessing.")

    processed_dir = boltz_run_dir / "processed"
    dm = Boltz2InferenceDataModule(
        manifest=manifest,
        target_dir=processed_dir / "structures",
        msa_dir=processed_dir / "msa",
        mol_dir=mol_dir,
        num_workers=0,
        constraints_dir=processed_dir / "constraints"
        if (processed_dir / "constraints").exists()
        else None,
        template_dir=processed_dir / "templates"
        if (processed_dir / "templates").exists()
        else None,
        extra_mols_dir=processed_dir / "mols"
        if (processed_dir / "mols").exists()
        else None,
    )
    loader = dm.predict_dataloader()
    batch = next(iter(loader))
    batch = dm.transfer_batch_to_device(batch, device, dataloader_idx=0)

    diffusion_params = Boltz2DiffusionParams()
    pairformer_args = PairformerArgsV2(activation_checkpointing=activation_checkpointing)
    msa_args = MSAModuleArgs(
        subsample_msa=True,
        num_subsampled_msa=1024,
        use_paired_feature=True,
        activation_checkpointing=activation_checkpointing,
    )
    steering = BoltzSteeringParams()
    steering.fk_steering = False
    steering.physical_guidance_update = False
    steering.contact_guidance_update = False

    if activation_checkpointing:
        import logging as _logging  # noqa: PLC0415
        _logging.getLogger(__name__).info(
            "Boltz-2: activation checkpointing enabled in Pairformer + MSA modules "
            "(takes effect only when modules are in training mode)."
        )

    ckpt = cache / "boltz2_conf.ckpt"
    predict_args = {
        "recycling_steps": recycling_steps,
        "sampling_steps": diffusion_steps,
        "diffusion_samples": 1,
        "max_parallel_samples": None,
        "write_confidence_summary": True,
        "write_full_pae": False,
        "write_full_pde": False,
    }

    model = Boltz2.load_from_checkpoint(
        str(ckpt),
        strict=True,
        predict_args=predict_args,
        map_location="cpu",
        diffusion_process_args=asdict(diffusion_params),
        ema=False,
        use_kernels=kernels,
        pairformer_args=asdict(pairformer_args),
        msa_args=asdict(msa_args),
        steering_args=asdict(steering),
    )
    model.to(device)

    if denoiser_variant is not None:
        from tps_cofolding.models.registry import (
            apply_score_model_variant,
            parse_denoiser_variant_config,
        )
        from tps_cofolding.core.inference.vanilla_score_snapshot import snapshot_vanilla_score_model

        dv_cfg = parse_denoiser_variant_config(denoiser_variant)
        if dv_cfg.variant == "equiformer":
            teacher = snapshot_vanilla_score_model(model)
            if teacher is not None:
                model._equiformer_distill_teacher = teacher  # noqa: SLF001
        apply_score_model_variant(model, dv_cfg)

    atom_mask, network_kwargs = boltz2_trunk_to_network_kwargs(
        model,
        batch,
        recycling_steps=recycling_steps,
        feats_perturbation=feats_perturbation,
        z_affine_fn=z_affine_fn,
    )
    for k, v in list(network_kwargs.items()):
        if hasattr(v, "to"):
            network_kwargs[k] = v.to(device)
    if isinstance(network_kwargs.get("feats"), dict):
        network_kwargs["feats"] = {
            fk: fv.to(device) if hasattr(fv, "to") else fv
            for fk, fv in network_kwargs["feats"].items()
        }

    diffusion = model.structure_module
    core = BoltzSamplerCore(
        diffusion,
        atom_mask,
        network_kwargs,
        multiplicity=int(multiplicity),
        quotient_space_sampling=quotient_space_sampling,
        inference_dtype=inference_dtype,
        compile_model=compile_model,
        compile_mode=compile_mode,
        compile_batch_pad=compile_batch_pad,
        sampling_solver=sampling_solver,
    )
    core.build_schedule(diffusion_steps)

    structs = sorted((processed_dir / "structures").glob("*.npz"))
    topo_npz = structs[0] if structs else None

    bundle = BoltzInferenceBundle(
        model=model,
        core=core,
        atom_mask=atom_mask,
        network_kwargs=network_kwargs,
        batch=batch,
        processed_dir=processed_dir,
        boltz_run_dir=boltz_run_dir,
        topo_npz=topo_npz,
    )
    do_extend = (
        extend_all_atom if extend_all_atom is not None else boltz_all_atom
    )
    if do_extend:
        bundle = apply_all_atom_extension(bundle, device=device)
    return bundle


def apply_all_atom_extension(
    bundle: BoltzInferenceBundle,
    *,
    device: torch.device,
) -> BoltzInferenceBundle:
    """Expand an inference bundle to joint all-atom (H + heavy) mode."""
    from tps_cofolding.backends.boltz.all_atom_batch import (
        expand_boltz_batch_for_all_atom,
        expand_network_kwargs_for_all_atom,
    )
    from tps_cofolding.backends.boltz.boltz2_trunk import (
        recompute_diffusion_conditioning_for_all_atom,
    )
    from tps_cofolding.io.all_atom_topology import (
        build_all_atom_topology,
        ensure_chain_mol_types,
        validate_heavy_inventory,
    )
    from tps_cofolding.io.boltz_npz_export import load_topo

    if bundle.topo_npz is None:
        raise ValueError("all-atom mode requires bundle.topo_npz")

    structure, _n_struct = load_topo(bundle.topo_npz)
    heavy_batch = bundle.batch
    from tps_cofolding.io.ligand_h_inventory import resolve_mol_dirs_for_bundle

    mol_dirs = resolve_mol_dirs_for_bundle(bundle)
    pH = 7.0
    aa_topo = None
    if bundle.processed_dir is not None:
        from tps_cofolding.backends.boltz.boltz_prep_validation import (  # noqa: PLC0415
            load_all_atom_inventory,
            save_all_atom_inventory,
            validate_h_inventory_stamp,
        )
        from tps_cofolding.io.all_atom_topology import h_inventory_fingerprint
        from tps_cofolding.io.allatom.ccd_templates import CCDTemplateCache, default_ccd_cif_path
        from tps_cofolding.io.allatom.protonation import PROTONATION_POLICY_ID

        aa_topo = load_all_atom_inventory(bundle.processed_dir)
        if aa_topo is not None:
            h_hash = h_inventory_fingerprint(aa_topo, pH=pH)
            ccd_sha = None
            ccd_path = default_ccd_cif_path()
            if ccd_path.is_file():
                ccd_sha = CCDTemplateCache(ccd_cif_path=ccd_path).cache_fingerprint()
            validate_h_inventory_stamp(
                bundle.processed_dir,
                expected_pH=pH,
                expected_hash=h_hash,
                expected_ccd_cache_sha256=ccd_sha,
                expected_protonation_policy_id=PROTONATION_POLICY_ID,
            )

    if aa_topo is None:
        aa_topo = build_all_atom_topology(
            structure,
            batch=heavy_batch,
            mol_dirs=mol_dirs,
            processed_dir=bundle.processed_dir,
            pH=pH,
        )
        if bundle.processed_dir is not None:
            from tps_cofolding.backends.boltz.boltz_prep_validation import (  # noqa: PLC0415
                save_all_atom_inventory,
            )
            from tps_cofolding.io.all_atom_topology import (
                _resolve_reference_coords_for_inventory,
            )

            ref_coords = _resolve_reference_coords_for_inventory(
                structure,
                None,
                batch=heavy_batch,
                processed_dir=bundle.processed_dir,
            )
            save_all_atom_inventory(
                bundle.processed_dir,
                aa_topo,
                ref_coords,
                pH=pH,
            )

    # an inventory pickled before chain_mol_types existed takes them from the structure
    aa_topo = ensure_chain_mol_types(aa_topo, structure)

    from tps_cofolding.io.all_atom_topology import _resolve_reference_coords_for_inventory

    ref_coords = getattr(bundle, "reference_coords_angstrom", None)
    if ref_coords is None:
        ref_coords = _resolve_reference_coords_for_inventory(
            structure,
            None,
            batch=heavy_batch,
            processed_dir=bundle.processed_dir,
        )

    validate_heavy_inventory(structure, heavy_batch, aa_topo)
    from tps_cofolding.physics.openmm.boltz_omm_mapping import log_all_atom_topology_counts

    log_all_atom_topology_counts(
        target_label=bundle.topo_npz.stem if bundle.topo_npz else "unknown",
        aa_topo=aa_topo,
    )
    heavy_mask = aa_topo.heavy_atom_mask

    # Step 1: expand feats and flat atom-dim tensors (s_atom) to all-atom width
    # (padded to next multiple of 32 for windowed attention).
    batch = expand_boltz_batch_for_all_atom(
        bundle.batch, aa_topo, device=device, structure=structure,
    )
    network_kwargs = expand_network_kwargs_for_all_atom(
        bundle.network_kwargs,
        aa_topo,
        device=device,
    )

    # Step 2: recompute diffusion_conditioning on expanded feats.
    # atom_enc_bias / atom_dec_bias are in windowed form and cannot be expanded
    # atom-by-atom; to_keys is a callable.  Re-run diffusion_conditioning using
    # the existing token-level s_trunk / z_trunk and the newly expanded feats.
    network_kwargs = recompute_diffusion_conditioning_for_all_atom(
        bundle.model,
        network_kwargs,
        network_kwargs["feats"],
    )

    atom_mask = batch["atom_pad_mask"].float()

    core = type(bundle.core)(
        bundle.core.diffusion,
        atom_mask,
        network_kwargs,
        multiplicity=bundle.core.multiplicity,
        quotient_space_sampling=bundle.core.quotient_space_sampling,
        inference_dtype=bundle.core.inference_dtype,
        compile_model=getattr(bundle.core, "compile_model", False),
        compile_mode=getattr(bundle.core, "compile_mode", "reduce-overhead"),
        sampling_solver=getattr(bundle.core, "sampling_solver", "euler"),
    )
    if hasattr(bundle.core, "_schedule"):
        core._schedule = bundle.core._schedule
    if hasattr(bundle.core, "_num_sampling_steps"):
        core._num_sampling_steps = bundle.core._num_sampling_steps

    heavy_mask_t = torch.as_tensor(heavy_mask, dtype=torch.bool, device=device)
    # Pad heavy_atom_mask to n_pad (window-aligned) so it matches atom_mask.
    n_pad_atoms = int(atom_mask.shape[-1])
    if heavy_mask_t.dim() == 1:
        heavy_mask_t = heavy_mask_t.unsqueeze(0)
    if heavy_mask_t.shape[-1] < n_pad_atoms:
        pad_len = n_pad_atoms - heavy_mask_t.shape[-1]
        heavy_mask_t = torch.cat(
            [heavy_mask_t, torch.zeros(1, pad_len, dtype=torch.bool, device=device)],
            dim=-1,
        )

    return BoltzInferenceBundle(
        model=bundle.model,
        core=core,
        atom_mask=atom_mask,
        network_kwargs=network_kwargs,
        batch=batch,
        processed_dir=bundle.processed_dir,
        boltz_run_dir=bundle.boltz_run_dir,
        topo_npz=bundle.topo_npz,
        all_atom_topology=aa_topo,
        heavy_atom_mask=heavy_mask_t,
        heavy_batch=heavy_batch,
        reference_coords_angstrom=ref_coords,
    )


def build_boltz_inference_bundle_given_model(
    model: Any,
    *,
    yaml_path: Path,
    cache: Path,
    boltz_prep_dir: Path,
    device: torch.device,
    diffusion_steps: int,
    recycling_steps: int = 3,
    kernels: bool = False,  # noqa: ARG001 — API parity; Boltz2 already loaded
    quotient_space_sampling: bool = False,
    activation_checkpointing: bool = False,  # noqa: ARG001
    inference_dtype: "torch.dtype | None" = None,
    compile_model: bool = False,
    compile_mode: str = "reduce-overhead",
    compile_batch_pad: int | None = None,
    use_msa_server: bool = False,
    msa_server_url: str = "https://api.colabfold.com",
    boltz_prep_disk_max_entries: int = 0,
    sampling_solver: str = "euler",
    boltz_all_atom: bool = False,
    extend_all_atom: bool | None = None,
    multiplicity: int = 1,
) -> BoltzInferenceBundle:
    """Build a :class:`BoltzInferenceBundle` for ``yaml_path`` using an existing Boltz-2 model.

    Skips ``load_from_checkpoint`` — reuse the same weights across pool targets.  Only
    runs preprocessing when needed, trunk forward, and :class:`BoltzSamplerCore` setup.
    """
    from boltz.data.module.inferencev2 import Boltz2InferenceDataModule
    from boltz.data.types import Manifest
    from boltz.main import check_inputs, process_inputs

    from tps_cofolding.backends.boltz.boltz2_trunk import boltz2_trunk_to_network_kwargs
    from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore

    dist = getattr(torch, "distributed", None)
    dist_ready = dist is not None and dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if dist_ready else 0

    from tps_cofolding.backends.boltz.prep_disk_cache import apply_prep_disk_lru  # noqa: PLC0415

    cache.mkdir(parents=True, exist_ok=True)
    mol_dir = cache / "mols"

    if rank == 0:
        apply_prep_disk_lru(boltz_prep_dir, yaml_path.stem, boltz_prep_disk_max_entries)

    boltz_run_dir = boltz_prep_dir / f"boltz_prep_{yaml_path.stem}"
    boltz_run_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = boltz_run_dir / "processed" / "manifest.json"
    need_preprocess = not _boltz_prep_manifest_ready(
        boltz_run_dir,
        boltz_all_atom=boltz_all_atom,
    )

    if rank == 0 and need_preprocess:
        if boltz_all_atom:
            _ensure_boltz_all_atom_env()
        install_glycan_parsing()
        data_list = check_inputs(yaml_path)
        if use_msa_server:
            import logging as _logging  # noqa: PLC0415

            _logging.getLogger(__name__).info(
                "Boltz preprocessing (shared-model path): use_msa_server=True (MSA via %s).",
                msa_server_url,
            )
        process_inputs(
            data=data_list,
            out_dir=boltz_run_dir,
            ccd_path=cache / "ccd.pkl",
            mol_dir=mol_dir,
            msa_server_url=msa_server_url,
            msa_pairing_strategy="greedy",
            use_msa_server=use_msa_server,
            boltz2=True,
            preprocessing_threads=1,
        )
        _finalize_boltz_prep(boltz_run_dir, boltz_all_atom=boltz_all_atom)
    if dist_ready:
        dist.barrier()

    manifest = Manifest.load(manifest_path)
    if not manifest.records:
        raise RuntimeError("No records in manifest after preprocessing (shared-model path).")

    processed_dir = boltz_run_dir / "processed"
    dm = Boltz2InferenceDataModule(
        manifest=manifest,
        target_dir=processed_dir / "structures",
        msa_dir=processed_dir / "msa",
        mol_dir=mol_dir,
        num_workers=0,
        constraints_dir=processed_dir / "constraints"
        if (processed_dir / "constraints").exists()
        else None,
        template_dir=processed_dir / "templates"
        if (processed_dir / "templates").exists()
        else None,
        extra_mols_dir=processed_dir / "mols" if (processed_dir / "mols").exists() else None,
    )
    loader = dm.predict_dataloader()
    batch = next(iter(loader))
    batch = dm.transfer_batch_to_device(batch, device, dataloader_idx=0)

    param_dev = next(model.parameters()).device
    if param_dev != device:
        model.to(device)

    predict_args = getattr(model, "predict_args", None)
    if isinstance(predict_args, dict):
        predict_args["recycling_steps"] = recycling_steps
        predict_args["sampling_steps"] = diffusion_steps

    atom_mask, network_kwargs = boltz2_trunk_to_network_kwargs(
        model, batch, recycling_steps=recycling_steps
    )
    for k, v in list(network_kwargs.items()):
        if hasattr(v, "to"):
            network_kwargs[k] = v.to(device)
    if isinstance(network_kwargs.get("feats"), dict):
        network_kwargs["feats"] = {
            fk: fv.to(device) if hasattr(fv, "to") else fv
            for fk, fv in network_kwargs["feats"].items()
        }

    diffusion = model.structure_module
    core = BoltzSamplerCore(
        diffusion,
        atom_mask,
        network_kwargs,
        multiplicity=int(multiplicity),
        quotient_space_sampling=quotient_space_sampling,
        inference_dtype=inference_dtype,
        compile_model=compile_model,
        compile_mode=compile_mode,
        compile_batch_pad=compile_batch_pad,
        sampling_solver=sampling_solver,
    )
    core.build_schedule(diffusion_steps)

    structs = sorted((processed_dir / "structures").glob("*.npz"))
    topo_npz = structs[0] if structs else None

    bundle = BoltzInferenceBundle(
        model=model,
        core=core,
        atom_mask=atom_mask,
        network_kwargs=network_kwargs,
        batch=batch,
        processed_dir=processed_dir,
        boltz_run_dir=boltz_run_dir,
        topo_npz=topo_npz,
    )
    do_extend = (
        extend_all_atom if extend_all_atom is not None else boltz_all_atom
    )
    if do_extend:
        bundle = apply_all_atom_extension(bundle, device=device)
    return bundle

