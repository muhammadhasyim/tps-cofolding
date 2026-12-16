"""Preprocessing of a Boltz-2 input, checkpoint load, and the all-atom extension of a session.

Centralizes preprocessing, checkpoint loading, :class:`~tps_cofolding.backends.boltz2.sampler_core.BoltzSamplerCore`
construction, and schedule building for Boltz-2 rollouts and campaign tooling.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from tps_cofolding.backends.boltz2.glycans import install_glycan_parsing
from tps_cofolding.backends.boltz2.sampling_assets import ensure_boltz2_sampling_assets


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
    #: the folder the weights and ``mols/`` were read from (:func:`...cache_paths.boltz_cache_dir`)
    cache_dir: Path | None = field(default=None)


def _boltz_prep_manifest_ready(
    boltz_run_dir: Path,
    *,
    boltz_all_atom: bool = False,
) -> bool:
    """Return True when prep exists and matches the requested all-atom mode."""
    from tps_cofolding.backends.boltz2.prep_validation import boltz_prep_cache_ready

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
    from tps_cofolding.backends.boltz2.prep_validation import (
        validate_boltz_prep_all_atom_consistency,
        write_all_atom_mode_stamp,
    )

    processed_dir = boltz_run_dir / "processed"
    write_all_atom_mode_stamp(processed_dir, boltz_all_atom=boltz_all_atom)
    validate_boltz_prep_all_atom_consistency(processed_dir, all_atom=boltz_all_atom)


def boltz_input_with_located_files(yaml_path: Path, work_dir: Path) -> Path:
    """The Boltz input to hand to Boltz: ``yaml_path`` itself, or a copy whose file paths are absolute.

    Boltz reads the alignment (``msa``) and template (``cif``, ``pdb``) paths of an input against the working
    directory. They are located here by the rule of :mod:`tps_cofolding.campaign.files` instead (explicit root,
    working directory, folder of the input), so a run does not have to start in a particular folder. When every
    path is found in the working directory anyway the input is returned unchanged; otherwise a copy of the same
    name, with the located paths, is written under ``work_dir/located_input/``.
    """
    import yaml

    from tps_cofolding.campaign import files as campaign_files

    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return yaml_path
    changed = False

    def locate(holder: dict[str, Any], field_name: str, key: str) -> None:
        nonlocal changed
        raw = holder.get(field_name)
        if not isinstance(raw, str) or not raw.strip() or raw == "empty":
            return
        if Path(raw).expanduser().is_absolute() or Path(raw).exists():
            return
        holder[field_name] = str(
            campaign_files.existing_path(raw, key=f"{yaml_path.name}: {key}", campaign_file=yaml_path)
        )
        changed = True

    for i, entry in enumerate(data.get("sequences") or []):
        for kind, body in (entry.items() if isinstance(entry, dict) else ()):
            if isinstance(body, dict):
                locate(body, "msa", f"sequences[{i}].{kind}.msa")
    for i, template in enumerate(data.get("templates") or []):
        if isinstance(template, dict):
            for field_name in ("cif", "pdb"):
                locate(template, field_name, f"templates[{i}].{field_name}")
    if not changed:
        return yaml_path
    out = work_dir / "located_input" / yaml_path.name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return out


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
    sampling_solver: str = "euler",
    boltz_all_atom: bool = False,
    extend_all_atom: bool | None = None,
    multiplicity: int = 1,
    feats_perturbation: Any | None = None,
    z_affine_fn: Any | None = None,
    ccd_cif_path: Path | None = None,
    override_method: str | None = None,
    use_potentials: bool = False,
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
        process_inputs,
    )
    from boltz.model.models.boltz2 import Boltz2

    from tps_cofolding.backends.boltz2.trunk import boltz2_trunk_to_network_kwargs
    from tps_cofolding.backends.boltz2.sampler_core import BoltzSamplerCore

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
        ensure_boltz2_sampling_assets(cache)
    if dist_ready:
        dist.barrier()

    from tps_cofolding.backends.boltz2.prep_disk_cache import apply_prep_disk_lru  # noqa: PLC0415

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
        data_list = check_inputs(boltz_input_with_located_files(yaml_path, boltz_run_dir))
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

    from tps_cofolding.backends.boltz2.properties import normalize_boltz_method

    normalized_method = normalize_boltz_method(override_method)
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
        override_method=normalized_method,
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
    steering.fk_steering = bool(use_potentials)
    steering.physical_guidance_update = bool(use_potentials)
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
        cache_dir=cache,
    )
    do_extend = (
        extend_all_atom if extend_all_atom is not None else boltz_all_atom
    )
    if do_extend:
        bundle = apply_all_atom_extension(bundle, device=device, ccd_cif_path=ccd_cif_path)
    return bundle


def apply_all_atom_extension(
    bundle: BoltzInferenceBundle,
    *,
    device: torch.device,
    ccd_cif_path: Path | None = None,
) -> BoltzInferenceBundle:
    """Expand an inference bundle to joint all-atom (H + heavy) mode.

    ``ccd_cif_path`` is the wwPDB ``components.cif`` the hydrogen inventory is built from; it is needed when
    the prepared input holds no inventory yet.
    """
    from tps_cofolding.backends.boltz2.all_atom_batch import (
        expand_boltz_batch_for_all_atom,
        expand_network_kwargs_for_all_atom,
    )
    from tps_cofolding.backends.boltz2.trunk import recompute_diffusion_conditioning_for_all_atom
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
        from tps_cofolding.backends.boltz2.prep_validation import (
            load_all_atom_inventory,
            save_all_atom_inventory,
            validate_h_inventory_stamp,
        )
        from tps_cofolding.io.all_atom_topology import h_inventory_fingerprint
        from tps_cofolding.io.allatom.ccd_templates import CCDTemplateCache
        from tps_cofolding.io.allatom.protonation import PROTONATION_POLICY_ID

        aa_topo = load_all_atom_inventory(bundle.processed_dir)
        if aa_topo is not None:
            h_hash = h_inventory_fingerprint(aa_topo, pH=pH)
            ccd_sha = None
            ccd_path = Path(ccd_cif_path) if ccd_cif_path is not None else None
            if ccd_path is not None and ccd_path.is_file():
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
            ccd_cif_path=ccd_cif_path,
        )
        if bundle.processed_dir is not None:
            from tps_cofolding.backends.boltz2.prep_validation import save_all_atom_inventory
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
                ccd_cif_path=ccd_cif_path,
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
    from tps_cofolding.backends.boltz2.all_atom_batch import log_all_atom_topology_counts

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
        compile_batch_pad=getattr(bundle.core, "compile_batch_pad", None),
        compile_batch_buckets=getattr(bundle.core, "compile_batch_buckets", None),
        compile_dynamic_batch=getattr(bundle.core, "compile_dynamic_batch", False),
        sampling_solver=getattr(bundle.core, "sampling_solver", "euler"),
        record_tilt_direction=getattr(bundle.core, "record_tilt_direction", False),
        tempering_gate=getattr(bundle.core, "tempering_gate", None),
        tempering_direction=getattr(bundle.core, "tempering_direction", "prefix_velocity"),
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
        cache_dir=bundle.cache_dir,
    )


