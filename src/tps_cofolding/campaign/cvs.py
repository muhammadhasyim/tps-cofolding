"""The CV function a campaign asks for."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any
import numpy as np
import torch

from tps_cofolding.cvs.builders import cv_names_require_topo_npz
from tps_cofolding.enhanced.from_campaign import BiasConfig, composite_cv_names_for_bias
from tps_cofolding.cvs.registry import domain_cv_parts, make_gpu_cv_fn_from_specs
from tps_cofolding.cvs.campaign_inputs import (
    _atom_keys_from_kernel_session,
    _live_atom_count,
    _native_cache_dir,
    _resolve_benchmark,
    _resolve_target_name,
    _resolve_topo_npz,
    _study_block,
)
from tps_cofolding.cvs.reference_states import (
    _ensure_mdd_native_ang,
    _load_reference_states,
    _pad_reference_state,
    _reference_state_atom_indices,
    _reference_state_selection_specs,
    _selection_masks_from_atom_keys,
)

__all__ = [
    "build_extended_study_cv_fn",
    "build_study_cv_fn_with_context",
]


def build_study_cv_fn_with_context(
    campaign_cfg: dict[str, Any],
    bias_cfg: BiasConfig,
    *,
    target: str | None = None,
    kernel_context: dict[str, Any] | None = None,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Build CV function using optional kernel session context (torchmd ca_indices)."""
    cv_names = composite_cv_names_for_bias(bias_cfg)
    benchmark = _resolve_benchmark(campaign_cfg)
    resolved_target = target or _resolve_target_name(campaign_cfg)
    study = _study_block(campaign_cfg)

    if benchmark == "chignolin":
        from tps_cofolding.cvs.campaign_inputs import ca_indices_from_atom_keys
        from tps_cofolding.cvs.chignolin_hbonds import HILL_CV_NAMES, make_chignolin_hill_cv_fn

        if kernel_context is None or kernel_context.get("session") is None:
            raise ValueError("chignolin CV build requires kernel_context with session")
        session = kernel_context["session"]
        atom_keys = _atom_keys_from_kernel_session(session, campaign_cfg)
        bundle = getattr(session, "bundle", None)
        extras = [n for n in cv_names if str(n) not in HILL_CV_NAMES]
        reference_coords = None
        ca_indices = None
        needs_reference = any(
            str(n) in {"rmsd", "native_contacts", "lddt"} or str(n).startswith("rmsd_to_")
            for n in extras
        )
        needs_ca = any(str(n) in {"rg", "end_to_end", "rmsd", "native_contacts"} for n in extras)
        if needs_ca:
            aa_topo = getattr(bundle, "all_atom_topology", None) if bundle is not None else None
            if aa_topo is not None and hasattr(aa_topo, "atom_keys"):
                ca_indices = ca_indices_from_atom_keys(aa_topo.atom_keys)
            else:
                ca_indices = np.asarray(
                    [i for i, key in enumerate(atom_keys) if str(key[2]).upper() == "CA"],
                    dtype=np.int64,
                )
        if needs_reference:
            # Must match Boltz rollout atom count, not torchmd_all_atom BM cache.
            ref = getattr(bundle, "reference_coords_angstrom", None) if bundle is not None else None
            if ref is None:
                raise ValueError(
                    "chignolin dump CVs rmsd/native_contacts require "
                    "bundle.reference_coords_angstrom matching live atom count "
                    f"(atom_keys={len(atom_keys)})",
                )
            reference_coords = np.asarray(ref, dtype=np.float64)
            if reference_coords.ndim == 3:
                reference_coords = reference_coords[0]
            if int(reference_coords.shape[0]) != len(atom_keys):
                raise ValueError(
                    "chignolin reference_coords atom count mismatch: "
                    f"ref={reference_coords.shape[0]} atom_keys={len(atom_keys)}",
                )
        n_live_chig = _live_atom_count(kernel_context) or len(atom_keys)
        if reference_coords is not None and int(reference_coords.shape[0]) < n_live_chig:
            padded_ref = np.zeros((n_live_chig, 3), dtype=np.float64)
            padded_ref[: int(reference_coords.shape[0])] = reference_coords
            reference_coords = padded_ref
        session_mask_chig = _session_real_atom_mask(session, n_live=n_live_chig)
        extra_chig_kwargs: dict[str, Any] = {"n_atoms": n_live_chig}
        if ca_indices is None and session_mask_chig is not None:
            extra_chig_kwargs["atom_mask"] = session_mask_chig
        prebuilt = _session_cv_factory_kwargs(
            session,
            [str(n) for n in cv_names],
            campaign_cfg=campaign_cfg,
            kernel_context=kernel_context,
            reference_coords=(
                reference_coords
                if reference_coords is not None
                else getattr(bundle, "reference_coords_angstrom", None)
            ),
        )
        cv_fn, _, _ = make_chignolin_hill_cv_fn(
            atom_keys,
            cv_names=cv_names,
            reference_coords=reference_coords,
            ca_indices=ca_indices,
            **extra_chig_kwargs,
            **prebuilt,
        )
        return cv_fn

    if benchmark == "alanine":
        raise ValueError(
            "the alanine dipeptide benchmark is not part of this release; "
            "use chignolin or mdd campaigns instead.",
        )

    if benchmark == "torchmd":
        from tps_cofolding.cvs.campaign_inputs import ca_indices_from_atom_keys
        from tps_cofolding.io.native_cache import load_native_coords_angstrom

        if kernel_context is None or kernel_context.get("session") is None:
            raise ValueError("torchmd CV build requires kernel_context with session")
        session = kernel_context["session"]
        aa_topo = getattr(session.bundle, "all_atom_topology", None)
        if aa_topo is None:
            raise RuntimeError("all_atom_topology required for torchmd study")
        ca_indices = ca_indices_from_atom_keys(aa_topo.atom_keys)
        cache_dir = _native_cache_dir(campaign_cfg, needed_by="the torchmd benchmark")
        native_ang = load_native_coords_angstrom(resolved_target, cache_dir=cache_dir)
        cv_fn, _, _ = make_gpu_cv_fn_from_specs(
            list(cv_names),
            reference_coords=native_ang,
            ca_indices=ca_indices,
            scale_distance_to_nm=True,
        )
        return cv_fn

    from tps_cofolding.io.native_cache import load_native_coords_angstrom

    name_list = [str(n) for n in cv_names]
    reference_states, reference_sources = _load_reference_states(
        campaign_cfg, name_list,
    )
    needs_topo = cv_names_require_topo_npz(name_list)
    needs_generic_ref = needs_topo or any(
        n in {"rmsd", "native_contacts", "lddt"} for n in name_list
    )
    native_ang = None
    cache_dir = None
    if needs_generic_ref:
        cache_dir = _native_cache_dir(
            campaign_cfg, needed_by=f"the reference structure of {resolved_target!r} (CVs {name_list})",
        )
        native_ang = load_native_coords_angstrom(resolved_target, cache_dir=cache_dir)
    topo_npz = _resolve_topo_npz(campaign_cfg) if needs_topo else None
    session = (kernel_context or {}).get("session")
    if native_ang is not None:
        native_ang = _ensure_mdd_native_ang(
            session,
            native_ang,
            target=resolved_target,
            topo_npz=topo_npz,
            cache_dir=cache_dir,
        )
    # Boltz live coords are window-padded; natives are unpadded structure width.
    n_live = _live_atom_count(kernel_context)
    reference_atom_indices = _reference_state_atom_indices(
        reference_states,
        reference_sources,
        session=session,
        campaign_cfg=campaign_cfg,
    )
    if n_live is not None:
        if reference_states and reference_atom_indices is None:
            from tps_cofolding.cvs.reference_checks import ensure_mdd_reference_states_match_kernel

            reference_states = ensure_mdd_reference_states_match_kernel(
                reference_states,
                reference_sources,
                session=session,
                campaign_cfg=campaign_cfg,
                n_live=n_live,
                topo_npz=topo_npz,
            )
            reference_states = {
                state: _pad_reference_state(ref, mask, n_live, state=state)
                for state, (ref, mask) in reference_states.items()
            }
        if native_ang is not None and int(native_ang.shape[0]) < n_live:
            padded = np.zeros((n_live, 3), dtype=np.float64)
            padded[: int(native_ang.shape[0])] = native_ang
            native_ang = padded
    selection_specs = _reference_state_selection_specs(campaign_cfg, name_list)
    reference_state_selections: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None
    if selection_specs:
        if reference_atom_indices is not None:
            raise ValueError(
                "align_residues/measure_residues need reference_states in the live atom "
                "layout; the compacted Cα-by-residue layout cannot be selected by residue",
            )
        atom_keys = _atom_keys_from_kernel_session(session, campaign_cfg)
        width = int(reference_states[next(iter(selection_specs))][0].shape[0])
        reference_state_selections = {
            state: _selection_masks_from_atom_keys(spec, atom_keys, width, state=state)
            for state, spec in selection_specs.items()
        }
    funnel_kwargs = _funnel_factory_kwargs(study)
    domain_kwargs = _domain_factory_kwargs(campaign_cfg, name_list, session)
    all_atom_topology = None
    if session is not None:
        bundle = getattr(session, "bundle", session)
        all_atom_topology = getattr(bundle, "all_atom_topology", None)
    session_atom_mask = _session_real_atom_mask(session, n_live=n_live)
    mask_kwargs: dict[str, Any] = {}
    if session_atom_mask is not None:
        mask_kwargs["atom_mask"] = session_atom_mask
    pocket_plddt_kwargs = _pocket_plddt_factory_kwargs(session, name_list)
    session_cv_kwargs = _session_cv_factory_kwargs(
        session,
        name_list,
        campaign_cfg=campaign_cfg,
        kernel_context=kernel_context,
        reference_coords=native_ang,
    )
    cv_fn, _, _ = make_gpu_cv_fn_from_specs(
        name_list,
        reference_coords=native_ang,
        topo_npz=topo_npz,
        all_atom_topology=all_atom_topology,
        scale_distance_to_nm=True,
        reference_states=reference_states or None,
        reference_state_atom_indices=reference_atom_indices,
        reference_state_selections=reference_state_selections,
        **mask_kwargs,
        **funnel_kwargs,
        **domain_kwargs,
        **pocket_plddt_kwargs,
        **session_cv_kwargs,
    )
    return cv_fn


def _session_real_atom_mask(session: Any | None, *, n_live: int | None) -> torch.Tensor | None:
    """Extract 1-D real-atom mask from a Boltz session so 32-padded window slots are excluded."""
    if session is None:
        return None
    bundle = getattr(session, "bundle", session)
    raw = getattr(bundle, "atom_mask", None)
    if raw is None:
        core = getattr(bundle, "core", None)
        raw = getattr(core, "atom_mask", None) if core is not None else None
    if raw is None:
        return None
    mask = torch.as_tensor(raw).detach().cpu()
    if mask.ndim >= 2:
        mask = mask[0]
    mask = (mask.reshape(-1) > 0.5).to(dtype=torch.bool)
    if n_live is not None and int(mask.numel()) != int(n_live):
        if int(mask.numel()) < int(n_live):
            padded = torch.zeros(int(n_live), dtype=torch.bool)
            padded[: int(mask.numel())] = mask
            return padded
        return mask[: int(n_live)]
    return mask


def domain_atom_indices_from_keys(
    domains: Mapping[str, Any],
    names: Sequence[str],
    atom_keys: Sequence[tuple[str, int, str]],
) -> dict[str, torch.Tensor]:
    """Cα rows of each named domain; a domain is a list of ``{chain, residues: [first, last]}`` parts."""
    out: dict[str, torch.Tensor] = {}
    for name in names:
        parts = domains.get(name) if isinstance(domains, Mapping) else None
        if not parts:
            raise ValueError(f"study.domains has no domain {name!r} (needed by a domain_* CV)")
        rows = [
            i
            for i, (chain, resseq, atom) in enumerate(atom_keys)
            if str(atom).upper() == "CA"
            and any(
                str(chain) == str(p["chain"]) and int(p["residues"][0]) <= int(resseq) <= int(p["residues"][1])
                for p in parts
            )
        ]
        if len(rows) < 3:
            raise ValueError(f"study.domains[{name!r}] selects {len(rows)} Cα atoms of the live topology")
        out[name] = torch.as_tensor(rows, dtype=torch.long)
    return out


def _domain_factory_kwargs(
    campaign_cfg: dict[str, Any],
    name_list: Sequence[str],
    session: Any,
) -> dict[str, Any]:
    """``domain_atom_indices`` for ``domain_distance_*`` / ``domain_angle_*`` CVs, from ``study.domains``::

        domains:
          fab1: [{chain: A, residues: [1, 219]}, {chain: C, residues: [1, 213]}]
          fc:   [{chain: A, residues: [241, 451]}, {chain: B, residues: [241, 451]}]

    Residue numbers are live (per-chain resseq). Empty when the study names no domain CV.
    """
    names = sorted({d for n in name_list if (p := domain_cv_parts(str(n))) is not None for d in p[1]})
    if not names:
        return {}
    if session is None:
        raise ValueError("domain_* CVs need the kernel session's atom keys")
    atom_keys = _atom_keys_from_kernel_session(session, campaign_cfg)
    domains = _study_block(campaign_cfg).get("domains") or {}
    return {"domain_atom_indices": domain_atom_indices_from_keys(domains, names, atom_keys)}


def _session_cv_factory_kwargs(
    session: Any,
    name_list: list[str],
    *,
    campaign_cfg: dict[str, Any],
    kernel_context: dict[str, Any] | None,
    reference_coords: Any | None,
) -> dict[str, Any]:
    """``prebuilt_cv_fns`` for CVs that need the session's atom chemistry.

    AMARO energy CVs (``physics.cv``) label the live slots from the session
    topology; they reach the registry already built. Empty when the study
    names none of them, so other campaigns are untouched.
    """
    from tps_cofolding.cvs.model_chemistry import prebuilt_cv_fns_for_session, session_cv_names

    if not session_cv_names(name_list):
        return {}
    ref = reference_coords
    if ref is None and session is not None:
        bundle = getattr(session, "bundle", session)
        ref = getattr(bundle, "reference_coords_angstrom", None)
    fns = prebuilt_cv_fns_for_session(
        name_list,
        session,
        campaign_cfg=campaign_cfg,
        n_live=_live_atom_count(kernel_context),
        reference_coords=None if ref is None else np.asarray(ref, dtype=np.float64),
    )
    return {"prebuilt_cv_fns": fns}


def _pocket_plddt_factory_kwargs(
    session: Any,
    name_list: list[str],
) -> dict[str, Any]:
    """Refuse the ``pocket_plddt`` CV, which needs the confidence rescoring that this release does not include."""
    del session
    if "pocket_plddt" in name_list:
        raise ValueError(
            "the CV 'pocket_plddt' is not supported: this release does not include the confidence rescoring "
            "it is computed with; remove it from the CV lists of the run definition"
        )
    return {}


def _funnel_factory_kwargs(study: dict[str, Any]) -> dict[str, Any]:
    """Optional ``study.funnel:`` overrides for trypsin-style funnel CVs (Å)."""
    block = study.get("funnel")
    if not isinstance(block, dict):
        return {}
    out: dict[str, Any] = {}
    if block.get("anchor") is not None:
        out["funnel_anchor"] = block["anchor"]
    if block.get("axis") is not None:
        out["funnel_axis"] = block["axis"]
    if block.get("alpha") is not None:
        out["funnel_alpha"] = float(block["alpha"])
    if block.get("zcc_a") is not None:
        out["funnel_zcc_a"] = float(block["zcc_a"])
    if block.get("rcyl_a") is not None:
        out["funnel_rcyl_a"] = float(block["rcyl_a"])
    if block.get("cone_offset_a") is not None:
        out["funnel_cone_offset_a"] = float(block["cone_offset_a"])
    return out


def build_extended_study_cv_fn(
    campaign_cfg: dict[str, Any],
    bias_cfg: BiasConfig,
    *,
    aux_cvs: Sequence[str] | None = None,
    dump_cvs: Sequence[str] | None = None,
    kernel_context: dict[str, Any] | None = None,
) -> tuple[Callable[[torch.Tensor], torch.Tensor], int, tuple[str, ...]]:
    """Build CV fn returning wall-aware leading + dump extras + auxiliary CVs.

    Stored order is ``composite_cv_names_for_bias(bias)`` (bias CVs plus any
    wall-only derived CVs), then dump CVs not already present, then aux.
    ``leading_ndim`` remains ``len(bias.cvs)`` so OPES bias still sees only
    the leading bias-CV prefix (walls consume later columns).
    """
    leading_names = composite_cv_names_for_bias(bias_cfg)
    aux = tuple(str(c) for c in (aux_cvs or ()))
    dump = tuple(str(c) for c in (dump_cvs or ()))
    all_names = list(leading_names)
    for name in dump:
        if name not in all_names:
            all_names.append(name)
    for name in aux:
        if name not in all_names:
            all_names.append(name)

    extended_cfg = BiasConfig(
        engine=bias_cfg.engine,
        method=bias_cfg.method,
        cvs=tuple(all_names),
        kbt=bias_cfg.kbt,
        pace=bias_cfg.pace,
        params=dict(bias_cfg.params),
        walls=bias_cfg.walls,
    )
    cv_fn = build_study_cv_fn_with_context(
        campaign_cfg,
        extended_cfg,
        kernel_context=kernel_context,
    )
    return cv_fn, len(bias_cfg.cvs), aux
