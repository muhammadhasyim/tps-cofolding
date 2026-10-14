"""Factory helpers for building GPU-native OPES / TPS collective-variable callables.

All returned CV functions have the signature::

    cv_fn(coords: torch.Tensor) -> torch.Tensor

where *coords* is a ``(B, M, 3)`` or ``(M, 3)`` GPU tensor and the return
value is a scalar tensor on the same device.  No OPS Trajectory objects.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tps_cofolding.physics.cv.rdkit_exact.exact_cpu import EXACT_SUCOS_NAMES as PAPER_SUCOS_CV_NAMES
from tps_cofolding.backends.boltz.cv_geometric import (
    _residue_index_for_masked_points,
    native_contacts_q_from_coords,
    radius_of_gyration_from_coords,
    ramachandran_outlier_fraction,
)
from tps_cofolding.backends.boltz.cv_pose import (
    build_pose_cv_indexer,
    make_funnel_proj_cv,
    make_funnel_radial_cv,
    make_funnel_wall_cv,
    make_ligand_phi_cv,
    make_ligand_pose_rmsd_cv,
    make_ligand_pocket_distance_cv,
    make_ligand_rho_cv,
    make_ligand_theta_cv,
    make_pocket_plddt_cv,
    make_protein_ligand_contacts_cv,
    make_protein_ligand_hbond_count_cv,
)
from tps_cofolding.evaluation.posebusters import (
    POSEBUSTERS_CV_PREFIX,
    POSEBUSTERS_GPU_CV_PREFIX,
    POSEBUSTERS_GPU_PASS_FRACTION,
)

# NOTE: ``OpenMMEnergy`` / ``OpenMMLocalMinRMSD`` are imported lazily inside the
# ``openmm`` / ``openmm_energy`` branches of ``make_cv_function`` so that the
# geometry-only CVs (rmsd, rg, contacts, ...) do not require the OpenMM physics
# stack to be importable.

# All supported single-CV names for ``--bias-cv`` (OPES / TPS scripts).
SINGLE_CV_NAMES: list[str] = [
    "rmsd",
    "rg",
    "openmm",
    "openmm_energy",
    "contact_order",
    "clash_count",
    "end_to_end",
    "ca_contact_count",
    "shape_kappa2",
    "shape_acylindricity",
    "lddt",
    "ramachandran_outlier",
    "native_contacts",
    "ligand_rmsd",
    "ligand_pocket_dist",
    "ligand_contacts",
    "pocket_plddt",
    "ligand_hbonds",
    "funnel_proj",
    "funnel_radial",
    "funnel_wall",
    "ligand_rho",
    "ligand_theta",
    "ligand_phi",
    "posebusters_pass_fraction",
    POSEBUSTERS_GPU_PASS_FRACTION,
    # Session-built (tps_cofolding.physics.cv); diagnostic dump CVs.
    "amaro_energy",
    "amaro_force_sq",
    "amaro_laplacian",
    "sucos_pocket_protein",
    "sucos_pocket_shape",
    "sucos_pocket_qcov",
    "sucos_pocket_ref",
    # The paper's exact Runs N' Poses score (tps_cofolding.physics.cv.rdkit_exact), walker-level maxima.
    "sucos_shape_pocket_qcov",
    "sucos_protein_pocket_qcov",
    "sucos_shape",
    "sucos_protein",
    "pocket_qcov",
    "sucos_ref",
    "ligand_rmsd_xtal",
    "lddt_pli_xtal",
    "ligand_rmsd_site2_xtal",
    "lddt_pli_site2_xtal",
]

# Replaced by the GPU SuCOS-pocket CVs (tps_cofolding.physics.cv.sucos_pocket);
# the scorer module this name needed was never part of the repository.
RETIRED_CV_NAMES: dict[str, str] = {
    "training_sucos_pocket_qcov": "sucos_pocket_protein (or sucos_pocket_shape)",
}


def bias_cv_string_needs_topo_early(bias_cv_raw: str, list_posebusters_cvs: bool) -> bool:
    """Whether resolving ``--topo-npz`` must happen before parsing ``--bias-cv``."""
    if list_posebusters_cvs:
        return True
    low = bias_cv_raw.lower()
    for key in ("openmm", "ligand_", "pocket_plddt", "funnel_", "posebusters"):
        if key in low:
            return True
    return False


_FKC_NON_DIFFERENTIABLE_CVS: frozenset[str] = frozenset(
    {
        # Hard boolean thresholds — zero gradient almost everywhere.
        "ca_contact_count",
        "contact_order",
        "clash_count",
        "ramachandran_outlier",
        # Step-function scoring; technically zero-gradient; numerically unstable
        # for FKC autograd.
        "lddt",
        # Step-function native Q contacts.
        "native_contacts",
        # OpenMM / external engine calls — not autograd-compatible.
        "openmm",
        "openmm_energy",
        "ligand_hbonds",
        "pocket_plddt",
        # AMARO NNP diagnostics: dump-only, never a bias direction.
        "amaro_energy",
        "amaro_force_sq",
        "amaro_laplacian",
        # Index of the dominant memorised pose: piecewise constant.
        "sucos_pocket_ref",
        # Thresholded distance agreement: zero gradient almost everywhere.
        "lddt_pli_xtal",
        "lddt_pli_site2_xtal",
    }
)
"""CV types that are NOT autograd-differentiable and must not be used as FKC
bias CVs (where ``nabla_x V`` is required for the drift correction)."""


def cv_names_require_differentiable_for_fkc(cv_names: list[str]) -> list[str]:
    """Return the subset of *cv_names* that are not differentiable.

    An empty list means all requested CVs are safe to use with FKC steering.
    A non-empty list means those CV names would break ``evaluate_with_grad``
    and should trigger a hard error before starting a FKC+OPES campaign.
    """
    return [n for n in cv_names if n in _FKC_NON_DIFFERENTIABLE_CVS]


def cv_names_require_topo_npz(cv_names: list[str]) -> bool:
    static = {
        "openmm",
        "openmm_energy",
        "ligand_rmsd",
        "ligand_pocket_dist",
        "ligand_contacts",
        "pocket_plddt",
        "ligand_hbonds",
        "funnel_proj",
        "funnel_radial",
        "funnel_wall",
        "ligand_rho",
        "ligand_theta",
        "ligand_phi",
        "posebusters_pass_fraction",
    }
    if static & set(cv_names):
        return True
    return any(n.startswith(POSEBUSTERS_CV_PREFIX) for n in cv_names)


def make_cv_function(
    cv_type: str,
    reference_coords: torch.Tensor | None = None,
    atom_mask: torch.Tensor | None = None,
    topo_npz: Path | None = None,
    all_atom_topology: Any | None = None,
    openmm_platform: str = "CUDA",
    openmm_max_iter: int = 500,
    openmm_device_index: int | None = None,
    mol_dir: Path | None = None,
    lddt_reference: torch.Tensor | None = None,
    pocket_radius: float = 6.0,
    contact_r0: float = 3.5,
    hbond_cutoff: float = 3.5,
    posebusters_context: dict | None = None,
    backbone_indices: "torch.Tensor | None" = None,
    funnel_anchor: np.ndarray | torch.Tensor | None = None,
    funnel_axis: np.ndarray | torch.Tensor | None = None,
    funnel_alpha: float = 0.55,
    # OneOPES reference: zcc=1.2 nm, rcyl=0.2 nm, cone_offset=1.6 nm (Å-scale below).
    funnel_zcc_a: float = 12.0,
    funnel_rcyl_a: float = 2.0,
    funnel_cone_offset_a: float = 16.0,
    residue_index: "torch.Tensor | None" = None,
    confidence_module: Any | None = None,
    confidence_network_kwargs: dict[str, Any] | None = None,
    confidence_chunk_size: int | None = None,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Build a scalar GPU-native CV function.

    The returned callable has signature::

        cv_fn(coords: torch.Tensor) -> torch.Tensor

    where *coords* is ``(B, M, 3)`` or ``(M, 3)`` on any device and the return
    value is a scalar tensor on the same device.

    Notes
    -----
    The sequence-separation CVs (``ca_contact_count``, ``contact_order``)
    measure separation by array position, so they assume the (masked) *coords*
    are **one ordered Cα per residue**.  When the coordinate tensor is not
    ordered Cα (e.g. all-atom coordinates or a reordered subset), pass
    ``residue_index`` (a per-point residue index tensor whose length matches the
    masked coordinate selection) so separation is computed from residue numbers.
    """

    def _seq_sep(
        n: int,
        device: torch.device,
        *,
        masked: bool = True,
    ) -> torch.Tensor:
        """Pairwise sequence separation; positional unless ``residue_index`` given."""
        ri = residue_index
        mask_for_sep = atom_mask if masked and residue_index is not None else None
        if ri is None:
            idx = torch.arange(n, device=device)
        else:
            idx = _residue_index_for_masked_points(
                n,
                mask_for_sep,
                ri,
                device=device,
            )
            assert idx is not None
        return (idx.unsqueeze(1) - idx.unsqueeze(0)).abs()

    def _cv_rmsd(coords: torch.Tensor) -> torch.Tensor:
        assert reference_coords is not None
        from tps_cofolding.core.bridge import kabsch_rmsd_aligned_torch  # noqa: PLC0415

        mobile = coords.unsqueeze(0) if coords.dim() == 2 else coords
        ref_b = reference_coords.unsqueeze(0).expand(mobile.shape[0], -1, -1)
        mask = atom_mask
        if mask is not None and mask.dim() == 1:
            mask = mask.unsqueeze(0).expand(mobile.shape[0], -1)
        rmsd_b = kabsch_rmsd_aligned_torch(mobile, ref_b, mask=mask)
        return rmsd_b.reshape(()) if rmsd_b.numel() == 1 else rmsd_b[0]

    def _cv_rg(coords: torch.Tensor) -> torch.Tensor:
        return radius_of_gyration_from_coords(coords, atom_mask)

    e2e_ends: list[tuple[int, int] | None] = []

    def _cv_end_to_end(coords: torch.Tensor) -> torch.Tensor:
        if coords.dim() == 3 and int(coords.shape[0]) > 1:
            # Batched walkers: a scalar here would push the whole dump vector
            # onto build_multi_cv's per-walker loop. The masked end points are
            # fixed, so resolve them once and index every walker with them.
            if not e2e_ends:
                if atom_mask is not None:
                    m = atom_mask[0] if atom_mask.dim() > 1 else atom_mask
                    kept = torch.nonzero(m.bool()).reshape(-1).tolist()
                else:
                    kept = list(range(int(coords.shape[1])))
                e2e_ends.append((kept[0], kept[-1]) if len(kept) >= 2 else None)
            ends = e2e_ends[0]
            if ends is None:
                return torch.zeros(coords.shape[0], device=coords.device, dtype=coords.dtype)
            return torch.linalg.norm(coords[:, ends[0]] - coords[:, ends[1]], dim=-1)
        x = coords[0] if coords.dim() == 3 else coords
        if atom_mask is not None:
            m = atom_mask[0] if atom_mask.dim() > 1 else atom_mask
            x = x[m.bool()]
        n = x.shape[0]
        if n < 2:
            return torch.zeros((), device=x.device, dtype=x.dtype)
        return torch.linalg.norm(x[0] - x[n - 1])

    def _cv_ca_contact_count(coords: torch.Tensor) -> torch.Tensor:
        x = coords[0] if coords.dim() == 3 else coords
        if atom_mask is not None:
            m = atom_mask[0] if atom_mask.dim() > 1 else atom_mask
            x = x[m.bool()]
        n = x.shape[0]
        if n < 2:
            return torch.zeros((), device=x.device, dtype=x.dtype)
        dists = torch.cdist(x.unsqueeze(0), x.unsqueeze(0))[0]
        sep = _seq_sep(n, x.device)
        upper = torch.triu((sep >= 6) & (dists < 8.0), diagonal=1)
        return upper.sum().to(x.dtype)

    def _cv_shape_kappa2(coords: torch.Tensor) -> torch.Tensor:
        x = coords[0] if coords.dim() == 3 else coords
        if atom_mask is not None:
            m = atom_mask[0] if atom_mask.dim() > 1 else atom_mask
            x = x[m.bool()]
        n = x.shape[0]
        if n < 2:
            return torch.zeros((), device=x.device, dtype=x.dtype)
        r = x - x.mean(dim=0, keepdim=True)
        s = (r.T @ r) / float(n)
        w = torch.linalg.eigvalsh(s).flip(0)
        t = w.sum()
        i2 = w[0] * w[1] + w[1] * w[2] + w[2] * w[0]
        k2 = 1.0 - 3.0 * (i2 / (t * t).clamp(min=1e-24))
        k2c = torch.clamp(k2, 0.0, 1.0)
        return torch.where(t < 1e-12, torch.zeros((), device=x.device, dtype=x.dtype), k2c)

    def _cv_shape_acylindricity(coords: torch.Tensor) -> torch.Tensor:
        x = coords[0] if coords.dim() == 3 else coords
        if atom_mask is not None:
            m = atom_mask[0] if atom_mask.dim() > 1 else atom_mask
            x = x[m.bool()]
        n = x.shape[0]
        if n < 2:
            return torch.zeros((), device=x.device, dtype=x.dtype)
        r = x - x.mean(dim=0, keepdim=True)
        s = (r.T @ r) / float(n)
        w = torch.linalg.eigvalsh(s).flip(0)
        return w[1] - w[2]

    def _cv_contact_order(coords: torch.Tensor) -> torch.Tensor:
        x = coords[0] if coords.dim() == 3 else coords
        if atom_mask is not None:
            m = atom_mask[0] if atom_mask.dim() > 1 else atom_mask
            x = x[m.bool()]
        n = x.shape[0]
        if n < 2:
            return torch.zeros((), device=x.device, dtype=x.dtype)
        dists = torch.cdist(x.unsqueeze(0), x.unsqueeze(0))[0]
        sep = _seq_sep(n, x.device)
        eligible = sep >= 6
        n_eligible = eligible.sum().to(x.dtype)
        zero = torch.zeros((), device=x.device, dtype=x.dtype)
        contacts = (dists < 8.0) & eligible
        return torch.where(
            n_eligible > 0,
            contacts.sum().to(x.dtype) / n_eligible.clamp(min=1.0),
            zero,
        )

    def _cv_clash_count(coords: torch.Tensor) -> torch.Tensor:
        x = coords[0] if coords.dim() == 3 else coords
        if atom_mask is not None:
            m = atom_mask[0] if atom_mask.dim() > 1 else atom_mask
            x = x[m.bool()]
        n = x.shape[0]
        if n < 2:
            return torch.zeros((), device=x.device, dtype=x.dtype)
        dists = torch.cdist(x.unsqueeze(0), x.unsqueeze(0))[0]
        idx = torch.arange(n, device=x.device)
        sep = (idx.unsqueeze(1) - idx.unsqueeze(0)).abs()
        clashes = (dists < 3.0) & (sep >= 3)
        return (clashes.sum() // 2).to(x.dtype)

    def _cv_ramachandran_outlier(coords: torch.Tensor) -> torch.Tensor:
        x = coords[0] if coords.dim() == 3 else coords
        if backbone_indices is None:
            import warnings  # noqa: PLC0415
            warnings.warn(
                "ramachandran_outlier CV called without backbone_indices; returning 0. "
                "Pass backbone_indices=<(N_res, 3) index tensor> to make_cv_function.",
                UserWarning,
                stacklevel=2,
            )
            return torch.zeros((), device=x.device, dtype=x.dtype)

        class _CoordShim:
            """Minimal snapshot shim for ramachandran_outlier_fraction."""
            def __init__(self, t: torch.Tensor) -> None:
                self.tensor_coords = t.unsqueeze(0)

        return ramachandran_outlier_fraction(
            _CoordShim(x),
            backbone_indices=backbone_indices.to(device=x.device),
        )

    _lddt_ref = lddt_reference if lddt_reference is not None else reference_coords

    def _cv_lddt(coords: torch.Tensor) -> torch.Tensor:
        if _lddt_ref is None:
            raise RuntimeError(
                "--bias-cv lddt requires a reference structure. "
                "Provide --reference-pdb or ensure the initial trajectory "
                "snapshot has valid coordinates."
            )
        x = coords[0] if coords.dim() == 3 else coords
        ref = _lddt_ref.to(device=x.device, dtype=x.dtype)
        if ref.dim() == 3:
            ref = ref[0]
        inclusion_radius = 15.0
        thresholds = (0.5, 1.0, 2.0, 4.0)
        n = x.shape[0]
        if n < 2:
            return torch.zeros((), device=x.device, dtype=x.dtype)
        d_query = torch.cdist(x.unsqueeze(0), x.unsqueeze(0))[0]
        d_ref = torch.cdist(ref.unsqueeze(0), ref.unsqueeze(0))[0]
        eye = torch.eye(n, device=x.device, dtype=torch.bool)
        pair_mask = (d_ref < inclusion_radius) & (~eye)
        if not pair_mask.any().item():  # explicit .item() sync to avoid tensor-in-if
            return torch.zeros((), device=x.device, dtype=x.dtype)
        diff = (d_query - d_ref).abs()
        scores = [
            (diff[pair_mask] < t).float().mean() for t in thresholds
        ]
        return torch.stack(scores).mean()

    def _cv_native_contacts(coords: torch.Tensor) -> torch.Tensor:
        if reference_coords is None:
            raise ValueError("native_contacts CV requires a reference structure.")
        return native_contacts_q_from_coords(coords, reference_coords, atom_mask=atom_mask)

    if cv_type == "rmsd":
        if reference_coords is None:
            raise ValueError("RMSD CV requires a reference structure.")
        return _cv_rmsd
    if cv_type == "rg":
        return _cv_rg
    if cv_type == "end_to_end":
        return _cv_end_to_end
    if cv_type == "ca_contact_count":
        return _cv_ca_contact_count
    if cv_type == "shape_kappa2":
        return _cv_shape_kappa2
    if cv_type == "shape_acylindricity":
        return _cv_shape_acylindricity
    if cv_type == "openmm":
        if topo_npz is None:
            raise ValueError(
                "--bias-cv openmm requires --topo-npz pointing to the Boltz "
                "processed/structures/*.npz file."
            )
        from tps_cofolding.physics.openmm.cv import OpenMMLocalMinRMSD  # noqa: PLC0415

        openmm_cv = OpenMMLocalMinRMSD(
            topo_npz=topo_npz,
            platform=openmm_platform,
            max_iter=openmm_max_iter,
            mol_dir=mol_dir,
            openmm_device_index=openmm_device_index,
        )
        return openmm_cv
    if cv_type == "openmm_energy":
        if topo_npz is None:
            raise ValueError(
                "--bias-cv openmm_energy requires --topo-npz pointing to the "
                "Boltz processed/structures/*.npz file."
            )
        from tps_cofolding.physics.openmm.cv import OpenMMEnergy  # noqa: PLC0415

        openmm_energy_cv = OpenMMEnergy(
            topo_npz=topo_npz,
            platform=openmm_platform,
            mol_dir=mol_dir,
            openmm_device_index=openmm_device_index,
        )
        return openmm_energy_cv
    if cv_type == "contact_order":
        return _cv_contact_order
    if cv_type == "clash_count":
        return _cv_clash_count
    if cv_type == "ramachandran_outlier":
        return _cv_ramachandran_outlier
    if cv_type == "lddt":
        return _cv_lddt
    if cv_type == "native_contacts":
        return _cv_native_contacts
    if cv_type in (
        "ligand_rmsd",
        "ligand_pocket_dist",
        "ligand_contacts",
        "pocket_plddt",
        "ligand_hbonds",
        "funnel_proj",
        "funnel_radial",
        "funnel_wall",
        "ligand_rho",
        "ligand_theta",
        "ligand_phi",
    ):
        if topo_npz is None:
            raise ValueError(
                f"--bias-cv {cv_type} requires --topo-npz pointing to the Boltz "
                "processed/structures/*.npz file."
            )
        if reference_coords is None:
            raise ValueError(
                f"--bias-cv {cv_type} requires reference coordinates from the "
                "initial trajectory snapshot."
            )
        from tps_cofolding.io.boltz_npz_export import load_topo  # noqa: PLC0415

        structure, _ = load_topo(Path(topo_npz))
        ref_np = (
            reference_coords.detach().cpu().numpy()
            if isinstance(reference_coords, torch.Tensor)
            else np.asarray(reference_coords)
        )
        anchor_np = None
        if funnel_anchor is not None:
            anchor_np = (
                funnel_anchor.detach().cpu().numpy()
                if isinstance(funnel_anchor, torch.Tensor)
                else np.asarray(funnel_anchor)
            )
        axis_np = None
        if funnel_axis is not None:
            axis_np = (
                funnel_axis.detach().cpu().numpy()
                if isinstance(funnel_axis, torch.Tensor)
                else np.asarray(funnel_axis)
            )
        indexer = build_pose_cv_indexer(
            ref_np,
            structure=structure,
            all_atom_topology=all_atom_topology,
            pocket_radius=pocket_radius,
            funnel_anchor=anchor_np,
            funnel_axis=axis_np,
        )
        if cv_type == "ligand_rmsd":
            return make_ligand_pose_rmsd_cv(cv_type, indexer)
        if cv_type == "ligand_pocket_dist":
            return make_ligand_pocket_distance_cv(cv_type, indexer)
        if cv_type == "ligand_contacts":
            return make_protein_ligand_contacts_cv(cv_type, indexer, r0=contact_r0)
        if cv_type == "pocket_plddt":
            if confidence_module is None or confidence_network_kwargs is None:
                raise ValueError(
                    "--bias-cv pocket_plddt requires a Boltz confidence_module "
                    "and confidence_network_kwargs from the live session."
                )
            return make_pocket_plddt_cv(
                cv_type,
                indexer,
                confidence_module=confidence_module,
                network_kwargs=confidence_network_kwargs,
                confidence_chunk_size=confidence_chunk_size,
            )
        if cv_type == "ligand_hbonds":
            return make_protein_ligand_hbond_count_cv(cv_type, indexer, cutoff=hbond_cutoff)
        if cv_type == "funnel_proj":
            return make_funnel_proj_cv(cv_type, indexer)
        if cv_type == "funnel_radial":
            return make_funnel_radial_cv(cv_type, indexer)
        if cv_type == "funnel_wall":
            return make_funnel_wall_cv(
                cv_type,
                indexer,
                alpha=funnel_alpha,
                zcc=funnel_zcc_a,
                rcyl=funnel_rcyl_a,
                cone_offset=funnel_cone_offset_a,
            )
        if cv_type == "ligand_rho":
            return make_ligand_rho_cv(cv_type, indexer)
        if cv_type == "ligand_theta":
            return make_ligand_theta_cv(cv_type, indexer)
        return make_ligand_phi_cv(cv_type, indexer)
    if cv_type in RETIRED_CV_NAMES:
        raise ValueError(
            f"CV {cv_type!r} was retired; use {RETIRED_CV_NAMES[cv_type]} with "
            "study.sucos.bundle (scripts/build_sucos_reference_bundle.py)",
        )
    if cv_type.startswith(("amaro_", "sucos_pocket_")) or cv_type.endswith("_xtal") or cv_type in PAPER_SUCOS_CV_NAMES:
        raise ValueError(
            f"CV {cv_type!r} needs the sampler session's atom chemistry; it is "
            "built by tps_cofolding.physics.cv.session_cvs through the study CV "
            "builder, not by make_cv_function",
        )
    if cv_type == "posebusters_pass_fraction":
        if posebusters_context is None or posebusters_context.get("evaluator") is None:
            raise ValueError(
                "--bias-cv posebusters_pass_fraction requires PoseBusters setup (internal error)."
            )
        from tps_cofolding.evaluation.posebusters import (  # noqa: PLC0415
            make_posebusters_pass_fraction_traj_fn,
        )

        return make_posebusters_pass_fraction_traj_fn(posebusters_context["evaluator"])
    if cv_type == POSEBUSTERS_GPU_PASS_FRACTION:
        if posebusters_context is None or posebusters_context.get("gpu_evaluator") is None:
            raise ValueError(
                "--bias-cv posebusters_gpu_pass_fraction requires GPU PoseBusters setup (internal error)."
            )
        from tps_cofolding.evaluation.posebusters import (  # noqa: PLC0415
            make_posebusters_gpu_pass_fraction_traj_fn,
        )

        return make_posebusters_gpu_pass_fraction_traj_fn(posebusters_context["gpu_evaluator"])
    raise ValueError(
        f"Unknown CV type: {cv_type!r}. "
        f"Available: {SINGLE_CV_NAMES}"
    )


def parse_bias_cv_list(bias_cv_str: str) -> list[str]:
    """Parse comma-separated ``--bias-cv`` string into a list of CV names."""
    names = [n.strip() for n in bias_cv_str.split(",") if n.strip()]
    for n in names:
        if (
            n in SINGLE_CV_NAMES
            or n.startswith(POSEBUSTERS_CV_PREFIX)
            or n.startswith(POSEBUSTERS_GPU_CV_PREFIX)
        ):
            continue
        raise ValueError(
            f"Unknown --bias-cv: {n!r}. "
            f"Supported base names: {SINGLE_CV_NAMES}.  "
            "PoseBusters per-check columns use the posebusters__ prefix (see "
            "--list-posebusters-cvs). GPU-native geometry checks use the "
            "posebusters_gpu__ prefix.  "
            "Separate multiple CVs with commas, e.g. "
            "--bias-cv contact_order,clash_count"
        )
    return names


def make_multi_cv_function(
    cv_names: list[str],
    reference_coords: torch.Tensor | None = None,
    atom_mask: torch.Tensor | None = None,
    topo_npz: Path | None = None,
    all_atom_topology: Any | None = None,
    openmm_platform: str = "CUDA",
    openmm_max_iter: int = 500,
    openmm_device_index: int | None = None,
    mol_dir: Path | None = None,
    lddt_reference: torch.Tensor | None = None,
    pocket_radius: float = 6.0,
    contact_r0: float = 3.5,
    hbond_cutoff: float = 3.5,
    posebusters_context: dict | None = None,
    backbone_indices: "torch.Tensor | None" = None,
    funnel_anchor: np.ndarray | torch.Tensor | None = None,
    funnel_axis: np.ndarray | torch.Tensor | None = None,
    funnel_alpha: float = 0.55,
    # OneOPES reference: zcc=1.2 nm, rcyl=0.2 nm, cone_offset=1.6 nm (Å-scale below).
    funnel_zcc_a: float = 12.0,
    funnel_rcyl_a: float = 2.0,
    funnel_cone_offset_a: float = 16.0,
    residue_index: "torch.Tensor | None" = None,
    confidence_module: Any | None = None,
    confidence_network_kwargs: dict[str, Any] | None = None,
    confidence_chunk_size: int | None = None,
) -> tuple[Callable[[torch.Tensor], torch.Tensor], int]:
    """Build a vector GPU-native CV function for multi-dimensional OPES bias.

    Returns ``(cv_fn, ndim)`` where ``cv_fn(coords) -> Tensor`` of shape
    ``(ndim,)`` and ``ndim = len(cv_names)``.  For ``ndim == 1`` the returned
    tensor is a scalar (0-dim).
    """
    pb_cols = [n for n in cv_names if n.startswith(POSEBUSTERS_CV_PREFIX)]
    gpu_pb_cols = [n for n in cv_names if n.startswith(POSEBUSTERS_GPU_CV_PREFIX)]
    if pb_cols:
        if len(pb_cols) != len(cv_names):
            raise ValueError(
                "posebusters__* CVs cannot be mixed with other names in one --bias-cv list."
            )
        if posebusters_context is None or posebusters_context.get("ordered_columns") is None:
            raise ValueError("internal error: posebusters_context missing ordered_columns")
        from tps_cofolding.evaluation.posebusters import (  # noqa: PLC0415
            make_posebusters_cached_column_scalar_fns,
        )

        ev = posebusters_context["evaluator"]
        cols: list[str] = posebusters_context["ordered_columns"]
        if len(cols) != len(cv_names):
            raise ValueError(
                f"PoseBusters column count {len(cols)} does not match CV name count {len(cv_names)}."
            )
        scalar_fns = make_posebusters_cached_column_scalar_fns(ev, cols)
    elif gpu_pb_cols:
        if len(gpu_pb_cols) != len(cv_names):
            raise ValueError(
                "posebusters_gpu__* CVs cannot be mixed with other names in one --bias-cv list."
            )
        if posebusters_context is None or posebusters_context.get("gpu_ordered_columns") is None:
            raise ValueError("internal error: posebusters_context missing gpu_ordered_columns")
        from tps_cofolding.evaluation.posebusters import (  # noqa: PLC0415
            make_posebusters_gpu_cached_column_scalar_fns,
        )

        ev = posebusters_context["gpu_evaluator"]
        cols = posebusters_context["gpu_ordered_columns"]
        if len(cols) != len(cv_names):
            raise ValueError(
                f"GPU PoseBusters column count {len(cols)} does not match CV name count {len(cv_names)}."
            )
        scalar_fns = make_posebusters_gpu_cached_column_scalar_fns(ev, cols)
    else:
        scalar_fns = [
            make_cv_function(
                name,
                reference_coords=reference_coords,
                atom_mask=atom_mask,
                topo_npz=topo_npz,
                all_atom_topology=all_atom_topology,
                openmm_platform=openmm_platform,
                openmm_max_iter=openmm_max_iter,
                openmm_device_index=openmm_device_index,
                mol_dir=mol_dir,
                lddt_reference=lddt_reference,
                pocket_radius=pocket_radius,
                contact_r0=contact_r0,
                hbond_cutoff=hbond_cutoff,
                posebusters_context=(
                    posebusters_context
                    if name in ("posebusters_pass_fraction", POSEBUSTERS_GPU_PASS_FRACTION)
                    else None
                ),
                backbone_indices=backbone_indices,
                funnel_anchor=funnel_anchor,
                funnel_axis=funnel_axis,
                funnel_alpha=funnel_alpha,
                funnel_zcc_a=funnel_zcc_a,
                funnel_rcyl_a=funnel_rcyl_a,
                funnel_cone_offset_a=funnel_cone_offset_a,
                residue_index=residue_index,
                confidence_module=confidence_module,
                confidence_network_kwargs=confidence_network_kwargs,
                confidence_chunk_size=confidence_chunk_size,
            )
            for name in cv_names
        ]
    ndim = len(scalar_fns)

    if ndim == 1:
        fn0 = scalar_fns[0]

        def _scalar_cv(coords: torch.Tensor) -> torch.Tensor:
            return fn0(coords)

        return _scalar_cv, 1

    def _vector_cv(coords: torch.Tensor) -> torch.Tensor:
        parts = [fn(coords) for fn in scalar_fns]
        device = parts[0].device if hasattr(parts[0], "device") else torch.device("cpu")
        return torch.stack([
            p if isinstance(p, torch.Tensor) else torch.tensor(float(p), device=device)
            for p in parts
        ])

    return _vector_cv, ndim


def build_diagnostic_cv_functions(
    names_csv: str | None,
    backbone_indices: "torch.Tensor | None" = None,
    residue_index: "torch.Tensor | None" = None,
) -> dict[str, Callable[[torch.Tensor], torch.Tensor]] | None:
    """Map comma-separated diagnostic CV names to GPU-native callables on tensors.

    Parameters
    ----------
    names_csv:
        Comma-separated CV names (e.g. ``"contact_order,rg"``).
    backbone_indices:
        Optional ``(N_res, 3)`` int tensor of ``[N, CA, C]`` indices into the
        coordinate array, required for ``ramachandran_outlier`` to return a
        non-zero value.
    residue_index:
        Optional per-point residue indices for sequence-separation CVs when
        coordinates are not ordered Cα (e.g. all-atom tensors).
    """
    if not names_csv:
        return None
    from tps_cofolding.backends.boltz.cv_geometric import (  # noqa: PLC0415
        radius_of_gyration_from_coords as _rg,
    )

    seq_sep_kwargs = {"residue_index": residue_index}

    def _contact_order_fn(coords: torch.Tensor) -> torch.Tensor:
        return make_cv_function("contact_order", **seq_sep_kwargs)(coords)

    def _ca_contact_count_fn(coords: torch.Tensor) -> torch.Tensor:
        return make_cv_function("ca_contact_count", **seq_sep_kwargs)(coords)

    def _clash_count_fn(coords: torch.Tensor) -> torch.Tensor:
        x = coords[0] if coords.dim() == 3 else coords
        n = x.shape[0]
        if n < 2:
            return torch.zeros((), device=x.device, dtype=x.dtype)
        dists = torch.cdist(x.unsqueeze(0), x.unsqueeze(0))[0]
        idx = torch.arange(n, device=x.device)
        sep = (idx.unsqueeze(1) - idx.unsqueeze(0)).abs()
        return ((dists < 3.0) & (sep >= 3)).sum().to(x.dtype) // 2

    def _end_to_end_fn(coords: torch.Tensor) -> torch.Tensor:
        x = coords[0] if coords.dim() == 3 else coords
        n = x.shape[0]
        if n < 2:
            return torch.zeros((), device=x.device, dtype=x.dtype)
        return torch.linalg.norm(x[0] - x[n - 1])

    _registry: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
        "contact_order": _contact_order_fn,
        "clash_count": _clash_count_fn,
        "end_to_end": _end_to_end_fn,
        "ca_contact_count": _ca_contact_count_fn,
        "shape_kappa2": lambda coords: make_cv_function("shape_kappa2")(coords),
        "shape_acylindricity": lambda coords: make_cv_function("shape_acylindricity")(coords),
        "ramachandran_outlier": make_cv_function(
            "ramachandran_outlier", backbone_indices=backbone_indices
        ),
        "rg": lambda coords: _rg(coords),
    }
    result: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {}
    for name in [n.strip() for n in names_csv.split(",") if n.strip()]:
        if name in _registry:
            result[name] = _registry[name]
        else:
            print(
                f"[TPS-OPES] WARNING: unknown diagnostic CV '{name}'; skipping. "
                f"Available: {sorted(_registry)}",
                file=sys.stderr,
                flush=True,
            )
    return result if result else None


__all__ = [
    "SINGLE_CV_NAMES",
    "bias_cv_string_needs_topo_early",
    "build_diagnostic_cv_functions",
    "cv_names_require_topo_npz",
    "make_cv_function",
    "make_multi_cv_function",
    "parse_bias_cv_list",
]
