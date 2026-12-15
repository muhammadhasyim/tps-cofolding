"""The CV function of one name: builders of the collective variables the biases act on.

All returned CV functions have the signature::

    cv_fn(coords: torch.Tensor) -> torch.Tensor

where *coords* is a ``(B, M, 3)`` or ``(M, 3)`` GPU tensor and the return
value is a scalar tensor on the same device.  No OPS Trajectory objects.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tps_cofolding.cvs.sucos.rdkit_exact.exact_cpu import EXACT_SUCOS_NAMES as PAPER_SUCOS_CV_NAMES
from tps_cofolding.cvs.contacts import _residue_index_for_masked_points, native_contacts_q_from_coords
from tps_cofolding.cvs.gyration import radius_of_gyration_from_coords
from tps_cofolding.cvs.distances import ramachandran_outlier_fraction
from tps_cofolding.cvs.pose import (
    build_pose_cv_indexer,
    make_funnel_proj_cv,
    make_funnel_radial_cv,
    make_funnel_wall_cv,
    make_ligand_phi_cv,
    make_ligand_pose_rmsd_cv,
    make_ligand_pocket_distance_cv,
    make_ligand_rho_cv,
    make_ligand_theta_cv,
    make_protein_ligand_contacts_cv,
    make_protein_ligand_hbond_count_cv,
)
from tps_cofolding.cvs.posebusters import POSEBUSTERS_CV_PREFIX, POSEBUSTERS_GPU_PASS_FRACTION

# All supported single-CV names for ``--bias-cv`` (OPES / TPS scripts).
SINGLE_CV_NAMES: list[str] = [
    "rmsd",
    "rg",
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
    "ligand_hbonds",
    "funnel_proj",
    "funnel_radial",
    "funnel_wall",
    "ligand_rho",
    "ligand_theta",
    "ligand_phi",
    "posebusters_pass_fraction",
    POSEBUSTERS_GPU_PASS_FRACTION,
    # Built from the model session (tps_cofolding.cvs.energy); diagnostic dump CVs.
    "amaro_energy",
    "amaro_force_sq",
    "amaro_laplacian",
    "sucos_pocket_protein",
    "sucos_pocket_shape",
    "sucos_pocket_qcov",
    "sucos_pocket_ref",
    # The paper's exact Runs N' Poses score (tps_cofolding.cvs.sucos.rdkit_exact), walker-level maxima.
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
    # tRNA pose against a crystal ternary complex (physics/cv/trna_pose.py)
    "trna_rmsd_xtal",
    "acceptor_rmsd_xtal",
]

# Replaced by the GPU SuCOS-pocket CVs (tps_cofolding.cvs.sucos.pocket);
# the scorer module this name needed was never part of the repository.
RETIRED_CV_NAMES: dict[str, str] = {
    "training_sucos_pocket_qcov": "sucos_pocket_protein (or sucos_pocket_shape)",
}


def cv_names_require_topo_npz(cv_names: list[str]) -> bool:
    static = {
        "ligand_rmsd",
        "ligand_pocket_dist",
        "ligand_contacts",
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
    # Funnel of Rizzi et al. (2023): zcc=1.2 nm, rcyl=0.2 nm, cone_offset=1.6 nm (Å-scale below).
    funnel_zcc_a: float = 12.0,
    funnel_rcyl_a: float = 2.0,
    funnel_cone_offset_a: float = 16.0,
    residue_index: "torch.Tensor | None" = None,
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

    def _mask_select_1d(x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        if mask is None:
            return x
        m = mask[0] if mask.dim() > 1 else mask
        if int(m.shape[0]) < int(x.shape[0]):
            x = x[: int(m.shape[0])]
        elif int(m.shape[0]) > int(x.shape[0]):
            m = m[: int(x.shape[0])]
        return x[m.bool()]

    def _cv_rmsd(coords: torch.Tensor) -> torch.Tensor:
        assert reference_coords is not None
        from tps_cofolding.cvs.alignment import kabsch_rmsd_aligned_torch  # noqa: PLC0415

        mobile = coords.unsqueeze(0) if coords.dim() == 2 else coords
        n_m = int(mobile.shape[1])
        ref_cur = reference_coords
        if int(ref_cur.shape[0]) < n_m:
            mobile = mobile[:, : int(ref_cur.shape[0])]
            n_m = int(ref_cur.shape[0])
        elif int(ref_cur.shape[0]) > n_m:
            ref_cur = ref_cur[:n_m]
        ref_b = ref_cur.unsqueeze(0).expand(mobile.shape[0], -1, -1)
        mask = atom_mask
        if mask is not None:
            if mask.dim() > 1:
                mask = mask[0]
            if int(mask.shape[0]) < n_m:
                padded_m = torch.zeros(n_m, dtype=torch.bool, device=mask.device)
                padded_m[: int(mask.shape[0])] = mask.bool()
                mask = padded_m
            elif int(mask.shape[0]) > n_m:
                mask = mask[:n_m]
            mask = mask.unsqueeze(0).expand(mobile.shape[0], -1)
        rmsd_b = kabsch_rmsd_aligned_torch(mobile, ref_b, mask=mask)
        if coords.dim() == 2 or int(coords.shape[0]) == 1:
            return rmsd_b[0].reshape(())
        return rmsd_b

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
        x = _mask_select_1d(coords[0] if coords.dim() == 3 else coords, atom_mask)
        n = x.shape[0]
        if n < 2:
            return torch.zeros((), device=x.device, dtype=x.dtype)
        return torch.linalg.norm(x[0] - x[n - 1])

    def _cv_ca_contact_count(coords: torch.Tensor) -> torch.Tensor:
        x = _mask_select_1d(coords[0] if coords.dim() == 3 else coords, atom_mask)
        n = x.shape[0]
        if n < 2:
            return torch.zeros((), device=x.device, dtype=x.dtype)
        dists = torch.cdist(x.unsqueeze(0), x.unsqueeze(0))[0]
        sep = _seq_sep(n, x.device)
        upper = torch.triu((sep >= 6) & (dists < 8.0), diagonal=1)
        return upper.sum().to(x.dtype)

    def _cv_shape_kappa2(coords: torch.Tensor) -> torch.Tensor:
        x = _mask_select_1d(coords[0] if coords.dim() == 3 else coords, atom_mask)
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
        x = _mask_select_1d(coords[0] if coords.dim() == 3 else coords, atom_mask)
        n = x.shape[0]
        if n < 2:
            return torch.zeros((), device=x.device, dtype=x.dtype)
        r = x - x.mean(dim=0, keepdim=True)
        s = (r.T @ r) / float(n)
        w = torch.linalg.eigvalsh(s).flip(0)
        return w[1] - w[2]

    def _cv_contact_order(coords: torch.Tensor) -> torch.Tensor:
        x = _mask_select_1d(coords[0] if coords.dim() == 3 else coords, atom_mask)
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
        x = _mask_select_1d(coords[0] if coords.dim() == 3 else coords, atom_mask)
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
        x = _mask_select_1d(coords[0] if coords.dim() == 3 else coords, atom_mask)
        ref = _lddt_ref.to(device=x.device, dtype=x.dtype)
        if ref.dim() == 3:
            ref = ref[0]
        ref = _mask_select_1d(ref, atom_mask)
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
    if cv_type == "pocket_plddt":
        raise ValueError(
            "the CV 'pocket_plddt' is not supported: this release does not include the confidence rescoring "
            "it is computed with; remove it from the CV lists of the run definition"
        )
    if cv_type in ("openmm", "openmm_energy"):
        raise ValueError(
            f"the CV {cv_type!r} is not supported: this release does not include the OpenMM minimisation "
            "collective variables, which need a script that is not part of the package; force-field energies "
            "of structures are in tps_cofolding.forcefields"
        )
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
            "study.sucos.bundle (a bundle written by reproduce/prepare/sucos_bundles.py of the repository)",
        )
    if cv_type.startswith(("amaro_", "sucos_pocket_")) or cv_type.endswith("_xtal") or cv_type in PAPER_SUCOS_CV_NAMES:
        raise ValueError(
            f"CV {cv_type!r} needs the sampler session's atom chemistry; it is "
            "built by tps_cofolding.cvs.model_chemistry through the study CV "
            "builder, not by make_cv_function",
        )
    if cv_type == "posebusters_pass_fraction":
        if posebusters_context is None or posebusters_context.get("evaluator") is None:
            raise ValueError(
                "--bias-cv posebusters_pass_fraction requires PoseBusters setup (internal error)."
            )
        from tps_cofolding.cvs.posebusters import make_posebusters_pass_fraction_traj_fn

        return make_posebusters_pass_fraction_traj_fn(posebusters_context["evaluator"])
    if cv_type == POSEBUSTERS_GPU_PASS_FRACTION:
        if posebusters_context is None or posebusters_context.get("gpu_evaluator") is None:
            raise ValueError(
                "--bias-cv posebusters_gpu_pass_fraction requires GPU PoseBusters setup (internal error)."
            )
        from tps_cofolding.cvs.posebusters import make_posebusters_gpu_pass_fraction_traj_fn

        return make_posebusters_gpu_pass_fraction_traj_fn(posebusters_context["gpu_evaluator"])
    raise ValueError(
        f"Unknown CV type: {cv_type!r}. "
        f"Available: {SINGLE_CV_NAMES}"
    )


__all__ = [
    "SINGLE_CV_NAMES",
    "cv_names_require_topo_npz",
    "make_cv_function",
]
