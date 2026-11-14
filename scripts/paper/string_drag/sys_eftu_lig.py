"""System builders for EF-Tu complexes ('eftu_ternary' and 'eftu_aurodox') for string dragging.

Implements:
- ``eftu_ternary()``: EF-Tu + GppNHp (GNP) + Mg2+ + Phe-tRNA, plane ``ternary-trna``,
  CVs ``dom_1exm`` (x) and ``trna_1ttt`` (y), path along edge (1, 2) from S1 to S2.
- ``eftu_aurodox(branch: int = 1)``: EF-Tu + GDP + Mg2+ + aurodox (MAU), plane ``aurodox-antibiotic``,
  CVs ``pocket_holo`` (x) and ``lig_mau`` (y), with ``AURODOX_BRANCHES = (1, 2, 3, 4, 5)``.
"""
from __future__ import annotations

import glob
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from scripts.paper.string_drag import cvs as CV
from scripts.paper.string_drag.sys_eftu import kabsch_align_measure_rmsd
from scripts.paper.string_drag.systems import REPO, read_cif, walk

EXPANDED_DIR = REPO / "outputs/analysis/eftu_expanded_20261101"
COMPLEXES_STRUCT_DIR = REPO / "outputs/analysis/eftu_complexes_20261030/structures"
SWITCH_CELLS_DIR = REPO / "outputs/eftu_switch_af3"

REF_1EXM_NPZ = REPO / "cache/bm_targets/pilot/cryptic_apo_native_x1.npz"
REF_HOLO_NPZ = REPO / "cache/bm_targets/pilot/cryptic_holo_native_x1.npz"
XTAL_TRNA_1TTT_NPZ = REPO / "cache/xtal_refs/eftu_switch/eftu_ternary_trna_1TTT.npz"
XTAL_MAU_1HA3_NPZ = REPO / "cache/xtal_refs/eftu_switch/eftu_aurodox_mau_1HA3.npz"

# Chain A of Thermus aquaticus EF-Tu occupies the leading 3,127 heavy atoms in all EF-Tu dumps.
# Restricting protein selections to i < N_PROT_HEAVY avoids Chain E's single-residue PHE (res_num=1)
# in the ternary complex, which systems.read_cif also classifies as amino acid (not "LIG").
N_PROT_HEAVY = 3127

# Residue ranges on EF-Tu Chain A (1..403):
DOM1_RES = (1, 210)
DOM23_RES = (211, 403)
G_DOMAIN_RES = (6, 198)

# 30 aurodox/kirromycin pocket residues on EF-Tu Chain A (study.reference_states.holo.measure_residues):
POCKET_RES: tuple[int, ...] = (
    91, 95, 115, 116, 119, 120, 122, 123, 124, 125,
    158, 159, 160, 319, 321, 323, 324, 325, 326, 341,
    342, 343, 383, 384, 385, 387, 392, 394, 395, 396,
)

RMSD_SOFTMIN_TAU_A = 0.1

#: Independent branch ("path") numbers in ``aurodox-antibiotic_route.json``.
AURODOX_BRANCHES: tuple[int, ...] = (1, 2, 3, 4, 5)


def _resolve_cif_path(raw_path: str | Path) -> Path:
    """Resolve a CIF path from a ``*_structures.json`` document, falling back to REPO-relative resolution."""
    p = Path(raw_path)
    if p.exists():
        return p
    s = str(raw_path)
    worktree_prefix = ".claude/worktrees/score-tempering-v2/"
    if worktree_prefix in s:
        rel = s.split(worktree_prefix, 1)[1]
        cand = REPO / rel
        if cand.exists():
            return cand
    marker = "tps-cofolding/"
    if marker in s:
        rel = s.split(marker, 1)[1]
        cand = REPO / rel
        if cand.exists():
            return cand
    cand = REPO / p
    if cand.exists():
        return cand
    return p


@lru_cache(maxsize=4)
def _load_reference_npz(npz_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load reference heavy-atom coordinates ``(N_ref, 3)`` in Å and resolved-atom boolean mask ``(N_ref,)``.

    Matches ``_reference_atom_mask_from_npz`` in ``_kernel_build.py`` and
    ``src/tps_cofolding/physics/bias/cv_registry.py``:
    ``resolved = (atom_mask > 0.5) & (||x||_2 >= 1.0)``.
    """
    with np.load(npz_path, allow_pickle=False) as data:
        coords = np.asarray(data["x1"], dtype=np.float64)
        if coords.ndim == 3:
            coords = coords[0]
        if "atom_mask" in data:
            mask = np.asarray(data["atom_mask"], dtype=np.float64).reshape(-1)
            resolved = (mask > 0.5) & (np.linalg.norm(coords, axis=1) >= 1.0)
        else:
            resolved = np.linalg.norm(coords, axis=1) >= 1.0
    return coords, resolved


def dom_1exm_cv(atoms: list[tuple[int, str, str, str]]):
    """Build differentiable ``dom_1exm`` CV (Å): Domain-I (1..210) Cα RMSD to 1EXM after Domains II-III (211..403) Cα superposition."""
    ref_coords, resolved = _load_reference_npz(REF_1EXM_NPZ)
    if ref_coords.shape != (N_PROT_HEAVY, 3):
        raise ValueError(f"Expected 1EXM reference shape {(N_PROT_HEAVY, 3)}, got {ref_coords.shape}")

    a0, a1 = DOM23_RES
    m0, m1 = DOM1_RES
    align_indices = [
        i
        for i, (res_num, _res_name, atom_name, _elem) in enumerate(atoms[:N_PROT_HEAVY])
        if bool(resolved[i]) and atom_name == "CA" and a0 <= int(res_num) <= a1
    ]
    measure_indices = [
        i
        for i, (res_num, _res_name, atom_name, _elem) in enumerate(atoms[:N_PROT_HEAVY])
        if bool(resolved[i]) and atom_name == "CA" and m0 <= int(res_num) <= m1
    ]
    if len(align_indices) != 193:
        raise ValueError(f"Expected 193 Domains II-III Cα atoms, got {len(align_indices)}")
    if len(measure_indices) != 210:
        raise ValueError(f"Expected 210 Domain I Cα atoms, got {len(measure_indices)}")

    ref_t = torch.tensor(ref_coords, dtype=torch.float64)
    align_idx = torch.tensor(align_indices, dtype=torch.long)
    measure_idx = torch.tensor(measure_indices, dtype=torch.long)

    def f(x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x, dtype=torch.float64)
        return kabsch_align_measure_rmsd(
            x,
            ref_t.to(device=x.device, dtype=x.dtype),
            align_idx.to(device=x.device),
            measure_idx.to(device=x.device),
        )

    return f


def trna_1ttt_cv(atoms: list[tuple[int, str, str, str]]):
    """Build differentiable ``trna_1ttt`` CV (Å): tRNA 76-P RMSD to 1TTT after 403-Cα EF-Tu superposition.

    Matches ``make_trna_rmsd_xtal_cv`` in ``src/tps_cofolding/physics/cv/trna_pose.py``.
    """
    with np.load(XTAL_TRNA_1TTT_NPZ, allow_pickle=False) as z:
        n_live = int(np.asarray(z["n_live"]).item())
        align_idx_np = np.asarray(z["align_idx"], dtype=np.int64)
        align_ref_np = np.asarray(z["align_ref"], dtype=np.float64)
        trna_idx_np = np.asarray(z["trna_idx"], dtype=np.int64)
        trna_ref_np = np.asarray(z["trna_ref"], dtype=np.float64)

    if len(atoms) != n_live:
        raise ValueError(f"trna_1ttt expects {n_live} heavy atoms, got {len(atoms)}")

    align_idx = torch.tensor(align_idx_np, dtype=torch.long)
    align_ref = torch.tensor(align_ref_np, dtype=torch.float64)
    trna_idx = torch.tensor(trna_idx_np, dtype=torch.long)
    trna_ref = torch.tensor(trna_ref_np, dtype=torch.float64)

    def f(x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x, dtype=torch.float64)
        x_aln = x.index_select(0, align_idx.to(device=x.device))
        r_aln = align_ref.to(device=x.device, dtype=x.dtype)
        c_x = x_aln.mean(dim=0)
        c_r = r_aln.mean(dim=0)
        p = x_aln - c_x
        q = r_aln - c_r
        h = p.T @ q
        u, _s, vh = torch.linalg.svd(h)
        v = vh.T
        ut = u.T
        d = torch.sign(torch.linalg.det(v @ ut))
        d = torch.where(d == 0, torch.ones_like(d), d)
        ones = torch.ones_like(d)
        rot = (v * torch.stack([ones, ones, d])) @ ut

        x_trna = x.index_select(0, trna_idx.to(device=x.device))
        r_trna = trna_ref.to(device=x.device, dtype=x.dtype)
        placed = (x_trna - c_x) @ rot.T + c_r
        msd = ((placed - r_trna).pow(2).sum(dim=-1)).mean()
        return torch.sqrt(msd + 1e-12)

    return f


def pocket_holo_cv(atoms: list[tuple[int, str, str, str]]):
    """Build differentiable ``pocket_holo`` CV (Å): 30-residue pocket Cα RMSD to 1HA3 after resolved G-domain (6..198) Cα superposition.

    Matches ``rmsd_to_holo`` in ``data/campaigns/studies/eftu_switch/oneopes_eftu_aurodox_iid.yaml``
    and ``_rmsd_to_state`` in ``src/tps_cofolding/physics/bias/cv_registry.py`` (scaled by 10 to Å).
    """
    ref_coords, resolved = _load_reference_npz(REF_HOLO_NPZ)
    if ref_coords.shape != (N_PROT_HEAVY, 3):
        raise ValueError(f"Expected 1HA3 reference shape {(N_PROT_HEAVY, 3)}, got {ref_coords.shape}")

    g0, g1 = G_DOMAIN_RES
    pocket_set = set(POCKET_RES)
    align_indices = [
        i
        for i, (res_num, _res_name, atom_name, _elem) in enumerate(atoms[:N_PROT_HEAVY])
        if bool(resolved[i]) and atom_name == "CA" and g0 <= int(res_num) <= g1
    ]
    measure_indices = [
        i
        for i, (res_num, _res_name, atom_name, _elem) in enumerate(atoms[:N_PROT_HEAVY])
        if bool(resolved[i]) and atom_name == "CA" and int(res_num) in pocket_set
    ]
    if len(align_indices) != 181:
        raise ValueError(f"Expected 181 resolved G-domain Cα atoms in 1HA3, got {len(align_indices)}")
    if len(measure_indices) != 30:
        raise ValueError(f"Expected 30 resolved pocket Cα atoms in 1HA3, got {len(measure_indices)}")

    ref_t = torch.tensor(ref_coords, dtype=torch.float64)
    align_idx = torch.tensor(align_indices, dtype=torch.long)
    measure_idx = torch.tensor(measure_indices, dtype=torch.long)

    def f(x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x, dtype=torch.float64)
        return kabsch_align_measure_rmsd(
            x,
            ref_t.to(device=x.device, dtype=x.dtype),
            align_idx.to(device=x.device),
            measure_idx.to(device=x.device),
        )

    return f


def lig_mau_cv(atoms: list[tuple[int, str, str, str]], softmin_tau: float = RMSD_SOFTMIN_TAU_A):
    """Build differentiable ``lig_mau`` CV (Å): symmetry-corrected heavy-atom RMSD of MAU to 1HA3 after 92-atom pocket backbone superposition.

    Matches ``XtalPoseEvaluator._rmsd`` in ``src/tps_cofolding/physics/cv/xtal_pose.py`` with
    softmin temperature ``tau = 0.1 Å`` over the 2 graph automorphisms of MAU.
    """
    with np.load(XTAL_MAU_1HA3_NPZ, allow_pickle=False) as z:
        n_live = int(np.asarray(z["n_live"]).item())
        site_idx_np = np.asarray(z["site_idx"], dtype=np.int64)
        site_ref_np = np.asarray(z["site_ref"], dtype=np.float64)
        lig_idx_np = np.asarray(z["lig_idx"], dtype=np.int64)
        lig_ref_np = np.asarray(z["lig_ref"], dtype=np.float64)
        perms_np = np.asarray(z["perms"], dtype=np.int64)

    if len(atoms) != n_live:
        raise ValueError(f"lig_mau expects {n_live} heavy atoms, got {len(atoms)}")

    site_idx = torch.tensor(site_idx_np, dtype=torch.long)
    site_ref = torch.tensor(site_ref_np, dtype=torch.float64)
    lig_idx = torch.tensor(lig_idx_np, dtype=torch.long)
    lig_ref = torch.tensor(lig_ref_np, dtype=torch.float64)
    perms = torch.tensor(perms_np, dtype=torch.long)

    def f(x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x, dtype=torch.float64)
        x_site = x.index_select(0, site_idx.to(device=x.device))
        r_site = site_ref.to(device=x.device, dtype=x.dtype)
        c_x = x_site.mean(dim=0)
        c_r = r_site.mean(dim=0)
        p = x_site - c_x
        q = r_site - c_r
        h = p.T @ q
        u, _s, vh = torch.linalg.svd(h)
        v = vh.T
        ut = u.T
        d = torch.sign(torch.linalg.det(v @ ut))
        d = torch.where(d == 0, torch.ones_like(d), d)
        ones = torch.ones_like(d)
        rot = (v * torch.stack([ones, ones, d])) @ ut

        x_lig = x.index_select(0, lig_idx.to(device=x.device))
        placed = (x_lig - c_x) @ rot.T + c_r  # (58, 3)
        permuted = placed[perms.to(device=x.device)]  # (P, 58, 3)
        r_lig = lig_ref.to(device=x.device, dtype=x.dtype).unsqueeze(0)  # (1, 58, 3)
        msd = ((permuted - r_lig).pow(2).sum(dim=-1)).mean(dim=-1)  # (P,)
        rmsd = torch.sqrt(msd + 1e-12)
        if rmsd.shape[0] == 1 or softmin_tau <= 0.0:
            return rmsd.min(dim=-1).values
        w = torch.softmax(-rmsd / softmin_tau, dim=-1)
        return (w * rmsd).sum(dim=-1)

    return f


def make_ternary_cv_funcs(atoms: list[tuple[int, str, str, str]]):
    """Return ``(dom_1exm_cv(atoms), trna_1ttt_cv(atoms))``."""
    return dom_1exm_cv(atoms), trna_1ttt_cv(atoms)


def make_aurodox_cv_funcs(atoms: list[tuple[int, str, str, str]]):
    """Return ``(pocket_holo_cv(atoms), lig_mau_cv(atoms))``."""
    return pocket_holo_cv(atoms), lig_mau_cv(atoms)


def _collect_refs_and_pool(
    plane: str,
    cell_subdir: str,
    tpl_atoms: list[tuple[int, str, str, str]],
    cv_fn,
) -> tuple[list[tuple[str, np.ndarray, np.ndarray]], list[str]]:
    """Collect reference structures (marks/insets with matching atoms) and i.i.d. starting pool CIFs."""
    st_doc = json.loads((EXPANDED_DIR / f"{plane}_structures.json").read_text())
    seen: set[Path] = set()
    candidate_cifs: list[Path] = []
    for m in st_doc.get("marks", []):
        p = _resolve_cif_path(m["cif"])
        if p.exists() and p not in seen:
            seen.add(p)
            candidate_cifs.append(p)
    for pat in (
        str(EXPANDED_DIR / f"structures/{plane}_*.cif"),
        str(COMPLEXES_STRUCT_DIR / f"{plane}_*.cif"),
    ):
        for f in sorted(glob.glob(pat)):
            p = Path(f)
            if p not in seen:
                seen.add(p)
                candidate_cifs.append(p)

    refs: list[tuple[str, np.ndarray, np.ndarray]] = []
    matching_mark_cifs: list[str] = []
    for p in candidate_cifs:
        a, x = read_cif(p)
        if a == tpl_atoms:
            refs.append((p.stem, cv_fn(x)[0], x))
            matching_mark_cifs.append(str(p))

    pool = sorted(
        glob.glob(str(SWITCH_CELLS_DIR / cell_subdir / "iid/checkpoints/step_*/structures/r000_w*.cif"))
    )
    if not pool:
        pool = sorted(matching_mark_cifs)
    return refs, pool


def eftu_ternary() -> dict:
    """System builder for EF-Tu / GppNHp / Mg2+ / Phe-tRNA on plane 'ternary-trna' (edge 1 -> 2)."""
    doc_path = EXPANDED_DIR / "ternary-trna.json"
    st_doc = json.loads((EXPANDED_DIR / "ternary-trna_structures.json").read_text())
    s1_mark = next(m for m in st_doc["marks"] if m["key"] == "S1")
    tpl = _resolve_cif_path(s1_mark["cif"])
    atoms, x0 = read_cif(tpl)
    f_x, f_y = make_ternary_cv_funcs(atoms)
    cv = CV.make_cvs([f_x, f_y])

    path = walk(doc_path, [(1, 2, True)])
    marks = {"1": 0, "2": len(path) - 1}
    refs, pool = _collect_refs_and_pool("ternary-trna", "eftu_ternary", atoms, cv)
    return {
        "name": "eftu_ternary",
        "template": tpl,
        "atoms": atoms,
        "cv": cv,
        "cv_names": ["domain I RMSD to 1EXM (Å)", "tRNA RMSD to 1TTT (Å)"],
        "path": path,
        "marks": marks,
        "medoid": x0,
        "pool": pool,
        "refs": refs,
        "ligand": "GNP",
        "backends": ("amber",),
        "amber_kwargs": {
            "scope": "assembly_amber",
            "nucleotide_state": "physiological",
            "rna_5p_mode": "monophosphate",
            "phe_ester_mode": "nh3",
        },
    }


def eftu_aurodox(branch: int = 1) -> dict:
    """System builder for EF-Tu / GDP / Mg2+ / aurodox (MAU) on plane 'aurodox-antibiotic'."""
    if branch not in AURODOX_BRANCHES:
        raise ValueError(f"Unknown aurodox branch {branch!r}; choose from {AURODOX_BRANCHES}")

    doc_path = EXPANDED_DIR / "aurodox-antibiotic.json"
    route_doc = json.loads((EXPANDED_DIR / "aurodox-antibiotic_route.json").read_text())
    st_doc = json.loads((EXPANDED_DIR / "aurodox-antibiotic_structures.json").read_text())

    # Displayed state labels follow the 1-based position in route["order"] (first entry is displayed "1").
    state_order = [k for k in route_doc["order"] if k.startswith("S")]
    displayed_label = {k: str(i + 1) for i, k in enumerate(state_order)}

    branch_steps = [st for st in route_doc["steps"] if int(st.get("path", 1)) == int(branch)]
    if not branch_steps:
        raise ValueError(f"No steps found for branch={branch!r} in aurodox-antibiotic_route.json")

    first_state_key = f"S{int(branch_steps[0]['from'])}"
    first_mark = next(m for m in st_doc["marks"] if m["key"] == first_state_key)
    tpl = _resolve_cif_path(first_mark["cif"])
    atoms, x0 = read_cif(tpl)
    f_x, f_y = make_aurodox_cv_funcs(atoms)
    cv = CV.make_cvs([f_x, f_y])

    walk_steps = [(st["edge"][0], st["edge"][1], bool(st["forward"])) for st in branch_steps]
    path = walk(doc_path, walk_steps)

    doc = json.loads(doc_path.read_text())
    marks: dict[str, int] = {displayed_label[first_state_key]: 0}
    total_len = 0
    for k, st in enumerate(branch_steps):
        a, b = st["edge"]
        e = next(e for e in doc["edges"] if float(e["from"]) == float(a) and float(e["to"]) == float(b))
        seg_len = len(e["string_xy"])
        total_len += seg_len if k == 0 else seg_len - 1
        to_state_key = f"S{int(st['to'])}"
        marks[displayed_label[to_state_key]] = total_len - 1

    refs, pool = _collect_refs_and_pool("aurodox-antibiotic", "eftu_aurodox", atoms, cv)
    name = "eftu_aurodox" if int(branch) == 1 else f"eftu_aurodox_b{int(branch)}"
    return {
        "name": name,
        "template": tpl,
        "atoms": atoms,
        "cv": cv,
        "cv_names": ["pocket RMSD to holo (Å)", "MAU RMSD to 1HA3 (Å)"],
        "path": path,
        "marks": marks,
        "medoid": x0,
        "pool": pool,
        "refs": refs,
        "ligand": "MAU",
        "backends": ("amber",),
        "amber_kwargs": {
            "scope": "assembly_amber",
            "nucleotide_state": "physiological",
        },
    }
