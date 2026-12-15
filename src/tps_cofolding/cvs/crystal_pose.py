"""Ligand pose against the experimental (crystal) complex: RMSD and LDDT-PLI on GPU.

Runs N' Poses (Škrinjar et al.) scores a predicted complex with OpenStructure's
ligand scorer: a symmetry-corrected ligand RMSD after superposing the binding
site, and LDDT-PLI, the fraction of protein--ligand distances (receptor atoms
within 6 Å of the reference ligand) preserved within 0.5/1/2/4 Å, maximised
over ligand symmetries. This module evaluates both per walker:

``ligand_rmsd_xtal``
    Ligand heavy-atom RMSD (Å) after a Kabsch fit of the binding-site
    backbone (N, CA, C, O of residues with an atom within 4 Å of the crystal
    ligand). Symmetric atom permutations are combined with a softmin, so the
    value is smooth enough to bias.
``lddt_pli_xtal``
    LDDT-PLI in [0, 1], including contacts the model makes that the crystal
    does not (OpenStructure's ``add_mdl_contacts``), maximised over ligand
    symmetries. Dump only.
``ligand_rmsd_<code>_xtal``
    ``ligand_rmsd_xtal`` of one ligand of a complex with several, against its own
    reference ``study.xtal.references[<code>]`` (``<code>`` the lower-case CCD code,
    e.g. ``ligand_rmsd_gnp_xtal`` for the GTP analogue of EF-Tu).

The reference is built once from the crystal structure mapped onto the live
atom slots (:func:`build_xtal_reference`); unresolved atoms are left out of
every term. Evaluation is fixed-shape tensor algebra with no host
synchronisation.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tps_cofolding.cvs.live_atoms import LiveAtomTable

__all__ = [
    "XTAL_CV_NAMES",
    "XTAL_SITE2_CV_NAMES",
    "XtalPoseEvaluator",
    "XtalReference",
    "build_xtal_reference",
    "coded_xtal_code",
    "load_xtal_reference",
    "make_xtal_cv_functions",
    "native_live_coords",
    "save_xtal_reference",
]

XTAL_CV_NAMES = ("ligand_rmsd_xtal", "lddt_pli_xtal")
#: The same two scores against a second crystal site of the ligand (``study.xtal.reference_site2``).
XTAL_SITE2_CV_NAMES = ("ligand_rmsd_site2_xtal", "lddt_pli_site2_xtal")
_CODED_XTAL = re.compile(r"^ligand_rmsd_([a-z0-9]{1,3})_xtal$")
LDDT_THRESHOLDS = (0.5, 1.0, 2.0, 4.0)


def coded_xtal_code(name: str) -> str | None:
    """The CCD code of a per-ligand pose CV ``ligand_rmsd_<code>_xtal`` (lower case), else None."""
    m = _CODED_XTAL.match(str(name))
    return None if m is None or m.group(1) == "site2" else m.group(1)

LDDT_PLI_RADIUS = 6.0
BINDING_SITE_RADIUS = 4.0
_BACKBONE = ("N", "CA", "C", "O")


@dataclass(frozen=True)
class XtalReference:
    """Crystal complex on live slots (numpy; see :func:`build_xtal_reference`).

    Parameters
    ----------
    lig_idx
        ``(m,)`` live slots of the resolved ligand heavy atoms.
    lig_ref
        ``(m, 3)`` their crystal coordinates.
    perms
        ``(P, m)`` symmetry-equivalent orderings of ``lig_idx`` (row 0 is the
        identity): position ``k`` of the model ligand is compared with
        reference atom ``perms[p, k]``.
    site_idx, site_ref
        Binding-site backbone slots and crystal coordinates (superposition).
    prot_idx, prot_ref
        All resolved receptor heavy atoms (LDDT-PLI candidates).
    n_live
        Live row count the slots index.
    """

    lig_idx: np.ndarray
    lig_ref: np.ndarray
    perms: np.ndarray
    site_idx: np.ndarray
    site_ref: np.ndarray
    prot_idx: np.ndarray
    prot_ref: np.ndarray
    n_live: int


def save_xtal_reference(path: str | Path, ref: XtalReference, **meta: Any) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        **{k: np.asarray(getattr(ref, k)) for k in ("lig_idx", "lig_ref", "perms", "site_idx", "site_ref", "prot_idx", "prot_ref")},
        n_live=np.asarray(ref.n_live),
        meta=np.asarray(repr(meta)),
    )
    return out


def load_xtal_reference(path: str | Path) -> XtalReference:
    z = np.load(Path(path), allow_pickle=False)
    return XtalReference(
        lig_idx=z["lig_idx"], lig_ref=z["lig_ref"], perms=z["perms"],
        site_idx=z["site_idx"], site_ref=z["site_ref"],
        prot_idx=z["prot_idx"], prot_ref=z["prot_ref"], n_live=int(z["n_live"]),
    )


def _heavy_atom_graph(mol: Any) -> Any:
    """``mol`` with every bond single and every atom neutral and non-aromatic.

    A CCD entry writes one resonance form, e.g. a phosphate as one P=O and two
    P-O(H), and the model names the oxygens without regard to it. Matching on
    elements and connectivity alone, as the Runs N' Poses (OpenStructure)
    scorer does, makes such atoms equivalent.
    """
    from rdkit import Chem  # noqa: PLC0415

    graph = Chem.RWMol(mol)
    for atom in graph.GetAtoms():
        atom.SetFormalCharge(0)
        atom.SetIsAromatic(False)
        atom.SetNoImplicit(True)
        atom.SetNumExplicitHs(0)
    for bond in graph.GetBonds():
        bond.SetBondType(Chem.BondType.SINGLE)
        bond.SetIsAromatic(False)
    out = graph.GetMol()
    out.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(out)
    return out


def _ligand_symmetries(code: str, names: Sequence[str], max_perms: int) -> np.ndarray:
    """Automorphisms of the ligand's heavy-atom graph as permutations of ``names`` order.

    Atoms match on element and bonds on connectivity (:func:`_heavy_atom_graph`).
    Until 31 Oct 2026 the CCD bond orders took part, which kept two of GDP's
    twelve orderings (the beta-phosphate's formally double-bonded O1B could not
    trade places with O2B/O3B): the model's three equivalent oxygens then gave
    one nucleotide pose three bands of RMSD (0.40, 0.80, 1.02 Å). The same
    applied to GppNHp (2 of 24), T9C (2 of 8) and UV3 (1 of 2); references
    built before then keep their stored ``perms``.
    """

    from tps_cofolding.cvs.sucos.reference import ccd_mol  # noqa: PLC0415

    mol = _heavy_atom_graph(ccd_mol(code))
    pos = {n: k for k, n in enumerate(names)}
    order = [a.GetProp("_Name") for a in mol.GetAtoms()]
    if set(order) != set(names):
        # Unresolved ligand atoms: only the identity is safe.
        return np.arange(len(names), dtype=np.int64)[None, :]
    matches = mol.GetSubstructMatches(mol, uniquify=False, useChirality=False, maxMatches=max_perms)
    if len(matches) >= max_perms:
        # RDKit stops at maxMatches: a truncated list is not a group, and the RMSD would depend on atom order
        raise ValueError(f"{code}: at least {max_perms} automorphisms; build the reference with a larger max_perms")
    perms = []
    for match in matches:
        # match[i] = atom of mol matched to query atom i
        perm = np.empty(len(names), dtype=np.int64)
        for q, t in enumerate(match):
            perm[pos[order[q]]] = pos[order[t]]
        perms.append(perm)
    ident = np.arange(len(names), dtype=np.int64)
    perms = [p for p in perms if not np.array_equal(p, ident)]
    return np.stack([ident, *perms]) if perms else ident[None, :]


#: Share of the overlapping residues whose names must agree for a numbering match.
_NUMBERING_MATCH_FRACTION = 0.9


def _match_chain_numbering(
    live_chain: str,
    live_res: dict[int, str],
    xtal_chains: dict[str, dict[int, tuple[str, dict[str, np.ndarray]]]],
    crystal_cif: str | Path,
) -> tuple[str, int]:
    """The crystal chain and offset (``label_seq - live resseq``) that reproduce a live chain.

    A crystal entity often carries residues the sampled construct does not (a
    tag, a longer terminus), so ``label_seq_id`` runs ahead of the live index.
    The offset is chosen by residue-name agreement over the overlap; a live
    chain no crystal chain reproduces is refused rather than paired atom by
    atom with the wrong residues.
    """
    best: tuple[int, str, int] | None = None
    for chain_name, residues in xtal_chains.items():
        offsets = {
            label_seq - resseq for label_seq in residues for resseq in live_res
        }
        for offset in offsets:
            matched = sum(
                1 for label_seq, (name, _atoms) in residues.items()
                if live_res.get(label_seq - offset) == name
            )
            overlap = sum(1 for label_seq in residues if (label_seq - offset) in live_res)
            if overlap == 0 or matched < _NUMBERING_MATCH_FRACTION * overlap:
                continue
            key = (matched, chain_name, -abs(offset))
            if best is None or key > best:
                best = key
    if best is None:
        raise ValueError(
            f"{crystal_cif}: no receptor chain reproduces the residue names of live "
            f"chain {live_chain!r} at any numbering offset",
        )
    _matched, chain_name, neg_offset = best
    return chain_name, -neg_offset


def build_xtal_reference(
    table: LiveAtomTable,
    crystal_cif: str | Path,
    *,
    ligand_code: str,
    receptor_subchains: Sequence[str] | None = None,
    ligand_subchains: Sequence[str] | None = None,
    max_perms: int = 64,
    residue_map: dict[tuple[str, int], tuple[str, int]] | None = None,
) -> tuple[XtalReference, dict[str, Any]]:
    """Map a crystal complex onto the live slots of ``table``.

    Protein residues are matched by the crystal's ``label_seq_id``, which is
    the residue index in the entity sequence -- the numbering Boltz gives
    sampled chains when the input sequence is the full entity sequence --
    and atoms by name; the ligand by CCD atom name.

    ``residue_map`` (live ``(chain, resseq)`` -> crystal ``(chain, label_seq)``, e.g. from a sequence
    alignment to a homolog) replaces the constant-offset match; a mapped residue whose name differs keeps
    its backbone atoms only.

    Returns
    -------
    tuple
        The reference and a summary (matched/unresolved counts, sizes).
    """
    import gemmi  # noqa: PLC0415

    st = gemmi.read_structure(str(crystal_cif))
    st.setup_entities()
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    # Crystal receptor residues per chain: label_seq -> (residue name, atom -> xyz).
    xtal_chains: dict[str, dict[int, tuple[str, dict[str, np.ndarray]]]] = {}
    lig_xyz: dict[str, np.ndarray] = {}
    for ch in st[0]:
        for res in ch:
            sub = res.subchain.split(".")[-1]
            if res.het_flag == "H":
                if res.name.upper() != ligand_code.upper():
                    continue
                if ligand_subchains is not None and sub not in ligand_subchains:
                    continue
                if lig_xyz:
                    continue  # first copy only
                for a in res:
                    lig_xyz[a.name.upper()] = np.asarray(a.pos.tolist())
            else:
                if receptor_subchains is not None and sub not in receptor_subchains:
                    continue
                if not res.label_seq:
                    continue
                xtal_chains.setdefault(ch.name, {})[int(res.label_seq)] = (
                    res.name.upper(),
                    {a.name.upper(): np.asarray(a.pos.tolist()) for a in res},
                )
    if not lig_xyz:
        raise ValueError(f"{crystal_cif}: no {ligand_code} ligand")

    # Live receptor residues per chain, then the crystal chain and numbering
    # offset that reproduce each live chain's residue names.
    live_chains: dict[str, dict[int, str]] = {}
    for i in np.flatnonzero(table.is_protein):
        live_chains.setdefault(str(table.chain[i]), {})[int(table.resseq[i])] = str(table.res_name[i]).upper()
    residue_offset: dict[str, int | str] = {}
    prot_xyz: dict[tuple[str, int, str], np.ndarray] = {}
    if residue_map is not None:
        for live_chain, live_res in live_chains.items():
            residue_offset[live_chain] = "map"
            for resseq, live_name in live_res.items():
                hit = residue_map.get((live_chain, resseq))
                if hit is None or hit[0] not in xtal_chains or hit[1] not in xtal_chains[hit[0]]:
                    continue
                xname, atoms = xtal_chains[hit[0]][hit[1]]
                for aname, xyz in atoms.items():
                    if xname == live_name or aname in _BACKBONE:
                        prot_xyz[(live_chain, resseq, aname)] = xyz
    else:
        for live_chain, live_res in live_chains.items():
            chain_name, offset = _match_chain_numbering(live_chain, live_res, xtal_chains, crystal_cif)
            residue_offset[live_chain] = offset
            for label_seq, (_name, atoms) in xtal_chains[chain_name].items():
                for aname, xyz in atoms.items():
                    prot_xyz[(live_chain, label_seq - offset, aname)] = xyz

    lig_slots = [
        int(i) for i in np.flatnonzero(table.is_ligand & (table.res_name == ligand_code.upper()))
    ]
    lig_names = [str(table.atom_name[i]) for i in lig_slots]
    resolved = [(s, n) for s, n in zip(lig_slots, lig_names, strict=True) if n in lig_xyz]
    lig_idx = np.asarray([s for s, _ in resolved], dtype=np.int64)
    names = [n for _, n in resolved]
    lig_ref = np.stack([lig_xyz[n] for n in names])
    perms = _ligand_symmetries(ligand_code, names, max_perms)

    prot_idx, prot_ref = [], []
    for i in np.flatnonzero(table.is_protein):
        key = (str(table.chain[i]), int(table.resseq[i]), str(table.atom_name[i]).upper())
        if key in prot_xyz:
            prot_idx.append(int(i))
            prot_ref.append(prot_xyz[key])
    prot_idx = np.asarray(prot_idx, dtype=np.int64)
    prot_ref = np.stack(prot_ref)

    d = np.linalg.norm(prot_ref[:, None, :] - lig_ref[None, :, :], axis=-1).min(1)
    site_keys = {
        (str(table.chain[prot_idx[k]]), int(table.resseq[prot_idx[k]]))
        for k in np.flatnonzero(d < BINDING_SITE_RADIUS)
    }
    radius = BINDING_SITE_RADIUS
    while len(site_keys) < 3 and radius < 12.0:
        radius += 2.0
        site_keys = {
            (str(table.chain[prot_idx[k]]), int(table.resseq[prot_idx[k]]))
            for k in np.flatnonzero(d < radius)
        }
    site = [
        k for k, i in enumerate(prot_idx)
        if (str(table.chain[i]), int(table.resseq[i])) in site_keys
        and str(table.atom_name[i]) in _BACKBONE
    ]
    site_chains = {c for c, _r in site_keys}
    site_res_summary: list[Any] = (
        sorted(r for _c, r in site_keys)
        if len(site_chains) <= 1
        else [f"{c}:{r}" for c, r in sorted(site_keys)]
    )
    ref = XtalReference(
        lig_idx=lig_idx,
        lig_ref=lig_ref,
        perms=perms,
        site_idx=prot_idx[site],
        site_ref=prot_ref[site],
        prot_idx=prot_idx,
        prot_ref=prot_ref,
        n_live=int(table.n_live),
    )
    summary = {
        "crystal": str(crystal_cif),
        "ligand_code": ligand_code.upper(),
        "ligand_atoms_live": len(lig_slots),
        "ligand_atoms_resolved": int(lig_idx.size),
        "ligand_symmetries": int(perms.shape[0]),
        "protein_heavy_live": int(table.is_protein.sum()),
        "protein_heavy_resolved": int(prot_idx.size),
        "binding_site_residues": site_res_summary,
        "binding_site_radius": radius,
        "residue_offset": residue_offset,
        "pli_receptor_atoms_within_6A": int((d < LDDT_PLI_RADIUS).sum()),
    }
    return ref, summary


def native_live_coords(ref: XtalReference) -> np.ndarray:
    """``(n_live, 3)`` crystal coordinates on live slots, NaN where unresolved."""
    out = np.full((ref.n_live, 3), np.nan)
    out[ref.prot_idx] = ref.prot_ref
    out[ref.lig_idx] = ref.lig_ref
    return out


class XtalPoseEvaluator:
    """Batched ligand RMSD / LDDT-PLI against the crystal for ``(B, N, 3)`` walkers.

    Parameters
    ----------
    ref
        From :func:`build_xtal_reference`.
    device
        Kernel device.
    rmsd_softmin_angstrom
        Softmin temperature over ligand symmetries for ``ligand_rmsd_xtal``;
        the softmax-weighted mean never goes below the hard minimum.
    chunk_walkers
        Walkers per LDDT-PLI pass (memory ~ chunk * P * m * n_receptor).
    """

    def __init__(
        self,
        ref: XtalReference,
        *,
        device: torch.device | str,
        rmsd_softmin_angstrom: float = 0.1,
        chunk_walkers: int = 64,
    ) -> None:
        from tps_cofolding.cvs.sucos.pocket import _weighted_kabsch  # noqa: PLC0415

        self._kabsch = _weighted_kabsch
        dev = torch.device(device)
        f64 = torch.float64
        self.device = dev
        self.lig_idx = torch.as_tensor(ref.lig_idx, device=dev)
        self.lig_ref = torch.as_tensor(ref.lig_ref, device=dev, dtype=f64)
        self.perms = torch.as_tensor(ref.perms, device=dev)
        self.site_idx = torch.as_tensor(ref.site_idx, device=dev)
        self.site_ref = torch.as_tensor(ref.site_ref, device=dev, dtype=f64)
        self.prot_idx = torch.as_tensor(ref.prot_idx, device=dev)
        # Reference ligand--receptor distances, one row per permuted ligand order.
        d_ref = torch.cdist(self.lig_ref, torch.as_tensor(ref.prot_ref, device=dev, dtype=f64))
        self.d_ref = d_ref  # (m, Np), reference atom order
        self.tau = float(rmsd_softmin_angstrom)
        self.chunk = int(chunk_walkers)
        self.max_elements = 3e7  # per LDDT-PLI pass: walkers * P * m * Np
        self._site_w = torch.ones(ref.site_idx.shape[0], device=dev, dtype=f64)
        self._cache: tuple[tuple[Any, ...], dict[str, torch.Tensor], torch.Tensor] | None = None

    def _rmsd(self, x: torch.Tensor) -> torch.Tensor:
        mobile = x[:, self.site_idx]
        target = self.site_ref.expand_as(mobile)
        rot, c_m, c_t = self._kabsch(mobile, target, self._site_w.expand(mobile.shape[:-1]))
        lig = (x[:, self.lig_idx] - c_m) @ rot.transpose(-1, -2) + c_t  # (B, m, 3)
        ref_p = self.lig_ref[self.perms]  # (P, m, 3): reference atom compared at each position
        msd = (lig.unsqueeze(1) - ref_p.unsqueeze(0)).square().sum(-1).mean(-1)  # (B, P)
        rmsd = torch.sqrt(msd + 1e-12)
        w = torch.softmax(-rmsd / self.tau, dim=-1)
        return (w * rmsd).sum(-1)

    def _lddt_pli(self, x: torch.Tensor) -> torch.Tensor:
        d_ref = self.d_ref[self.perms]  # (P, m, Np)
        ref_pair = d_ref < LDDT_PLI_RADIUS
        per_walker = int(d_ref.numel())
        chunk = max(1, min(self.chunk, int(self.max_elements // max(per_walker, 1))))
        out = []
        for s in range(0, x.shape[0], chunk):
            xb = x[s : s + chunk]
            d_mdl = torch.cdist(xb[:, self.lig_idx], xb[:, self.prot_idx]).unsqueeze(1)  # (b, 1, m, Np)
            pairs = (ref_pair.unsqueeze(0) | (d_mdl < LDDT_PLI_RADIUS)).to(x.dtype)
            diff = (d_mdl - d_ref.unsqueeze(0)).abs()  # (b, P, m, Np)
            kept = torch.zeros_like(diff)
            for t in LDDT_THRESHOLDS:
                kept += (diff < t).to(x.dtype)
            kept /= len(LDDT_THRESHOLDS)
            score = (kept * pairs).sum((-1, -2)) / pairs.sum((-1, -2)).clamp_min(1.0)  # (b, P)
            out.append(score.amax(-1))
        return torch.cat(out)

    def evaluate(self, coords: torch.Tensor, *, need: Sequence[str] = XTAL_CV_NAMES) -> dict[str, torch.Tensor]:
        x = coords if coords.dim() == 3 else coords.unsqueeze(0)
        x = x.to(device=self.device, dtype=torch.float64)
        finite = torch.isfinite(x).flatten(1).all(-1)
        x = torch.where(finite.view(-1, 1, 1), x, torch.zeros_like(x))
        nan = torch.full(finite.shape, float("nan"), device=self.device, dtype=torch.float64)
        out: dict[str, torch.Tensor] = {}
        if "ligand_rmsd_xtal" in need:
            out["ligand_rmsd_xtal"] = torch.where(finite, self._rmsd(x), nan)
        if "lddt_pli_xtal" in need:
            with torch.no_grad():
                out["lddt_pli_xtal"] = torch.where(finite, self._lddt_pli(x.detach()), nan)
        return out

    def cached(self, coords: torch.Tensor, names: Sequence[str]) -> dict[str, torch.Tensor]:
        ver = None if coords.is_inference() else coords._version
        key = (coords.data_ptr(), ver, tuple(coords.shape), coords.dtype,
               str(coords.device), coords.requires_grad, tuple(names))
        if coords.requires_grad:
            return self.evaluate(coords, need=names)
        if not _same_coordinates(self._cache, key, coords):
            self._cache = (key, self.evaluate(coords, need=names), coords.detach().clone())
        return self._cache[1]


def _same_coordinates(cache: tuple | None, key: tuple, coords: torch.Tensor) -> bool:
    """Whether ``cache`` holds the values of ``coords``.

    The key (address, version, shape, ...) is necessary, not sufficient: a
    fresh tensor the allocator places at the address of a freed one has the
    same key at version 0, and a run of independent generation read round 1's
    values for 1,250 rounds that way. The cached copy of the coordinates settles it.
    """
    return cache is not None and cache[0] == key and torch.equal(cache[2], coords)


def make_xtal_cv_functions(
    evaluator: XtalPoseEvaluator,
    names: Sequence[str],
) -> dict[str, Callable[[torch.Tensor], torch.Tensor]]:
    """One callable per requested name, sharing ``evaluator``."""
    wanted = tuple(n for n in XTAL_CV_NAMES if n in set(names))
    unknown = sorted(set(names) - set(XTAL_CV_NAMES))
    if unknown:
        raise ValueError(f"unknown crystal-pose CV names {unknown}; expected {XTAL_CV_NAMES}")

    def _make(name: str) -> Callable[[torch.Tensor], torch.Tensor]:
        def _cv(coords: torch.Tensor) -> torch.Tensor:
            vals = evaluator.cached(coords, wanted)[name].to(device=coords.device)
            if coords.requires_grad:
                vals = vals.to(coords.dtype)
            return vals[0] if coords.dim() == 2 else vals

        _cv.__name__ = name
        return _cv

    return {name: _make(name) for name in wanted}
