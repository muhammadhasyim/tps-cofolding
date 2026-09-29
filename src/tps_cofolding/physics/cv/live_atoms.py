"""Per-slot chemistry for the live coordinate tensor, whatever the backend.

The sampler hands CVs a ``(B, N, 3)`` tensor whose rows follow the backend's
atom layout: Boltz order (padded to the diffusion window) for Boltz-2 and for
backends remapped onto it, the query order for OF3p ConforNets. CVs that need
more than indices -- elements, residue names, bonded-hydrogen counts -- read
them from a :class:`LiveAtomTable`, built once from whichever topology the
session carries. Padding rows are present with ``real=False`` so indices into
the table are indices into the live tensor.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "STANDARD_PROTEIN_RESIDUES",
    "LiveAtomTable",
    "live_atom_table_from_session",
]

STANDARD_PROTEIN_RESIDUES = frozenset({
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "HID", "HIE", "HIP", "HSD", "HSE", "HSP", "CYX", "ASH", "GLH",
})
_WATER = frozenset({"HOH", "WAT", "DOD", "TIP3", "SOL"})
_HYDROGEN = frozenset({"H", "D"})


_TWO_LETTER = frozenset({"CL", "BR", "SE", "FE", "ZN", "MG", "MN", "NA", "CU", "CO", "NI", "CA", "LI", "SI"})


def _infer_element(res_name: str, atom_name: str) -> str:
    """Element from names, for topologies that store none (Boltz-2 ``StructureV2``).

    Standard residues use the PDB atom-name map. Otherwise: a single-atom
    residue named after its element is an ion (``ZN``/``ZN``, ``CA``/``CA``);
    CCD ligand names start with the element, two letters only for the
    halogens and similar (``CL1`` is chlorine, ``C10`` and ``CA1`` carbon).
    """
    from tps_cofolding.physics.openmm.boltz_pdb import _PROTEIN_ATOM_ELEMENT  # noqa: PLC0415

    res = res_name.strip().upper()
    name = atom_name.strip().upper().lstrip("0123456789")
    if res in STANDARD_PROTEIN_RESIDUES and name in _PROTEIN_ATOM_ELEMENT:
        return _PROTEIN_ATOM_ELEMENT[name]
    if name == res and name in _TWO_LETTER:
        return name
    letters = "".join(ch for ch in name[:2] if ch.isalpha())
    if len(letters) == 2 and letters in _TWO_LETTER - {"CA", "CO", "NI", "NA"}:
        return letters
    return letters[:1]


def _element_symbol(z: int) -> str:
    if int(z) <= 0:
        return ""
    from rdkit import Chem  # noqa: PLC0415

    return Chem.GetPeriodicTable().GetElementSymbol(int(z)).upper()


@dataclass(frozen=True)
class LiveAtomTable:
    """Parallel per-slot arrays over the live coordinate rows.

    Parameters
    ----------
    chain, atom_name, res_name, element
        String arrays of length ``n_live``. ``element`` is the upper-case
        symbol; padding rows hold empty strings.
    resseq
        Residue number per slot (``int64``).
    real
        ``False`` for window-padding rows that carry no atom.
    bonded_h
        Hydrogens bonded to each slot when the topology knows them (an
        explicit-H inventory), else ``None``.
    """

    chain: np.ndarray
    resseq: np.ndarray
    atom_name: np.ndarray
    res_name: np.ndarray
    element: np.ndarray
    real: np.ndarray
    bonded_h: np.ndarray | None = None

    def __post_init__(self) -> None:
        n = int(self.real.shape[0])
        for name in ("chain", "resseq", "atom_name", "res_name", "element"):
            if int(getattr(self, name).shape[0]) != n:
                raise ValueError(
                    f"LiveAtomTable.{name} has {getattr(self, name).shape[0]} rows, "
                    f"expected {n}: the arrays index the same live slots",
                )
        if self.bonded_h is not None and int(self.bonded_h.shape[0]) != n:
            raise ValueError("LiveAtomTable.bonded_h must match the slot count")

    @property
    def n_live(self) -> int:
        return int(self.real.shape[0])

    @property
    def is_heavy(self) -> np.ndarray:
        return self.real & ~np.isin(self.element, list(_HYDROGEN))

    @property
    def is_protein(self) -> np.ndarray:
        return self.is_heavy & np.isin(self.res_name, list(STANDARD_PROTEIN_RESIDUES))

    @property
    def is_ligand(self) -> np.ndarray:
        """Heavy atoms of non-standard, non-water residues (ligands, ions, cofactors)."""
        return (
            self.is_heavy
            & ~np.isin(self.res_name, list(STANDARD_PROTEIN_RESIDUES))
            & ~np.isin(self.res_name, list(_WATER))
        )

    def residue_ids(self) -> np.ndarray:
        """Dense residue index per slot (``-1`` on padding), in first-seen order."""
        out = np.full(self.n_live, -1, dtype=np.int64)
        seen: dict[tuple[str, int], int] = {}
        for i in np.flatnonzero(self.real):
            key = (str(self.chain[i]), int(self.resseq[i]))
            out[i] = seen.setdefault(key, len(seen))
        return out

    def padded_to(self, n_live: int) -> LiveAtomTable:
        """Extend with padding rows up to ``n_live`` (window-padded live tensors)."""
        n = self.n_live
        if n_live < n:
            raise ValueError(
                f"live tensor has {n_live} rows but the topology describes {n} atoms",
            )
        if n_live == n:
            return self
        pad = n_live - n

        def _ext(arr: np.ndarray, fill: Any) -> np.ndarray:
            return np.concatenate([arr, np.full(pad, fill, dtype=arr.dtype)])

        return LiveAtomTable(
            chain=_ext(self.chain, ""),
            resseq=_ext(self.resseq, -1),
            atom_name=_ext(self.atom_name, ""),
            res_name=_ext(self.res_name, ""),
            element=_ext(self.element, ""),
            real=_ext(self.real, False),
            bonded_h=None if self.bonded_h is None else _ext(self.bonded_h, 0),
        )

    # ---- constructors -------------------------------------------------------

    @classmethod
    def from_keys(
        cls,
        atom_keys: Any,
        *,
        res_names: Any,
        elements: Any,
        bonded_h: Any | None = None,
    ) -> LiveAtomTable:
        keys = list(atom_keys)
        res = [str(r).strip().upper() for r in res_names]
        elem = [
            str(e).strip().upper() or _infer_element(r, str(k[2]))
            for k, r, e in zip(keys, res, elements, strict=True)
        ]
        return cls(
            chain=np.asarray([str(k[0]) for k in keys], dtype=object),
            resseq=np.asarray([int(k[1]) for k in keys], dtype=np.int64),
            atom_name=np.asarray([str(k[2]).strip().upper() for k in keys], dtype=object),
            res_name=np.asarray(res, dtype=object),
            element=np.asarray(elem, dtype=object),
            real=np.ones(len(keys), dtype=bool),
            bonded_h=None if bonded_h is None else np.asarray(bonded_h, dtype=np.int64),
        )

    @classmethod
    def from_all_atom_topology(cls, topo: Any) -> LiveAtomTable:
        """Boltz ``AllAtomTopology``: bonds give real bonded-H counts."""
        keys = list(topo.atom_keys)
        z = np.asarray(topo.atomic_numbers, dtype=np.int64)
        elements = [_element_symbol(int(v)) for v in z]
        res_lookup = dict(getattr(topo, "residue_names", {}) or {})
        res_names = [res_lookup.get((str(k[0]), int(k[1])), "UNK") for k in keys]
        bonded_h = None
        bonds = np.asarray(getattr(topo, "bonds", np.empty((0, 2))), dtype=np.int64)
        if bonds.size and (z == 1).any():
            bonded_h = np.zeros(len(keys), dtype=np.int64)
            is_h = z == 1
            for a, b in bonds.reshape(-1, 2):
                if is_h[b] and not is_h[a]:
                    bonded_h[a] += 1
                elif is_h[a] and not is_h[b]:
                    bonded_h[b] += 1
        return cls.from_keys(keys, res_names=res_names, elements=elements, bonded_h=bonded_h)

    @classmethod
    def from_atom_key_topology(cls, topo: Any) -> LiveAtomTable:
        """OF3p ``AtomKeyTopology`` (per-atom residue names and elements)."""
        return cls.from_keys(
            topo.atom_keys, res_names=topo.residue_names, elements=topo.elements,
        )

    @classmethod
    def from_boltz_structure(cls, structure: Any) -> LiveAtomTable:
        """Boltz ``StructureV2`` walked in the sampler's heavy-atom order."""
        from tps_cofolding.io.all_atom_topology import (  # noqa: PLC0415
            _residue_name_by_chain_resseq,
            boltz_atom_keys_from_structure,
            boltz_atom_z_from_structure,
        )

        keys = boltz_atom_keys_from_structure(structure)
        z = boltz_atom_z_from_structure(structure)
        res_lookup = _residue_name_by_chain_resseq(structure)
        res_names = [res_lookup.get((str(k[0]), int(k[1])), "UNK") for k in keys]
        return cls.from_keys(
            keys, res_names=res_names, elements=[_element_symbol(int(v)) for v in z],
        )

    @classmethod
    def from_mmcif(
        cls,
        path: str | Path,
        coords: np.ndarray,
        *,
        tol_angstrom: float = 5e-3,
    ) -> LiveAtomTable:
        """Label the rows of ``coords`` from an mmCIF written from those same rows.

        The structure-dump writers may reorder atoms (residue-contiguous blocks),
        so rows are matched by position rather than assumed in file order.

        Parameters
        ----------
        path
            One walker's mmCIF from a ``structures/`` snapshot.
        coords
            That walker's live coordinates, ``(N, 3)`` Å, including any
            window padding.
        tol_angstrom
            Largest allowed position mismatch (mmCIF stores 3 decimals).
        """
        import gemmi  # noqa: PLC0415
        from scipy.spatial import cKDTree  # noqa: PLC0415

        xyz = np.asarray(coords, dtype=np.float64)
        st = gemmi.read_structure(str(path))
        st.setup_entities()
        rows: list[tuple[str, int, str, str, str, np.ndarray]] = []
        for chain in st[0]:
            for res in chain:
                for atom in res:
                    rows.append(
                        (
                            chain.name,
                            int(res.seqid.num),
                            atom.name,
                            res.name,
                            atom.element.name,
                            np.asarray(atom.pos.tolist(), dtype=np.float64),
                        ),
                    )
        if not rows:
            raise ValueError(f"no atoms in {path}")
        pos = np.stack([r[5] for r in rows])
        dist, idx = cKDTree(xyz).query(pos, k=1)
        if float(dist.max()) > tol_angstrom:
            bad = int(np.argmax(dist))
            raise ValueError(
                f"{path}: atom {rows[bad][:3]} is {dist[bad]:.3g} Å from every "
                "coordinate row; the mmCIF was not written from these coordinates",
            )
        if len(set(idx.tolist())) != len(idx):
            raise ValueError(f"{path}: two mmCIF atoms matched the same coordinate row")
        n = int(xyz.shape[0])
        chain = np.full(n, "", dtype=object)
        resseq = np.full(n, -1, dtype=np.int64)
        atom_name = np.full(n, "", dtype=object)
        res_name = np.full(n, "", dtype=object)
        element = np.full(n, "", dtype=object)
        real = np.zeros(n, dtype=bool)
        for row, slot in zip(rows, idx.tolist(), strict=True):
            chain[slot], resseq[slot], atom_name[slot] = row[0], row[1], row[2].upper()
            res_name[slot], element[slot], real[slot] = row[3].upper(), row[4].upper(), True
        return cls(
            chain=chain, resseq=resseq, atom_name=atom_name,
            res_name=res_name, element=element, real=real,
        )


def live_atom_table_from_session(
    session: Any,
    *,
    n_live: int | None = None,
    topo_npz: str | Path | None = None,
) -> LiveAtomTable:
    """Resolve the table from a sampler session (Boltz or OF3p), padded to ``n_live``.

    Order of preference matches the structure dump (``oneopes._resolve_structure_dump_topology``):
    the Boltz bundle's ``all_atom_topology``, then the backend's
    ``backend_all_atom_topology``, then the Boltz structure in ``topo_npz``.
    """
    bundle = getattr(session, "bundle", session)
    topo = getattr(bundle, "all_atom_topology", None)
    if topo is not None:
        table = LiveAtomTable.from_all_atom_topology(topo)
    else:
        topo = getattr(session, "backend_all_atom_topology", None)
        if topo is not None:
            table = LiveAtomTable.from_atom_key_topology(topo)
        else:
            npz = topo_npz or getattr(bundle, "topo_npz", None)
            if npz is None:
                raise ValueError(
                    "session carries no atom topology (all_atom_topology, "
                    "backend_all_atom_topology or topo_npz)",
                )
            from tps_cofolding.io.boltz_npz_export import load_topo  # noqa: PLC0415

            structure, _ = load_topo(Path(npz))
            table = LiveAtomTable.from_boltz_structure(structure)
    return table if n_live is None else table.padded_to(int(n_live))
