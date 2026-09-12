"""Viewable structure output for backends described only by an atom-key list.

:class:`~tps_cofolding.io.all_atom_topology.AllAtomTopology` is built by walking
a Boltz structure, and the mmCIF writer it feeds lives in ``boltz.data.write``.
OpenFold3 has neither: it carries a biotite ``AtomArray`` whose row order *is*
the diffusion order, and it runs in an environment where ``boltz`` is not
installed. This module writes mmCIF from that atom array through gemmi, which is
present in both environments.

The layout is taken from the same array, filtered by the same atom mask, that
:func:`~tps_cofolding.backends.of3p.trunk.atom_keys_from_of3p_atom_array` gives
the CVs, so a dumped structure is labelled with the atoms the CVs scored.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "AtomKeyTopology",
    "atom_key_coords_to_mmcif_string",
    "atom_key_topology_from_atom_array",
]


@dataclass(frozen=True)
class AtomKeyTopology:
    """One entry per coordinate row, in the sampler's own atom order.

    Parameters
    ----------
    atom_keys
        ``(chain_id, residue_number, atom_name)`` per atom, in the order the
        coordinates arrive in.
    residue_names
        Three-letter residue name **per atom**, not per residue, so the three
        fields can be indexed together.
    elements
        Element symbol per atom, used for the mmCIF ``type_symbol`` column.
    """

    atom_keys: tuple[tuple[str, int, str], ...]
    residue_names: tuple[str, ...]
    elements: tuple[str, ...]

    def __post_init__(self) -> None:
        n = len(self.atom_keys)
        if len(self.residue_names) != n or len(self.elements) != n:
            raise ValueError(
                "atom_keys, residue_names and elements are parallel arrays over "
                f"atoms but have lengths {n}, {len(self.residue_names)} and "
                f"{len(self.elements)}; indexing them together would mislabel "
                "atoms rather than fail",
            )
        seen: set[tuple[str, int]] = set()
        current: tuple[str, int] | None = None
        for chain, res_id, _name in self.atom_keys:
            residue = (str(chain), int(res_id))
            if residue == current:
                continue
            if residue in seen:
                raise ValueError(
                    f"residue {residue} appears in more than one block: the atom "
                    "layout must keep each residue contiguous, because mmCIF "
                    "writes residues as blocks and a split residue would be "
                    "written as two partial copies",
                )
            seen.add(residue)
            current = residue

    @property
    def n_all(self) -> int:
        return len(self.atom_keys)


def atom_key_topology_from_atom_array(
    atom_array: Any,
    *,
    atom_mask: Any | None = None,
) -> AtomKeyTopology:
    """Build a topology from a biotite ``AtomArray`` in diffusion order.

    Parameters
    ----------
    atom_array
        Array carrying the ``chain_id``, ``res_id``, ``atom_name``, ``res_name``
        and ``element`` annotations. ``element`` is required rather than inferred
        from the atom name, so a mislabelled atom surfaces here instead of
        becoming a wrong ``type_symbol`` in every dumped structure.
    atom_mask
        Optional per-atom keep mask, applied exactly as the CV atom-key builder
        applies it so both views stay row-aligned.
    """
    for field in ("chain_id", "res_id", "atom_name", "res_name", "element"):
        if not hasattr(atom_array, field):
            raise ValueError(
                f"atom array is missing the {field!r} annotation, which mmCIF "
                "output needs; it is a standard biotite AtomArray category",
            )
    n = int(len(atom_array))
    keep: Any = range(n)
    if atom_mask is not None:
        flat = np.asarray(
            atom_mask.detach().cpu().reshape(-1)
            if hasattr(atom_mask, "detach")
            else np.reshape(atom_mask, -1),
        )
        keep = [i for i in range(n) if i < flat.size and bool(flat[i])]
        # Dropping atoms renumbers the rows while the live coordinate tensor keeps
        # its own width, so consumers index row i of one against row i of the
        # other. That only holds when the dropped atoms are trailing padding.
        if list(keep) != list(range(len(keep))):
            first_gap = next(
                i for i, kept in enumerate(keep) if i != kept
            )
            raise ValueError(
                f"atom_mask drops atom {first_gap} but keeps a later one, so the "
                "kept atoms are not a leading prefix. Removing them would shift "
                "every following row out of step with the live coordinates, which "
                "are indexed by position and not by atom key.",
            )
    keys: list[tuple[str, int, str]] = []
    residue_names: list[str] = []
    elements: list[str] = []
    for i in keep:
        keys.append(
            (
                str(atom_array.chain_id[i]),
                int(atom_array.res_id[i]),
                str(atom_array.atom_name[i]).strip().upper(),
            ),
        )
        residue_names.append(str(atom_array.res_name[i]).strip().upper())
        elements.append(str(atom_array.element[i]).strip().upper())
    return AtomKeyTopology(
        atom_keys=tuple(keys),
        residue_names=tuple(residue_names),
        elements=tuple(elements),
    )


def atom_key_coords_to_mmcif_string(
    topology: AtomKeyTopology,
    coords_angstrom: np.ndarray,
    *,
    n_atoms: int,
) -> str:
    """Serialize one walker's coordinates as an mmCIF string.

    Parameters
    ----------
    topology
        Layout naming every row that will be written.
    coords_angstrom
        Cartesian coordinates in Ångströms, ``(N, 3)`` with ``N >= n_atoms``.
        Trailing rows beyond ``n_atoms`` are padding on the live tensor and are
        dropped.
    n_atoms
        Number of leading rows to write.
    """
    import gemmi

    xyz = np.asarray(coords_angstrom, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"coords must be (N, 3); got {tuple(xyz.shape)}")
    if int(xyz.shape[0]) < int(n_atoms):
        raise ValueError(
            f"topology names {int(n_atoms)} atoms but only "
            f"{int(xyz.shape[0])} coordinate rows were supplied",
        )
    if int(n_atoms) > topology.n_all:
        raise ValueError(
            f"asked to write {int(n_atoms)} atoms but the topology names only "
            f"{topology.n_all}",
        )

    structure = gemmi.Structure()
    structure.spacegroup_hm = "P 1"
    model = gemmi.Model("1")
    chain: Any = None
    residue: Any = None
    current_chain: str | None = None
    current_residue: tuple[str, int] | None = None
    for idx in range(int(n_atoms)):
        chain_id, res_id, atom_name = topology.atom_keys[idx]
        # The pending residue is flushed before the chain switches, so it lands
        # in the chain it came from rather than the one starting here.
        if (chain_id, res_id) != current_residue:
            if residue is not None:
                chain.add_residue(residue)
            residue = None
        if chain_id != current_chain:
            if chain is not None:
                model.add_chain(chain)
            chain = gemmi.Chain(str(chain_id))
            current_chain = chain_id
        if residue is None:
            residue = gemmi.Residue()
            residue.name = str(topology.residue_names[idx])
            residue.seqid = gemmi.SeqId(int(res_id), " ")
            current_residue = (chain_id, res_id)
        atom = gemmi.Atom()
        atom.name = str(atom_name)
        atom.element = gemmi.Element(str(topology.elements[idx]) or "X")
        atom.pos = gemmi.Position(*(float(v) for v in xyz[idx]))
        atom.occ = 1.0
        atom.b_iso = 0.0
        residue.add_atom(atom)
    if residue is not None and chain is not None:
        chain.add_residue(residue)
    if chain is not None:
        model.add_chain(chain)
    structure.add_model(model)
    structure.setup_entities()
    return structure.make_mmcif_document().as_string()
