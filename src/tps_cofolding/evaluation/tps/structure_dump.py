"""Periodic dumps of every replica × walker terminal, independent of checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from tps_cofolding.backends.boltz.constants import (
    DNA_MOL_TYPE,
    NONPOLYMER_MOL_TYPE,
    PROTEIN_MOL_TYPE,
    RNA_MOL_TYPE,
)
from tps_cofolding.io.atom_key_topology import (
    AtomKeyTopology,
    atom_key_coords_to_mmcif_string,
)
from tps_cofolding.physics.openmm.boltz_pdb import (
    _STANDARD_PROTEIN_RESIDUES,
    boltz_coords_to_mmcif_string,
    residue_contiguous_atom_indices,
)

__all__ = [
    "KNOWN_STRUCTURE_DUMP_FORMATS",
    "KNOWN_STRUCTURE_DUMP_SCOPES",
    "StructureDumpRuntime",
    "StructureDumpSettings",
    "snapshot_structures_dir",
    "structure_v2_from_all_atom_topology",
    "write_all_walker_snapshot",
]

KNOWN_STRUCTURE_DUMP_SCOPES = frozenset({"all_walkers"})
KNOWN_STRUCTURE_DUMP_FORMATS = frozenset({"npz", "mmcif"})

_DEFAULT_INTERVAL_ROUNDS = 250
_DEFAULT_SCOPE = "all_walkers"
_DEFAULT_FORMATS = ("npz", "mmcif")

#: Standard monomers of the nucleic-acid chain types (``Residue.is_standard``).
_STANDARD_NUCLEOTIDES = {
    RNA_MOL_TYPE: frozenset({"A", "C", "G", "U"}),
    DNA_MOL_TYPE: frozenset({"DA", "DC", "DG", "DT"}),
}


@dataclass(frozen=True)
class StructureDumpSettings:
    """Resolved ``study.structure_dump`` block.

    Parameters
    ----------
    interval_rounds
        Write one snapshot every this many completed MC rounds. Must be ``>= 1``.
        Independent of ``study.checkpoint.interval_rounds`` and of
        ``study.collect_replica0_interval``.
    scope
        Which terminals to write. Only ``all_walkers`` is accepted: every flat
        slot after ``expand_mw_slots``, including hot rungs.
    formats
        Output kinds. ``npz`` is the coordinate archive; ``mmcif`` is one
        viewable file per walker, using the same topology the CVs use.
    mmcif_walkers
        Write mmCIF for the first this-many flat slots of each snapshot only;
        ``None`` writes every walker. The npz always holds every walker.
    """

    interval_rounds: int = _DEFAULT_INTERVAL_ROUNDS
    scope: str = _DEFAULT_SCOPE
    formats: tuple[str, ...] = _DEFAULT_FORMATS
    mmcif_walkers: int | None = None


@dataclass(frozen=True)
class StructureDumpRuntime:
    """Live dump target passed into the replica-exchange collect phase.

    Parameters
    ----------
    settings
        Parsed cadence and formats.
    checkpoint_root
        Run ``checkpoints/`` directory. Snapshots land in
        ``<checkpoint_root>/step_<mc_step>/structures/``, not inside a
        generation directory (those are pruned by ``keep_last``).
    topology
        Boltz ``Structure`` / ``StructureV2`` or :class:`AllAtomTopology`.
        Atom names, chain IDs and residue numbers come from this object.
    n_struct
        Number of real atoms to write from each terminal (Ångström rows).
        Extra padded columns on the live tensor are dropped.
    """

    settings: StructureDumpSettings
    checkpoint_root: Path
    topology: Any | None = None
    n_struct: int | None = None


def snapshot_structures_dir(checkpoint_root: Path | str, mc_step: int) -> Path:
    """Return ``<checkpoint_root>/step_<mc_step:012d>/structures``.

    Parameters
    ----------
    checkpoint_root
        Run checkpoint directory (the parent of generation folders).
    mc_step
        Completed MC round index (1-based, same as ``advance_oneopes_round``).

    Returns
    -------
    pathlib.Path
        Directory for that snapshot. Not created.
    """
    return Path(checkpoint_root) / f"step_{int(mc_step):012d}" / "structures"


def write_all_walker_snapshot(
    out_dir: Path | str,
    *,
    coords: np.ndarray,
    replica_idx: np.ndarray,
    walker_idx: np.ndarray,
    mc_step: np.ndarray,
    score_scale: np.ndarray,
    log_path_weight: np.ndarray,
    formats: Sequence[str],
    topology: Any | None = None,
    n_struct: int | None = None,
    noise_scale: np.ndarray | None = None,
    beta_scale: np.ndarray | None = None,
    mmcif_walkers: int | None = None,
) -> Path:
    """Write one all-walker snapshot (compressed npz and optional per-walker mmCIF).

    Parameters
    ----------
    out_dir
        Destination directory, typically
        ``checkpoints/step_<mc_step>/structures``.
    coords
        Terminal coordinates for every flat slot, shape ``(n_walkers, N, 3)``,
        in Ångströms. ``N`` may include window padding.
    replica_idx, walker_idx, mc_step, score_scale, log_path_weight
        1-D arrays of length ``n_walkers``, aligned with ``coords`` rows.
        ``score_scale`` is dimensionless; ``log_path_weight`` is the path
        log-weight at that slot's ``(gamma, c)`` (NaN when unknown).
    noise_scale, beta_scale
        Optional 1-D arrays of length ``n_walkers``: the slot's noise scale
        ``c`` (1 when omitted) and the temperature factor its rung was written
        with, ``T = T0 / beta_scale`` (NaN where the rung carries none).
    mmcif_walkers
        Number of leading rows written as mmCIF; ``None`` writes them all.
    formats
        Subset of ``npz`` / ``mmcif``.
    topology
        CV topology used to name atoms in mmCIF. Required when ``mmcif`` is
        requested.
    n_struct
        Real atom count written to mmCIF. Defaults to the topology width or
        ``coords.shape[1]``.

    Returns
    -------
    pathlib.Path
        ``out_dir`` after the write.

    Raises
    ------
    ValueError
        Metadata length mismatch, empty formats, or mmCIF requested without
        topology.
    """
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    n_walkers = int(coords.shape[0])
    arrays = {
        "replica_idx": np.asarray(replica_idx),
        "walker_idx": np.asarray(walker_idx),
        "mc_step": np.asarray(mc_step),
        "score_scale": np.asarray(score_scale),
        "log_path_weight": np.asarray(log_path_weight),
        "noise_scale": (
            np.ones(n_walkers) if noise_scale is None else np.asarray(noise_scale)
        ),
        "beta_scale": (
            np.full(n_walkers, np.nan) if beta_scale is None else np.asarray(beta_scale)
        ),
    }
    for name, arr in arrays.items():
        if arr.shape[0] != n_walkers:
            raise ValueError(
                f"{name} length {arr.shape[0]} != number of coordinate rows {n_walkers}",
            )
    # (replica, walker) identifies a slot in both formats: it names the mmCIF
    # file and it is the join key into the npz metadata. A repeat would overwrite
    # one structure with another and leave the npz claiming both are present.
    pairs = list(
        zip(
            arrays["replica_idx"].tolist(),
            arrays["walker_idx"].tolist(),
            strict=True,
        ),
    )
    if len(set(pairs)) != len(pairs):
        seen: set[tuple[int, int]] = set()
        repeated = sorted({pair for pair in pairs if pair in seen or seen.add(pair)})
        raise ValueError(
            f"replica/walker pairs repeat in this snapshot: {repeated[:8]}. Each "
            "flat slot must appear once, because the pair names the mmCIF file "
            "and keys the npz metadata",
        )
    wanted = tuple(str(item).strip().lower() for item in formats)
    if not wanted:
        raise ValueError("structure dump formats must be non-empty")

    if "npz" in wanted:
        np.savez_compressed(
            dest / "all_walkers.npz",
            coords=np.asarray(coords, dtype=np.float32),
            replica_idx=arrays["replica_idx"].astype(np.int32, copy=False),
            walker_idx=arrays["walker_idx"].astype(np.int32, copy=False),
            mc_step=arrays["mc_step"].astype(np.int32, copy=False),
            score_scale=arrays["score_scale"].astype(np.float64, copy=False),
            log_path_weight=arrays["log_path_weight"].astype(np.float64, copy=False),
            noise_scale=arrays["noise_scale"].astype(np.float64, copy=False),
            beta_scale=arrays["beta_scale"].astype(np.float64, copy=False),
        )

    if "mmcif" in wanted:
        if topology is None:
            raise ValueError(
                "structure_dump formats include mmcif but no topology was provided; "
                "atom names must come from the same topology the CVs use",
            )
        n_atoms = _resolve_n_struct(topology, n_struct, n_coord_atoms=int(coords.shape[1]))
        xyz = np.asarray(coords, dtype=np.float64)[:, :n_atoms, :]
        n_cif = n_walkers if mmcif_walkers is None else min(n_walkers, int(mmcif_walkers))
        for row in range(n_cif):
            r_idx = int(arrays["replica_idx"][row])
            w_idx = int(arrays["walker_idx"][row])
            cif_path = dest / f"r{r_idx:03d}_w{w_idx:03d}.cif"
            cif_path.write_text(
                _coords_to_mmcif_string(topology, xyz[row], n_atoms=n_atoms),
                encoding="utf-8",
            )
    return dest


def _resolve_n_struct(topology: Any, n_struct: int | None, *, n_coord_atoms: int) -> int:
    if n_struct is not None:
        n_atoms = int(n_struct)
    elif hasattr(topology, "atoms"):
        n_atoms = int(len(topology.atoms))
    elif hasattr(topology, "n_all"):
        n_atoms = int(topology.n_all)
    else:
        n_atoms = int(n_coord_atoms)
    if n_coord_atoms < n_atoms:
        raise ValueError(
            f"terminal has {n_coord_atoms} atoms but topology expects {n_atoms}",
        )
    return n_atoms


def _coords_to_mmcif_string(topology: Any, coords_angstrom: np.ndarray, *, n_atoms: int) -> str:
    """Serialize one walker through the Boltz prediction mmCIF writer."""
    xyz = np.asarray(coords_angstrom, dtype=np.float64)[:n_atoms]
    if hasattr(topology, "atoms") and hasattr(topology, "residues") and hasattr(topology, "chains"):
        return boltz_coords_to_mmcif_string(topology, n_atoms, xyz)
    # Ordered before the atom_keys branch, which reaches boltz.data.write: an
    # AtomKeyTopology also has atom_keys, but the of3p environment where it is
    # produced has no boltz to write it with.
    if isinstance(topology, AtomKeyTopology):
        return atom_key_coords_to_mmcif_string(topology, xyz, n_atoms=n_atoms)
    if hasattr(topology, "atom_keys"):
        from boltz.data.write.mmcif import to_mmcif  # noqa: PLC0415

        structure = structure_v2_from_all_atom_topology(topology, xyz)
        return to_mmcif(structure, plddts=None, boltz2=True)
    raise TypeError(
        "structure dump topology must be a Boltz Structure or AllAtomTopology; "
        f"got {type(topology)!r}",
    )


def structure_v2_from_all_atom_topology(
    all_atom_topology: Any,
    coords_angstrom: np.ndarray,
) -> Any:
    """Build a Boltz ``StructureV2`` whose atom names match CV ``atom_keys``.

    Atoms are written in residue-contiguous order so ``to_mmcif``'s
    ``atom_idx:atom_idx+atom_num`` slices stay valid on a CCD block inventory.
    Each chain keeps the Boltz type in ``chain_mol_types`` (an RNA chain is
    written as a polymer, a lone amino-acid ligand as hetero); inventories
    without it fall back to residue names: a chain of standard amino acids is
    protein, anything else non-polymer.

    Parameters
    ----------
    all_atom_topology
        Inventory the CVs already index (``atom_keys`` = chain, resseq, name).
    coords_angstrom
        Cartesian coordinates in Ångströms, shape ``(N, 3)`` with
        ``N >= n_all`` or a leading heavy-atom prefix of that inventory.

    Returns
    -------
    boltz.data.types.StructureV2
        Topology carrying the supplied coordinates.
    """
    from boltz.data.types import (  # noqa: PLC0415
        AtomV2,
        BondV2,
        Chain,
        Coords,
        Ensemble,
        Interface,
        Residue,
        StructureV2,
    )

    n_all = int(all_atom_topology.n_all)
    fc_in = np.asarray(coords_angstrom, dtype=np.float32)
    if fc_in.ndim != 2 or fc_in.shape[1] != 3:
        raise ValueError(f"expected coords (N, 3); got {fc_in.shape}")
    n_write = min(int(fc_in.shape[0]), n_all)
    perm_all = residue_contiguous_atom_indices(all_atom_topology)
    perm = np.asarray([idx for idx in perm_all if int(idx) < n_write], dtype=np.int64)
    if perm.size != n_write:
        # Leading-prefix write (heavy block): keep inventory order for those rows.
        perm = np.arange(n_write, dtype=np.int64)

    atoms = np.zeros(n_write, dtype=AtomV2)
    keys = all_atom_topology.atom_keys
    for out_i, src in enumerate(perm):
        chain, resseq, atom_name = keys[int(src)]
        atoms[out_i]["name"] = str(atom_name)[:4]
        atoms[out_i]["coords"] = fc_in[int(src)]
        atoms[out_i]["is_present"] = True

    residue_names = dict(getattr(all_atom_topology, "residue_names", {}) or {})
    residue_rows: list[tuple[str, int, int, int, str]] = []
    current: tuple[str, int] | None = None
    start = 0
    for out_i, src in enumerate(perm):
        chain, resseq, _name = keys[int(src)]
        rid = (str(chain or "A"), int(resseq))
        if current is None:
            current = rid
            start = out_i
        elif rid != current:
            resname = str(residue_names.get(current, "UNK"))[:5] or "UNK"
            residue_rows.append((current[0], current[1], start, out_i - start, resname))
            current = rid
            start = out_i
    if current is not None:
        resname = str(residue_names.get(current, "UNK"))[:5] or "UNK"
        residue_rows.append((current[0], current[1], start, n_write - start, resname))

    chain_types = dict(getattr(all_atom_topology, "chain_mol_types", None) or {})

    def _is_standard(chain: str, resname: str) -> bool:
        mol_type = chain_types.get(chain)
        if mol_type in _STANDARD_NUCLEOTIDES:
            return resname in _STANDARD_NUCLEOTIDES[mol_type]
        if mol_type == NONPOLYMER_MOL_TYPE:
            return False
        return resname in _STANDARD_PROTEIN_RESIDUES

    residues = np.zeros(len(residue_rows), dtype=Residue)
    for r_i, (chain, resseq, atom_start, atom_num, resname) in enumerate(residue_rows):
        residues[r_i]["name"] = resname
        residues[r_i]["res_idx"] = int(resseq) - 1
        residues[r_i]["atom_idx"] = int(atom_start)
        residues[r_i]["atom_num"] = int(atom_num)
        residues[r_i]["atom_center"] = int(atom_start)
        residues[r_i]["atom_disto"] = int(atom_start)
        residues[r_i]["is_standard"] = _is_standard(chain, resname)
        residues[r_i]["is_present"] = True

    chain_rows: list[tuple[str, int, int, bool]] = []
    current_chain: str | None = None
    chain_start = 0
    protein_only = True
    for r_i, (chain, _resseq, _a0, _an, resname) in enumerate(residue_rows):
        is_prot = resname in _STANDARD_PROTEIN_RESIDUES
        if current_chain is None:
            current_chain = chain
            chain_start = r_i
            protein_only = is_prot
        elif chain != current_chain:
            chain_rows.append((current_chain, chain_start, r_i - chain_start, protein_only))
            current_chain = chain
            chain_start = r_i
            protein_only = is_prot
        else:
            protein_only = protein_only and is_prot
    if current_chain is not None:
        chain_rows.append(
            (current_chain, chain_start, len(residue_rows) - chain_start, protein_only),
        )

    chains = np.zeros(len(chain_rows), dtype=Chain)
    for c_i, (name, res_start, res_num, is_protein) in enumerate(chain_rows):
        atom_start = int(residues[res_start]["atom_idx"])
        last = res_start + res_num - 1
        atom_end = int(residues[last]["atom_idx"]) + int(residues[last]["atom_num"])
        chains[c_i]["name"] = str(name)[:5]
        chains[c_i]["mol_type"] = chain_types.get(
            name, PROTEIN_MOL_TYPE if is_protein else NONPOLYMER_MOL_TYPE,
        )
        chains[c_i]["entity_id"] = c_i
        chains[c_i]["sym_id"] = 0
        chains[c_i]["asym_id"] = c_i
        chains[c_i]["atom_idx"] = atom_start
        chains[c_i]["atom_num"] = atom_end - atom_start
        chains[c_i]["res_idx"] = res_start
        chains[c_i]["res_num"] = res_num
        chains[c_i]["cyclic_period"] = 0

    fc_out = np.asarray(atoms["coords"], dtype=np.float32)
    coord_arr = np.array([(row,) for row in fc_out], dtype=Coords)
    ensemble = np.zeros(1, dtype=Ensemble)
    ensemble[0]["atom_coord_idx"] = 0
    ensemble[0]["atom_num"] = n_write
    return StructureV2(
        atoms=atoms,
        bonds=np.zeros(0, dtype=BondV2),
        residues=residues,
        chains=chains,
        interfaces=np.zeros(0, dtype=Interface),
        mask=np.ones(len(chains), dtype=bool),
        coords=coord_arr,
        ensemble=ensemble,
    )
