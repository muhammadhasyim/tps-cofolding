"""A deposited PDB or mmCIF file in the model's atom order.

Public API:
  fix_pdb_in_memory(pdb_path, ...) -> str  # PDBFixer-cleaned PDB text (no disk write)
  prepare_native_pdb_for_bm(pdb_path, ...) -> Path  # legacy disk-based PDBFixer path
  load_native_x1_from_pdb(pdb_path, *, structure, atom_mask, all_atom_topology) -> (x1, mask)

The cache files themselves are written and read by :mod:`tps_cofolding.io.native_cache`.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any


from tps_cofolding.io.native_cache import load_x1_cache, save_x1_cache  # noqa: F401  (moved)

logger = logging.getLogger(__name__)

STANDARD_PROTEIN_RESIDUES = frozenset({
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "MSE",
})

# Heavy atoms retained when a clean-ops mutation changes residue type; sidechain
# is rebuilt by PDBFixer ``addMissingAtoms`` on the stripped backbone.
_MUTATION_BACKBONE_ATOMS = frozenset({"N", "CA", "C", "O", "OXT"})

_AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "NLE": "L",
}

PdbCleanOps = dict[str, Any]


def _pdbfixer_available() -> bool:
    try:
        import pdbfixer  # noqa: F401, PLC0415
        import openmm.app  # noqa: F401, PLC0415
        return True
    except ImportError:
        return False


def _strip_water_from_fixer(fixer: Any) -> int:
    """Remove water residues only (keep ligands and protein)."""
    from openmm.app import Modeller  # noqa: PLC0415

    to_delete = []
    for residue in fixer.topology.residues():
        if residue.name.upper() in {"HOH", "WAT", "DOD", "H2O"}:
            to_delete.extend(list(residue.atoms()))
    if not to_delete:
        return 0
    modeller = Modeller(fixer.topology, fixer.positions)
    modeller.delete(to_delete)
    fixer.topology = modeller.topology
    fixer.positions = modeller.positions
    logger.info("Removed %d water atom(s) from fixer topology.", len(to_delete))
    return len(to_delete)


def _strip_non_protein_from_fixer(fixer: Any) -> int:
    """Remove DNA/RNA, ligands, ions, and non-standard polymer residues."""
    from openmm.app import Modeller  # noqa: PLC0415

    to_delete = []
    for residue in fixer.topology.residues():
        if residue.name.upper() not in STANDARD_PROTEIN_RESIDUES:
            to_delete.extend(list(residue.atoms()))
    if not to_delete:
        return 0
    modeller = Modeller(fixer.topology, fixer.positions)
    modeller.delete(to_delete)
    fixer.topology = modeller.topology
    fixer.positions = modeller.positions
    logger.info(
        "Stripped %d non-protein atom(s) (DNA/RNA/ligand/non-standard residues).",
        len(to_delete),
    )
    return len(to_delete)


def _normalise_mutation_op(op: Any) -> tuple[str | None, int | None, str | None, str]:
    if isinstance(op, str):
        parts = op.split(":")
        if len(parts) == 2:
            return None, None, parts[0].strip().upper(), parts[1].strip().upper()
        if len(parts) == 3:
            return parts[0].strip() or None, int(parts[1]), None, parts[2].strip().upper()
    if isinstance(op, dict):
        chain = op.get("chain")
        resseq = op.get("resseq")
        old_name = op.get("from") or op.get("old_resname") or op.get("old")
        resname = op.get("resname") or op.get("to") or op.get("target")
        if not resname:
            raise ValueError(f"mutation clean op missing resname/to: {op!r}")
        return (
            str(chain).strip() if chain is not None and str(chain).strip() else None,
            int(resseq) if resseq is not None else None,
            str(old_name).strip().upper() if old_name is not None and str(old_name).strip() else None,
            str(resname).strip().upper(),
        )
    raise TypeError(f"Unsupported mutation clean op: {op!r}")


def _record_chain_resseq_resname(line: str) -> tuple[str, int, str] | None:
    try:
        chain = line[21:22].strip() or "A"
        resseq = int(line[22:26])
        resname = line[17:20].strip().upper()
    except ValueError:
        return None
    return chain, resseq, resname


def _select_chains_from_pdb_text(pdb_text: str, clean_ops: PdbCleanOps) -> str:
    raw = clean_ops.get("select_chains") or clean_ops.get("keep_chains")
    if not raw:
        return pdb_text
    if isinstance(raw, str):
        selected = {raw.strip() or "A"}
    else:
        selected = {str(x).strip() or "A" for x in raw}
    out: list[str] = []
    for line in pdb_text.splitlines():
        if line.startswith(("ATOM  ", "HETATM", "TER")):
            chain = line[21:22].strip() or "A"
            if chain not in selected:
                continue
        out.append(line)
    return "\n".join(out) + "\n"


def _rename_chains_in_pdb_text(pdb_text: str, clean_ops: PdbCleanOps) -> str:
    raw = clean_ops.get("rename_chains") or clean_ops.get("chain_map") or {}
    if not raw:
        return pdb_text
    mapping = {str(k).strip(): str(v).strip() or "A" for k, v in raw.items()}
    if not mapping:
        return pdb_text
    out: list[str] = []
    for line in pdb_text.splitlines():
        if line.startswith(("ATOM  ", "HETATM", "TER")) and len(line) >= 22:
            chain = line[21:22].strip() or "A"
            new_chain = mapping.get(chain, chain)
            line = f"{line[:21]}{new_chain:>1}{line[22:]}"
        out.append(line)
    return "\n".join(out) + "\n"


def _renumber_residues_in_pdb_text(pdb_text: str, clean_ops: PdbCleanOps) -> str:
    raw_start = clean_ops.get("renumber_residues_from")
    if raw_start is None:
        return pdb_text
    start = int(raw_start)
    lines = pdb_text.splitlines()
    residues = _pdb_residue_sequence(lines)
    by_chain: dict[str, list[int]] = {}
    for chain, resseq, _resname in residues:
        by_chain.setdefault(chain, [])
        if resseq not in by_chain[chain]:
            by_chain[chain].append(resseq)
    remap: dict[tuple[str, int], int] = {}
    for chain, seqs in by_chain.items():
        for offset, resseq in enumerate(seqs):
            remap[(chain, resseq)] = start + offset

    out: list[str] = []
    for line in lines:
        if line.startswith(("ATOM  ", "HETATM", "TER")):
            record = _record_chain_resseq_resname(line)
            if record is not None:
                chain, resseq, _resname = record
                new_resseq = remap.get((chain, resseq))
                if new_resseq is not None:
                    line = line[:22] + f"{new_resseq:4d}" + line[26:]
        out.append(line)
    return "\n".join(out) + "\n"


def _pdb_atom_name_from_line(line: str) -> str:
    return line[12:16].strip().upper()


def _apply_residue_renames_to_pdb_text(pdb_text: str, clean_ops: PdbCleanOps) -> str:
    mutations = clean_ops.get("mutations") or clean_ops.get("residue_renames") or []
    if not mutations:
        return pdb_text

    generic: list[tuple[str | None, str]] = []
    specific: dict[tuple[str, int], str] = {}
    for op in mutations:
        chain, resseq, old_name, new_name = _normalise_mutation_op(op)
        if chain is None or resseq is None:
            generic.append((old_name, new_name))
        else:
            specific[(chain, resseq)] = new_name

    out: list[str] = []
    for line in pdb_text.splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            out.append(line)
            continue
        record = _record_chain_resseq_resname(line)
        if record is None:
            out.append(line)
            continue
        chain, resseq, old_name = record
        new_name = specific.get((chain, resseq))
        if new_name is None:
            for generic_old, generic_new in generic:
                if generic_old is None:
                    if old_name not in STANDARD_PROTEIN_RESIDUES:
                        new_name = generic_new
                        break
                elif old_name == generic_old:
                    new_name = generic_new
                    break
        if new_name is not None and old_name != new_name:
            atom_name = _pdb_atom_name_from_line(line)
            if atom_name not in _MUTATION_BACKBONE_ATOMS:
                continue
        if new_name is not None:
            line = line[:17] + f"{new_name:>3}" + line[20:]
            if line.startswith("HETATM") and new_name in STANDARD_PROTEIN_RESIDUES:
                line = "ATOM  " + line[6:]
        out.append(line)
    return "\n".join(out) + "\n"


def _pdb_residue_sequence(lines: list[str]) -> list[tuple[str, int, str]]:
    seen: set[tuple[str, int]] = set()
    residues: list[tuple[str, int, str]] = []
    for line in lines:
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        record = _record_chain_resseq_resname(line)
        if record is None:
            continue
        chain, resseq, resname = record
        key = (chain, resseq)
        if key in seen:
            continue
        seen.add(key)
        residues.append((chain, resseq, resname))
    return residues


def _strip_terminal_sequences_from_pdb_text(pdb_text: str, clean_ops: PdbCleanOps) -> str:
    def _normalize_tags(raw: object) -> list[str]:
        if not raw:
            return []
        if isinstance(raw, str):
            raw = [raw]
        return [str(seq).strip().upper() for seq in raw if str(seq).strip()]

    n_tags = _normalize_tags(clean_ops.get("strip_n_terminal_sequences"))
    c_tags = _normalize_tags(clean_ops.get("strip_c_terminal_sequences"))
    both_tags = _normalize_tags(
        clean_ops.get("strip_terminal_sequences") or clean_ops.get("strip_terminal_tags")
    )
    if not n_tags and not c_tags and not both_tags:
        return pdb_text

    lines = pdb_text.splitlines()
    residues = _pdb_residue_sequence(lines)
    by_chain: dict[str, list[tuple[int, str]]] = {}
    for chain, resseq, resname in residues:
        one = _AA3_TO_1.get(resname)
        if one is None:
            continue
        by_chain.setdefault(chain, []).append((resseq, one))

    remove: set[tuple[str, int]] = set()
    for chain, chain_res in by_chain.items():
        sequence = "".join(one for _resseq, one in chain_res)
        for tag in n_tags:
            if sequence.startswith(tag):
                remove.update((chain, resseq) for resseq, _one in chain_res[: len(tag)])
        for tag in c_tags:
            if sequence.endswith(tag):
                remove.update((chain, resseq) for resseq, _one in chain_res[-len(tag) :])
        for tag in both_tags:
            if sequence.startswith(tag):
                remove.update((chain, resseq) for resseq, _one in chain_res[: len(tag)])
            if sequence.endswith(tag):
                remove.update((chain, resseq) for resseq, _one in chain_res[-len(tag) :])

    if not remove:
        return pdb_text

    out: list[str] = []
    for line in lines:
        if line.startswith(("ATOM  ", "HETATM")):
            record = _record_chain_resseq_resname(line)
            if record is not None and (record[0], record[1]) in remove:
                continue
        out.append(line)
    return "\n".join(out) + "\n"


def apply_bm_pdb_clean_ops(pdb_text: str, clean_ops: PdbCleanOps | None) -> str:
    """Apply manifest-driven structure cleanup before BM atom mapping."""
    if not clean_ops:
        return pdb_text
    cleaned = _select_chains_from_pdb_text(pdb_text, clean_ops)
    cleaned = _rename_chains_in_pdb_text(cleaned, clean_ops)
    cleaned = _apply_residue_renames_to_pdb_text(cleaned, clean_ops)
    cleaned = _strip_terminal_sequences_from_pdb_text(cleaned, clean_ops)
    cleaned = _renumber_residues_in_pdb_text(cleaned, clean_ops)
    return cleaned


def _coordinate_records_only(pdb_text: str) -> str:
    """Keep coordinate records and drop stale SEQRES/MODRES/LINK metadata."""
    keep_prefixes = ("ATOM  ", "HETATM", "TER", "END")
    lines: list[str] = []
    in_model = False
    model_seen = False
    model_done = False
    for line in pdb_text.splitlines():
        rec = line[:6].strip()
        if rec == "MODEL":
            if model_seen:
                model_done = True
                break
            model_seen = True
            in_model = True
            continue
        if rec == "ENDMDL":
            if in_model:
                model_done = True
                break
            continue
        if model_done:
            break
        if model_seen and not in_model:
            continue
        if line.startswith(keep_prefixes):
            lines.append(line)
    if not lines or not lines[-1].startswith("END"):
        lines.append("END")
    return "\n".join(lines) + "\n"


def fix_pdb_in_memory(
    pdb_path: Path,
    *,
    keep_ligands: bool = False,
    fix_missing: bool = True,
    remove_heterogens: bool = True,
    remove_water: bool = True,
    clean_ops: PdbCleanOps | None = None,
) -> str:
    """Run PDBFixer on *pdb_path* and return the cleaned PDB as a string (no disk write)."""
    pdb_path = Path(pdb_path).resolve()
    if not pdb_path.is_file():
        raise FileNotFoundError(pdb_path)
    if not _pdbfixer_available():
        raise ImportError("PDBFixer is not installed.")

    from openmm.app import PDBFile  # noqa: PLC0415
    from pdbfixer import PDBFixer  # noqa: PLC0415

    if clean_ops:
        precleaned = apply_bm_pdb_clean_ops(
            pdb_path.read_text(encoding="utf-8", errors="replace"),
            clean_ops,
        )
        precleaned = _coordinate_records_only(precleaned)
        fixer = PDBFixer(pdbfile=io.StringIO(precleaned))
    else:
        fixer = PDBFixer(filename=str(pdb_path))
    if keep_ligands:
        if remove_water:
            _strip_water_from_fixer(fixer)
    elif remove_heterogens or remove_water:
        fixer.removeHeterogens(keepWater=not remove_water and not remove_heterogens)
        _strip_non_protein_from_fixer(fixer)
    if fix_missing:
        fixer.findMissingResidues()
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()
    # Hydrogen inventory/coords come from CCD templates (allatom module), not PDBFixer.
    # PDBFixer is retained for missing heavy-atom / residue repair only.

    buf = io.StringIO()
    PDBFile.writeFile(fixer.topology, fixer.positions, buf)
    pdb_text = buf.getvalue()
    # PDBFixer output already reflects pre-fixer clean_ops (chain select/rename).
    if clean_ops:
        post_clean_ops = {
            k: v
            for k, v in clean_ops.items()
            if k
            not in (
                "select_chains",
                "keep_chains",
            )
        }
        if post_clean_ops:
            pdb_text = apply_bm_pdb_clean_ops(pdb_text, post_clean_ops)
    logger.info(
        "PDBFixer prepared %s in memory (heterogens=%s water=%s fix_missing=%s)",
        pdb_path.name,
        remove_heterogens,
        remove_water,
        fix_missing,
    )
    return pdb_text


def cif_to_pdb_text(cif_path: Path) -> str:
    """Convert mmCIF/mmcif deposition to canonical PDB ATOM records via gemmi."""
    import tempfile

    import gemmi

    cif_path = Path(cif_path).resolve()
    if not cif_path.is_file():
        raise FileNotFoundError(cif_path)
    structure = gemmi.read_structure(str(cif_path))
    with tempfile.NamedTemporaryFile(mode="w", suffix=".pdb", delete=False) as fh:
        tmp_path = Path(fh.name)
    try:
        structure.write_pdb(str(tmp_path))
        return tmp_path.read_text(encoding="utf-8")
    finally:
        tmp_path.unlink(missing_ok=True)


def resolve_bm_pdb_text(
    pdb_path: Path,
    *,
    use_pdbfixer: bool = True,
    keep_ligands: bool = False,
    fix_missing: bool = True,
    remove_heterogens: bool = True,
    remove_water: bool = True,
    clean_ops: PdbCleanOps | None = None,
) -> str:
    """Return PDB text for BM mapping, optionally cleaned in memory by PDBFixer."""
    pdb_path = Path(pdb_path).resolve()
    if not pdb_path.is_file():
        raise FileNotFoundError(pdb_path)

    suffix = pdb_path.suffix.lower()
    if suffix in {".cif", ".mmcif"}:
        pdb_text = cif_to_pdb_text(pdb_path)
        if use_pdbfixer and _pdbfixer_available():
            import tempfile

            with tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".pdb",
                delete=False,
                encoding="utf-8",
            ) as fh:
                tmp_pdb = Path(fh.name)
                fh.write(pdb_text)
            try:
                return fix_pdb_in_memory(
                    tmp_pdb,
                    keep_ligands=keep_ligands,
                    fix_missing=fix_missing,
                    remove_heterogens=remove_heterogens,
                    remove_water=remove_water,
                    clean_ops=clean_ops,
                )
            finally:
                tmp_pdb.unlink(missing_ok=True)
        return apply_bm_pdb_clean_ops(pdb_text, clean_ops)

    if use_pdbfixer and _pdbfixer_available():
        try:
            return fix_pdb_in_memory(
                pdb_path,
                keep_ligands=keep_ligands,
                fix_missing=fix_missing,
                remove_heterogens=remove_heterogens,
                remove_water=remove_water,
                clean_ops=clean_ops,
            )
        except Exception as exc:
            raise RuntimeError(
                f"PDBFixer failed for {pdb_path.name} — structure prep must succeed."
            ) from exc

    if use_pdbfixer and not _pdbfixer_available():
        logger.warning(
            "PDBFixer not installed; using raw PDB %s (install pdbfixer for "
            "cleaner RCSB structures).",
            pdb_path.name,
        )
    return apply_bm_pdb_clean_ops(
        pdb_path.read_text(encoding="utf-8", errors="replace"),
        clean_ops,
    )


def _pdb_text_lines(pdb_path: Path, *, pdb_text: str | None = None) -> list[str]:
    if pdb_text is not None:
        return pdb_text.splitlines()
    return pdb_path.read_text(encoding="utf-8", errors="replace").splitlines()


