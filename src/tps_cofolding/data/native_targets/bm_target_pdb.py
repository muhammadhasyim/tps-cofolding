"""Load native PDB coordinates in Boltz atom order for bridge-matching pretrain.

Public API:
  fix_pdb_in_memory(pdb_path, ...) -> str  # PDBFixer-cleaned PDB text (no disk write)
  prepare_native_pdb_for_bm(pdb_path, ...) -> Path  # legacy disk-based PDBFixer path
  load_native_x1_from_pdb(pdb_path, *, structure, atom_mask, all_atom_topology) -> (x1, mask)
  save_x1_cache(x1, atom_mask, path, x1_source=...)
  load_x1_cache(path) -> (x1, mask, cache_version|None, provenance)
"""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tps_cofolding.io.atom_naming import is_hydrogen_atom_name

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


def load_manifest_clean_ops_map(manifest_path: Path) -> dict[str, PdbCleanOps]:
    """Load optional per-target PDB cleanup directives from a BM manifest."""
    manifest_path = Path(manifest_path)
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise TypeError(f"manifest must be a JSON list, got {type(entries)!r}")
    out: dict[str, PdbCleanOps] = {}
    for row in entries:
        if not isinstance(row, dict):
            continue
        clean_ops = row.get("clean_ops")
        name = row.get("name")
        if isinstance(clean_ops, dict) and clean_ops and name:
            out[str(name)] = clean_ops
    return out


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


def prepare_native_pdb_for_bm(
    pdb_path: Path,
    *,
    out_path: Path | None = None,
    use_pdbfixer: bool = True,
    fix_missing: bool = True,
    remove_heterogens: bool = True,
    remove_water: bool = True,
    keep_ligands: bool = False,
    force_rebuild: bool = False,
) -> Path:
    """Return a PDB suitable for Boltz atom mapping.

    When *keep_ligands* is true (holo / protein-ligand complexes), ligand HETATM
    records are retained and only water is stripped.  Otherwise non-protein
    heterogens are removed (legacy protein-only path).
    """
    pdb_path = Path(pdb_path).resolve()
    if not pdb_path.is_file():
        raise FileNotFoundError(pdb_path)

    if not use_pdbfixer or not _pdbfixer_available():
        if use_pdbfixer and not _pdbfixer_available():
            logger.warning(
                "PDBFixer not installed; using raw PDB %s (install pdbfixer for "
                "cleaner RCSB structures).",
                pdb_path.name,
            )
        return pdb_path

    if out_path is None:
        out_path = pdb_path.with_name(f"{pdb_path.stem}_fixed.pdb")
    else:
        out_path = Path(out_path)

    if out_path.is_file() and not force_rebuild and out_path.stat().st_mtime >= pdb_path.stat().st_mtime:
        return out_path

    try:
        from openmm.app import PDBFile  # noqa: PLC0415
        from pdbfixer import PDBFixer  # noqa: PLC0415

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

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            PDBFile.writeFile(fixer.topology, fixer.positions, fh)
        logger.info(
            "PDBFixer prepared %s -> %s (heterogens=%s water=%s fix_missing=%s)",
            pdb_path.name,
            out_path.name,
            remove_heterogens,
            remove_water,
            fix_missing,
        )
        return out_path
    except Exception as exc:
        raise RuntimeError(
            f"PDBFixer failed for {pdb_path.name} — structure prep must succeed."
        ) from exc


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


def _is_hydrogen(atom_name: str) -> bool:
    """Return True if the atom name denotes a hydrogen."""
    return is_hydrogen_atom_name(atom_name)


def _parse_pdb_all_atoms(
    pdb_path: Path,
    *,
    pdb_text: str | None = None,
) -> dict[tuple[str, int, str], list[float]]:
    """Parse PDB ATOM records including hydrogens."""
    coords: dict[tuple[str, int, str], list[float]] = {}
    in_model = False
    model_seen = False
    model_done = False

    for line in _pdb_text_lines(pdb_path, pdb_text=pdb_text):
        rec = line[:6].strip()
        if rec == "MODEL":
            if model_seen:
                model_done = True
            model_seen = True
            in_model = True
            continue
        if rec == "ENDMDL":
            if in_model:
                in_model = False
                model_done = True
            continue
        if model_done:
            break
        if model_seen and not in_model:
            continue

        if rec not in ("ATOM",):
            continue
        resname = line[17:20].strip().upper()
        if resname not in STANDARD_PROTEIN_RESIDUES:
            continue
        atom_name = line[12:16].strip().upper()
        chain_id = line[21:22].strip() or "A"
        try:
            resseq = int(line[22:26])
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            continue
        key = (chain_id, resseq, atom_name)
        if key in coords:
            continue
        coords[key] = [x, y, z]
    return coords


def _parse_pdb_heavy_atoms(
    pdb_path: Path,
    *,
    pdb_text: str | None = None,
) -> dict[tuple[str, int, str], list[float]]:
    """Parse PDB ATOM records, returning heavy-atom coords keyed by (chain, resseq, atom_name).

    Chain blank (' ') is treated as chain 'A'. NMR ensembles (multiple MODEL blocks) use
    only the first model (representative conformer). Duplicate keys within that scope
    keep the first ATOM record (HETATM and non-standard residues are skipped).
    """
    coords: dict[tuple[str, int, str], list[float]] = {}
    in_model = False
    model_seen = False
    model_done = False

    for line in _pdb_text_lines(pdb_path, pdb_text=pdb_text):
        rec = line[:6].strip()
        if rec == "MODEL":
            if model_seen:
                model_done = True
            model_seen = True
            in_model = True
            continue
        if rec == "ENDMDL":
            if in_model:
                in_model = False
                model_done = True
            continue
        if model_done:
            break
        if model_seen and not in_model:
            continue

        if rec not in ("ATOM",):
            continue
        resname = line[17:20].strip().upper()
        if resname not in STANDARD_PROTEIN_RESIDUES:
            continue
        atom_name = line[12:16].strip().upper()
        if _is_hydrogen(atom_name):
            continue
        chain_id = line[21:22].strip() or "A"
        try:
            resseq = int(line[22:26])
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            continue
        key = (chain_id, resseq, atom_name)
        if key in coords:
            continue
        coords[key] = [x, y, z]
    return coords


def _boltz_atom_keys(structure: Any) -> list[tuple[str, int, str]]:
    """Extract (chain_name, residue_seq_1based, atom_name) for every Boltz atom in order."""
    keys: list[tuple[str, int, str]] = []
    for chain in structure.chains:
        chain_name = chain["name"]
        if isinstance(chain_name, bytes):
            chain_name = chain_name.decode()
        chain_name = str(chain_name).strip() or "A"
        res_start = int(chain["res_idx"])
        res_end = res_start + int(chain["res_num"])
        for ri in range(res_start, res_end):
            residue = structure.residues[ri]
            resseq = int(residue["res_idx"]) + 1
            atom_start = int(residue["atom_idx"])
            atom_end = atom_start + int(residue["atom_num"])
            for ai in range(atom_start, atom_end):
                atom = structure.atoms[ai]
                atom_name_raw = atom["name"]
                if isinstance(atom_name_raw, bytes):
                    atom_name_raw = atom_name_raw.decode()
                atom_name = str(atom_name_raw).strip().upper()
                keys.append((chain_name, resseq, atom_name))
    return keys


def load_native_x1_from_pdb(
    pdb_path: Path,
    *,
    structure: Any,
    atom_mask: torch.Tensor,
    all_atom_topology: Any,
    use_pdbfixer: bool = True,
    target_name: str = "",
    clean_ops: PdbCleanOps | None = None,
    torch_amber_artifact: str | Path | None = None,
) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Map native PDB coordinates to Boltz all-atom inventory order."""
    if all_atom_topology is None:
        raise ValueError(
            "all_atom_topology is required for native X_1*; rebuild the Boltz bundle "
            "with apply_all_atom_extension."
        )
    pdb_path = Path(pdb_path).resolve()
    pdb_text = resolve_bm_pdb_text(
        pdb_path,
        use_pdbfixer=use_pdbfixer,
        keep_ligands=True,
        remove_heterogens=False,
        clean_ops=clean_ops,
    )
    from tps_cofolding.data.native_targets.bm_target_holo import load_native_x1_holo_all_atom

    return load_native_x1_holo_all_atom(
        pdb_path,
        pdb_text=pdb_text,
        structure=structure,
        atom_mask=atom_mask,
        all_atom_topology=all_atom_topology,
        target_name=target_name,
        torch_amber_artifact=torch_amber_artifact,
    )


def load_native_x1_all_atom_openmm_h_fallback(
    bundle: Any,
    *,
    structure: Any,
    atom_mask: torch.Tensor,
    heavy_coords: torch.Tensor,
    all_atom_topology: Any | None = None,
    target_name: str = "",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bundle-keyed OpenMM H placement for explicit boltz_predict targets."""
    from tps_cofolding.data.native_targets.bm_target_holo import (
        load_native_x1_boltz_predict_bundle_keyed,
    )

    aa_topo = all_atom_topology or getattr(bundle, "all_atom_topology", None)
    if aa_topo is None:
        raise ValueError(
            "bundle.all_atom_topology is required for all-atom boltz_predict X_1*; "
            "inventory must be built once in apply_all_atom_extension."
        )

    return load_native_x1_boltz_predict_bundle_keyed(
        bundle,
        structure=structure,
        atom_mask=atom_mask,
        all_atom_topology=aa_topo,
        target_name=target_name,
    )


def load_native_x1_from_boltz_predict(
    bundle: Any,
    *,
    atom_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build ``X_1*`` from one Boltz-2 structure prediction (prep-only).

    Not for BM training or pool prewarm — use offline cache builders instead.
    """
    from tps_cofolding.backends.boltz.inference import predict_sample_atom_coords_numpy

    if getattr(bundle, "model", None) is None:
        raise ValueError("bundle.model is required for Boltz-predict native targets.")

    xyz = predict_sample_atom_coords_numpy(bundle)
    raw = torch.from_numpy(xyz).float()
    com = raw.mean(dim=0)
    raw = raw - com

    n_pad = atom_mask.shape[-1]
    n_real = raw.shape[0]
    x1 = torch.zeros(1, n_pad, 3, dtype=torch.float32)
    x1[0, :n_real] = raw
    mask = atom_mask.float().reshape(1, n_pad)
    logger.info(
        "Loaded X_1* from Boltz predict: %d real atoms, padded to %d, COM-subtracted.",
        n_real,
        n_pad,
    )
    return x1, mask


def _load_native_x1_all_atom_from_boltz_predict(
    bundle: Any,
    *,
    structure: Any,
    atom_mask: torch.Tensor,
    all_atom_topology: Any | None = None,
    target_name: str = "",
) -> tuple[torch.Tensor, torch.Tensor]:
    """All-atom X_1* via Boltz predict (prep-only; not used at training startup)."""
    from tps_cofolding.data.native_targets.bm_target_holo import (
        load_native_x1_boltz_predict_bundle_keyed,
    )

    return load_native_x1_boltz_predict_bundle_keyed(
        bundle,
        structure=structure,
        atom_mask=atom_mask,
        all_atom_topology=all_atom_topology or getattr(bundle, "all_atom_topology", None),
        target_name=target_name,
    )


def load_native_x1_for_bm(
    *,
    bundle: Any,
    structure: Any,
    atom_mask: torch.Tensor,
    pdb_path: Path | None = None,
    target_source: str = "auto",
    use_pdbfixer: bool = True,
    all_atom_topology: Any | None = None,
    target_name: str = "",
    clean_ops: PdbCleanOps | None = None,
    torch_amber_artifact: str | Path | None = None,
) -> tuple[torch.Tensor, torch.Tensor, str, str]:
    """Resolve experimental native ``X_1*`` for bridge matching from RCSB PDB.

    Training and BM pool startup must not synthesize regression targets from Boltz
    structure prediction.  Use offline cache builders (``scripts/build_bm_*_caches.py``)
    or ``tps_cofolding.data.native_targets.bm_target_holo.load_native_x1_boltz_predict_bundle_keyed``
    in prep-only scripts when Boltz-predict natives are required.

    *target_source*:
      - ``rcsb_pdb`` / ``auto`` / ``rcsb`` / ``pdb``: map experimental holo structure
        (fail loudly on mismatch; no Boltz-predict fallback).
    """
    source = str(target_source or "auto").strip().lower().replace("-", "_")

    if source == "boltz_predict":
        raise RuntimeError(
            "target_source='boltz_predict' is not allowed during BM training or "
            "pool prewarm. Precompute native X_1* offline and load from "
            "target_cache_dir, or call "
            "tps_cofolding.data.native_targets.bm_target_holo.load_native_x1_boltz_predict_bundle_keyed "
            "from a prep-only script."
        )

    if source not in {"auto", "rcsb_pdb", "rcsb", "pdb"}:
        raise ValueError(
            f"Unknown target_source {target_source!r} "
            "(expected 'auto' or 'rcsb_pdb')."
        )

    if pdb_path is None:
        raise ValueError(
            "pdb_path is required for experimental native targets. "
            "Precompute native X_1* offline when no RCSB holo is available."
        )

    aa_topo = all_atom_topology or getattr(bundle, "all_atom_topology", None)
    if aa_topo is None:
        raise ValueError(
            "bundle.all_atom_topology is required for native X_1*; rebuild Boltz bundle "
            "with apply_all_atom_extension."
        )

    x1, mask, h_provenance = load_native_x1_from_pdb(
        pdb_path,
        structure=structure,
        atom_mask=atom_mask,
        all_atom_topology=aa_topo,
        use_pdbfixer=use_pdbfixer,
        target_name=target_name,
        clean_ops=clean_ops,
        torch_amber_artifact=torch_amber_artifact,
    )
    return x1, mask, "rcsb_holo", h_provenance


def validate_native_x1_structure(
    x1_star: torch.Tensor,
    atom_mask: torch.Tensor,
    *,
    all_atom_topology: Any | None = None,
    target_name: str = "",
    min_nonbonded_dist_angstrom: float = 0.9,
    min_hh_dist_angstrom: float = 0.8,
) -> None:
    """Validate native X_1* coordinates; raise with localized clash report on failure.

    Parameters
    ----------
    min_nonbonded_dist_angstrom : float
        Minimum allowed distance between any non-bonded heavy–heavy or heavy–H
        atom pair.  Defaults to 0.9 Å.
    min_hh_dist_angstrom : float
        Minimum allowed distance between any two non-bonded H–H pair.  A lower
        threshold (default 0.8 Å) avoids false positives from H placement
        precision (e.g. holo + geometrically-repaired H on the same carbon)
        while still catching catastrophic collisions.
    """
    flat = x1_star.reshape(-1, 3)
    mask = atom_mask.reshape(-1).bool()
    if mask.device != flat.device:
        mask = mask.to(flat.device)
    if not bool(mask.any()):
        return

    real_indices = torch.nonzero(mask, as_tuple=False).reshape(-1).detach().cpu().numpy()
    coords = flat[mask].detach().cpu().numpy().astype(np.float64)
    if not np.isfinite(coords).all():
        bad = int((~np.isfinite(coords)).any(axis=1).sum())
        raise ValueError(
            f"Native X_1* [{target_name}]: {bad} atom(s) have non-finite coordinates."
        )

    bonded_pairs: set[tuple[int, int]] = set()
    # Track which global indices are H atoms so we can apply the looser H-H threshold
    h_indices: set[int] = set()
    if all_atom_topology is not None:
        parents = all_atom_topology.parent_heavy_index
        for i in range(all_atom_topology.n_all):
            p = int(parents[i])
            if p >= 0:
                bonded_pairs.add((min(i, p), max(i, p)))
            if not bool(all_atom_topology.heavy_atom_mask[i]):
                h_indices.add(i)
        bonds = getattr(all_atom_topology, "bonds", None)
        if bonds is not None and len(bonds):
            for a1, a2 in np.asarray(bonds, dtype=np.int64).reshape(-1, 2):
                i = int(a1)
                j = int(a2)
                if 0 <= i < all_atom_topology.n_all and 0 <= j < all_atom_topology.n_all:
                    bonded_pairs.add((min(i, j), max(i, j)))

    try:
        from scipy.spatial import cKDTree  # noqa: PLC0415
    except ImportError:
        cKDTree = None  # type: ignore[misc, assignment]

    # Use the broadest threshold for the initial tree query so we catch both
    # heavy-atom and H-H pairs in one pass, then filter per-pair below.
    broad_threshold = max(min_nonbonded_dist_angstrom, min_hh_dist_angstrom)

    min_dist = float("inf")
    worst_pair = (0, 1)
    n_sub_threshold = 0
    if cKDTree is not None and coords.shape[0] > 64:
        tree = cKDTree(coords)
        for ii, jj in tree.query_pairs(broad_threshold - 1e-6):
            i_orig = int(real_indices[ii])
            j_orig = int(real_indices[jj])
            if (min(i_orig, j_orig), max(i_orig, j_orig)) in bonded_pairs:
                continue
            d = float(np.linalg.norm(coords[ii] - coords[jj]))
            # Apply per-pair threshold: H-H pairs use the lower min_hh_dist.
            both_h = (i_orig in h_indices) and (j_orig in h_indices)
            threshold = min_hh_dist_angstrom if both_h else min_nonbonded_dist_angstrom
            if d >= threshold:
                continue
            n_sub_threshold += 1
            if d < min_dist:
                min_dist = d
                worst_pair = (i_orig, j_orig)
    else:
        n = coords.shape[0]
        for ii in range(n):
            for jj in range(ii + 1, n):
                i_orig = int(real_indices[ii])
                j_orig = int(real_indices[jj])
                if (min(i_orig, j_orig), max(i_orig, j_orig)) in bonded_pairs:
                    continue
                d = float(np.linalg.norm(coords[ii] - coords[jj]))
                both_h = (i_orig in h_indices) and (j_orig in h_indices)
                threshold = min_hh_dist_angstrom if both_h else min_nonbonded_dist_angstrom
                if d >= threshold:
                    continue
                n_sub_threshold += 1
                if d < min_dist:
                    min_dist = d
                    worst_pair = (i_orig, j_orig)

    if n_sub_threshold == 0:
        return

    label_a = str(worst_pair[0])
    label_b = str(worst_pair[1])
    if all_atom_topology is not None:
        keys = all_atom_topology.atom_keys
        if worst_pair[0] < len(keys):
            ka = keys[worst_pair[0]]
            label_a = f"{ka[0]}:{ka[1]}:{ka[2]}"
        if worst_pair[1] < len(keys):
            kb = keys[worst_pair[1]]
            label_b = f"{kb[0]}:{kb[1]}:{kb[2]}"

    both_h_worst = (worst_pair[0] in h_indices) and (worst_pair[1] in h_indices)
    effective_threshold = min_hh_dist_angstrom if both_h_worst else min_nonbonded_dist_angstrom

    if min_dist < 1e-3:
        cause_hint = (
            " Likely cause: holo->bundle residue numbering misalignment "
            "(e.g. PDBFixer added a cap/modeled residues). "
            "Check _align_holo_to_inventory coverage."
        )
    elif both_h_worst:
        cause_hint = (
            " Likely cause: H placement precision — two H atoms on the same "
            "parent placed too close. Check ligand H sources (holo vs RDKit repair)."
        )
    else:
        cause_hint = " Likely cause: genuine steric clash in input structure."

    raise ValueError(
        f"Native X_1* [{target_name}]: {n_sub_threshold} non-bonded atom pair(s) "
        f"below {effective_threshold:.2f} Å threshold. "
        f"Worst: {label_a} vs {label_b} at {min_dist:.4f} Å.{cause_hint}"
    )


def _openmm_context_from_teacher(teacher: Any) -> tuple[Any, Any, int]:
    """Return ``(context, boltz_to_omm, n_boltz)`` for an all-atom OpenMM teacher."""
    import numpy as np

    boltz_to_omm = getattr(teacher, "_boltz_to_omm", None)
    if boltz_to_omm is None:
        raise RuntimeError(
            "OpenMM teacher has no Boltz→OMM map; call scoring once before minimize."
        )

    bundle = getattr(teacher, "_bundle", None)
    if bundle is not None:
        context = bundle.context
    else:
        context = getattr(teacher, "_context", None)
    if context is None:
        raise RuntimeError("OpenMM teacher context not initialized after scoring.")

    n_boltz = int(getattr(teacher, "_n_boltz_all", 0))
    if n_boltz <= 0:
        aa_topo = getattr(teacher, "_aa_topo", None)
        if aa_topo is not None:
            n_boltz = len(aa_topo.atom_keys)
    if n_boltz <= 0:
        raise RuntimeError("Could not determine n_boltz for OpenMM teacher minimize.")

    return context, np.asarray(boltz_to_omm), n_boltz


def minimize_x1_with_openmm_teacher(
    x1_star: torch.Tensor,
    teacher: Any,
    n_steps: int,
    device: torch.device,
    *,
    tolerance_kj_nm: float = 10.0,
    target_name: str = "",
) -> torch.Tensor:
    """Relax X_1* with an OpenMM energy teacher (AMBER+GB or AMOEBA+GK).

    Takes the raw teacher (not ``TorchMLIPAdapter``), runs OpenMM
    ``LocalEnergyMinimizer`` until the **RMS force drops below *tolerance_kj_nm***
    (kJ/mol/nm) or *n_steps* iterations are reached — whichever comes first.

    ``n_steps=0`` skips minimization.  ``n_steps=-1`` means unlimited iterations
    (OpenMM ``maxIterations=0``) until tolerance is met.

    Parameters
    ----------
    x1_star:
        Native target coordinates, shape ``(1, N_pad, 3)`` in Å, Boltz ordering,
        COM-subtracted (as returned by :func:`load_native_x1_for_bm`).
    teacher:
        ``AmberGBCudaTeacher`` or ``AmoebaImplicitOpenMMTeacher`` in
        ``all_atom_mode=True`` with topology already injected.
    n_steps:
        Maximum L-BFGS iterations.  ``0`` = skip.  ``-1`` = run until tolerance is met.
    device:
        CUDA device for the lazy setup scoring call.
    tolerance_kj_nm:
        RMS-force threshold in kJ/mol/nm.  ``100.0`` (~1.0 eV/Å) works well for
        PDBFixer H on ff14SB+OBC2; ``10.0`` is the MD-prep literature default.
    target_name:
        Optional label for log messages (multi-target pools).

    Returns
    -------
    torch.Tensor
        Same shape and dtype as *x1_star*, on CPU.  Padding slots remain zero.
    """
    import numpy as np
    import openmm as mm
    import openmm.unit as unit

    label = f" [{target_name}]" if target_name else ""

    if n_steps == 0:
        logger.debug(
            "minimize_x1_with_openmm_teacher%s: n_steps=0; skipping minimization.",
            label,
        )
        return x1_star

    if n_steps < 0 and tolerance_kj_nm <= 0:
        logger.warning(
            "minimize_x1_with_openmm_teacher%s: n_steps<0 and tolerance<=0; skipping.",
            label,
        )
        return x1_star

    cfg = getattr(teacher, "_config", None)
    if cfg is None or not getattr(cfg, "all_atom_mode", False):
        logger.warning(
            "minimize_x1_with_openmm_teacher%s: teacher not in all_atom_mode; skipping.",
            label,
        )
        return x1_star

    x_dev = x1_star.to(device, dtype=torch.float32)
    with torch.no_grad():
        forces = teacher.compute_force_only_torch(x_dev, device=device)
    if forces is not None and not torch.isfinite(forces).all():
        validate_native_x1_structure(
            x1_star,
            torch.ones(1, x1_star.shape[1]),
            target_name=target_name or "unknown",
        )
        raise ValueError(
            f"Native X_1*{label}: non-finite forces before minimization; "
            "structure has clashes or invalid coordinates."
        )

    context, boltz_to_omm, n_boltz = _openmm_context_from_teacher(teacher)
    n_pad = x1_star.shape[1]

    max_iters = 0 if n_steps < 0 else n_steps
    cap_str = "unlimited iterations" if n_steps < 0 else f"max_iter={n_steps}"
    logger.info(
        "minimize_x1_with_openmm_teacher%s: L-BFGS tol=%.1f kJ/mol/nm (≈%.4f eV/Å)"
        "  %s  n_boltz=%d ...",
        label,
        tolerance_kj_nm,
        tolerance_kj_nm / 96.4853321233,
        cap_str,
        n_boltz,
    )

    mm.LocalEnergyMinimizer.minimize(
        context,
        tolerance=tolerance_kj_nm,
        maxIterations=max_iters,
    )

    state = context.getState(getPositions=True, getForces=True)
    pos_nm = np.asarray(
        state.getPositions(asNumpy=True).value_in_unit(unit.nanometers),
        dtype=np.float64,
    )
    forces_kj_nm = np.asarray(
        state.getForces(asNumpy=True).value_in_unit(
            unit.kilojoules_per_mole / unit.nanometer
        ),
        dtype=np.float64,
    )
    rms_f = float(np.sqrt((forces_kj_nm ** 2).sum(axis=-1).mean()))
    logger.info(
        "minimize_x1_with_openmm_teacher%s: done. post-min RMS|F|=%.2f kJ/mol/nm"
        " (%.4f eV/Å)  target tol=%.1f kJ/mol/nm",
        label,
        rms_f,
        rms_f / 96.4853321233,
        tolerance_kj_nm,
    )

    n_omm = pos_nm.shape[0]
    coords_boltz = np.zeros((n_pad, 3), dtype=np.float32)
    for i in range(n_boltz):
        omm_i = int(boltz_to_omm[i])
        if 0 <= omm_i < n_omm:
            coords_boltz[i] = pos_nm[omm_i] * 10.0

    real_coords = coords_boltz[:n_boltz]
    coords_boltz[:n_boltz] -= real_coords.mean(axis=0)

    x1_min = torch.zeros(1, n_pad, 3, dtype=x1_star.dtype)
    x1_min[0] = torch.as_tensor(coords_boltz, dtype=x1_star.dtype)
    return x1_min


def minimize_x1_with_amber_teacher(
    x1_star: torch.Tensor,
    teacher: Any,
    n_steps: int,
    device: torch.device,
    *,
    tolerance_kj_nm: float = 10.0,
) -> torch.Tensor:
    """Alias for :func:`minimize_x1_with_openmm_teacher` (AMBER+GB teachers)."""
    return minimize_x1_with_openmm_teacher(
        x1_star,
        teacher,
        n_steps,
        device,
        tolerance_kj_nm=tolerance_kj_nm,
    )


def save_x1_cache(
    x1: torch.Tensor,
    atom_mask: torch.Tensor,
    path: Path,
    *,
    x1_source: str = "",
    pdb_id: str = "",
    target_name: str = "",
    h_provenance: str = "",
    atom_keys: object | None = None,
) -> None:
    """Save (x1, atom_mask) to a .npz cache file.

    When ``atom_keys`` is provided, also writes a ``*.layout.json`` sidecar with
    the layout fingerprint for order-strict validation.
    """
    import numpy as np

    from tps_cofolding.data.native_targets.bm_target_holo import X1_CACHE_VERSION

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        x1=x1.detach().float().cpu().numpy(),
        atom_mask=atom_mask.detach().float().cpu().numpy(),
        cache_version=np.array(X1_CACHE_VERSION),
        x1_source=np.array(str(x1_source)),
        pdb_id=np.array(str(pdb_id)),
        target_name=np.array(str(target_name)),
        h_provenance=np.array(str(h_provenance)),
    )
    if atom_keys is not None:
        from tps_cofolding.backends.atom_layout import write_layout_sidecar

        write_layout_sidecar(path, atom_keys, source=str(x1_source or target_name))
    logger.info("X_1* cache saved: %s", path)


def _npz_scalar_to_str(raw: Any) -> str:
    """Return a Python string from an npz scalar/string array."""
    if raw.ndim == 0:
        return str(raw.item())
    if raw.size == 0:
        return ""
    return str(raw.reshape(-1)[0])


def load_x1_cache(path: Path) -> tuple[torch.Tensor, torch.Tensor, str | None, dict[str, str]]:
    """Load (x1, atom_mask[, cache_version]) plus optional provenance metadata."""
    import numpy as np

    d = np.load(path)
    version = None
    if "cache_version" in d:
        version = _npz_scalar_to_str(d["cache_version"])
    provenance = {
        "x1_source": _npz_scalar_to_str(d["x1_source"]) if "x1_source" in d else "",
        "pdb_id": _npz_scalar_to_str(d["pdb_id"]) if "pdb_id" in d else "",
        "target_name": _npz_scalar_to_str(d["target_name"]) if "target_name" in d else "",
        "h_provenance": _npz_scalar_to_str(d["h_provenance"]) if "h_provenance" in d else "",
    }
    return torch.from_numpy(d["x1"]), torch.from_numpy(d["atom_mask"]), version, provenance
