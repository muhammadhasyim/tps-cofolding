"""Map external CIF/PDB samples onto Boltz atom order and emit suite NPZs.

``suite score`` expects ``tps_terminal_ensemble.npz`` with ``coords`` in the
Boltz topology ordering of ``topo_npz``. External methods (OF3p, ConforNets,
ConforMix, AFsample3) emit CIF/PDB in their own atom order; this module remaps
heavy atoms onto the Boltz layout using residue+atom-name matching (with
optional sequence alignment), then writes a scorable ensemble via
:func:`~tps_cofolding.evaluation.suite.baseline_runner.write_terminal_ensemble_npz`.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from tps_cofolding.evaluation.suite.baseline_runner import write_terminal_ensemble_npz

logger = logging.getLogger(__name__)

__all__ = [
    "ComputeCost",
    "StructureRecord",
    "cif_dir_to_terminal_ensemble",
    "load_structure_coords_by_res_atom",
    "map_structure_coords_to_boltz_layout",
    "write_external_terminal_ensemble",
]

_AA3_TO_1 = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "MSE": "M",
    "SEC": "C",
    "PYL": "K",
}


@dataclass(frozen=True)
class ComputeCost:
    """Compute accounting for fair budget comparisons across methods."""

    wall_seconds: float = 0.0
    gpu_seconds: float = 0.0
    n_model_forwards: int = 0
    n_samples: int = 0
    method: str = ""

    def as_npz_extra(self) -> dict[str, Any]:
        return {
            "compute_wall_seconds": np.float64(self.wall_seconds),
            "compute_gpu_seconds": np.float64(self.gpu_seconds),
            "compute_n_model_forwards": np.int64(self.n_model_forwards),
            "compute_n_samples": np.int64(self.n_samples),
            "compute_method": self.method,
        }


@dataclass(frozen=True)
class StructureRecord:
    """One external structure after remapping into Boltz order."""

    coords_ang: np.ndarray  # (N, 3)
    source_path: str
    n_mapped: int


def load_structure_coords_by_res_atom(
    path: Path | str,
    *,
    chain_id: str | None = None,
    heavy_only: bool = True,
) -> tuple[str, dict[tuple[int, str], np.ndarray]]:
    """Load PDB/CIF heavy-atom coords keyed by (seq_index0, atom_name).

    Returns
    -------
    sequence, coords
        One-letter protein sequence for the selected chain and a mapping from
        ``(residue_index, atom_name_upper)`` to Cartesian coordinates in Å.
    """
    from Bio.PDB import MMCIFParser, PDBParser

    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".cif", ".mmcif"}:
        parser: Any = MMCIFParser(QUIET=True)
    else:
        parser = PDBParser(QUIET=True)
    structure = parser.get_structure("external", str(path))
    model = structure[0]
    if chain_id is None:
        chains = list(model)
        if not chains:
            raise ValueError(f"no chains in {path}")
        chain = chains[0]
    else:
        chain = model[chain_id]

    seq_chars: list[str] = []
    coords: dict[tuple[int, str], np.ndarray] = {}
    seq_i = -1
    for residue in chain:
        if residue.id[0] != " ":
            continue
        name = residue.get_resname().strip().upper()
        if name not in _AA3_TO_1:
            continue
        seq_i += 1
        seq_chars.append(_AA3_TO_1[name])
        for atom in residue:
            if heavy_only and atom.element.strip().upper() == "H":
                continue
            aname = atom.get_name().strip().upper()
            coords[(seq_i, aname)] = np.asarray(atom.coord, dtype=np.float64)
    if not seq_chars:
        raise ValueError(f"no standard protein residues found in {path}")
    return "".join(seq_chars), coords


def _align_query_to_boltz(query_seq: str, boltz_seq: str) -> dict[int, int]:
    from Bio import pairwise2

    alignments = pairwise2.align.localms(boltz_seq, query_seq, 2, -1, -0.5, -0.1)
    if not alignments:
        raise ValueError("failed to align external sequence to Boltz sequence")
    best = alignments[0]
    boltz_aln, query_aln = best.seqA, best.seqB
    mapping: dict[int, int] = {}
    bi = 0
    qi = 0
    for ba, qa in zip(boltz_aln, query_aln, strict=True):
        if ba != "-" and qa != "-":
            mapping[qi] = bi
            bi += 1
            qi += 1
        elif ba != "-":
            bi += 1
        elif qa != "-":
            qi += 1
    if len(mapping) < max(5, int(0.4 * len(query_seq))):
        raise ValueError(
            f"weak external↔Boltz alignment: only {len(mapping)}/{len(query_seq)} residues matched",
        )
    return mapping


def _boltz_layout_from_topo(
    topo_npz: Path | str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Return (base_coords, atom_names, res_idx, boltz_seq) from a Boltz topo NPZ."""
    from tps_cofolding.io.boltz_npz_export import coords_frame_from_npz, load_topo

    structure, n_struct = load_topo(topo_npz)
    data = np.load(topo_npz)
    base = np.asarray(
        coords_frame_from_npz(data, frame_idx=0, n_struct=n_struct),
        dtype=np.float64,
    )
    atom_names = np.array(
        [str(n).strip().upper() for n in structure.atoms["name"]],
        dtype=object,
    )
    res_idx = np.full(n_struct, -1, dtype=np.int64)
    boltz_chars: list[str] = []
    for residue in structure.residues:
        rname = str(residue["name"]).strip().upper()
        boltz_chars.append(_AA3_TO_1.get(rname, "X"))
        a0 = int(residue["atom_idx"])
        a_n = int(residue["atom_num"])
        r_i = int(residue["res_idx"])
        res_idx[a0 : a0 + a_n] = r_i
    return base, atom_names, res_idx, "".join(boltz_chars)


def map_structure_coords_to_boltz_layout(
    structure_path: Path | str,
    topo_npz: Path | str,
    *,
    chain_id: str | None = None,
    min_mapped: int = 20,
) -> StructureRecord:
    """Remap one CIF/PDB onto the Boltz heavy-atom layout of ``topo_npz``."""
    base, atom_names, res_idx, boltz_seq = _boltz_layout_from_topo(topo_npz)
    query_seq, pdb_coords = load_structure_coords_by_res_atom(
        structure_path,
        chain_id=chain_id,
        heavy_only=True,
    )
    q2b = _align_query_to_boltz(query_seq, boltz_seq)
    out = base.copy()
    n_mapped = 0
    for (q_i, aname), xyz in pdb_coords.items():
        if q_i not in q2b:
            continue
        b_i = q2b[q_i]
        hits = np.where((res_idx == b_i) & (atom_names == aname))[0]
        if hits.size == 0:
            continue
        out[int(hits[0])] = xyz
        n_mapped += 1
    if n_mapped < int(min_mapped):
        raise ValueError(
            f"mapped only {n_mapped} atoms from {Path(structure_path).name} "
            f"(min_mapped={min_mapped})",
        )
    return StructureRecord(
        coords_ang=out.astype(np.float32),
        source_path=str(structure_path),
        n_mapped=n_mapped,
    )


def _iter_structure_files(directory: Path) -> list[Path]:
    patterns = ("*.cif", "*.mmcif", "*.pdb")
    files: list[Path] = []
    for pat in patterns:
        files.extend(sorted(directory.rglob(pat)))
    # Prefer leaf files that look like models (avoid reference PDBs if nested)
    return files


def cif_dir_to_terminal_ensemble(
    samples_dir: Path | str,
    topo_npz: Path | str,
    output_npz: Path | str,
    *,
    sampling_mode: str,
    chain_id: str | None = None,
    weights: np.ndarray | Sequence[float] | None = None,
    compute_cost: ComputeCost | None = None,
    min_mapped: int = 20,
    max_samples: int | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Convert a directory of CIF/PDB samples into ``tps_terminal_ensemble.npz``."""
    samples_dir = Path(samples_dir)
    files = _iter_structure_files(samples_dir)
    if not files:
        raise FileNotFoundError(f"no CIF/PDB samples under {samples_dir}")
    if max_samples is not None:
        files = files[: int(max_samples)]

    records: list[StructureRecord] = []
    failures: list[str] = []
    for path in files:
        try:
            rec = map_structure_coords_to_boltz_layout(
                path,
                topo_npz,
                chain_id=chain_id,
                min_mapped=min_mapped,
            )
            records.append(rec)
        except Exception as exc:  # noqa: BLE001 — collect and continue
            failures.append(f"{path.name}: {exc}")
            logger.warning("skip %s: %s", path, exc)

    if not records:
        raise RuntimeError(
            f"failed to remap any of {len(files)} samples under {samples_dir}; "
            f"first errors: {failures[:3]}"
        )

    coords = np.stack([r.coords_ang for r in records], axis=0)
    if weights is None:
        w = np.ones(coords.shape[0], dtype=np.float32)
    else:
        w = np.asarray(weights, dtype=np.float32).ravel()
        if w.shape[0] != coords.shape[0]:
            raise ValueError(f"weights length {w.shape[0]} != n_samples {coords.shape[0]}")

    payload_extra: dict[str, Any] = {
        "source_paths": np.array([r.source_path for r in records]),
        "n_mapped": np.array([r.n_mapped for r in records], dtype=np.int64),
        "n_failed": np.int64(len(failures)),
    }
    if compute_cost is not None:
        payload_extra.update(compute_cost.as_npz_extra())
    if extra:
        payload_extra.update(extra)

    return write_terminal_ensemble_npz(
        output_npz,
        coords=coords,
        weights=w,
        sampling_mode=sampling_mode,
        reweight_method="uniform",
        extra=payload_extra,
    )


def write_external_terminal_ensemble(
    output_npz: Path | str,
    coords_ang: np.ndarray,
    *,
    sampling_mode: str,
    weights: np.ndarray | None = None,
    compute_cost: ComputeCost | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write already-aligned coords as a suite-compatible terminal ensemble."""
    coords = np.asarray(coords_ang, dtype=np.float32)
    if coords.ndim != 3 or coords.shape[-1] != 3:
        raise ValueError(f"coords must be (n, N, 3), got {coords.shape}")
    w = (
        np.ones(coords.shape[0], dtype=np.float32)
        if weights is None
        else np.asarray(weights, dtype=np.float32).ravel()
    )
    payload_extra: dict[str, Any] = {}
    if compute_cost is not None:
        payload_extra.update(compute_cost.as_npz_extra())
        # asdict kept for debugging dumps
        payload_extra["compute_cost_json"] = np.array(str(asdict(compute_cost)))
    if extra:
        payload_extra.update(extra)
    return write_terminal_ensemble_npz(
        output_npz,
        coords=coords,
        weights=w,
        sampling_mode=sampling_mode,
        reweight_method="uniform",
        extra=payload_extra or None,
    )


def list_structure_files(directory: Path | str) -> list[Path]:
    """Public helper: sorted CIF/PDB paths under ``directory``."""
    return _iter_structure_files(Path(directory))
