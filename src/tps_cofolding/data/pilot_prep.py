"""Shared helpers for ConforNets-style pilot Boltz prep + dual-state natives."""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from tps_cofolding.paths import repo_root
from tps_cofolding.data.native_targets.bm_target_pdb import save_x1_cache
from tps_cofolding.data.native_targets.bm_target_pool import download_rcsb_pdb

logger = logging.getLogger(__name__)

REPO_ROOT = repo_root()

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


def ensure_stub_msa(boltz_yaml: Path) -> None:
    """Write a query-only stub only when the MSA path is missing.

    Never overwrite an existing file (including a previous stub). Prefer
    ``scripts/fetch_boltz_msa_server.py`` + ``require_real_msa`` for production.
    """
    from tps_cofolding.data.msa_fetch import is_stub_msa

    with boltz_yaml.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    protein = data["sequences"][0]["protein"]
    msa_key = protein.get("msa")
    if not msa_key:
        return
    msa_path = REPO_ROOT / msa_key
    if msa_path.is_file() and msa_path.stat().st_size > 0:
        if is_stub_msa(msa_path):
            print(
                f"WARNING: stub MSA present at {msa_path} "
                "(fetch a real MSA before Boltz prep)",
            )
        return
    msa_path.parent.mkdir(parents=True, exist_ok=True)
    msa_path.write_text(f">query\n{protein['sequence']}\n", encoding="utf-8")
    print(f"Wrote query-only stub MSA -> {msa_path}")


def download_pdb(pdb_id: str, dest_dir: Path) -> Path:
    """Download a PDB; fall back to ``curl`` when urllib SSL fails."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    pdb_id_norm = str(pdb_id).strip().upper()
    out_path = dest_dir / f"{pdb_id_norm}.pdb"
    if out_path.is_file() and out_path.stat().st_size > 0:
        return out_path
    try:
        return download_rcsb_pdb(pdb_id_norm, dest_dir)
    except RuntimeError:
        url = f"https://files.rcsb.org/download/{pdb_id_norm}.pdb"
        subprocess.run(
            ["curl", "-fsSL", url, "-o", str(out_path)],
            check=True,
        )
        if not out_path.is_file() or out_path.stat().st_size == 0:
            raise RuntimeError(f"curl download produced empty file: {out_path}") from None
        return out_path


def observed_protein_sequence(pdb_path: Path, *, chain_id: str = "A") -> str:
    """Return 1-letter sequence of standard amino acids observed in *chain_id*."""
    from Bio.PDB import PDBParser

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("pilot", str(pdb_path))
    chain = structure[0][chain_id]
    letters: list[str] = []
    for residue in chain:
        if residue.id[0] != " ":
            continue
        name = residue.get_resname().strip().upper()
        if name not in _AA3_TO_1:
            continue
        letters.append(_AA3_TO_1[name])
    if not letters:
        raise ValueError(f"no standard residues found in {pdb_path} chain {chain_id}")
    return "".join(letters)


def write_boltz_yaml(
    path: Path,
    *,
    sequence: str,
    msa_relpath: str,
    write_stub_msa: bool = False,
) -> None:
    """Write Boltz YAML. Does **not** overwrite an existing real MSA.

    Set ``write_stub_msa=True`` only for smoke tests. Production prep should
    fetch via ``scripts/fetch_boltz_msa_server.py`` then ``require_real_msa``.
    """
    from tps_cofolding.data.msa_fetch import is_stub_msa

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": sequence,
                    "msa": msa_relpath,
                },
            },
        ],
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    msa_path = REPO_ROOT / msa_relpath
    msa_path.parent.mkdir(parents=True, exist_ok=True)
    if msa_path.is_file() and not is_stub_msa(msa_path):
        return
    if write_stub_msa and (not msa_path.is_file() or is_stub_msa(msa_path)):
        msa_path.write_text(f">query\n{sequence}\n", encoding="utf-8")



def run_boltz_prep(
    *,
    campaign_yaml: Path,
    boltz_yaml: Path,
    out_dir: Path,
    device: str,
    require_msa: bool = True,
) -> Any:
    from tps_cofolding.config.yaml_config import load_yaml
    from tps_cofolding.core.inference.boltz_eval_session import build_boltz_eval_session
    from tps_cofolding.data.msa_fetch import msa_path_from_boltz_yaml, require_real_msa

    if require_msa:
        _, msa_path = msa_path_from_boltz_yaml(boltz_yaml, repo_root=REPO_ROOT)
        n = require_real_msa(msa_path)
        print(f"Using real MSA {msa_path} (n_sequences={n})")

    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_yaml(campaign_yaml)
    cfg = dict(cfg)
    sys_cfg = dict(cfg.get("system") or {})
    sys_cfg["boltz_all_atom"] = False
    cfg["system"] = sys_cfg
    # Heavy-only prep/inference for score tempering (no Amber all-atom extension).
    cfg["amber"] = dict(cfg.get("amber") or {})
    cfg["amber"]["all_atom_mode"] = False
    session = build_boltz_eval_session(
        campaign_yaml,
        out_dir=out_dir,
        device=device,
        boltz_yaml_override=boltz_yaml,
        cfg=cfg,
    )
    return session


def _pdb_heavy_coords_by_res_atom(
    pdb_path: Path,
    *,
    chain_id: str = "A",
) -> tuple[str, dict[tuple[int, str], np.ndarray]]:
    """Return (observed_seq, {(seq_index0, atom_name): xyz_angstrom})."""
    from Bio.PDB import PDBParser

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("pilot", str(pdb_path))
    chain = structure[0][chain_id]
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
            # Skip hydrogens; Boltz heavy topo has no H.
            if atom.element.strip().upper() == "H":
                continue
            aname = atom.get_name().strip().upper()
            coords[(seq_i, aname)] = np.asarray(atom.coord, dtype=np.float64)
    return "".join(seq_chars), coords


def _align_query_to_boltz(query_seq: str, boltz_seq: str) -> dict[int, int]:
    """Map query residue index -> Boltz residue index via local pairwise alignment."""
    from Bio import pairwise2

    alignments = pairwise2.align.localms(boltz_seq, query_seq, 2, -1, -0.5, -0.1)
    if not alignments:
        raise ValueError("failed to align PDB sequence to Boltz sequence")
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
    if len(mapping) < max(10, int(0.5 * len(query_seq))):
        raise ValueError(
            f"weak PDB↔Boltz alignment: only {len(mapping)}/{len(query_seq)} residues matched",
        )
    return mapping


def write_heavy_native_from_pdb(
    *,
    session: Any,
    pdb_path: Path,
    cache_dir: Path,
    stem: str,
    force_rebuild: bool = False,
    chain_id: str = "A",
) -> Path:
    """Map experimental PDB heavy atoms onto Boltz heavy layout and cache X1*."""
    from tps_cofolding.io.boltz_npz_export import coords_frame_from_npz, load_topo

    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"{stem}_native_x1.npz"
    if out_path.is_file() and not force_rebuild:
        return out_path

    bundle = session.bundle
    if bundle.topo_npz is None:
        raise RuntimeError("bundle.topo_npz is required to size heavy natives")

    structure, n_struct = load_topo(bundle.topo_npz)
    data = np.load(bundle.topo_npz)
    base = np.asarray(
        coords_frame_from_npz(data, frame_idx=0, n_struct=n_struct),
        dtype=np.float64,
    )
    if base.shape[0] != n_struct:
        raise ValueError(f"structure coords {base.shape[0]} != n_struct {n_struct}")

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
    boltz_seq = "".join(boltz_chars)

    query_seq, pdb_coords = _pdb_heavy_coords_by_res_atom(pdb_path, chain_id=chain_id)
    q2b = _align_query_to_boltz(query_seq, boltz_seq)
    out = base.copy()
    atom_mask_np = np.zeros(n_struct, dtype=np.float32)
    n_mapped = 0
    for (q_i, aname), xyz in pdb_coords.items():
        if q_i not in q2b:
            continue
        b_i = q2b[q_i]
        hits = np.where((res_idx == b_i) & (atom_names == aname))[0]
        if hits.size == 0:
            continue
        idx = int(hits[0])
        out[idx] = xyz
        atom_mask_np[idx] = 1.0
        n_mapped += 1

    if n_mapped < 50:
        raise ValueError(
            f"mapped only {n_mapped} heavy atoms from {pdb_path.name} onto Boltz layout "
            f"(query_len={len(query_seq)} boltz_len={len(boltz_seq)})",
        )

    x1 = torch.from_numpy(out).float().unsqueeze(0)
    atom_mask = torch.from_numpy(atom_mask_np).float().unsqueeze(0)
    save_x1_cache(
        x1,
        atom_mask,
        out_path,
        x1_source="rcsb_heavy_aligned",
        pdb_id=pdb_path.stem,
        target_name=stem,
    )
    print(
        f"Wrote heavy native {stem} -> {out_path} "
        f"shape={tuple(x1.shape)} mapped={n_mapped}/{n_struct}",
    )
    return out_path


def copy_external_pdb(pdb_path: Path, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        shutil.copy2(pdb_path, dest)
    return dest


__all__ = [
    "REPO_ROOT",
    "copy_external_pdb",
    "download_pdb",
    "ensure_stub_msa",
    "observed_protein_sequence",
    "run_boltz_prep",
    "write_boltz_yaml",
    "write_heavy_native_from_pdb",
]
