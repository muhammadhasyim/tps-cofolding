"""Query-aligned Cα native caches for the PF0708-transfer membrane campaign.

Writes ``*_native_x1.npz`` files that match the ``save_x1_cache`` contract
used by ``cache/bm_targets/confornets/TM_0287v2_state1_native_x1.npz``:
``x1`` is ``(1, N, 3)`` float32 in Å, plus ``atom_mask`` and provenance.
Both conformational states share the same residue layout (intersection of
Cα atoms present after aligning each reference PDB to the OF3p query
sequence) so ``rmsd_to_state1`` / ``rmsd_to_state2`` are well-defined.

Row ``i`` is query residue ``i``'s Cα, for every residue in the query, with
``atom_mask`` marking the residues both reference structures resolve. Keeping
the query's own numbering is what makes the layout reproducible from the live
sampler: selecting the Cα atoms out of any backend's atom list, in that list's
order, lands on the same rows. Compacting to the shared subset instead would
leave an ordering nothing downstream can reconstruct, and ``rmsd_to_state``
compares row ``i`` against row ``i`` with no atom-key remapping.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from tps_cofolding.data.native_targets.bm_target_pdb import save_x1_cache
from tps_cofolding.paths import repo_root

#: ``x1_source`` written by :func:`write_query_aligned_ca_native_pair`. One row
#: per query residue, holding that residue's Cα, with ``atom_mask`` marking the
#: residues both reference structures resolve. A consumer must select the live
#: Cα atoms before comparing, which is why the layout name has to travel with
#: the coordinates.
QUERY_CA_BY_RESIDUE_LAYOUT = "query_ca_by_residue"

__all__ = [
    "CAMPAIGN_MEMBRANE_IDS",
    "QUERY_CA_BY_RESIDUE_LAYOUT",
    "chain_id_from_ref_name",
    "lookup_state_refs",
    "prepare_all_campaign_targets",
    "prepare_campaign_target",
    "query_aligned_ca_coords",
    "query_sequence_from_of3p_json",
    "write_campaign_manifest",
    "write_query_aligned_ca_native_pair",
]

CAMPAIGN_MEMBRANE_IDS: tuple[str, ...] = (
    "PF0708",
    "OCC_13226",
    "TSIB_1728",
    "TM_1701",
    "mdfA",
    "ptsG",
)

_TAU_A = 2.0
_MIN_SHARED_CA = 3


def chain_id_from_ref_name(ref_name: str) -> str:
    """Return the PDB chain id encoded in a ConforNets ``{PDBID}_{CHAIN}`` stem."""
    stem = str(ref_name).strip()
    if "_" in stem:
        return stem.rsplit("_", 1)[-1].strip().upper() or "A"
    return "A"


def query_sequence_from_of3p_json(path: Path, tid: str | None = None) -> str:
    """Return the protein sequence from an OF3p query JSON.

    Parameters
    ----------
    path
        Query JSON path.
    tid
        Optional query key under ``queries``. When omitted, the first protein
        sequence in the file is used.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    chain_blocks: list[dict[str, Any]] = []
    queries = payload.get("queries") or {}
    if tid is not None and tid in queries:
        chain_blocks.extend((queries[tid] or {}).get("chains") or [])
    else:
        for query in queries.values():
            chain_blocks.extend((query or {}).get("chains") or [])
        chain_blocks.extend(payload.get("chains") or [])
    for chain in chain_blocks:
        seq = chain.get("sequence")
        if seq:
            return str(seq)
    raise ValueError(f"no protein sequence in {path}")


def lookup_state_refs(tid: str, root: Path | None = None) -> tuple[str, str]:
    """Return ``(state1, state2)`` PDB-id/chain stems from the official CSVs."""
    base = root if root is not None else repo_root()
    membrane = base / "third_party" / "confornets" / "assets" / "membrane"
    for csv_path in (membrane / "references.csv", membrane / "transfer_ladder.csv"):
        if not csv_path.is_file():
            continue
        with csv_path.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if str(row.get("test_case") or "").strip() == tid:
                    inward = str(row["pdbidchain_i"]).strip()
                    outward = str(row["pdbidchain_j"]).strip()
                    if not inward or not outward:
                        raise ValueError(f"empty state refs for {tid} in {csv_path}")
                    return inward, outward
    raise KeyError(tid)


def query_aligned_ca_coords(
    pdb_path: Path,
    query_seq: str,
    *,
    chain_id: str = "A",
) -> tuple[np.ndarray, np.ndarray]:
    """Map observed Cα coordinates onto the query sequence.

    Parameters
    ----------
    pdb_path
        Reference PDB.
    query_seq
        One-letter query sequence (same as the OF3p JSON).
    chain_id
        PDB chain to read.

    Returns
    -------
    coords, mask
        ``coords`` is ``(L, 3)`` in Å (float64); ``mask`` is ``(L,)`` with 1.0
        where a Cα was placed. Unobserved residues are left at the origin and
        masked off.
    """
    from tps_cofolding.data.pilot_prep import (
        _align_query_to_boltz,
        _pdb_heavy_coords_by_res_atom,
    )

    pdb_seq, pdb_coords = _pdb_heavy_coords_by_res_atom(pdb_path, chain_id=chain_id)
    query_to_pdb = _align_query_to_boltz(query_seq, pdb_seq)
    n_res = len(query_seq)
    coords = np.zeros((n_res, 3), dtype=np.float64)
    mask = np.zeros(n_res, dtype=np.float64)
    for q_i, p_i in query_to_pdb.items():
        xyz = pdb_coords.get((p_i, "CA"))
        if xyz is None:
            continue
        coords[int(q_i)] = np.asarray(xyz, dtype=np.float64)
        mask[int(q_i)] = 1.0
    return coords, mask


def write_query_aligned_ca_native_pair(
    *,
    query_seq: str,
    state1_pdb: Path,
    state2_pdb: Path,
    cache_dir: Path,
    stem_prefix: str,
    state1_pdb_id: str,
    state2_pdb_id: str,
    state1_chain: str | None = None,
    state2_chain: str | None = None,
) -> dict[str, Path]:
    """Write two native caches indexed by query residue, sharing one mask.

    Each cache holds one row per query residue, so row ``i`` is residue ``i``'s
    Cα in both states, and ``atom_mask`` marks the residues both reference
    structures resolve. Rows outside that intersection are zeroed in both states
    so an unmasked consumer cannot pick up a coordinate present in only one.

    Parameters
    ----------
    query_seq
        Query sequence used for residue indexing.
    state1_pdb, state2_pdb
        Inward- and outward-facing reference PDBs.
    cache_dir
        Output directory for ``{stem}_native_x1.npz``.
    stem_prefix
        Filename prefix (``{stem_prefix}_state1``, ``{stem_prefix}_state2``).
    state1_pdb_id, state2_pdb_id
        Provenance stems stored in the npz.
    state1_chain, state2_chain
        Optional chain ids; default is the trailing ``_{CHAIN}`` of the stem.

    Returns
    -------
    dict
        ``{"state1": path, "state2": path}``.
    """
    chain1 = state1_chain or chain_id_from_ref_name(state1_pdb_id)
    chain2 = state2_chain or chain_id_from_ref_name(state2_pdb_id)
    xyz1, mask1 = query_aligned_ca_coords(state1_pdb, query_seq, chain_id=chain1)
    xyz2, mask2 = query_aligned_ca_coords(state2_pdb, query_seq, chain_id=chain2)
    both = (mask1 > 0.5) & (mask2 > 0.5)
    n_shared = int(both.sum())
    if n_shared < _MIN_SHARED_CA:
        raise ValueError(
            f"only {n_shared} shared Cα atoms between {state1_pdb.name} and "
            f"{state2_pdb.name} (query_len={len(query_seq)})"
        )
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    shared = np.zeros((len(query_seq), 3), dtype=np.float64)
    shared[both] = 1.0
    out: dict[str, Path] = {}
    for state, xyz, pdb_id in (
        ("state1", xyz1, state1_pdb_id),
        ("state2", xyz2, state2_pdb_id),
    ):
        stem = f"{stem_prefix}_{state}"
        path = cache_dir / f"{stem}_native_x1.npz"
        coords = np.asarray(xyz, dtype=np.float64) * shared
        x1 = torch.from_numpy(coords).float().unsqueeze(0)
        atom_mask = torch.from_numpy(both.astype(np.float32)).unsqueeze(0)
        save_x1_cache(
            x1,
            atom_mask,
            path,
            x1_source=QUERY_CA_BY_RESIDUE_LAYOUT,
            pdb_id=str(pdb_id),
            target_name=stem,
        )
        out[state] = path
    return out


def write_campaign_manifest(
    path: Path,
    *,
    tid: str,
    native_state1: str,
    native_state2: str,
    source_pdb_state1: str,
    source_pdb_state2: str,
    description: str,
    tau_a: float = _TAU_A,
) -> Path:
    """Write a TM_0287v2-schema membrane benchmark YAML."""
    tau_nm = float(tau_a) / 10.0
    payload = {
        "id": f"confornets_membrane_{tid}",
        "tier": "multistate",
        "description": description,
        "source": "third_party/confornets/assets",
        "references": {
            "state1": {
                "native_x1_npz": native_state1,
                "source_pdb": source_pdb_state1,
            },
            "state2": {
                "native_x1_npz": native_state2,
                "source_pdb": source_pdb_state2,
            },
        },
        "cv": ["rmsd_to_state1", "rmsd_to_state2"],
        "cv_reference_state": "state1",
        "thresholds": {"rmsd_success_a": float(tau_a)},
        "budget": {"b": 100, "n_boot": 100},
        "basins": {
            "state1": {
                "rmsd_to_state1": [0.0, tau_nm],
                "rmsd_to_state2": [tau_nm, 10.0],
            },
            "state2": {
                "rmsd_to_state1": [tau_nm, 10.0],
                "rmsd_to_state2": [0.0, tau_nm],
            },
        },
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return path


def _rel(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def prepare_campaign_target(
    tid: str,
    *,
    state1_ref: str,
    state2_ref: str,
    root: Path | None = None,
    description: str | None = None,
) -> dict[str, Path]:
    """Build natives + YAML for one campaign target under ``root``."""
    base = Path(root) if root is not None else repo_root()
    query_json = base / "data" / "of3p_queries" / "confornets" / f"{tid}.json"
    if not query_json.is_file():
        raise FileNotFoundError(query_json)
    seq = query_sequence_from_of3p_json(query_json, tid)
    ref_dir = (
        base
        / "third_party"
        / "confornets"
        / "assets"
        / "membrane"
        / "test_cases"
        / tid
        / "reference"
    )
    pdb1 = ref_dir / f"{state1_ref}.pdb"
    pdb2 = ref_dir / f"{state2_ref}.pdb"
    if not pdb1.is_file():
        raise FileNotFoundError(pdb1)
    if not pdb2.is_file():
        raise FileNotFoundError(pdb2)
    native_dir = base / "cache" / "bm_targets" / "confornets"
    natives = write_query_aligned_ca_native_pair(
        query_seq=seq,
        state1_pdb=pdb1,
        state2_pdb=pdb2,
        cache_dir=native_dir,
        stem_prefix=tid,
        state1_pdb_id=state1_ref,
        state2_pdb_id=state2_ref,
    )
    desc = description or (
        f"Imported ConforNets membrane / {tid}: state1 = {state1_ref} "
        f"(inward-facing), state2 = {state2_ref} (outward-facing)."
    )
    manifest = write_campaign_manifest(
        base / "data" / "benchmarks" / "confornets" / "membrane" / f"{tid}.yaml",
        tid=tid,
        native_state1=_rel(natives["state1"], base),
        native_state2=_rel(natives["state2"], base),
        source_pdb_state1=_rel(pdb1, base),
        source_pdb_state2=_rel(pdb2, base),
        description=desc,
    )
    return {"manifest": manifest, **natives}


def prepare_all_campaign_targets(root: Path | None = None) -> list[dict[str, Path]]:
    """Prepare all six PF0708-transfer membrane campaign targets."""
    base = Path(root) if root is not None else repo_root()
    written: list[dict[str, Path]] = []
    for tid in CAMPAIGN_MEMBRANE_IDS:
        state1, state2 = lookup_state_refs(tid, base)
        written.append(
            prepare_campaign_target(
                tid,
                state1_ref=state1,
                state2_ref=state2,
                root=base,
            )
        )
    return written
