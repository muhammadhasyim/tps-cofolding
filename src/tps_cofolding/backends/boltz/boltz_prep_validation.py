"""Validation and cache-stamp helpers for Boltz prep in all-atom mode."""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

ALL_ATOM_MODE_STAMP = "all_atom_mode.json"
H_INVENTORY_STAMP = "h_inventory_mode.json"
ALL_ATOM_INVENTORY_PKL = "all_atom_inventory.pkl"
INVENTORY_REF_COORDS_NPY = "inventory_ref_coords.npy"


def read_all_atom_mode_stamp(processed_dir: Path) -> bool | None:
    """Return stamped ``boltz_all_atom`` value, or ``None`` if missing/invalid."""
    stamp_path = processed_dir / ALL_ATOM_MODE_STAMP
    if not stamp_path.is_file():
        return None
    try:
        data = json.loads(stamp_path.read_text())
        return bool(data.get("boltz_all_atom", False))
    except (json.JSONDecodeError, TypeError, OSError) as exc:
        # A present-but-unreadable/corrupt stamp is treated as stale (rebuild),
        # but it is logged so the corruption is not silently swallowed.
        logger.warning(
            "Corrupt/unreadable all-atom stamp %s (%s); treating cache as stale.",
            stamp_path,
            exc,
        )
        return None


def write_all_atom_mode_stamp(
    processed_dir: Path,
    *,
    boltz_all_atom: bool,
) -> None:
    """Persist raw Boltz prep mode (``system.boltz_all_atom``) for cache validation."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    stamp_path = processed_dir / ALL_ATOM_MODE_STAMP
    payload: dict[str, Any] = {"boltz_all_atom": bool(boltz_all_atom)}
    stamp_path.write_text(json.dumps(payload, indent=2) + "\n")


def read_h_inventory_stamp(processed_dir: Path) -> dict[str, Any] | None:
    """Return parsed H-inventory stamp payload, or ``None`` if missing/invalid."""
    stamp_path = processed_dir / H_INVENTORY_STAMP
    if not stamp_path.is_file():
        return None
    try:
        data = json.loads(stamp_path.read_text())
        return data if isinstance(data, dict) else None
    except (json.JSONDecodeError, TypeError, OSError) as exc:
        logger.warning(
            "Corrupt/unreadable H-inventory stamp %s (%s); treating as stale.",
            stamp_path,
            exc,
        )
        return None


def write_h_inventory_stamp(
    processed_dir: Path,
    *,
    pH: float,
    h_inventory_sha256: str,
    ccd_cache_sha256: str | None = None,
    protonation_policy_id: str | None = None,
    use_ccd_templates: bool | None = None,
) -> None:
    """Persist canonical H-inventory fingerprints (separate from raw prep mode stamp)."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    stamp_path = processed_dir / H_INVENTORY_STAMP
    payload: dict[str, Any] = {
        "pH": float(pH),
        "h_inventory_sha256": str(h_inventory_sha256),
    }
    if ccd_cache_sha256:
        payload["ccd_cache_sha256"] = str(ccd_cache_sha256)
    if protonation_policy_id:
        payload["protonation_policy_id"] = str(protonation_policy_id)
    if use_ccd_templates is not None:
        payload["use_ccd_templates"] = bool(use_ccd_templates)
    stamp_path.write_text(json.dumps(payload, indent=2) + "\n")


def validate_h_inventory_stamp(
    processed_dir: Path,
    *,
    expected_pH: float,
    expected_hash: str,
    expected_ccd_cache_sha256: str | None = None,
    expected_protonation_policy_id: str | None = None,
) -> None:
    """Raise when runtime H inventory differs from a previously stamped fingerprint."""
    data = read_h_inventory_stamp(processed_dir)
    if data is None:
        return
    prev_hash = data.get("h_inventory_sha256")
    prev_ph = data.get("pH")
    if prev_ph is not None and float(prev_ph) != float(expected_pH):
        raise RuntimeError(
            f"pH mismatch in {processed_dir.name}: "
            f"stamp={float(prev_ph):.1f} runtime={expected_pH:.1f}. "
            "Delete all_atom_inventory.pkl and rebuild boltz_prep for this target."
        )
    if prev_hash and prev_hash != expected_hash:
        raise RuntimeError(
            f"H inventory fingerprint mismatch in {processed_dir.name}: "
            f"stamp={prev_hash} runtime={expected_hash} "
            f"(pH stamp={prev_ph} runtime={expected_pH:.1f}). "
            "Random ref_pos augmentation or target swap altered H inventory. "
            "Delete all_atom_inventory.pkl and rebuild boltz_prep / X_1* "
            "caches for this target."
        )
    if expected_ccd_cache_sha256:
        prev_ccd = data.get("ccd_cache_sha256")
        if prev_ccd and prev_ccd != expected_ccd_cache_sha256:
            raise RuntimeError(
                f"CCD cache fingerprint mismatch in {processed_dir.name}: "
                f"stamp={prev_ccd} runtime={expected_ccd_cache_sha256}. "
                "Rebuild all_atom_inventory.pkl after updating components.cif."
            )
    if expected_protonation_policy_id:
        prev_policy = data.get("protonation_policy_id")
        if prev_policy and prev_policy != expected_protonation_policy_id:
            raise RuntimeError(
                f"Protonation policy mismatch in {processed_dir.name}: "
                f"stamp={prev_policy} runtime={expected_protonation_policy_id}."
            )


def all_atom_inventory_path(processed_dir: Path) -> Path:
    return processed_dir / ALL_ATOM_INVENTORY_PKL


def inventory_ref_coords_path(processed_dir: Path) -> Path:
    return processed_dir / INVENTORY_REF_COORDS_NPY


def load_all_atom_inventory(processed_dir: Path) -> Any | None:
    """Load persisted :class:`AllAtomTopology` for *processed_dir*, if present."""
    path = all_atom_inventory_path(processed_dir)
    if not path.is_file():
        return None
    try:
        with path.open("rb") as fh:
            return pickle.load(fh)
    except (OSError, pickle.UnpicklingError, TypeError) as exc:
        logger.warning("Failed to load %s: %s", path, exc)
        return None


def save_all_atom_inventory(
    processed_dir: Path,
    aa_topo: Any,
    ref_coords: Any,
    *,
    pH: float = 7.0,
) -> None:
    """Persist canonical H inventory and reference heavy coords for reuse."""
    import numpy as np

    from tps_cofolding.io.all_atom_topology import h_inventory_fingerprint
    from tps_cofolding.io.allatom.ccd_templates import CCDTemplateCache, default_ccd_cif_path
    from tps_cofolding.io.allatom.protonation import PROTONATION_POLICY_ID

    processed_dir.mkdir(parents=True, exist_ok=True)
    coords = np.asarray(ref_coords, dtype=np.float64)
    with all_atom_inventory_path(processed_dir).open("wb") as fh:
        pickle.dump(aa_topo, fh, protocol=pickle.HIGHEST_PROTOCOL)
    np.save(inventory_ref_coords_path(processed_dir), coords)
    h_hash = h_inventory_fingerprint(aa_topo, pH=pH)
    ccd_path = default_ccd_cif_path()
    ccd_sha = None
    if ccd_path.is_file():
        ccd_sha = CCDTemplateCache(ccd_cif_path=ccd_path).cache_fingerprint()
    write_h_inventory_stamp(
        processed_dir,
        pH=pH,
        h_inventory_sha256=h_hash,
        ccd_cache_sha256=ccd_sha,
        protonation_policy_id=PROTONATION_POLICY_ID,
        use_ccd_templates=True,
    )


def delete_all_atom_inventory(processed_dir: Path) -> None:
    """Remove persisted inventory artifacts so the next summon rebuilds canonically."""
    for path in (
        all_atom_inventory_path(processed_dir),
        inventory_ref_coords_path(processed_dir),
        processed_dir / H_INVENTORY_STAMP,
    ):
        if path.is_file():
            path.unlink()


def boltz_prep_cache_ready(
    boltz_run_dir: Path,
    *,
    boltz_all_atom: bool = False,
) -> bool:
    """Return True when prep is complete and matches the requested all-atom mode."""
    processed_dir = boltz_run_dir / "processed"
    manifest_path = processed_dir / "manifest.json"
    if not manifest_path.is_file():
        return False
    from boltz.data.types import Manifest  # noqa: PLC0415

    try:
        mf = Manifest.load(manifest_path)
        if not mf.records:
            return False
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        # A malformed/unreadable manifest means the cache is not usable; treat as
        # not-ready (rebuild) but log the concrete error rather than swallowing
        # every possible exception silently.  ImportError from the boltz import
        # above is intentionally *not* caught here — that is an environment error.
        logger.warning(
            "boltz_prep %s manifest %s is unreadable/invalid (%s); "
            "treating cache as stale (will rebuild).",
            boltz_run_dir.name,
            manifest_path.name,
            exc,
        )
        return False

    stamped = read_all_atom_mode_stamp(processed_dir)
    if stamped is None:
        logger.warning(
            "boltz_prep %s lacks %s; treating cache as stale (will rebuild).",
            boltz_run_dir.name,
            ALL_ATOM_MODE_STAMP,
        )
        return False
    if stamped != bool(boltz_all_atom):
        logger.warning(
            "boltz_prep %s all-atom mode mismatch: cache=%s requested=%s; rebuilding.",
            boltz_run_dir.name,
            stamped,
            boltz_all_atom,
        )
        return False
    return True


def _ligand_residue_atom_names(structure: Any) -> dict[str, list[str]]:
    """Map ligand residue name -> atom names from a Boltz StructureV2 NPZ."""
    out: dict[str, list[str]] = {}
    for res in structure.residues:
        res_name = str(res["name"]).strip()
        if not res_name.upper().startswith("LIG"):
            continue
        start = int(res["atom_idx"])
        n = int(res["atom_num"])
        names = [str(a["name"]).strip() for a in structure.atoms[start : start + n]]
        out[res_name] = names
    return out


def validate_boltz_prep_all_atom_consistency(
    processed_dir: Path,
    *,
    all_atom: bool,
    record_id: str | None = None,
) -> None:
    """Raise ``ValueError`` when structure ligand atoms disagree with ``extra_mols``.

    Parameters
    ----------
    processed_dir
        ``boltz_prep_<stem>/processed`` directory.
    all_atom
        Whether joint all-atom prep was requested.
    record_id
        Optional manifest record id (defaults to sole ``structures/*.npz`` stem).
    """
    from tps_cofolding.io.boltz_npz_export import load_topo

    structures_dir = processed_dir / "structures"
    mols_dir = processed_dir / "mols"
    if not structures_dir.is_dir():
        raise ValueError(f"Missing structures dir: {structures_dir}")

    struct_files = sorted(structures_dir.glob("*.npz"))
    if not struct_files:
        raise ValueError(f"No structure NPZ in {structures_dir}")

    for struct_npz in struct_files:
        rid = record_id or struct_npz.stem
        structure, _ = load_topo(struct_npz)
        ligand_atoms = _ligand_residue_atom_names(structure)

        mol_pkl = mols_dir / f"{rid}.pkl"
        if not ligand_atoms:
            continue
        if not mol_pkl.is_file():
            raise ValueError(
                f"Record {rid}: ligand atoms in structure but missing {mol_pkl}"
            )

        with mol_pkl.open("rb") as fh:
            extra_mols: dict[str, Any] = pickle.load(fh)

        mol_by_res = {}
        for key, mol in extra_mols.items():
            res_key = str(key).upper()
            if res_key.startswith("LIG"):
                mol_by_res[res_key] = mol

        for res_name, struct_names in ligand_atoms.items():
            mol = mol_by_res.get(res_name.upper())
            if mol is None:
                # SMILES ligands are keyed by a synthetic name (e.g. LIG1) in
                # extra_mols regardless of the structure token name.  Only fall
                # back to a positional match when it is unambiguous: a single
                # ligand entry.  With multiple ligand entries, silently grabbing
                # the first mol could validate against the wrong molecule, so
                # fail with a clear ambiguity error instead.
                if len(mol_by_res) == 1:
                    mol = next(iter(mol_by_res.values()))
                elif len(mol_by_res) > 1:
                    raise ValueError(
                        f"Record {rid} residue {res_name}: no exact extra_mols "
                        f"match and {len(mol_by_res)} ligand entries present "
                        f"({sorted(mol_by_res)}); cannot unambiguously resolve "
                        "the SMILES-ligand fallback. Ensure extra_mols keys "
                        "match structure ligand residue names."
                    )
            if mol is None:
                raise ValueError(
                    f"Record {rid} residue {res_name}: no matching entry in extra_mols"
                )
            mol_names = {
                mol.GetAtomWithIdx(i).GetProp("name")
                if mol.GetAtomWithIdx(i).HasProp("name")
                else mol.GetAtomWithIdx(i).GetSymbol()
                for i in range(mol.GetNumAtoms())
            }
            missing = set(struct_names) - mol_names
            if missing:
                raise ValueError(
                    f"Record {rid} residue {res_name}: structure atom names "
                    f"{sorted(missing)} missing from extra_mols mol "
                    f"(all_atom={all_atom}). Rebuild boltz_prep with BOLTZ_ALL_ATOM=1."
                )
            if all_atom:
                h_in_struct = {n for n in struct_names if n.upper().startswith("H")}
                h_in_mol = {n for n in mol_names if n.upper().startswith("H")}
                if h_in_struct and not h_in_struct.issubset(h_in_mol):
                    raise ValueError(
                        f"Record {rid} residue {res_name}: all-atom prep requires "
                        f"hydrogen names in extra_mols; missing "
                        f"{sorted(h_in_struct - h_in_mol)}"
                    )


def validate_all_atom_h_inventory_for_campaign(
    *,
    pool_paths: list[Path],
    summon_bundle: Callable[[Path], Any],
    all_atom_enabled: bool,
    amber_all_atom_mode: bool,
) -> None:
    """Fail fast when all-atom BM lacks persisted hydrogen inventory."""
    import sys

    if not all_atom_enabled or not amber_all_atom_mode:
        return

    for yaml_path in pool_paths:
        label = yaml_path.stem
        bundle = summon_bundle(yaml_path)
        processed_dir = getattr(bundle, "processed_dir", None)
        if processed_dir is None:
            logger.error(
                "Target %s: all_atom_mode requires boltz processed_dir for H inventory.",
                label,
            )
            sys.exit(1)
        aa_topo = load_all_atom_inventory(processed_dir)
        if aa_topo is None:
            logger.error(
                "Target %s: missing %s — rebuild boltz_prep with boltz_all_atom enabled.",
                label,
                all_atom_inventory_path(processed_dir),
            )
            sys.exit(1)
        n_h = int(getattr(aa_topo, "n_h", 0))
        if n_h <= 0:
            logger.error(
                "Target %s: all_atom inventory has n_h=%d; cannot run all-atom BM "
                "without hydrogen slots.",
                label,
                n_h,
            )
            sys.exit(1)
        logger.info(
            "H inventory OK for %s: n_heavy=%d n_h=%d n_all=%d",
            label,
            int(aa_topo.n_heavy),
            n_h,
            int(aa_topo.n_all),
        )
