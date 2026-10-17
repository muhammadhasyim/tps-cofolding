"""Load persisted all-atom topology for cache validation without Boltz-2 weights."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from tps_cofolding.backends.boltz.all_atom_batch import _ceil_to_window
from tps_cofolding.backends.boltz.boltz_prep_validation import load_all_atom_inventory
from tps_cofolding.io.all_atom_topology import AllAtomTopology, ensure_chain_mol_types
from tps_cofolding.io.boltz_npz_export import load_topo

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CacheTopologyBundle:
    """Minimal topology bundle for native X_1* cache validation and rebuild."""

    target_name: str
    all_atom_topology: AllAtomTopology
    topo_npz: Path
    processed_dir: Path
    n_real: int
    n_padded: int


def boltz_prep_processed_dir(
    *,
    target_name: str,
    yaml_path: Path,
    boltz_prep_dir: Path,
) -> Path:
    """Return ``boltz_prep_{yaml_stem}/processed`` for a manifest target."""
    yaml_path = Path(yaml_path)
    boltz_prep_dir = Path(boltz_prep_dir)
    yaml_stem = yaml_path.stem
    return boltz_prep_dir / f"boltz_prep_{yaml_stem}" / "processed"


def _resolve_topo_npz(processed_dir: Path) -> Path:
    structures_dir = processed_dir / "structures"
    if not structures_dir.is_dir():
        raise FileNotFoundError(
            f"Missing Boltz structures directory: {structures_dir}. "
            "Run one full boltz prep or rebuild for this target first."
        )
    structs = sorted(structures_dir.glob("*.npz"))
    if not structs:
        raise FileNotFoundError(
            f"No structure npz files under {structures_dir}. "
            "Run one full boltz prep or rebuild for this target first."
        )
    return structs[0]


def load_cache_topology_bundle(
    *,
    target_name: str,
    yaml_path: Path,
    boltz_prep_dir: Path,
    strict_topology: bool = True,
) -> CacheTopologyBundle | None:
    """Load persisted ``AllAtomTopology`` without initializing Boltz-2.

    Parameters
    ----------
    target_name
        Manifest target name (for logging and bundle metadata).
    yaml_path
        Boltz YAML path for this target (used to locate prep cache).
    boltz_prep_dir
        Root directory containing ``boltz_prep_{yaml_stem}/`` trees.
    strict_topology
        When True (default), raise if ``all_atom_inventory.pkl`` is missing.
        When False, log a warning and return ``None``.
    """
    processed_dir = boltz_prep_processed_dir(
        target_name=target_name,
        yaml_path=yaml_path,
        boltz_prep_dir=boltz_prep_dir,
    )
    aa_topo = load_all_atom_inventory(processed_dir)
    if aa_topo is None:
        msg = (
            f"Missing all-atom inventory for {target_name!r} under {processed_dir}. "
            "Run one full boltz prep or rebuild_one_torchmd_native_x1 for this target."
        )
        if strict_topology:
            raise FileNotFoundError(msg)
        logger.warning(msg)
        return None

    n_real = int(aa_topo.n_all)
    n_padded = _ceil_to_window(n_real)
    topo_npz = _resolve_topo_npz(processed_dir)
    # an inventory pickled before chain_mol_types existed takes them from the structure;
    # without a readable structure, writers fall back to residue names
    if getattr(aa_topo, "chain_mol_types", None) is None:
        try:
            aa_topo = ensure_chain_mol_types(aa_topo, load_topo(topo_npz)[0])
        except (OSError, ValueError, EOFError, KeyError) as exc:
            logger.warning("chain types not attached to %s's inventory: %s", target_name, exc)
    return CacheTopologyBundle(
        target_name=str(target_name),
        all_atom_topology=aa_topo,
        topo_npz=topo_npz,
        processed_dir=processed_dir,
        n_real=n_real,
        n_padded=n_padded,
    )


def warn_if_mask_real_count_mismatch(
    *,
    target_name: str,
    mask_real_count: int,
    bundle: CacheTopologyBundle,
) -> None:
    """Log when cached X_1* real atom count differs from inventory ``n_all``."""
    if int(mask_real_count) == int(bundle.n_real):
        return
    logger.warning(
        "X_1* cache [%s]: mask real count %d != inventory n_all %d",
        target_name,
        int(mask_real_count),
        int(bundle.n_real),
    )


__all__ = [
    "CacheTopologyBundle",
    "boltz_prep_processed_dir",
    "load_cache_topology_bundle",
    "warn_if_mask_real_count_mismatch",
]
