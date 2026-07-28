"""Multi-target native structures for bridge-matching pretrain (torchmd pool).

Builds per-protein ``X_1*`` caches from RCSB PDBs mapped to Boltz atom order,
with one :class:`BmTargetEntry` per pool YAML.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from tps_cofolding.io.boltz_npz_export import load_topo
from tps_cofolding.data.native_targets.bm_target_pdb import (
    load_manifest_clean_ops_map,
    load_native_x1_for_bm,
    load_x1_cache,
    save_x1_cache,
)

logger = logging.getLogger(__name__)

RCSB_PDB_URL = "https://files.rcsb.org/download/{pdb_id}.pdb"

VALID_NCK_KEYS = frozenset({
    "s_inputs",
    "s_trunk",
    "s_atom",
    "feats",
    "multiplicity",
    "diffusion_conditioning",
})


@dataclasses.dataclass
class BmTargetEntry:
    """One pool target: native coords + Boltz conditioning for BM steps."""

    name: str
    pdb_id: str
    yaml_path: Path
    pool_index: int
    x1_star: torch.Tensor
    atom_mask: torch.Tensor
    network_condition_kwargs: dict[str, Any]
    energy_fn: Callable[[torch.Tensor], torch.Tensor] | None = None
    force_terms_fn: Callable[[torch.Tensor], dict[str, torch.Tensor]] | None = None
    r_safe_ij: torch.Tensor | None = None
    heavy_atom_mask: torch.Tensor | None = None
    all_atom_topology: Any | None = None
    n_atoms: int = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        mask = self.atom_mask
        if mask.dim() == 3:
            mask = mask.squeeze(-1)
        if mask.shape[0] == 1:
            self.n_atoms = int(mask[0].detach().sum().cpu())
        else:
            self.n_atoms = int(mask.detach().sum(dim=-1).max().cpu())


def resolve_bm_target_cache_path(cache_dir: Path, name: str) -> Path:
    """Return ``{cache_dir}/{name}_native_x1.npz``."""
    return Path(cache_dir) / f"{name}_native_x1.npz"


def download_rcsb_pdb(
    pdb_id: str,
    dest_dir: Path,
    *,
    timeout_s: float = 60.0,
    retries: int = 3,
) -> Path:
    """Download a PDB from RCSB into *dest_dir* and return the local path."""
    pdb_id_norm = str(pdb_id).strip().upper()
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_path = dest_dir / f"{pdb_id_norm}.pdb"
    if out_path.is_file() and out_path.stat().st_size > 0:
        return out_path

    url = RCSB_PDB_URL.format(pdb_id=pdb_id_norm)
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            logger.info("Downloading RCSB PDB %s (attempt %d/%d)...", pdb_id_norm, attempt, retries)
            with urllib.request.urlopen(url, timeout=timeout_s) as response:
                data = response.read()
            if not data:
                raise RuntimeError(f"Empty response from {url}")
            out_path.write_bytes(data)
            logger.info("RCSB PDB saved: %s", out_path)
            return out_path
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(2.0)
    raise RuntimeError(
        f"Failed to download PDB {pdb_id_norm} from RCSB after {retries} attempts: {last_exc}"
    ) from last_exc


def filter_network_condition_kwargs(bundle: Any) -> dict[str, Any]:
    """Extract diffusion conditioning tensors from a Boltz inference bundle."""
    if isinstance(bundle, dict):
        raw = bundle.get("network_kwargs") or {}
    else:
        raw = getattr(bundle, "network_kwargs", None) or {}
    if not isinstance(raw, dict):
        raw = {}
    return {k: v for k, v in raw.items() if k in VALID_NCK_KEYS}


def load_manifest_pdb_map(manifest_path: Path) -> dict[str, str]:
    """Load manifest JSON; return ``name -> pdb_id`` (uppercase)."""
    manifest_path = Path(manifest_path)
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise TypeError(f"manifest must be a JSON list, got {type(entries)!r}")
    out: dict[str, str] = {}
    for row in entries:
        if not isinstance(row, dict):
            continue
        if "name" not in row:
            raise ValueError(
                f"manifest row missing required 'name' key in {manifest_path}: {row!r}"
            )
        name = str(row["name"])
        pdb = row.get("pdb") or row.get("reference_pdb") or name
        out[name] = str(pdb).strip().upper()
    return out


def load_manifest_target_source_map(
    manifest_path: Path,
    *,
    default: str = "auto",
) -> dict[str, str]:
    """Load per-target ``target_source`` overrides from manifest JSON."""
    manifest_path = Path(manifest_path)
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise TypeError(f"manifest must be a JSON list, got {type(entries)!r}")
    out: dict[str, str] = {}
    for row in entries:
        if not isinstance(row, dict):
            continue
        name = row.get("name")
        if not name:
            continue
        src = row.get("target_source")
        if src is not None and str(src).strip():
            out[str(name)] = str(src).strip().lower().replace("-", "_")
    return out


def _resolve_target_source(
    name: str,
    *,
    global_source: str,
    per_target_sources: dict[str, str],
) -> str:
    return per_target_sources.get(name, global_source)


def _target_sources_in_use(
    global_source: str,
    per_target_sources: dict[str, str],
) -> set[str]:
    return {global_source} | set(per_target_sources.values())


def _cache_is_current(version: str | None) -> bool:
    from tps_cofolding.data.native_targets.bm_target_holo import X1_CACHE_VERSION

    return version == X1_CACHE_VERSION


def _native_x1_cache_rebuild_hint(target_name: str, *, pool: str = "pli") -> str:
    if pool == "plinder":
        return (
            f"Rebuild offline: python scripts/build_plinder_bm_caches.py "
            f"--only {target_name} --force-rebuild "
            f"(or lazy build during BM with PLINDER_DATA_ROOT_DIR set)."
        )
    return (
        f"Rebuild offline: python scripts/build_pli_benchmark_bm_caches.py "
        f"--only {target_name} --force-rebuild "
        f"(or scripts/build_bm_torchmd_target_caches.py for torchmd pools)."
    )


def assert_native_x1_cache_aligned(
    *,
    cache_path: Path,
    bundle: Any,
    target_name: str = "",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load native X_1* cache and verify it matches *bundle* atom inventory."""
    from tps_cofolding.data.native_targets.bm_target_holo import X1_CACHE_VERSION

    cache_path = Path(cache_path)
    name = target_name or cache_path.stem.replace("_native_x1", "")
    if not cache_path.is_file():
        raise RuntimeError(
            f"Native X_1* cache missing for {name!r}: {cache_path}. "
            f"{_native_x1_cache_rebuild_hint(name)}"
        )
    x1_cached, mask_cached, cache_version, _provenance = load_x1_cache(cache_path)
    expected_n = int(bundle.atom_mask.shape[-1])
    cached_n = int(mask_cached.shape[-1])
    if cached_n != expected_n:
        raise RuntimeError(
            f"Native X_1* cache {cache_path.name} has {cached_n} padded atoms but "
            f"Boltz bundle expects {expected_n} for {name!r}. "
            f"{_native_x1_cache_rebuild_hint(name)}"
        )
    if not _cache_is_current(cache_version):
        raise RuntimeError(
            f"Native X_1* cache {cache_path.name} has version {cache_version!r} "
            f"(expected {X1_CACHE_VERSION}) for {name!r}. "
            f"{_native_x1_cache_rebuild_hint(name)}"
        )
    n_real_cache = int(mask_cached.reshape(-1).sum().item())
    n_real_bundle = int(bundle.atom_mask.reshape(-1).sum().item())
    if n_real_cache != n_real_bundle:
        raise RuntimeError(
            f"Native X_1* cache {cache_path.name} has {n_real_cache} real atoms but "
            f"Boltz bundle expects {n_real_bundle} for {name!r}. "
            f"{_native_x1_cache_rebuild_hint(name)}"
        )
    # Optional order-strict check via layout sidecar.
    aa_topo = getattr(bundle, "all_atom_topology", None)
    if aa_topo is not None and getattr(aa_topo, "atom_keys", None) is not None:
        from tps_cofolding.backends.atom_layout import (
            layout_fingerprint,
            read_layout_sidecar,
            strict_layout_enabled,
        )

        sidecar = read_layout_sidecar(cache_path)
        actual_fp = layout_fingerprint(aa_topo.atom_keys)
        if sidecar is None:
            msg = (
                f"Native X_1* layout sidecar missing for {cache_path.name} "
                f"(expected fingerprint {actual_fp[:16]}…). "
                "Run scripts/backfill_native_x1_layout.py or rebuild the cache."
            )
            if strict_layout_enabled():
                raise RuntimeError(msg)
            import logging

            logging.getLogger(__name__).warning(msg)
        else:
            expected_fp = str(sidecar.get("fingerprint", ""))
            if expected_fp and expected_fp != actual_fp:
                raise RuntimeError(
                    f"Native X_1* layout fingerprint mismatch for {name!r}: "
                    f"sidecar={expected_fp[:16]}… bundle={actual_fp[:16]}…. "
                    f"{_native_x1_cache_rebuild_hint(name)}"
                )
    return x1_cached, mask_cached


def resolve_pdbfixer_output_path(pdb_dir: Path, pdb_id: str) -> Path:
    """Deprecated: PDBFixer now runs in memory; kept for backward compatibility."""
    return Path(pdb_dir) / f"{str(pdb_id).strip().upper()}_fixed.pdb"


def ensure_native_x1_cache(
    *,
    pdb_path: Path,
    bundle: Any,
    cache_path: Path,
    use_pdbfixer: bool = True,
    target_source: str = "auto",
    force_rebuild: bool = False,
    require_cache: bool = False,
    target_name: str = "",
    clean_ops: dict[str, Any] | None = None,
    torch_amber_artifact: str | Path | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load or build ``(x1_star, atom_mask)`` and persist to *cache_path*."""
    cache_path = Path(cache_path)
    name = target_name or cache_path.stem.replace("_native_x1", "")
    if require_cache:
        return assert_native_x1_cache_aligned(
            cache_path=cache_path,
            bundle=bundle,
            target_name=name,
        )
    if cache_path.is_file() and not force_rebuild:
        x1_cached, mask_cached, cache_version, _provenance = load_x1_cache(cache_path)
        expected_n = int(bundle.atom_mask.shape[-1])
        cached_n = int(mask_cached.shape[-1])
        if cached_n != expected_n:
            logger.warning(
                "X_1* cache %s has %d atoms but bundle expects %d — rebuilding.",
                cache_path.name,
                cached_n,
                expected_n,
            )
        elif not _cache_is_current(cache_version):
            from tps_cofolding.data.native_targets.bm_target_holo import X1_CACHE_VERSION

            logger.warning(
                "X_1* cache %s has version %r (expected %s) — rebuilding.",
                cache_path.name,
                cache_version,
                X1_CACHE_VERSION,
            )
        else:
            n_real_cache = int(mask_cached.reshape(-1).sum().item())
            n_real_bundle = int(bundle.atom_mask.reshape(-1).sum().item())
            if n_real_cache != n_real_bundle:
                logger.warning(
                    "X_1* cache %s has %d real atoms but bundle expects %d — rebuilding.",
                    cache_path.name,
                    n_real_cache,
                    n_real_bundle,
                )
            else:
                return x1_cached, mask_cached

    if bundle.topo_npz is None:
        raise ValueError("bundle.topo_npz is None; cannot map PDB to Boltz atoms.")

    structure, _n_atoms = load_topo(bundle.topo_npz)
    ref_batch = getattr(bundle, "heavy_batch", None) or getattr(bundle, "batch", None)
    aa_topo = getattr(bundle, "all_atom_topology", None)
    if aa_topo is None:
        raise ValueError(
            f"bundle.all_atom_topology is required for native X_1* cache "
            f"({target_name or cache_path.name}); rebuild Boltz bundle with "
            "apply_all_atom_extension."
        )
    x1_star, atom_mask, x1_source, h_provenance = load_native_x1_for_bm(
        bundle=bundle,
        structure=structure,
        atom_mask=bundle.atom_mask,
        pdb_path=pdb_path,
        target_source=target_source,
        use_pdbfixer=use_pdbfixer,
        all_atom_topology=aa_topo,
        target_name=target_name or cache_path.stem.replace("_native_x1", ""),
        clean_ops=clean_ops,
        torch_amber_artifact=torch_amber_artifact,
    )
    from tps_cofolding.data.native_targets.bm_target_pdb import validate_native_x1_structure

    validate_native_x1_structure(
        x1_star,
        atom_mask,
        all_atom_topology=aa_topo,
        target_name=target_name or cache_path.stem.replace("_native_x1", ""),
    )
    save_x1_cache(
        x1_star,
        atom_mask,
        cache_path,
        x1_source=x1_source,
        pdb_id=pdb_path.stem.upper(),
        target_name=target_name or cache_path.stem.replace("_native_x1", ""),
        h_provenance=h_provenance,
        atom_keys=getattr(aa_topo, "atom_keys", None),
    )
    return assert_native_x1_cache_aligned(
        cache_path=cache_path,
        bundle=bundle,
        target_name=name,
    )


def ensure_plinder_native_x1_cache(
    *,
    system_id: str,
    data_root: Path,
    bundle: Any,
    cache_path: Path,
    pdb_id: str = "",
    force_rebuild: bool = False,
    require_cache: bool = False,
    target_name: str = "",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load or build PLINDER holo ``(x1_star, atom_mask)`` from system.cif."""
    from tps_cofolding.data.plinder_native_x1 import load_native_x1_for_plinder

    cache_path = Path(cache_path)
    name = target_name or cache_path.stem.replace("_native_x1", "")
    if require_cache:
        return assert_native_x1_cache_aligned(
            cache_path=cache_path,
            bundle=bundle,
            target_name=name,
        )
    if cache_path.is_file() and not force_rebuild:
        x1_cached, mask_cached, cache_version, _provenance = load_x1_cache(cache_path)
        expected_n = int(bundle.atom_mask.shape[-1])
        cached_n = int(mask_cached.shape[-1])
        if cached_n != expected_n:
            logger.warning(
                "PLINDER X_1* cache %s has %d atoms but bundle expects %d — rebuilding.",
                cache_path.name,
                cached_n,
                expected_n,
            )
        elif not _cache_is_current(cache_version):
            from tps_cofolding.data.native_targets.bm_target_holo import X1_CACHE_VERSION

            logger.warning(
                "PLINDER X_1* cache %s has version %r (expected %s) — rebuilding.",
                cache_path.name,
                cache_version,
                X1_CACHE_VERSION,
            )
        else:
            n_real_cache = int(mask_cached.reshape(-1).sum().item())
            n_real_bundle = int(bundle.atom_mask.reshape(-1).sum().item())
            if n_real_cache != n_real_bundle:
                logger.warning(
                    "PLINDER X_1* cache %s has %d real atoms but bundle expects "
                    "%d — rebuilding.",
                    cache_path.name,
                    n_real_cache,
                    n_real_bundle,
                )
            else:
                return x1_cached, mask_cached

    if data_root is None or not Path(data_root).is_dir():
        raise RuntimeError(
            f"target_source=plinder_holo requires PLINDER_DATA_ROOT_DIR to be set "
            f"for {name!r}, or pre-built X_1* caches at {cache_path}. "
            f"{_native_x1_cache_rebuild_hint(name, pool='plinder')}"
        )

    aa_topo = getattr(bundle, "all_atom_topology", None)
    x1_star, atom_mask = load_native_x1_for_plinder(
        system_id=system_id,
        data_root=Path(data_root),
        bundle=bundle,
    )
    if aa_topo is not None:
        from tps_cofolding.data.native_targets.bm_target_pdb import validate_native_x1_structure

        validate_native_x1_structure(
            x1_star,
            atom_mask,
            all_atom_topology=aa_topo,
            target_name=name,
        )
    from tps_cofolding.data.native_targets.h_placement_provenance import provenance_for_structure_backend

    save_x1_cache(
        x1_star,
        atom_mask,
        cache_path,
        x1_source="plinder_cif",
        pdb_id=pdb_id or name[:4].upper(),
        target_name=name,
        h_provenance=provenance_for_structure_backend("plinder_cif"),
    )
    return assert_native_x1_cache_aligned(
        cache_path=cache_path,
        bundle=bundle,
        target_name=name,
    )


def build_bm_target_pool_from_manifest(
    manifest_path: Path,
    pool_yaml_paths: list[Path],
    bundle_summoner: Callable[[Path], Any],
    *,
    cache_dir: Path,
    pdb_dir: Path,
    device: torch.device | None = None,
    pool_weights: list[float] | None = None,
    use_pdbfixer: bool = True,
    target_source: str = "auto",
    force_rebuild: bool = False,
    require_cache: bool = False,
    torch_amber_artifact: str | Path | None = None,
) -> tuple[list[BmTargetEntry], list[float]]:
    """Build one :class:`BmTargetEntry` per resolved pool YAML.

    Parameters
    ----------
    manifest_path:
        JSON manifest with ``name`` and ``pdb`` fields (torchmd ``manifest.json``).
    pool_yaml_paths:
        Resolved Boltz YAML paths (primary first, deduped).
    bundle_summoner:
        Callable ``yaml_path -> BoltzInferenceBundle``.
    cache_dir:
        Directory for ``{name}_native_x1.npz`` caches.
    pdb_dir:
        Directory for downloaded RCSB ``{PDB_ID}.pdb`` files.
    device:
        If set, move ``x1_star``, ``atom_mask``, and NCK tensors to this device.
    pool_weights:
        Optional per-target weights (same length as pool); normalized on return.

    Returns
    -------
    targets, normalized_weights
    """
    pdb_by_name = load_manifest_pdb_map(manifest_path)
    target_source_by_name = load_manifest_target_source_map(
        manifest_path,
        default=target_source,
    )
    clean_ops_by_name = load_manifest_clean_ops_map(manifest_path)
    cache_dir = Path(cache_dir)
    pdb_dir = Path(pdb_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    pdb_dir.mkdir(parents=True, exist_ok=True)

    # Protenix bioassembly source: load coordinates from pkl.gz instead of RCSB
    protenix_data_root: Path | None = None
    sources_in_use = _target_sources_in_use(target_source, target_source_by_name)
    if "protenix_bioassembly" in sources_in_use:
        import os as _os  # noqa: PLC0415
        _env = _os.environ.get("PROTENIX_DATA_ROOT_DIR")
        if _env:
            protenix_data_root = Path(_env)

    # PLINDER holo source: load coordinates from system.cif instead of RCSB
    plinder_data_root: Path | None = None
    if "plinder_holo" in sources_in_use:
        import os as _os  # noqa: PLC0415
        _env = _os.environ.get("PLINDER_DATA_ROOT_DIR")
        if _env:
            plinder_data_root = Path(_env)

    targets: list[BmTargetEntry] = []
    for idx, yaml_path in enumerate(pool_yaml_paths):
        yaml_path = Path(yaml_path).resolve()
        name = yaml_path.stem
        pdb_id = pdb_by_name.get(name)
        if pdb_id is None:
            raise KeyError(
                f"No PDB id for target {name!r} in manifest {manifest_path}. "
                f"Known names: {sorted(pdb_by_name)}"
            )

        bundle = bundle_summoner(yaml_path)
        cache_path = resolve_bm_target_cache_path(cache_dir, name)
        entry_source = _resolve_target_source(
            name,
            global_source=target_source,
            per_target_sources=target_source_by_name,
        )

        if entry_source == "protenix_bioassembly":
            # Skip RCSB download; use Protenix pre-filtered bioassembly coordinates.
            use_cache = cache_path.is_file() and not force_rebuild
            if use_cache:
                x1_star, atom_mask, cache_version, _provenance = load_x1_cache(cache_path)
                if not _cache_is_current(cache_version):
                    use_cache = False
            if not use_cache:
                if protenix_data_root is None:
                    raise RuntimeError(
                        "target_source=protenix_bioassembly requires PROTENIX_DATA_ROOT_DIR "
                        "to be set, or pre-built X_1* caches at target_cache_dir. "
                        "Run scripts/build_protenix_bm_caches.py first."
                    )
                from tps_cofolding.data.protenix_native_x1 import (  # noqa: PLC0415
                    load_bioassembly_for_pdb,
                    load_native_x1_from_bioassembly,
                )
                bio = load_bioassembly_for_pdb(protenix_data_root, pdb_id)
                if bio is None:
                    raise FileNotFoundError(
                        f"Protenix bioassembly not found for {pdb_id} "
                        f"in {protenix_data_root / 'mmcif_bioassembly'}."
                    )
                x1_star, atom_mask = load_native_x1_from_bioassembly(bio, bundle)
                from tps_cofolding.data.native_targets.h_placement_provenance import (
                    provenance_for_structure_backend,
                )

                save_x1_cache(
                    x1_star,
                    atom_mask,
                    cache_path,
                    x1_source="protenix_bioassembly",
                    pdb_id=pdb_id,
                    target_name=name,
                    h_provenance=provenance_for_structure_backend("protenix_bioassembly"),
                )
        elif entry_source == "plinder_holo":
            x1_star, atom_mask = ensure_plinder_native_x1_cache(
                system_id=name,
                data_root=plinder_data_root or Path("."),
                bundle=bundle,
                cache_path=cache_path,
                pdb_id=pdb_id,
                force_rebuild=force_rebuild,
                require_cache=require_cache,
                target_name=name,
            )
        else:
            if require_cache:
                x1_star, atom_mask = assert_native_x1_cache_aligned(
                    cache_path=cache_path,
                    bundle=bundle,
                    target_name=name,
                )
            else:
                pdb_path = download_rcsb_pdb(pdb_id, pdb_dir)
                x1_star, atom_mask = ensure_native_x1_cache(
                    pdb_path=pdb_path,
                    bundle=bundle,
                    cache_path=cache_path,
                    use_pdbfixer=use_pdbfixer,
                    target_source=entry_source,
                    force_rebuild=force_rebuild,
                    require_cache=require_cache,
                    target_name=name,
                    clean_ops=clean_ops_by_name.get(name),
                    torch_amber_artifact=torch_amber_artifact,
                )

        heavy_atom_mask = getattr(bundle, "heavy_atom_mask", None)
        aa_topo = getattr(bundle, "all_atom_topology", None)

        nck = filter_network_condition_kwargs(bundle)
        if device is not None:
            x1_star = x1_star.to(device, non_blocking=True)
            atom_mask = atom_mask.to(device, non_blocking=True)
            if heavy_atom_mask is not None:
                heavy_atom_mask = heavy_atom_mask.to(device, non_blocking=True)
            nck = {
                k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                for k, v in nck.items()
            }

        targets.append(
            BmTargetEntry(
                name=name,
                pdb_id=pdb_id,
                yaml_path=yaml_path,
                pool_index=idx,
                x1_star=x1_star,
                atom_mask=atom_mask,
                network_condition_kwargs=nck,
                heavy_atom_mask=heavy_atom_mask,
                all_atom_topology=aa_topo,
            )
        )
        n_h = 0 if aa_topo is None else aa_topo.n_h
        logger.info(
            "BM target pool[%d]: %s (PDB %s, x1 %s, mask %s, n_h=%d)",
            idx,
            name,
            pdb_id,
            tuple(x1_star.shape),
            tuple(atom_mask.shape),
            n_h,
        )

    n = len(targets)
    if n == 0:
        raise ValueError("BM target pool is empty: no YAML paths resolved.")
    if pool_weights is None:
        w = [1.0 / n] * n
    else:
        if len(pool_weights) != n:
            raise ValueError(
                f"pool_weights length {len(pool_weights)} != n_targets {n}"
            )
        total = sum(pool_weights)
        if total <= 0:
            raise ValueError("pool_weights must sum to a positive value")
        w = [float(x) / total for x in pool_weights]

    return targets, w


class LazyBmTargetRegistry:
    """On-demand BM target builder for large pools (e.g. full PLINDER corpus).

    Unlike :func:`build_bm_target_pool_from_manifest` which constructs all
    targets at startup, this registry builds each :class:`BmTargetEntry` on
    first access and caches it in memory.  This keeps startup latency O(1) and
    avoids running ``process_inputs`` for every pool member before training begins.

    Parameters
    ----------
    manifest_path:
        JSON manifest with ``name`` and ``pdb`` fields.
    pool_yaml_paths:
        Ordered list of resolved Boltz YAML paths (primary first).
    bundle_summoner:
        Callable ``yaml_path → BoltzInferenceBundle``.
    cache_dir:
        Directory for ``{name}_native_x1.npz`` files.
    pdb_dir:
        Directory for downloaded RCSB ``{PDB_ID}.pdb`` files.
    device, pool_weights, use_pdbfixer, target_source, force_rebuild:
        Forwarded to the underlying build helpers (same semantics as
        :func:`build_bm_target_pool_from_manifest`).
    """

    def __init__(
        self,
        manifest_path: Path,
        pool_yaml_paths: list[Path],
        bundle_summoner: Callable[[Path], Any],
        *,
        cache_dir: Path,
        pdb_dir: Path,
        device: torch.device | None = None,
        pool_weights: list[float] | None = None,
        use_pdbfixer: bool = True,
        target_source: str = "auto",
        force_rebuild: bool = False,
        require_cache: bool = False,
        torch_amber_artifact: str | Path | None = None,
    ) -> None:
        self._manifest_path = Path(manifest_path)
        self._yaml_paths = list(pool_yaml_paths)
        self._bundle_summoner = bundle_summoner
        self._cache_dir = Path(cache_dir)
        self._pdb_dir = Path(pdb_dir)
        self._device = device
        self._use_pdbfixer = use_pdbfixer
        self._target_source = target_source
        self._force_rebuild = force_rebuild
        self._require_cache = require_cache
        self._torch_amber_artifact = torch_amber_artifact

        n = len(self._yaml_paths)
        if n == 0:
            raise ValueError("BM target pool is empty: no YAML paths resolved.")
        if pool_weights is None:
            total = float(n)
            self.normalized_weights = [1.0 / total] * n
        else:
            if len(pool_weights) != n:
                raise ValueError(
                    f"pool_weights length {len(pool_weights)} != n_targets {n}"
                )
            s = sum(pool_weights)
            if s <= 0:
                raise ValueError("pool_weights must sum to a positive value")
            self.normalized_weights = [float(w) / s for w in pool_weights]

        self._pdb_by_name = load_manifest_pdb_map(self._manifest_path)
        self._target_source_by_name = load_manifest_target_source_map(
            self._manifest_path,
            default=target_source,
        )
        self._clean_ops_by_name = load_manifest_clean_ops_map(self._manifest_path)
        self._cache: dict[int, BmTargetEntry] = {}

        # Environment roots for lazy plinder/protenix source builds.
        import os as _os  # noqa: PLC0415
        sources_in_use = _target_sources_in_use(
            target_source,
            self._target_source_by_name,
        )
        self._plinder_data_root: Path | None = None
        if "plinder_holo" in sources_in_use:
            _env = _os.environ.get("PLINDER_DATA_ROOT_DIR")
            if _env:
                self._plinder_data_root = Path(_env)
        self._protenix_data_root: Path | None = None
        if "protenix_bioassembly" in sources_in_use:
            _env = _os.environ.get("PROTENIX_DATA_ROOT_DIR")
            if _env:
                self._protenix_data_root = Path(_env)

        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._pdb_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self) -> int:
        return len(self._yaml_paths)

    def __getitem__(self, idx: int) -> "BmTargetEntry":
        return self.get(idx)

    def get(self, idx: int) -> "BmTargetEntry":
        """Return the :class:`BmTargetEntry` for pool index ``idx``, building it lazily."""
        if idx in self._cache:
            return self._cache[idx]

        yaml_path = Path(self._yaml_paths[idx]).resolve()
        name = yaml_path.stem
        pdb_id = self._pdb_by_name.get(name)
        if pdb_id is None:
            raise KeyError(
                f"No PDB id for target {name!r} in manifest {self._manifest_path}."
            )

        bundle = self._bundle_summoner(yaml_path)
        cache_path = resolve_bm_target_cache_path(self._cache_dir, name)
        entry_source = _resolve_target_source(
            name,
            global_source=self._target_source,
            per_target_sources=self._target_source_by_name,
        )

        if entry_source == "plinder_holo":
            x1_star, atom_mask = ensure_plinder_native_x1_cache(
                system_id=name,
                data_root=self._plinder_data_root or Path("."),
                bundle=bundle,
                cache_path=cache_path,
                pdb_id=pdb_id,
                force_rebuild=self._force_rebuild,
                require_cache=self._require_cache,
                target_name=name,
            )
        elif entry_source == "protenix_bioassembly":
            use_cache = cache_path.is_file() and not self._force_rebuild
            if use_cache:
                x1_star, atom_mask, cache_version, _provenance = load_x1_cache(cache_path)
                if not _cache_is_current(cache_version):
                    use_cache = False
            if not use_cache:
                if self._protenix_data_root is None:
                    raise RuntimeError(
                        "target_source=protenix_bioassembly requires PROTENIX_DATA_ROOT_DIR "
                        "or pre-built X_1* caches."
                    )
                from tps_cofolding.data.protenix_native_x1 import (  # noqa: PLC0415
                    load_bioassembly_for_pdb,
                    load_native_x1_from_bioassembly,
                )
                bio = load_bioassembly_for_pdb(self._protenix_data_root, pdb_id)
                if bio is None:
                    raise FileNotFoundError(
                        f"Protenix bioassembly not found for {pdb_id}."
                    )
                x1_star, atom_mask = load_native_x1_from_bioassembly(bio, bundle)
                from tps_cofolding.data.native_targets.h_placement_provenance import (
                    provenance_for_structure_backend,
                )

                save_x1_cache(
                    x1_star,
                    atom_mask,
                    cache_path,
                    x1_source="protenix_bioassembly",
                    pdb_id=pdb_id,
                    target_name=name,
                    h_provenance=provenance_for_structure_backend("protenix_bioassembly"),
                )
        else:
            if self._require_cache:
                x1_star, atom_mask = assert_native_x1_cache_aligned(
                    cache_path=cache_path,
                    bundle=bundle,
                    target_name=name,
                )
            else:
                pdb_path = download_rcsb_pdb(pdb_id, self._pdb_dir)
                x1_star, atom_mask = ensure_native_x1_cache(
                    pdb_path=pdb_path,
                    bundle=bundle,
                    cache_path=cache_path,
                    use_pdbfixer=self._use_pdbfixer,
                    target_source=entry_source,
                    force_rebuild=self._force_rebuild,
                    require_cache=self._require_cache,
                    target_name=name,
                    clean_ops=self._clean_ops_by_name.get(name),
                    torch_amber_artifact=self._torch_amber_artifact,
                )

        heavy_atom_mask = getattr(bundle, "heavy_atom_mask", None)
        aa_topo = getattr(bundle, "all_atom_topology", None)
        nck = filter_network_condition_kwargs(bundle)

        dev = self._device
        if dev is not None:
            x1_star = x1_star.to(dev, non_blocking=True)
            atom_mask = atom_mask.to(dev, non_blocking=True)
            if heavy_atom_mask is not None:
                heavy_atom_mask = heavy_atom_mask.to(dev, non_blocking=True)
            nck = {
                k: (v.to(dev, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                for k, v in nck.items()
            }

        entry = BmTargetEntry(
            name=name,
            pdb_id=pdb_id,
            yaml_path=yaml_path,
            pool_index=idx,
            x1_star=x1_star,
            atom_mask=atom_mask,
            network_condition_kwargs=nck,
            heavy_atom_mask=heavy_atom_mask,
            all_atom_topology=aa_topo,
        )
        self._cache[idx] = entry
        logger.info(
            "LazyBmTargetRegistry[%d]: built %s (PDB %s, x1 %s)",
            idx, name, pdb_id, tuple(x1_star.shape),
        )
        return entry

    def evict(self, idx: int) -> None:
        """Remove entry ``idx`` from the in-memory cache (free GPU tensors)."""
        self._cache.pop(idx, None)

    def cached_indices(self) -> list[int]:
        """Return indices currently held in memory."""
        return list(self._cache.keys())


__all__ = [
    "BmTargetEntry",
    "LazyBmTargetRegistry",
    "VALID_NCK_KEYS",
    "assert_native_x1_cache_aligned",
    "build_bm_target_pool_from_manifest",
    "download_rcsb_pdb",
    "ensure_native_x1_cache",
    "ensure_plinder_native_x1_cache",
    "filter_network_condition_kwargs",
    "load_manifest_pdb_map",
    "load_manifest_target_source_map",
    "resolve_bm_target_cache_path",
    "resolve_pdbfixer_output_path",
]
