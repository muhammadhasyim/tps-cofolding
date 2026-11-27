"""What the CV builders read from a campaign: target, topology file, atom keys."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tps_cofolding.campaign import files as campaign_files
from collections.abc import Sequence
import numpy as np


def _boltz_keys_from_campaign(campaign_cfg: dict[str, Any]) -> list[tuple[str, int, str]] | None:
    """Boltz atom-key inventory for layout remapping.

    Precedence: explicit ``study/system.boltz_atom_keys``, else keys loaded from
    ``study.topo_npz`` (or resolved prep structure). Returns ``None`` only when
    neither source is available.
    """
    study = campaign_cfg.get("study") or {}
    keys = study.get("boltz_atom_keys") or (campaign_cfg.get("system") or {}).get(
        "boltz_atom_keys"
    )
    if keys is not None:
        return [(str(c), int(r), str(a).upper()) for c, r, a in keys]
    try:
        topo_npz = _resolve_topo_npz(campaign_cfg)
    except ValueError:
        return None
    if not topo_npz.is_file():
        return None
    from tps_cofolding.io.all_atom_topology import boltz_atom_keys_from_topo_npz

    try:
        return boltz_atom_keys_from_topo_npz(topo_npz)
    except RuntimeError:
        return None


def _resolve_benchmark(campaign_cfg: dict[str, Any]) -> str:
    system = campaign_cfg.get("system") or {}
    benchmark = str(system.get("benchmark", "mdd")).strip().lower()
    if benchmark in {"trypsin", "trypsin_benzamidine", "benzamidine"}:
        return "trypsin"
    if benchmark in {"chignolin", "torchmd_chignolin"}:
        return "chignolin"
    if benchmark in {"alanine", "ala2", "alanine_dipeptide"}:
        return "alanine"
    return benchmark


def _study_block(campaign_cfg: dict[str, Any]) -> dict[str, Any]:
    study = campaign_cfg.get("study") or {}
    return study if isinstance(study, dict) else {}


def _resolve_target_name(campaign_cfg: dict[str, Any]) -> str:
    system = campaign_cfg.get("system") or {}
    boltz_yaml = system.get("boltz_yaml")
    if boltz_yaml:
        return Path(str(boltz_yaml)).stem
    name = str(campaign_cfg.get("name", "target"))
    for prefix in ("oneopes_", "funnel_metad_", "vmetad_", "opes_explore_"):
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


def _resolve_topo_npz(campaign_cfg: dict[str, Any]) -> Path:
    study = _study_block(campaign_cfg)
    topo_raw = study.get("topo_npz")
    if topo_raw is not None:
        return campaign_files.candidate_path(topo_raw)
    system = campaign_cfg.get("system") or {}
    prep_dir = system.get("boltz_prep_dir")
    boltz_yaml = system.get("boltz_yaml")
    candidates: list[Path] = []
    if prep_dir and boltz_yaml:
        stem = Path(str(boltz_yaml)).stem
        root = campaign_files.candidate_path(prep_dir)
        candidates.extend(
            [
                root / f"boltz_prep_{stem}" / "processed" / "structures" / f"{stem}.npz",
                root / stem / "processed" / "structures" / f"{stem}.npz",
            ],
        )
    for path in candidates:
        if path.is_file():
            return path
    if candidates:
        return candidates[0]
    raise ValueError(
        "Cannot resolve topo_npz: set study.topo_npz or system.boltz_prep_dir + boltz_yaml",
    )


def _native_cache_dir(campaign_cfg: dict[str, Any], *, needed_by: str) -> Path:
    """The folder ``study.native_cache_dir`` of the ``<name>_native_x1.npz`` reference coordinates."""
    raw = _study_block(campaign_cfg).get("native_cache_dir")
    if not raw:
        raise ValueError(
            f"{needed_by} needs study.native_cache_dir: the folder holding the reference coordinates "
            "<name>_native_x1.npz",
        )
    return campaign_files.candidate_path(raw)


def _atom_keys_from_kernel_session(
    session: Any,
    campaign_cfg: dict[str, Any],
) -> list[tuple[str, int, str]]:
    """Resolve ordered atom keys for a session that carries its own key list.

    Prefer key lists whose length matches ``session.n_atoms`` (heavy-atom
    inventories can differ from Boltz topo key counts).
    """
    from tps_cofolding.cvs.chignolin_hbonds import atom_keys_from_boltz_bundle

    n_atoms = getattr(session, "n_atoms", None)
    candidates: list[list[tuple[str, int, str]]] = []
    for attr in ("backend_atom_keys", "boltz_atom_keys"):
        keys = getattr(session, attr, None)
        if keys:
            candidates.append([(str(c), int(r), str(a).upper()) for c, r, a in keys])

    bundle = getattr(session, "bundle", None)
    if bundle is not None:
        try:
            candidates.append(atom_keys_from_boltz_bundle(bundle))
        except ValueError:
            pass

    campaign_keys = _boltz_keys_from_campaign(campaign_cfg)
    if campaign_keys:
        candidates.append(campaign_keys)

    if n_atoms is not None:
        for keys in candidates:
            if len(keys) == int(n_atoms):
                return keys
    if candidates:
        return candidates[0]
    raise ValueError(
        "chignolin CV build could not resolve atom keys from session "
        "(boltz_atom_keys/backend_atom_keys/bundle) or campaign topo_npz"
    )


def _live_atom_count(kernel_context: dict[str, Any] | None) -> int | None:
    """Return padded live atom count from the session, if available."""
    if kernel_context is None:
        return None
    session = kernel_context.get("session")
    if session is None:
        return None
    for attr in ("n_atoms",):
        n = getattr(session, attr, None)
        if n is not None:
            return int(n)
    bundle = getattr(session, "bundle", None)
    if bundle is not None:
        atom_mask = getattr(bundle, "atom_mask", None)
        if atom_mask is not None:
            return int(atom_mask.shape[-1])
        n = getattr(bundle, "n_atoms", None)
        if n is not None:
            return int(n)
    return None


def ca_indices_from_atom_keys(
    atom_keys: Sequence[tuple[str, int, str]],
) -> np.ndarray:
    """Return atom indices for Cα atoms in ``AllAtomTopology.atom_keys`` order."""
    idx = [i for i, key in enumerate(atom_keys) if len(key) >= 3 and key[2] == "CA"]
    return np.asarray(idx, dtype=np.int64)
