"""TorchMD benchmark catalog: manifest entries + reference trajectory index."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

from tps_cofolding.paths import repo_root as get_repo_root
from tps_cofolding.paths import resolve_repo_path

_DEFAULT_MANIFEST_REL = "data/boltz_yamls/torchmd/manifest.json"
_DEFAULT_YAML_DIR_REL = "data/boltz_yamls/torchmd"
_DEFAULT_TRAJ_ROOT_REL = "data/torchmd_protein_thermodynamics/reference_trajectories"

_TRAJ_NAME_ALIASES: dict[str, tuple[str, ...]] = {
    "chignolin": ("chignolin",),
    "trpcage": ("trpcage", "trp_cage"),
    "bba": ("bba",),
    "ww_domain": ("ww_domain", "wwdomain"),
    "villin": ("villin",),
    "ntl9": ("ntl9",),
    "bbl": ("bbl",),
    "protein_b": ("protein_b", "proteinb"),
    "homeodomain": ("homeodomain",),
    "protein_g": ("protein_g", "proteing"),
    "alpha3d": ("alpha3d", "a3d", "a3D"),
    "lambda_repressor": ("lambda_repressor", "lambda"),
}

__all__ = [
    "TorchmdTarget",
    "TrajectoryRef",
    "build_catalog",
    "find_target",
    "load_manifest",
    "resolve_repo_path",
]


@dataclasses.dataclass(frozen=True)
class TrajectoryRef:
    """One reference MD trajectory file."""

    path: str
    topology: str | None = None


@dataclasses.dataclass
class TorchmdTarget:
    """One TorchMD benchmark protein with Boltz YAML and reference trajectories."""

    name: str
    pdb_id: str
    yaml_path: str
    trajectories: list[TrajectoryRef] = dataclasses.field(default_factory=list)


def _rel(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def load_manifest(
    *,
    manifest_path: Path | str | None = None,
    root: Path | None = None,
) -> list[dict[str, Any]]:
    """Load ``manifest.json`` entries (``name``, ``pdb``, ``yaml``, …)."""
    base = root if root is not None else get_repo_root()
    path = (
        Path(manifest_path)
        if manifest_path is not None
        else base / _DEFAULT_MANIFEST_REL
    )
    if not path.is_file():
        raise FileNotFoundError(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"expected manifest list in {path}")
    return data


def _topology_for_target(
    pdb_id: str,
    yaml_rel: str,
    *,
    root: Path,
) -> str:
    """Prefer RCSB PDB under ``data/boltz_yamls/torchmd``, else Boltz YAML path."""
    yaml_dir = root / _DEFAULT_YAML_DIR_REL
    pdb_candidates = (
        yaml_dir / f"{pdb_id.upper()}.pdb",
        yaml_dir / f"{pdb_id.lower()}.pdb",
        root / "cache" / "bm_targets" / "pdb" / f"{pdb_id.upper()}.pdb",
    )
    for candidate in pdb_candidates:
        if candidate.is_file():
            return _rel(candidate, root)
    return _rel(yaml_dir / yaml_rel, root)


def _traj_search_roots(traj_root: Path) -> list[Path]:
    roots: list[Path] = []
    for candidate in (
        traj_root,
        traj_root / "reference_md",
        traj_root.parent / "reference_md",
        traj_root.parent / "reference_trajectories",
    ):
        if candidate.is_dir() and candidate not in roots:
            roots.append(candidate)
    return roots


def _path_matches_alias(path: Path, aliases: tuple[str, ...]) -> bool:
    norm = str(path).lower().replace("_", "")
    return any(alias.lower().replace("_", "") in norm for alias in aliases)


def _resolve_trajectory_topology(
    traj_path: Path,
    default_topology: str,
    *,
    root: Path,
) -> str:
    """Prefer co-located PSF/PDB/GRO, else catalog default topology."""
    for ext in (".psf", ".pdb", ".gro"):
        matches = sorted(traj_path.parent.glob(f"*{ext}"))
        if matches:
            return _rel(matches[0], root)
    parent = traj_path.parent.parent
    for ext in (".psf", ".pdb", ".gro"):
        matches = sorted(parent.glob(f"*{ext}"))
        if matches:
            return _rel(matches[0], root)
    return default_topology


def _scan_trajectories(
    name: str,
    traj_root: Path,
    default_topology: str,
    *,
    root: Path,
) -> list[TrajectoryRef]:
    aliases = _TRAJ_NAME_ALIASES.get(name, (name,))
    trajs: list[TrajectoryRef] = []
    seen: set[str] = set()

    for base in _traj_search_roots(traj_root):
        for alias in aliases:
            for subdir in (
                alias,
                f"{alias}_trajectories",
                f"{alias.replace('_', '')}_trajectories",
            ):
                candidate = base / subdir
                if not candidate.is_dir():
                    continue
                for pattern in ("**/*.dcd", "**/*.xtc"):
                    for traj_file in sorted(candidate.glob(pattern)):
                        rel = _rel(traj_file, root)
                        if rel in seen:
                            continue
                        seen.add(rel)
                        top = _resolve_trajectory_topology(
                            traj_file,
                            default_topology,
                            root=root,
                        )
                        trajs.append(TrajectoryRef(path=rel, topology=top))

        for pattern in ("**/*.dcd", "**/*.xtc"):
            for traj_file in sorted(base.glob(pattern)):
                if not _path_matches_alias(traj_file, aliases):
                    continue
                rel = _rel(traj_file, root)
                if rel in seen:
                    continue
                seen.add(rel)
                top = _resolve_trajectory_topology(
                    traj_file,
                    default_topology,
                    root=root,
                )
                trajs.append(TrajectoryRef(path=rel, topology=top))

    return trajs


def build_catalog(
    *,
    manifest_path: Path | str | None = None,
    traj_root: Path | str | None = None,
    repo_root: Path | str | None = None,
) -> list[TorchmdTarget]:
    """Build TorchMD targets from manifest + extracted reference trajectories."""
    root = Path(repo_root) if repo_root is not None else get_repo_root()
    records = load_manifest(manifest_path=manifest_path, root=root)
    traj_base = (
        Path(traj_root)
        if traj_root is not None
        else root / _DEFAULT_TRAJ_ROOT_REL
    )

    targets: list[TorchmdTarget] = []
    for record in records:
        name = str(record["name"])
        pdb_id = str(record["pdb"]).upper()
        yaml_name = str(record.get("yaml") or f"{name}.yaml")
        yaml_rel = f"{_DEFAULT_YAML_DIR_REL}/{yaml_name}"
        topology = _topology_for_target(pdb_id, yaml_name, root=root)
        trajectories = _scan_trajectories(name, traj_base, topology, root=root)
        targets.append(
            TorchmdTarget(
                name=name,
                pdb_id=pdb_id,
                yaml_path=yaml_rel,
                trajectories=trajectories,
            )
        )
    return targets


def find_target(name: str, *, repo_root: Path | str | None = None) -> TorchmdTarget:
    """Look up one catalog target by name."""
    targets = build_catalog(repo_root=repo_root)
    for target in targets:
        if target.name == name:
            return target
    known = ", ".join(sorted(t.name for t in targets))
    raise KeyError(f"unknown TorchMD target {name!r}; known targets include: {known}")
