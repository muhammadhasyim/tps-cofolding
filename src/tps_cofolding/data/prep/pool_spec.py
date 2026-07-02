"""Pool descriptor for source-agnostic prep pipelines."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml as _yaml

from tps_cofolding.data.prep.prep_common import REPO_ROOT, resolve_path

StructureBackend = Literal[
    "rcsb_pdb", "local_pdb", "mdd_holo", "protenix_bioassembly", "plinder_cif"
]
MsaBackend = Literal["colabfold", "protenix_lookup", "none"]
PresetName = Literal["torchmd", "protenix", "plinder", "gb99dms", "mdd", "custom"]

PRESET_NAMES: tuple[str, ...] = ("torchmd", "protenix", "plinder", "gb99dms", "mdd")


@dataclass
class PoolSpec:
    """Describes one training pool's on-disk layout and prep backends."""

    name: str
    manifest_path: Path
    yaml_dir: Path
    prep_root: Path
    x1_dir: Path
    msa_cache_root: Path
    structure_backend: StructureBackend
    msa_backend: MsaBackend
    data_root: Path | None = None
    pdb_dir: Path | None = None
    amber_artifact_dir: Path | None = None
    boltz_all_atom: bool = False
    use_pdbfixer: bool = True
    target_source: str = "auto"
    preset: str | None = None

    def yaml_path_for(self, record: dict[str, Any]) -> Path:
        yaml_name = record.get("yaml")
        if yaml_name is not None:
            return self.yaml_dir / str(yaml_name)
        name = record.get("name")
        if not name:
            raise ValueError("manifest record requires 'name' or 'yaml'")
        return self.yaml_dir / f"{name}.yaml"

    def boltz_prep_dir_for(self, name: str) -> Path:
        return self.prep_root / f"boltz_prep_{name}"

    def x1_cache_path_for(self, name: str) -> Path:
        return self.x1_dir / f"{name}_native_x1.npz"

    def amber_artifact_path_for(self, name: str) -> Path | None:
        if self.amber_artifact_dir is None:
            return None
        return self.amber_artifact_dir / f"{name}.pt"


def _pool_yaml_path(pool_dir: Path) -> Path:
    return Path(pool_dir) / "pool.yaml"


def load_pool_spec(pool_dir: Path) -> PoolSpec:
    """Load ``pool.yaml`` from *pool_dir*."""
    path = _pool_yaml_path(pool_dir)
    if not path.is_file():
        raise FileNotFoundError(f"pool.yaml not found in {pool_dir}")
    raw = _yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = Path(pool_dir).resolve()

    def _p(key: str, default: str | None = None) -> Path:
        val = raw.get(key, default)
        if val is None:
            raise ValueError(f"pool.yaml missing required key {key!r}")
        p = Path(str(val))
        return p if p.is_absolute() else (base / p).resolve()

    data_root = raw.get("data_root")
    pdb_dir = raw.get("pdb_dir")
    amber_dir = raw.get("amber_artifact_dir")
    return PoolSpec(
        name=str(raw.get("name", base.name)),
        manifest_path=_p("manifest", "manifest.json"),
        yaml_dir=_p("yaml_dir", "yamls"),
        prep_root=_p("prep_root", "boltz_prep"),
        x1_dir=_p("x1_dir", "native_x1"),
        msa_cache_root=_p("msa_cache_root", "msa"),
        structure_backend=str(raw.get("structure_backend", "rcsb_pdb")),
        msa_backend=str(raw.get("msa_backend", "colabfold")),
        data_root=(
            resolve_path(str(data_root), base=base)
            if data_root is not None
            else None
        ),
        pdb_dir=(
            resolve_path(str(pdb_dir), base=base)
            if pdb_dir is not None
            else None
        ),
        amber_artifact_dir=(
            resolve_path(str(amber_dir), base=base)
            if amber_dir is not None
            else None
        ),
        boltz_all_atom=bool(raw.get("boltz_all_atom", False)),
        use_pdbfixer=bool(raw.get("use_pdbfixer", True)),
        target_source=str(raw.get("target_source", "auto")),
        preset=raw.get("preset"),
    )


def write_pool_yaml(spec: PoolSpec, pool_dir: Path) -> Path:
    """Write a ``pool.yaml`` describing *spec* into *pool_dir*."""
    pool_dir = Path(pool_dir)
    pool_dir.mkdir(parents=True, exist_ok=True)

    def _rel(p: Path | None) -> str | None:
        if p is None:
            return None
        try:
            return str(p.relative_to(pool_dir))
        except ValueError:
            return str(p)

    payload = {
        "name": spec.name,
        "manifest": _rel(spec.manifest_path) or "manifest.json",
        "yaml_dir": _rel(spec.yaml_dir) or "yamls",
        "prep_root": _rel(spec.prep_root) or "boltz_prep",
        "x1_dir": _rel(spec.x1_dir) or "native_x1",
        "msa_cache_root": _rel(spec.msa_cache_root) or "msa",
        "structure_backend": spec.structure_backend,
        "msa_backend": spec.msa_backend,
        "boltz_all_atom": spec.boltz_all_atom,
        "use_pdbfixer": spec.use_pdbfixer,
        "target_source": spec.target_source,
    }
    if spec.data_root is not None:
        payload["data_root"] = _rel(spec.data_root)
    if spec.pdb_dir is not None:
        payload["pdb_dir"] = _rel(spec.pdb_dir)
    if spec.amber_artifact_dir is not None:
        payload["amber_artifact_dir"] = _rel(spec.amber_artifact_dir)
    if spec.preset is not None:
        payload["preset"] = spec.preset

    out = _pool_yaml_path(pool_dir)
    out.write_text(_yaml.dump(payload, sort_keys=False), encoding="utf-8")
    return out


def preset_pool_spec(name: str, *, repo_root: Path | None = None) -> PoolSpec:
    """Return the canonical ``PoolSpec`` for a built-in corpus preset."""
    root = repo_root if repo_root is not None else REPO_ROOT
    preset = name.strip().lower()
    if preset == "torchmd":
        return PoolSpec(
            name="torchmd",
            manifest_path=root / "data/boltz_yamls/torchmd/manifest.json",
            yaml_dir=root / "data/boltz_yamls/torchmd",
            prep_root=root / "outputs/bm_pretrain/torchmd_shared_boltz_prep",
            x1_dir=root / "cache/bm_targets/torchmd_all_atom",
            msa_cache_root=root / "cache/msa/torchmd",
            pdb_dir=root / "cache/bm_targets/pdb",
            structure_backend="rcsb_pdb",
            msa_backend="colabfold",
            use_pdbfixer=True,
            target_source="rcsb_pdb",
            preset="torchmd",
        )
    if preset == "protenix":
        data_root = Path(
            os.environ.get(
                "PROTENIX_DATA_ROOT_DIR",
                str(Path.home() / "protenix" / "release_data"),
            )
        )
        return PoolSpec(
            name="protenix",
            manifest_path=root / "data/boltz_yamls/protenix/manifest.json",
            yaml_dir=root / "data/boltz_yamls/protenix",
            prep_root=root / "cache/boltz_prep/protenix",
            x1_dir=root / "cache/bm_targets/protenix",
            msa_cache_root=root / "cache/msa/protenix",
            data_root=data_root,
            structure_backend="protenix_bioassembly",
            msa_backend="protenix_lookup",
            use_pdbfixer=False,
            target_source="protenix_bioassembly",
            preset="protenix",
        )
    if preset == "plinder":
        data_root = Path(
            os.environ.get(
                "PLINDER_DATA_ROOT_DIR",
                str(Path(os.environ.get("SCRATCH", Path.home())) / "plinder" / "2024-06" / "v2"),
            )
        )
        return PoolSpec(
            name="plinder",
            manifest_path=root / "data/boltz_yamls/plinder/manifest.json",
            yaml_dir=root / "data/boltz_yamls/plinder/train",
            prep_root=root / "cache/boltz_prep/plinder",
            x1_dir=root / "cache/bm_targets/plinder",
            msa_cache_root=root / "cache/msa/plinder",
            data_root=data_root,
            structure_backend="plinder_cif",
            msa_backend="colabfold",
            use_pdbfixer=False,
            target_source="plinder_holo",
            preset="plinder",
        )
    if preset == "gb99dms":
        return PoolSpec(
            name="gb99dms",
            manifest_path=root / "data/boltz_yamls/gb99dms/train/manifest.json",
            yaml_dir=root / "data/boltz_yamls/gb99dms/train",
            prep_root=root / "cache/boltz_prep/gb99dms",
            x1_dir=root / "cache/bm_targets/gb99dms",
            msa_cache_root=root / "cache/msa/gb99dms",
            structure_backend="local_pdb",
            msa_backend="colabfold",
            use_pdbfixer=False,
            target_source="gb99dms_pdb",
            preset="gb99dms",
        )
    if preset == "mdd":
        return PoolSpec(
            name="mdd",
            manifest_path=root / "data/boltz_yamls/mdd/train/manifest.json",
            yaml_dir=root / "data/boltz_yamls/mdd/train",
            prep_root=root / "cache/boltz_prep/mdd",
            x1_dir=root / "cache/bm_targets/mdd",
            msa_cache_root=root / "cache/msa/mdd",
            pdb_dir=root / "cache/bm_targets/mdd_structures",
            structure_backend="mdd_holo",
            msa_backend="colabfold",
            use_pdbfixer=False,
            target_source="mdd_holo",
            preset="mdd",
        )
    raise ValueError(
        f"Unknown preset {name!r}. Choose from: {', '.join(PRESET_NAMES)}"
    )


def pool_spec_from_campaign_yaml(campaign_yaml: Path) -> PoolSpec:
    """Build a ``PoolSpec`` from a bridge-matching campaign YAML (torchmd path)."""
    raw = _yaml.safe_load(campaign_yaml.read_text(encoding="utf-8")) or {}
    sys_cfg = raw.get("system", {})
    bm_cfg = raw.get("bridge_matching", {})
    torch_amber = raw.get("torchmd_amber") or {}

    campaign_dir = campaign_yaml.resolve().parent

    def _resolve(path_str: str) -> Path:
        p = Path(path_str).expanduser()
        if p.is_absolute():
            return p.resolve()
        repo_candidate = (REPO_ROOT / path_str).resolve()
        if repo_candidate.is_file() or repo_candidate.parent.is_dir():
            return repo_candidate
        return (campaign_dir / path_str).resolve()

    manifest = bm_cfg.get("target_manifest")
    if not manifest:
        raise ValueError("bridge_matching.target_manifest is required in campaign YAML")

    amber_dir = torch_amber.get("artifact_dir")
    if amber_dir is None and torch_amber.get("artifact"):
        artifact = Path(str(torch_amber["artifact"]))
        amber_dir = str(artifact.parent)

    yaml_dir_default = str(
        sys_cfg.get("boltz_yaml_dir")
        or bm_cfg.get("yaml_dir")
        or "data/boltz_yamls/torchmd"
    )
    prep_root_default = str(
        sys_cfg.get("boltz_prep_dir", "outputs/bm_pretrain/torchmd_shared_boltz_prep")
    )
    return PoolSpec(
        name=str(sys_cfg.get("name", campaign_yaml.stem)),
        manifest_path=_resolve(str(manifest)),
        yaml_dir=_resolve(yaml_dir_default),
        prep_root=_resolve(prep_root_default),
        x1_dir=_resolve(
            str(bm_cfg.get("target_cache_dir", "cache/bm_targets/torchmd_all_atom"))
        ),
        msa_cache_root=_resolve(
            str(bm_cfg.get("msa_cache_root", "cache/msa/torchmd"))
        ),
        pdb_dir=_resolve(
            str(bm_cfg.get("target_pdb_dir", "cache/bm_targets/pdb"))
        ),
        structure_backend="rcsb_pdb",
        msa_backend="colabfold",
        amber_artifact_dir=(
            _resolve(str(amber_dir)) if amber_dir is not None else None
        ),
        use_pdbfixer=bool(bm_cfg.get("use_pdbfixer", True)),
        target_source=str(bm_cfg.get("target_source", "rcsb_pdb")),
        boltz_all_atom=bool(sys_cfg.get("boltz_all_atom", False)),
        preset="torchmd",
    )


def resolve_pool_spec(
    *,
    preset: str | None = None,
    pool_dir: Path | None = None,
    campaign_yaml: Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> PoolSpec:
    """Resolve a ``PoolSpec`` from preset, pool dir, or campaign YAML."""
    if pool_dir is not None:
        spec = load_pool_spec(pool_dir)
    elif campaign_yaml is not None:
        spec = pool_spec_from_campaign_yaml(campaign_yaml)
    elif preset is not None:
        spec = preset_pool_spec(preset)
    else:
        raise ValueError("One of preset, pool_dir, or campaign_yaml is required")

    if overrides:
        for key, val in overrides.items():
            if not hasattr(spec, key):
                raise ValueError(f"Unknown PoolSpec override {key!r}")
            if val is None:
                continue
            if key.endswith("_path") or key.endswith("_dir") or key.endswith("_root"):
                setattr(spec, key, Path(str(val)))
            else:
                setattr(spec, key, val)
    return spec


__all__ = [
    "PRESET_NAMES",
    "PoolSpec",
    "load_pool_spec",
    "pool_spec_from_campaign_yaml",
    "preset_pool_spec",
    "resolve_pool_spec",
    "write_pool_yaml",
]
