"""Campaign YAML loading shared by runners and validation tools."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge *overlay* into a copy of *base*."""
    out = deepcopy(base)
    for key, value in overlay.items():
        if (
            key in out
            and isinstance(out[key], dict)
            and isinstance(value, dict)
        ):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


def resolve_recipe_path(recipe: str, *, repo_root: Path | None = None) -> Path:
    """Resolve a recipe name or path under ``data/recipes/``."""
    p = Path(recipe).expanduser()
    if p.is_file():
        return p.resolve()
    root = repo_root or Path.cwd()
    candidate = root / "data" / "recipes" / f"{recipe}.yaml"
    if candidate.is_file():
        return candidate.resolve()
    candidate = root / "data" / "recipes" / recipe
    if candidate.is_file():
        return candidate.resolve()
    raise FileNotFoundError(f"Training recipe not found: {recipe!r}")


def load_recipe_campaign(
    campaign_path: Path,
    *,
    recipe: str | Path | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Load campaign YAML and optionally deep-merge a recipe overlay.

    Merge order: campaign base, then recipe overlay (recipe wins on conflicts).
    """
    cfg = load_yaml(campaign_path)
    if recipe is None:
        return cfg
    recipe_path = (
        Path(recipe).expanduser().resolve()
        if Path(recipe).is_file()
        else resolve_recipe_path(str(recipe), repo_root=repo_root)
    )
    overlay = load_yaml(recipe_path)
    return _deep_merge(cfg, overlay)


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML mapping from *path*."""
    import yaml

    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise TypeError(f"Expected YAML mapping in {path}, got {type(data).__name__}")
    return data


def parse_yaml_bool(value: object, *, default: bool) -> bool:
    """Parse YAML booleans that may arrive as strings."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in ("true", "1", "yes", "on"):
        return True
    if text in ("false", "0", "no", "off"):
        return False
    return default
