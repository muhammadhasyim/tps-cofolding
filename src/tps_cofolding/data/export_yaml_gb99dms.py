"""Export GB99dms Boltz predict YAMLs from catalog targets."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tps_cofolding.data.gb99dms_catalog import Gb99dmsTarget


def _write_gb99dms_yaml(
    *,
    target_name: str,
    reference_pdb: str,
    chain_sequences: dict[str, str],
    out_path: Path,
) -> Path:
    lines = [
        f"# GB99dms target: {target_name}",
        "version: 1",
        "sequences:",
    ]
    for chain_id, sequence in sorted(chain_sequences.items()):
        lines.extend(
            [
                "  - protein:",
                f"      id: {chain_id}",
                f"      sequence: {sequence}",
                "      msa: empty",
            ]
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def export_target_yaml(
    target: Gb99dmsTarget,
    out_path: Path,
    *,
    repo_root: Path,
) -> Path:
    """Write one GB99dms Boltz YAML for *target*."""
    return _write_gb99dms_yaml(
        target_name=target.name,
        reference_pdb=target.reference_pdb or target.name,
        chain_sequences=target.chain_sequences,
        out_path=out_path,
    )


def export_targets(
    targets: list[Gb99dmsTarget],
    out_dir: Path,
    *,
    repo_root: Path,
) -> list[Path]:
    """Write Boltz YAML files for all *targets* into *out_dir*."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for target in targets:
        out_path = out_dir / target.yaml
        written.append(export_target_yaml(target, out_path, repo_root=repo_root))
    return written


def main(argv: list[str] | None = None) -> int:
    from tps_cofolding.data.gb99dms_catalog import build_catalog

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=None)
    args = parser.parse_args(argv)

    repo_root = args.repo_root or Path(__import__("tps_cofolding.paths", fromlist=["repo_root"]).repo_root())
    targets = build_catalog(repo_root=repo_root)
    export_targets(targets, args.out_dir, repo_root=repo_root)
    return 0


__all__ = ["export_target_yaml", "export_targets", "main"]
