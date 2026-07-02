"""Export MDD protein-ligand Boltz predict YAMLs from catalog targets."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tps_cofolding.data.mdd_catalog import MddTarget


def _write_mdd_yaml(
    *,
    target_name: str,
    n_chains: int,
    n_ligands: int,
    n_res: int,
    chain_sequences: dict[str, str],
    ligands: list[Any],
    out_path: Path,
) -> Path:
    lines = [
        (
            f"# MDD protein-ligand: {target_name} "
            f"({n_chains} protein chain(s), {n_ligands} ligand(s), {n_res} residues)"
        ),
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
    for ligand in ligands:
        lines.extend(
            [
                "  - ligand:",
                f"      id: {ligand.chain_id}",
                f"      ccd: {ligand.ccd}",
            ]
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def export_target_yaml(
    target: MddTarget,
    out_path: Path,
    *,
    repo_root: Path,
) -> Path:
    """Write one MDD Boltz YAML for *target*."""
    return _write_mdd_yaml(
        target_name=target.name,
        n_chains=target.n_chains,
        n_ligands=target.n_ligands,
        n_res=target.n_res,
        chain_sequences=target.chain_sequences,
        ligands=target.ligands,
        out_path=out_path,
    )


def export_targets(
    targets: list[MddTarget],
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
    from tps_cofolding.data.mdd_catalog import build_catalog

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=None)
    args = parser.parse_args(argv)

    repo_root = args.repo_root or Path(__import__("tps_cofolding.paths", fromlist=["repo_root"]).repo_root())
    targets = build_catalog(repo_root=repo_root)
    export_targets(targets, args.out_dir, repo_root=repo_root)
    return 0


__all__ = ["export_target_yaml", "export_targets", "main"]
