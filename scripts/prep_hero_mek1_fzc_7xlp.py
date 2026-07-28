#!/usr/bin/env python3
"""Prepare hero MEK1/FZC (7XLP) Boltz caches and native reference structures."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from boltz.data.types import StructureV2

REPO_ROOT = Path(__file__).resolve().parents[1]
BOLTZ_YAML = REPO_ROOT / "data/boltz_yamls/hero/mek1_fzc_7xlp.yaml"
HERO_CAMPAIGN = REPO_ROOT / "data/campaigns/studies/hero_mek1_fzc_7xlp.yaml"
CIF_SOURCE = Path(
    "/scratch/mh7373/cofolding-boltzmann/data/campaigns/tps_diagnostic/reference_structures/7XLP.cif"
)
NATIVE_DIR = REPO_ROOT / "cache/bm_targets/hero"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--skip-boltz-prep",
        action="store_true",
        help="Only symlink basin natives from bound X1 (prep already done)",
    )
    parser.add_argument(
        "--use-msa-server",
        action="store_true",
        help=(
            "Fetch protein MSA from ColabFold api.colabfold.com during Boltz prep. "
            "Prefer scripts/fetch_hero_mek1_msa_server.py for a one-shot cached .a3m."
        ),
    )
    return parser.parse_args()


def _ensure_stub_msa(yaml_path: Path) -> None:
    """Write query-only stub only when no real MSA file exists (legacy fallback)."""
    with yaml_path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    protein = data["sequences"][0]["protein"]
    msa_key = protein.get("msa")
    if msa_key in (None, "", 0):
        return
    msa_path = REPO_ROOT / protein["msa"]
    if msa_path.is_file():
        n_lines = sum(1 for _ in msa_path.open(encoding="utf-8", errors="replace"))
        if n_lines > 10:
            return
    msa_path.parent.mkdir(parents=True, exist_ok=True)
    msa_path.write_text(f">query\n{protein['sequence']}\n", encoding="utf-8")
    print(f"Wrote query-only stub MSA -> {msa_path}")


def _run_prep(device: str, *, use_msa_server: bool) -> int:
    from tps_cofolding.config.yaml_config import load_yaml
    from tps_cofolding.core.inference.boltz_eval_session import build_boltz_eval_session

    if not use_msa_server:
        _ensure_stub_msa(BOLTZ_YAML)
    out_dir = REPO_ROOT / "outputs/hero_prep/mek1_fzc_7xlp"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_yaml(HERO_CAMPAIGN)
    if use_msa_server:
        cfg = dict(cfg)
        cfg["system"] = dict(cfg.get("system") or {})
        cfg["system"]["use_msa_server"] = True
        cfg["system"]["msa_server_url"] = "https://api.colabfold.com"
    session = build_boltz_eval_session(
        HERO_CAMPAIGN,
        out_dir=out_dir,
        device=device,
        boltz_yaml_override=BOLTZ_YAML,
        cfg=cfg,
    )
    _ = session.bundle
    return 0


def _write_bound_native(device: str) -> Path:
    """Write bound native X1* from 7XLP holo deposition (not Boltz prep placeholders)."""
    bound_npz = NATIVE_DIR / "mek1_fzc_7xlp_bound_native_x1.npz"
    holo_cif = REPO_ROOT / "data/external/hero/7XLP.cif"
    if not holo_cif.is_file() and CIF_SOURCE.is_file():
        holo_cif.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(CIF_SOURCE, holo_cif)

    from tps_cofolding.config.yaml_config import load_yaml
    from tps_cofolding.core.inference.boltz_eval_session import build_boltz_eval_session
    from tps_cofolding.data.mdd_build_caches import ensure_mdd_native_x1_cache

    out_dir = REPO_ROOT / "outputs/hero_prep/mek1_fzc_7xlp"
    session = build_boltz_eval_session(
        HERO_CAMPAIGN,
        out_dir=out_dir,
        device=device,
        boltz_yaml_override=BOLTZ_YAML,
        cfg=load_yaml(HERO_CAMPAIGN),
    )
    bundle = session.bundle
    if holo_cif.is_file():
        return ensure_mdd_native_x1_cache(
            name="mek1_fzc_7xlp",
            pdb_path=holo_cif,
            bundle=bundle,
            cache_dir=NATIVE_DIR,
            force_rebuild=True,
        )

    # Fallback: heavy-only prep structure (legacy; pocket CVs will be unreliable).
    prep_struct = (
        REPO_ROOT
        / "cache/boltz_prep/hero/boltz_prep_mek1_fzc_7xlp/processed/structures/mek1_fzc_7xlp.npz"
    )
    alt_struct = REPO_ROOT / "cache/boltz_prep/hero/mek1_fzc_7xlp/processed/structures/mek1_fzc_7xlp.npz"
    struct_path = prep_struct if prep_struct.is_file() else alt_struct
    if not struct_path.is_file():
        raise FileNotFoundError(f"Boltz structure NPZ not found: {struct_path}")

    from tps_cofolding.data.native_targets.bm_target_pdb import save_x1_cache

    structure = StructureV2.load(struct_path).remove_invalid_chains()
    coords = np.asarray(structure.coords["coords"], dtype=np.float64)
    if coords.ndim == 3:
        coords = coords[0]
    n_atoms = int(structure.atoms.shape[0])
    if coords.shape[0] != n_atoms:
        raise ValueError(
            f"Structure coords rows {coords.shape[0]} != topology atoms {n_atoms}"
        )

    x1 = torch.from_numpy(coords).unsqueeze(0)
    atom_mask = torch.ones(n_atoms, dtype=torch.float32)
    save_x1_cache(
        x1,
        atom_mask,
        bound_npz,
        x1_source="boltz_prep_structure",
        target_name="mek1_fzc_7xlp",
    )
    return bound_npz


def _symlink_basin_natives(bound_npz: Path) -> None:
    """Until MD-clustered basin poses exist, alias B1–B3 to bound for pipeline smoke tests."""
    for basin in ("basin_b1", "basin_b2", "basin_b3"):
        target = NATIVE_DIR / f"mek1_fzc_7xlp_{basin}_native_x1.npz"
        if target.exists() or target.is_symlink():
            target.unlink()
        target.symlink_to(bound_npz.resolve())


def main() -> int:
    args = _parse_args()
    if not BOLTZ_YAML.is_file():
        print(f"ERROR: missing Boltz YAML {BOLTZ_YAML}", file=sys.stderr)
        return 1
    if not args.skip_boltz_prep:
        code = _run_prep(args.device, use_msa_server=bool(args.use_msa_server))
        if code != 0:
            return code
    try:
        bound = _write_bound_native(args.device)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    _symlink_basin_natives(bound)
    print(f"Hero prep complete: bound native -> {bound}")
    if CIF_SOURCE.is_file():
        dest = REPO_ROOT / "data/external/hero/7XLP.cif"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copy2(CIF_SOURCE, dest)
            print(f"Copied reference CIF -> {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
