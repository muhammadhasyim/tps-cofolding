#!/usr/bin/env python3
"""IID OF3p + TM_0287v2 ConforNet samples → apo/holo RMSD 2-plane FES.

Uses the wired ``of3p_confornet_tm0287v2`` path (full W,b affine on pair
channel ``z`` before the Pairformer). Default budget is 200 diffusion steps
and 3 recycles. Queries should list ``main_msa_file_paths`` from
``scripts/prep_confornet_transfer_ladder_of3p_msa.py``. Writes
``rmsd_by_state.npy`` per rung and a five-panel FES.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

import numpy as np

from tps_cofolding.backends.cache_paths import default_of3p_checkpoint
from tps_cofolding.backends.of3p.kernel import OF3pKernel
from tps_cofolding.backends.of3p.session import build_of3p_session
from tps_cofolding.config.model_registry import require_ready_model
from tps_cofolding.evaluation.confornet_transfer_ladder import (
    estimate_rmsd_plane_fes,
    load_ladder,
    plot_ladder_fes_grid,
    score_ladder,
    write_rmsd_plane_fes,
)
from tps_cofolding.evaluation.suite.usalign import kabsch_rmsd, resolve_usalign_binary
from tps_cofolding.paths import repo_root
from tps_cofolding.utils.random_seeds import seed_all

logger = logging.getLogger(__name__)

ASSETS_CANDIDATES = (
    Path("third_party/confornets"),
    Path("/scratch/mh7373/tps-cofolding/third_party/confornets"),
)


def _assets_root(root: Path) -> Path:
    for rel in ASSETS_CANDIDATES:
        cand = rel if rel.is_absolute() else (root / rel)
        if (cand / "assets").is_dir():
            return cand
    raise FileNotFoundError("third_party/confornets/assets not found")


def _resolve_existing(root: Path, rel: str) -> Path:
    candidates = [
        Path(rel) if Path(rel).is_absolute() else (root / rel),
        Path("/scratch/mh7373/tps-cofolding") / rel,
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(rel)


def _usalign_bin() -> Path:
    found = resolve_usalign_binary()
    if found is not None:
        return found
    fallback = Path("/scratch/mh7373/tps-cofolding/third_party/confornets/packages/USalign")
    if fallback.is_file():
        return fallback
    raise FileNotFoundError("USalign binary not found")


def _parse_usalign_rmsd(stdout: str) -> float:
    for line in stdout.splitlines():
        if "Aligned length" in line and "RMSD" in line:
            # Aligned length=  123, RMSD=   2.15, ...
            for part in line.split(","):
                if "RMSD" in part.upper() and "=" in part:
                    return float(part.split("=")[1].split()[0])
        if "RMSD=" in line.replace(" ", ""):
            try:
                return float(line.split("RMSD=")[-1].split()[0].split(",")[0])
            except ValueError:
                continue
    raise ValueError(f"no RMSD in US-align output:\n{stdout[:400]}")


def _usalign_pdb_rmsd(mobile: Path, target: Path) -> float:
    import subprocess

    proc = subprocess.run(
        [str(_usalign_bin()), str(mobile), str(target), "-ter", "0"],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr or proc.stdout or "USalign failed")
    return _parse_usalign_rmsd(proc.stdout)


def _write_ca_pdb(path: Path, coords: np.ndarray) -> None:
    lines = []
    for i, xyz in enumerate(np.asarray(coords), start=1):
        lines.append(
            f"ATOM  {i:5d}  CA  ALA A{i:4d}    "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00           C\n"
        )
    lines.append("END\n")
    path.write_text("".join(lines), encoding="utf-8")


def _ca_coords_from_pdb(path: Path) -> np.ndarray:
    rows: list[list[float]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("ATOM"):
            continue
        if line[12:16].strip() != "CA":
            continue
        rows.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    if not rows:
        raise ValueError(f"no CA atoms in {path}")
    return np.asarray(rows, dtype=np.float64)


def _ca_from_sample(
    coords: np.ndarray,
    atom_keys: list[tuple[str, int, str]],
) -> np.ndarray:
    idx = [i for i, key in enumerate(atom_keys) if str(key[2]).strip().upper() == "CA"]
    if not idx:
        raise ValueError("sample has no CA atoms")
    return np.asarray(coords[idx], dtype=np.float64)


def _rmsd_to_refs(sample_ca: np.ndarray, ref_pdbs: tuple[Path, Path], tmp_dir: Path) -> np.ndarray:
    mob = tmp_dir / "sample_ca.pdb"
    _write_ca_pdb(mob, sample_ca)
    return np.array(
        [_usalign_pdb_rmsd(mob, ref_pdbs[0]), _usalign_pdb_rmsd(mob, ref_pdbs[1])],
        dtype=np.float64,
    )


def _sample_rung(
    *,
    query_json: Path,
    of3p_ckpt: Path,
    confornet_ckpt: Path,
    device: str,
    n_samples: int,
    n_steps: int,
    num_recycles: int,
    batch_cache: Path,
    seed: int,
) -> tuple[np.ndarray, list[tuple[str, int, str]]]:
    batch_cache.mkdir(parents=True, exist_ok=True)
    session = build_of3p_session(
        query_json,
        checkpoint=of3p_ckpt,
        device=device,
        num_sampling_steps=n_steps,
        cfg={
            "confornet_ckpt": str(confornet_ckpt),
            "num_recycles": int(num_recycles),
            "batch_cache_dir": str(batch_cache),
            "use_reverse_sde": True,
        },
    )
    kernel = OF3pKernel(session, n_steps=n_steps)
    keys = list(session.backend_atom_keys or [])
    stacked: list[np.ndarray] = []
    for i in range(n_samples):
        seed_all(int(seed) + i)
        path = kernel.generate_path(batch_size=1, score_scale=1.0)
        terminal = path.terminal
        coord = terminal[0] if terminal.ndim == 3 else terminal.reshape(-1, 3)
        stacked.append(coord.detach().float().cpu().numpy())
        logger.info("  sample %d/%d n_atoms=%d", i + 1, n_samples, int(coord.shape[0]))
    return np.stack(stacked, axis=0).astype(np.float32), keys


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--n-samples", type=int, default=8)
    parser.add_argument("--n-steps", type=int, default=200)
    parser.add_argument("--num-recycles", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20260816)
    parser.add_argument("--rungs", nargs="*", default=None, help="Subset of target_ids")
    parser.add_argument(
        "--wipe-batches",
        action="store_true",
        help="Delete cached OF3p batches so MSA-backed queries are re-featurized",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("outputs/confornet_transfer_ladder/of3p_confornet_tm0287v2"),
    )
    parser.add_argument(
        "--refs-only",
        action="store_true",
        help="Skip sampling; write a two-point FES from the crystal pair only",
    )
    args = parser.parse_args()

    root = repo_root()
    assets = _assets_root(root)
    spec = require_ready_model("of3p_confornet_tm0287v2")
    confornet_ckpt = Path(spec.confornet_ckpt) if spec.confornet_ckpt is not None else None
    if confornet_ckpt is None or not confornet_ckpt.is_file():
        confornet_ckpt = (
            assets / "repo" / "toy_assets" / "toy_benchmark" / "confornet" / "TM_0287v2_6QV1_B.pt"
        )
    if not confornet_ckpt.is_file():
        raise SystemExit(f"ConforNet checkpoint missing: {confornet_ckpt}")
    of3p_ckpt = default_of3p_checkpoint()
    if not of3p_ckpt.is_file():
        of3p_ckpt = Path("/scratch/mh7373/tps-cofolding/.cache/openfold/of3-p2-155k.pt")
    if not of3p_ckpt.is_file():
        raise SystemExit(f"OF3p checkpoint missing: {of3p_ckpt}")

    wanted = set(args.rungs) if args.rungs else None
    rungs = [r for r in load_ladder() if wanted is None or r.target_id in wanted]
    if not rungs:
        raise SystemExit("no rungs selected")

    out_root = args.output if args.output.is_absolute() else (root / args.output)
    out_root.mkdir(parents=True, exist_ok=True)
    rmsds: list[np.ndarray] = []
    kept = []
    for rung in rungs:
        ref_pdbs = tuple(_resolve_existing(root, p) for p in rung.pdb_paths)
        inter = _usalign_pdb_rmsd(ref_pdbs[0], ref_pdbs[1])
        logger.info("%s inter-state US-align RMSD = %.2f Å", rung.target_id, inter)

        rung_dir = out_root / rung.target_id
        rung_dir.mkdir(parents=True, exist_ok=True)
        if args.refs_only:
            xy = np.array([[0.15, inter], [inter, 0.15]], dtype=np.float64)
        else:
            query = root / "data" / "of3p_queries" / "confornets" / f"{rung.target_id}.json"
            if not query.is_file():
                raise SystemExit(f"missing OF3p query {query}")
            payload = json.loads(query.read_text(encoding="utf-8"))
            qblock = (payload.get("queries") or {}).get(rung.target_id) or {}
            if not qblock.get("use_msas"):
                raise SystemExit(f"{query} has use_msas=false; run the AF2 MSA search first")
            if not any((c.get("main_msa_file_paths") for c in qblock.get("chains") or [])):
                raise SystemExit(f"{query} has no main_msa_file_paths; run the AF2 MSA search first")
            batch_cache = root / "cache" / "of3p_batches" / "confornets" / rung.target_id
            if args.wipe_batches and batch_cache.exists():
                shutil.rmtree(batch_cache)
                logger.info("wiped batch cache %s", batch_cache)
            try:
                coords, keys = _sample_rung(
                    query_json=query,
                    of3p_ckpt=of3p_ckpt,
                    confornet_ckpt=confornet_ckpt,
                    device=args.device,
                    n_samples=int(args.n_samples),
                    n_steps=int(args.n_steps),
                    num_recycles=int(args.num_recycles),
                    batch_cache=batch_cache,
                    seed=int(args.seed),
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception("sampling failed for %s: %s", rung.target_id, exc)
                (rung_dir / "error.txt").write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
                continue
            np.savez(rung_dir / "samples_coords.npz", coords=coords)
            xy = np.vstack(
                [
                    _rmsd_to_refs(_ca_from_sample(c, keys), ref_pdbs, rung_dir)
                    for c in coords
                ]
            )
        np.save(rung_dir / "rmsd_by_state.npy", xy)
        fes = estimate_rmsd_plane_fes(xy, grid_max=rung.fes_grid_max, n_bins=24)
        write_rmsd_plane_fes(fes, rung_dir / "rmsd_plane_fes.npz")
        (rung_dir / "rmsd_summary.json").write_text(
            json.dumps(
                {
                    "target_id": rung.target_id,
                    "n": int(xy.shape[0]),
                    "mean_rmsd": xy.mean(axis=0).tolist(),
                    "min_rmsd": xy.min(axis=0).tolist(),
                    "inter_state_rmsd": float(inter),
                    "confornet_ckpt": str(confornet_ckpt),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        logger.info(
            "%s rmsd mean=(%.2f, %.2f) min=(%.2f, %.2f)",
            rung.target_id,
            xy[:, 0].mean(),
            xy[:, 1].mean(),
            xy[:, 0].min(),
            xy[:, 1].min(),
        )
        rmsds.append(xy)
        kept.append(rung)

    if not kept:
        raise SystemExit("no rungs produced samples")
    scored = score_ladder(kept, rmsds, budget=min(20, args.n_samples), n_boot=40, seed=args.seed)
    grid = out_root / "rmsd_plane_fes_grid.png"
    plot_ladder_fes_grid(kept, rmsds, n_bins=24, path=grid)
    payload = {
        "model_id": "of3p_confornet_tm0287v2",
        "n_samples": int(args.n_samples),
        "n_steps": int(args.n_steps),
        "num_recycles": int(args.num_recycles),
        "refs_only": bool(args.refs_only),
        "spearman_rho": scored.spearman_rho,
        "spearman_p": scored.spearman_p,
        "fes_grid_png": str(grid),
        "rungs": [
            {
                "target_id": s.target_id,
                "tm_distance": s.tm_distance,
                "frac_state_0": s.frac_state_0,
                "frac_state_1": s.frac_state_1,
                "diversity_index": s.diversity_index,
            }
            for s in scored.rungs
        ],
    }
    (out_root / "scores.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {grid}")
    print(f"wrote {out_root / 'scores.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
