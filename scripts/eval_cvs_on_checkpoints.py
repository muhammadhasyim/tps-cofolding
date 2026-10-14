#!/usr/bin/env python
"""Evaluate AMARO / SuCOS-pocket CVs on structures an ablation cell already saved.

Running cells are left alone: this reads ``checkpoints/step_*/structures``
snapshots (every walker at that round) and, where present, the cell's
``tps_terminal_ensemble.npz`` (the iid arm's full history), and writes one
``posthoc_cvs/<source>.npz`` per input under the cell directory -- nothing
else in the cell is touched.

The live atom layout is recovered from a snapshot mmCIF matched to its
coordinate rows (:meth:`LiveAtomTable.from_mmcif`), so no model or trunk is
loaded and every backend works the same way.

AMARO energies here are the raw model output (kJ/mol). The offset is
arbitrary but identical for every cell of the same target (same model, same
bead types), so methods compare directly; in-run dump CVs instead subtract
U(native).

Examples
--------
::

    pixi run python scripts/eval_cvs_on_checkpoints.py \\
        outputs/ablation_5x11_adaptive_sigma/chignolin/iid \\
        --cvs amaro_energy amaro_force_sq amaro_laplacian --max-samples 200000

    pixi run python scripts/eval_cvs_on_checkpoints.py \\
        outputs/ablation_5x11_adaptive_sigma/mek1/* \\
        --cvs amaro_energy sucos_pocket_protein sucos_pocket_shape \\
        --sucos-bundle cache/sucos_refs/mek1_fzc_7xlp/boltz2.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from tps_cofolding.physics.cv import amaro_energy as ae  # noqa: E402
from tps_cofolding.physics.cv import sucos_reference as sr  # noqa: E402
from tps_cofolding.physics.cv.live_atoms import LiveAtomTable  # noqa: E402
from tps_cofolding.physics.cv.rdkit_exact.exact_cpu import (  # noqa: E402
    EXACT_PAIR_NAMES,
    EXACT_SUCOS_NAMES,
    ExactSucosRDKit,
)
from tps_cofolding.physics.cv.sucos_pocket import (  # noqa: E402
    SUCOS_CV_NAMES,
    SucosPocketEvaluator,
)
from tps_cofolding.physics.cv.xtal_pose import (  # noqa: E402
    XTAL_CV_NAMES,
    XtalPoseEvaluator,
    load_xtal_reference,
)

logger = logging.getLogger("eval_cvs_on_checkpoints")
OUT_SUBDIR = "posthoc_cvs"


def _snapshot_table(cell: Path) -> tuple[LiveAtomTable, int]:
    """Atom table from the earliest snapshot with an mmCIF, and its live width."""
    for snap in sorted(cell.glob("checkpoints/step_*/structures")):
        cifs = sorted(snap.glob("r*_w*.cif"))
        npz = snap / "all_walkers.npz"
        if not cifs or not npz.is_file():
            continue
        z = np.load(npz)
        rows = {
            (int(r), int(w)): i
            for i, (r, w) in enumerate(zip(z["replica_idx"], z["walker_idx"], strict=True))
        }
        r, w = cifs[0].stem[1:].split("_w")
        row = rows[(int(r), int(w))]
        return LiveAtomTable.from_mmcif(cifs[0], z["coords"][row]), int(z["coords"].shape[1])
    raise FileNotFoundError(f"{cell}: no checkpoint structure snapshot with mmCIFs")


def _sources(cell: Path, max_samples: int | None, seed: int, last: int | None = None):
    """Yield ``(name, coords, meta)`` for each structure source of a cell."""
    snaps = sorted(cell.glob("checkpoints/step_*/structures/all_walkers.npz"))
    for npz in snaps[-last:] if last else snaps:
        z = np.load(npz)
        meta = {k: z[k] for k in ("replica_idx", "walker_idx", "mc_step", "score_scale", "log_path_weight")}
        # Snapshots written before the thermal preset carry neither.
        meta.update({k: z[k] for k in ("noise_scale", "beta_scale") if k in z.files})
        yield npz.parent.parent.name, z["coords"], meta
    ens = cell / "tps_terminal_ensemble.npz"
    if ens.is_file():
        z = np.load(ens, allow_pickle=True)
        n = int(z["coords"].shape[0])
        idx = np.arange(n)
        if max_samples is not None and n > max_samples:
            idx = np.sort(np.random.default_rng(seed).choice(n, size=max_samples, replace=False))
        meta = {
            "sample_index": idx,
            "weights": np.asarray(z["weights"])[idx],
            "sample_cvs": np.asarray(z["sample_cvs"])[idx],
            "sample_times": np.asarray(z["sample_times"])[idx],
            "cv_names": np.asarray(z["cv_names"]),
        }
        yield "terminal_ensemble", z["coords"], {**meta, "_rows": idx}


def _md5(path: Path) -> str:
    h = hashlib.md5()  # noqa: S324 - provenance fingerprint only
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cells", nargs="+", type=Path, help="ablation cell directories")
    ap.add_argument(
        "--cvs", nargs="+", required=True,
        choices=list(ae.AMARO_POSTHOC_NAMES) + list(SUCOS_CV_NAMES) + list(EXACT_SUCOS_NAMES) + list(XTAL_CV_NAMES),
        help="sucos_pocket_*: the soft GPU CV; sucos_shape_pocket_qcov etc.: the paper's exact score through RDKit on the CPU",
    )
    ap.add_argument("--sucos-bundle", type=Path, help="bundle for sucos_* CVs (version >= 2 for the exact ones)")
    ap.add_argument("--exact-workers", type=int, default=None, help="CPU processes for the exact score (default: all cores)")
    ap.add_argument(
        "--xtal-reference", type=Path,
        help="reference.npz from scripts/build_xtal_reference.py, for *_xtal CVs",
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=512, help="walkers per GPU call")
    ap.add_argument("--max-samples", type=int, default=None, help="subsample terminal ensembles")
    ap.add_argument("--hutchinson-probes", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--last", type=int, default=None, help="only the newest K checkpoint snapshots of each cell")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    dev = torch.device(args.device)
    amaro_names = [n for n in args.cvs if n in ae.AMARO_POSTHOC_NAMES]
    sucos_names = [n for n in args.cvs if n in SUCOS_CV_NAMES]
    exact_names = [n for n in args.cvs if n in EXACT_SUCOS_NAMES]
    xtal_names = [n for n in args.cvs if n in XTAL_CV_NAMES]
    if (sucos_names or exact_names) and args.sucos_bundle is None:
        raise SystemExit("sucos_* CVs need --sucos-bundle")
    if xtal_names and args.xtal_reference is None:
        raise SystemExit("*_xtal CVs need --xtal-reference")
    model = ae.load_amaro_model(device=dev) if amaro_names else None

    for cell in args.cells:
        if not (cell / "checkpoints").is_dir():
            logger.warning("skip %s: no checkpoints/", cell)
            continue
        out_dir = cell / OUT_SUBDIR
        try:
            table, n_live = _snapshot_table(cell)
        except FileNotFoundError as exc:
            logger.warning("skip %s", exc)
            continue
        evaluators = {}
        if amaro_names:
            z, mask = ae.amaro_bead_types(table)
            evaluators["amaro"] = ae.AmaroEvaluator(
                z, mask, device=dev, model=model,
                hutchinson_probes=args.hutchinson_probes, seed=args.seed,
            )
        if sucos_names:
            query, refs = sr.sucos_tensors_for_live_table(sr.load_bundle(args.sucos_bundle), table)
            evaluators["sucos"] = SucosPocketEvaluator(query, refs, device=dev)
        if exact_names:
            evaluators["exact"] = ExactSucosRDKit(sr.load_bundle(args.sucos_bundle), table, workers=args.exact_workers)
        if xtal_names:
            xtal_ref = load_xtal_reference(args.xtal_reference)
            if xtal_ref.n_live > table.n_live:
                raise SystemExit(
                    f"{args.xtal_reference} indexes {xtal_ref.n_live} live slots but "
                    f"{cell} has {table.n_live}",
                )
            evaluators["xtal"] = XtalPoseEvaluator(xtal_ref, device=dev)
        logger.info("%s: %d live slots, CVs %s", cell, n_live, args.cvs)
        for name, coords, meta in _sources(cell, args.max_samples, args.seed, args.last):
            dest = out_dir / f"{name}.npz"
            if dest.is_file() and not args.overwrite:
                logger.info("  %s exists, skipping", dest)
                continue
            rows = meta.pop("_rows", np.arange(coords.shape[0]))
            cols: dict[str, list[np.ndarray]] = {n: [] for n in args.cvs}
            pair_cols: dict[str, list[np.ndarray]] = {f"exact_pair_{n}": [] for n in EXACT_PAIR_NAMES} if exact_names else {}
            t0 = time.perf_counter()
            for s in range(0, len(rows), args.batch):
                if "exact" in evaluators:
                    vals = evaluators["exact"].evaluate(np.asarray(coords[rows[s : s + args.batch]], dtype=np.float64), need=exact_names)
                    for n in exact_names:
                        cols[n].append(vals[n])
                    for n in EXACT_PAIR_NAMES:
                        pair_cols[f"exact_pair_{n}"].append(vals["pairs"][n])
                if not (amaro_names or sucos_names or xtal_names):
                    continue
                x = torch.as_tensor(np.asarray(coords[rows[s : s + args.batch]], dtype=np.float32), device=dev)
                if "amaro" in evaluators:
                    vals = evaluators["amaro"].evaluate(x, need=amaro_names)
                    for n in amaro_names:
                        cols[n].append(vals[n].cpu().numpy())
                if "sucos" in evaluators:
                    vals = evaluators["sucos"].evaluate(x, need=sucos_names)
                    for n in sucos_names:
                        cols[n].append(vals[n].cpu().numpy())
                if "xtal" in evaluators:
                    vals = evaluators["xtal"].evaluate(x, need=xtal_names)
                    for n in xtal_names:
                        cols[n].append(vals[n].cpu().numpy())
            elapsed = time.perf_counter() - t0
            out_dir.mkdir(exist_ok=True)
            arrays = {n: np.concatenate(v) for n, v in cols.items()}
            arrays.update({n: np.concatenate(v) for n, v in pair_cols.items()})
            np.savez_compressed(dest, **arrays, **{k: np.asarray(v) for k, v in meta.items()})
            logger.info("  %s: %d structures in %.1fs -> %s", name, len(rows), elapsed, dest)
        manifest = {
            "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "cvs": args.cvs,
            "amaro_checkpoint": str(ae.default_amaro_checkpoint()) if amaro_names else None,
            "amaro_checkpoint_md5": _md5(ae.default_amaro_checkpoint()) if amaro_names else None,
            "amaro_energy": "raw model output, kJ/mol (offset arbitrary, identical per target)",
            "sucos_bundle": str(args.sucos_bundle) if (sucos_names or exact_names) else None,
            "exact_sucos_references": list(evaluators["exact"].ids) if "exact" in evaluators else None,
            "exact_sucos_iters": list(evaluators["exact"].iters) if "exact" in evaluators else None,
            "xtal_reference": str(args.xtal_reference) if xtal_names else None,
            "hutchinson_probes": args.hutchinson_probes,
            "max_samples": args.max_samples,
            "n_live": n_live,
            "n_amaro_atoms": int(evaluators["amaro"].n_atoms) if "amaro" in evaluators else None,
            "sources": sorted(p.name for p in out_dir.glob("*.npz")) if out_dir.is_dir() else [],
        }
        if out_dir.is_dir():
            (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
