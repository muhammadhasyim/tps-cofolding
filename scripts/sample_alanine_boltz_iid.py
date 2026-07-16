#!/usr/bin/env python3
"""Unbiased i.i.d. Boltz-2 sampling for alanine φ/ψ; FES via histogram/KDE/GPR.

Repeatedly draws independent structures from the pretrained Boltz generative model
(no TPS path, no OPES bias) and estimates the empirical Ramachandran FES by
histogramming / smoothing terminal φ/ψ samples.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

from tps_cofolding.config.yaml_config import load_yaml
from tps_cofolding.core.inference.boltz_eval_session import build_boltz_eval_session
from tps_cofolding.evaluation.alanine_dipeptide_cvs import (
    atom_keys_from_boltz_bundle,
    format_alanine_torsion_atom_names,
    make_alanine_ramachandran_cv_fn,
    resolve_alanine_torsion_indices,
)
from tps_cofolding.evaluation.fes_smoothing import (
    compute_multimethod_fes,
    plot_fes_comparison,
    save_multimethod_npz_fields,
)
from tps_cofolding.paths import repo_root

logger = logging.getLogger(__name__)


def _predict_iid_coords_batch(bundle: object, batch_size: int) -> np.ndarray:
    """Draw ``batch_size`` independent Boltz structures; return (B, n_atoms, 3) Å."""
    model = bundle.model  # type: ignore[attr-defined]
    if getattr(bundle, "all_atom_topology", None) is not None:
        batch = bundle.batch  # type: ignore[attr-defined]
    else:
        batch = getattr(bundle, "heavy_batch", None) or bundle.batch  # type: ignore[attr-defined]
    pa = model.predict_args
    n = max(1, int(batch_size))
    model.eval()
    with torch.inference_mode():
        out = model(
            batch,
            recycling_steps=pa["recycling_steps"],
            num_sampling_steps=pa["sampling_steps"],
            diffusion_samples=n,
            max_parallel_samples=pa.get("max_parallel_samples"),
            run_confidence_sequentially=True,
        )
    coords_b = out["sample_atom_coords"]
    mask = batch["atom_pad_mask"][0].bool()
    xyz = coords_b[:, mask].detach().float().cpu().numpy()
    return np.asarray(xyz, dtype=np.float64)


def _eval_phi_psi_batch(
    cv_fn: object,
    coords: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate φ/ψ per structure (torsion CVs are single-frame only)."""
    phi_out: list[float] = []
    psi_out: list[float] = []
    for row in coords:
        c = torch.as_tensor(row, device=device, dtype=torch.float64)
        cv = cv_fn(c)  # type: ignore[operator]
        phi_out.append(float(cv[0]))
        psi_out.append(float(cv[1]))
    return np.asarray(phi_out, dtype=np.float64), np.asarray(psi_out, dtype=np.float64)


def _append_samples(
    phi_path: Path,
    psi_path: Path,
    phi_new: np.ndarray,
    psi_new: np.ndarray,
) -> int:
    """Append φ/ψ batches to memmap-backed arrays; return total count."""
    phi_new = np.asarray(phi_new, dtype=np.float64).ravel()
    psi_new = np.asarray(psi_new, dtype=np.float64).ravel()
    if phi_new.shape != psi_new.shape:
        raise ValueError("phi and psi batch shapes must match")

    if phi_path.is_file() and psi_path.is_file():
        phi_all = np.load(phi_path, mmap_mode="r")
        psi_all = np.load(psi_path, mmap_mode="r")
        n_old = int(phi_all.shape[0])
        phi_out = np.lib.format.open_memmap(
            phi_path.with_suffix(".tmp.npy"),
            mode="w+",
            dtype=np.float64,
            shape=(n_old + phi_new.size,),
        )
        psi_out = np.lib.format.open_memmap(
            psi_path.with_suffix(".tmp.npy"),
            mode="w+",
            dtype=np.float64,
            shape=(n_old + psi_new.size,),
        )
        phi_out[:n_old] = phi_all
        psi_out[:n_old] = psi_all
        phi_out[n_old:] = phi_new
        psi_out[n_old:] = psi_new
        phi_out.flush()
        psi_out.flush()
        phi_path.with_suffix(".tmp.npy").replace(phi_path)
        psi_path.with_suffix(".tmp.npy").replace(psi_path)
        return n_old + phi_new.size

    phi_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(phi_path, phi_new)
    np.save(psi_path, psi_new)
    return phi_new.size


def _load_all_samples(phi_path: Path, psi_path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not phi_path.is_file() or not psi_path.is_file():
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    return np.load(phi_path), np.load(psi_path)


def _write_fes_artifacts(
    *,
    out_dir: Path,
    phi: np.ndarray,
    psi: np.ndarray,
    fes_cfg: dict,
    tag: str,
) -> dict:
    grid_min = float(fes_cfg.get("grid_min", -np.pi))
    grid_max = float(fes_cfg.get("grid_max", np.pi))
    n_bins = int(fes_cfg.get("n_bins", 72))
    kbt = float(fes_cfg.get("kbt", 2.4943398))
    methods_raw = fes_cfg.get("methods") or ["histogram", "kde", "gpr"]
    methods = tuple(str(m) for m in methods_raw)

    bundle = compute_multimethod_fes(
        phi,
        psi,
        n_bins=n_bins,
        kbt=kbt,
        methods=methods,
        x_min=grid_min,
        x_max=grid_max,
        y_min=grid_min,
        y_max=grid_max,
    )

    prefix = out_dir / f"boltz_iid_fes_{tag}"
    save_dict: dict[str, np.ndarray | float | int | str] = {
        "phi": phi,
        "psi": psi,
        "x_centres": bundle.x_centres,
        "y_centres": bundle.y_centres,
        "fes_2d": bundle.fes_2d,
        "fes_x": bundle.fes_x,
        "fes_y": bundle.fes_y,
        "kbt": kbt,
        "n_samples": int(phi.size),
        "grid_min": grid_min,
        "grid_max": grid_max,
        "n_bins": n_bins,
    }
    save_multimethod_npz_fields(bundle, save_dict)
    npz_path = prefix.with_suffix(".npz")
    np.savez_compressed(npz_path, **save_dict)

    png_path = prefix.with_suffix(".png")
    plot_fes_comparison(
        target_name="alanine_boltz_iid",
        cv_x="phi",
        cv_y="psi",
        kbt=kbt,
        bundle=bundle,
        png_path=png_path,
    )

    summary = {
        "n_samples": int(phi.size),
        "kbt": kbt,
        "grid_min": grid_min,
        "grid_max": grid_max,
        "n_bins": n_bins,
        "methods": list(methods),
        "npz": str(npz_path),
        "png": str(png_path),
        "phi_deg_range": [
            float(np.rad2deg(phi.min())),
            float(np.rad2deg(phi.max())),
        ],
        "psi_deg_range": [
            float(np.rad2deg(psi.min())),
            float(np.rad2deg(psi.max())),
        ],
    }
    json_path = prefix.with_suffix(".json")
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "FES %s: n=%d phi=[%.1f, %.1f]° psi=[%.1f, %.1f]° -> %s",
        tag,
        phi.size,
        summary["phi_deg_range"][0],
        summary["phi_deg_range"][1],
        summary["psi_deg_range"][0],
        summary["psi_deg_range"][1],
        png_path,
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--yaml",
        type=Path,
        default=repo_root() / "data/campaigns/eval/alanine_boltz_iid.yaml",
    )
    parser.add_argument("--output", "-o", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20260716)
    parser.add_argument(
        "--n-samples",
        type=int,
        default=0,
        help="Stop after this many samples (0 = run until killed)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Independent Boltz structures per GPU forward pass",
    )
    parser.add_argument(
        "--fes-every",
        type=int,
        default=200,
        help="Recompute histogram/GPR FES every N new samples",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=20,
        help="Log batch timing every N samples",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")

    cfg = load_yaml(args.yaml)
    fes_cfg = dict(cfg.get("fes") or {})
    out_dir = args.output.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    session = build_boltz_eval_session(
        args.yaml,
        out_dir=out_dir,
        device=device,
        seed=int(args.seed),
    )
    bundle = session.bundle

    atom_keys = atom_keys_from_boltz_bundle(bundle)
    indices = resolve_alanine_torsion_indices(atom_keys)
    phi_names, psi_names = format_alanine_torsion_atom_names(atom_keys, indices)
    logger.info("φ atoms: %s", phi_names)
    logger.info("ψ atoms: %s", psi_names)

    cv_fn = make_alanine_ramachandran_cv_fn(atom_keys)
    phi_path = out_dir / "phi_samples.npy"
    psi_path = out_dir / "psi_samples.npy"

    n_target = int(args.n_samples)
    batch_size = max(1, int(args.batch_size))
    fes_every = max(1, int(args.fes_every))
    log_every = max(1, int(args.log_every))

    n_total = 0
    if phi_path.is_file():
        n_total = int(np.load(phi_path, mmap_mode="r").shape[0])
        logger.info("Resuming with %d stored φ/ψ samples", n_total)
        if n_target > 0 and n_total >= n_target:
            phi, psi = _load_all_samples(phi_path, psi_path)
            _write_fes_artifacts(out_dir=out_dir, phi=phi, psi=psi, fes_cfg=fes_cfg, tag="final")
            return 0

    status_path = out_dir / "sampling_status.json"
    t0 = time.perf_counter()

    while n_target == 0 or n_total < n_target:
        n_draw = batch_size
        if n_target > 0:
            n_draw = min(batch_size, n_target - n_total)

        t_batch = time.perf_counter()
        coords = _predict_iid_coords_batch(bundle, n_draw)
        phi_batch, psi_batch = _eval_phi_psi_batch(cv_fn, coords, device)

        n_total = _append_samples(phi_path, psi_path, phi_batch, psi_batch)
        dt = time.perf_counter() - t_batch

        if n_total % log_every < batch_size or n_total == n_draw:
            logger.info(
                "i.i.d. batch +%d -> n=%d (%.2fs, %.2fs/sample)",
                n_draw,
                n_total,
                dt,
                dt / max(n_draw, 1),
            )

        if n_total % fes_every < batch_size or (n_target > 0 and n_total >= n_target):
            phi, psi = _load_all_samples(phi_path, psi_path)
            _write_fes_artifacts(
                out_dir=out_dir,
                phi=phi,
                psi=psi,
                fes_cfg=fes_cfg,
                tag=f"n{n_total:06d}",
            )
            status = {
                "n_samples": n_total,
                "elapsed_s": time.perf_counter() - t0,
                "batch_size": batch_size,
                "seed": int(args.seed),
                "device": str(device),
            }
            status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")

    logger.info("Done: %d unbiased Boltz samples in %.1fs", n_total, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
