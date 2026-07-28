#!/usr/bin/env python3
"""Sample one Boltz i.i.d. chignolin near the IID CV minimum and compare to native.

Draws a small batch of unbiased Boltz structures with the same study CV function
as OneOPES, picks the sample closest to the accumulated IID CV mean (or an
explicit target), Kabsch-aligns it onto the cached native (1UAO), and writes:

  - sample / native / overlay PDBs
  - a 3D overlay PNG (sample vs native)
  - a JSON summary (Hill CVs + heavy-atom RMSD)

Usage:
  pixi run python scripts/visualize_chignolin_iid_vs_native.py \\
      --yaml data/campaigns/studies/oneopes_chignolin_score_tempering_aggressive.yaml \\
      --iid-dir outputs/boltz_iid/chignolin_hill_cuda0 \\
      -o outputs/boltz_iid/chignolin_hill_cuda0/structure_vs_native \\
      --device cuda:1 --n-draw 8
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from tps_cofolding.backends.boltz.cv_geometric import kabsch_rmsd_aligned
from tps_cofolding.evaluation.chignolin_hill_cvs import (
    atom_keys_from_boltz_bundle,
    make_chignolin_hill_cv_fn,
    native_hill_cv,
    resolve_chignolin_hill_indices,
)
from tps_cofolding.evaluation.tps.studies._kernel_build import (
    build_live_boltz_kernel,
    build_study_cv_fn_with_context,
)
from tps_cofolding.evaluation.tps.studies.oneopes import load_campaign_yaml
from tps_cofolding.io.boltz_npz_export import coords_centered_for_pdb_export, load_topo
from tps_cofolding.physics.bias.factory import resolve_bias_config_from_campaign
from tps_cofolding.physics.openmm.boltz_pdb import boltz_coords_to_pdb_string
from tps_cofolding.paths import repo_root

logger = logging.getLogger(__name__)


def pick_nearest_sample(
    cvs: np.ndarray,
    *,
    target: tuple[float, float],
) -> tuple[int, float]:
    """Return index and Euclidean distance of the CV row nearest to ``target``."""
    arr = np.asarray(cvs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2 or arr.shape[0] == 0:
        raise ValueError(f"cvs must be (N, >=2); got {arr.shape}")
    d = np.linalg.norm(arr[:, :2] - np.asarray(target, dtype=np.float64), axis=1)
    idx = int(np.argmin(d))
    return idx, float(d[idx])


def kabsch_align_mobile_to_ref(
    mobile: np.ndarray,
    ref: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Align ``mobile`` onto ``ref``; return aligned coords and RMSD (Å)."""
    mobile = np.asarray(mobile, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    if mobile.shape != ref.shape or mobile.ndim != 2 or mobile.shape[1] != 3:
        raise ValueError(f"expected matching (N,3); got {mobile.shape} vs {ref.shape}")
    p = mobile - mobile.mean(axis=0)
    q = ref - ref.mean(axis=0)
    h = p.T @ q
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    aligned = (p @ r.T) + ref.mean(axis=0)
    rmsd = float(np.sqrt(((aligned - ref) ** 2).sum(axis=-1).mean()))
    # Parity check vs shared helper.
    _ = kabsch_rmsd_aligned(mobile, ref)
    return aligned, rmsd


def _predict_iid_coords_batch(bundle: object, batch_size: int) -> np.ndarray:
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
    return np.asarray(coords_b[:, mask].detach().float().cpu().numpy(), dtype=np.float64)


def _eval_cv_batch(cv_fn: object, coords: np.ndarray, device: torch.device) -> np.ndarray:
    rows: list[list[float]] = []
    for row in coords:
        c = torch.as_tensor(row, device=device, dtype=torch.float64)
        cv = cv_fn(c)  # type: ignore[operator]
        if isinstance(cv, torch.Tensor):
            rows.append([float(v) for v in cv.detach().cpu().reshape(-1).tolist()])
        else:
            rows.append([float(v) for v in cv])
    return np.asarray(rows, dtype=np.float64)


def load_heavy_native_from_pdb(
    pdb_path: Path,
    atom_keys: list[tuple[str, int, str]],
) -> np.ndarray:
    """Map a PDB onto Boltz heavy-atom ``atom_keys`` order (Å)."""
    pdb_map: dict[tuple[int, str], np.ndarray] = {}
    for line in pdb_path.read_text(encoding="utf-8").splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        name = line[12:16].strip()
        resid = int(line[22:26])
        element = line[76:78].strip() if len(line) >= 78 else ""
        if element == "H" or (not element and name.startswith("H")):
            continue
        xyz = np.asarray(
            [float(line[30:38]), float(line[38:46]), float(line[46:54])],
            dtype=np.float64,
        )
        pdb_map[(resid, name.upper())] = xyz
    rows: list[np.ndarray] = []
    missing: list[tuple[str, int, str]] = []
    for chain, resid, name in atom_keys:
        key = (int(resid), str(name).strip().upper())
        if key not in pdb_map:
            missing.append((str(chain), int(resid), str(name)))
            continue
        rows.append(pdb_map[key])
    if missing:
        raise KeyError(f"PDB missing {len(missing)} Boltz heavy atoms, e.g. {missing[:5]}")
    return np.stack(rows, axis=0)


def _write_pdb(coords: np.ndarray, topo_npz: Path, out_pdb: Path) -> None:
    structure, n_struct = load_topo(topo_npz)
    fc = np.asarray(coords[:n_struct], dtype=np.float64)
    fc, com = coords_centered_for_pdb_export(fc)
    pdb = boltz_coords_to_pdb_string(structure, n_struct, fc)
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    remark = f"REMARK   1 COM shift (Å): {com[0]:.3f} {com[1]:.3f} {com[2]:.3f}\n"
    out_pdb.write_text(remark + pdb, encoding="utf-8")


def _plot_overlay(
    *,
    sample_aligned: np.ndarray,
    native: np.ndarray,
    hill_indices: Any,
    sample_cv: tuple[float, float],
    native_cv: tuple[float, float],
    rmsd: float,
    out_png: Path,
) -> None:
    fig = plt.figure(figsize=(11.5, 5.0), layout="constrained")
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax2d = fig.add_subplot(1, 2, 2)

    ax3d.scatter(
        native[:, 0],
        native[:, 1],
        native[:, 2],
        c="#4C72B0",
        s=10,
        alpha=0.45,
        label="native (1UAO)",
        depthshade=True,
    )
    ax3d.scatter(
        sample_aligned[:, 0],
        sample_aligned[:, 1],
        sample_aligned[:, 2],
        c="#DD8452",
        s=10,
        alpha=0.45,
        label="Boltz i.i.d.",
        depthshade=True,
    )
    ax2d.scatter(native[:, 0], native[:, 1], c="#4C72B0", s=12, alpha=0.5, label="native")
    ax2d.scatter(
        sample_aligned[:, 0],
        sample_aligned[:, 1],
        c="#DD8452",
        s=12,
        alpha=0.5,
        label="i.i.d.",
    )

    hi = hill_indices
    for idx, lab in (
        (hi.asp3_n, "Asp3 N"),
        (hi.gly7_o, "Gly7 O"),
        (hi.thr8_o, "Thr8 O"),
    ):
        pn = native[idx]
        ps = sample_aligned[idx]
        ax3d.scatter(*pn, c="#1f4e79", s=70, edgecolors="k", linewidths=0.4)
        ax3d.scatter(*ps, c="#8c2d04", s=70, edgecolors="k", linewidths=0.4)
        ax2d.scatter(pn[0], pn[1], c="#1f4e79", s=70, edgecolors="k", linewidths=0.4)
        ax2d.scatter(ps[0], ps[1], c="#8c2d04", s=70, edgecolors="k", linewidths=0.4)
        ax2d.annotate(lab, (pn[0], pn[1]), fontsize=7, color="#1f4e79")

    # Hill distance sticks on native.
    p1, p2, p3 = native[hi.asp3_n], native[hi.gly7_o], native[hi.thr8_o]
    for a, b, col in ((p1, p2, "#55A868"), (p1, p3, "#8172B3")):
        ax3d.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], c=col, lw=2.0)
        ax2d.plot([a[0], b[0]], [a[1], b[1]], c=col, lw=2.0)

    ax3d.set_title(f"Overlay (Kabsch)  RMSD={rmsd:.2f} Å")
    ax3d.set_xlabel("x (Å)")
    ax3d.set_ylabel("y (Å)")
    ax3d.set_zlabel("z (Å)")
    ax3d.legend(loc="upper left", fontsize=8)

    ax2d.set_title("XY projection")
    ax2d.set_xlabel("x (Å)")
    ax2d.set_ylabel("y (Å)")
    ax2d.set_aspect("equal", adjustable="box")
    ax2d.legend(loc="best", fontsize=8)
    ax2d.text(
        0.02,
        0.02,
        f"IID sample CV: ({sample_cv[0]:.2f}, {sample_cv[1]:.2f}) Å\n"
        f"Native CV:     ({native_cv[0]:.2f}, {native_cv[1]:.2f}) Å\n"
        f"Heavy-atom RMSD after align: {rmsd:.2f} Å",
        transform=ax2d.transAxes,
        fontsize=8,
        va="bottom",
        family="monospace",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.9},
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=170)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--yaml", type=Path, required=True)
    p.add_argument("--iid-dir", type=Path, required=True, help="Dir with cv_samples.npy / summary")
    p.add_argument("-o", "--output-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--seed", type=int, default=20260724)
    p.add_argument("--n-draw", type=int, default=8, help="How many i.i.d. structures to draw")
    p.add_argument(
        "--native-pdb",
        type=Path,
        default=Path("third_party/OneOPES/Chignolin/OneOPES/0/chignolin-ref.pdb"),
        help="Experimental / MD reference PDB (heavy atoms mapped to Boltz keys)",
    )
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    iid_dir = args.iid_dir.expanduser().resolve()
    summary_path = iid_dir / "iid_cv_summary.json"
    target = (6.37, 2.77)
    if summary_path.is_file():
        meta = json.loads(summary_path.read_text(encoding="utf-8"))
        mean = meta.get("cv_mean") or []
        if len(mean) >= 2:
            target = (float(mean[0]), float(mean[1]))

    yaml_path = args.yaml.expanduser().resolve()
    if not yaml_path.is_file():
        yaml_path = (repo_root() / args.yaml).resolve()
    campaign = load_campaign_yaml(yaml_path)
    device = torch.device(args.device)
    torch.manual_seed(int(args.seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(args.seed))

    bias_cfg = resolve_bias_config_from_campaign(campaign)
    _kernel, context = build_live_boltz_kernel(
        campaign,
        yaml_path=yaml_path,
        device=str(args.device),
        seed=int(args.seed),
    )
    del _kernel
    cv_fn = build_study_cv_fn_with_context(
        campaign,
        bias_cfg,
        kernel_context=context,
    )
    bundle = context["session"].bundle
    atom_keys = atom_keys_from_boltz_bundle(bundle)
    _cv2, _, hill_indices = make_chignolin_hill_cv_fn(atom_keys)

    logger.info("Drawing %d i.i.d. structures on %s …", args.n_draw, args.device)
    coords_b = _predict_iid_coords_batch(bundle, int(args.n_draw))
    cvs = _eval_cv_batch(cv_fn, coords_b, device)
    idx, dist = pick_nearest_sample(cvs, target=target)
    sample = coords_b[idx]
    sample_cv = (float(cvs[idx, 0]), float(cvs[idx, 1]))
    logger.info(
        "Picked sample %d/%d  CV=(%.3f, %.3f)  dist_to_target=%.4f",
        idx,
        len(cvs),
        sample_cv[0],
        sample_cv[1],
        dist,
    )

    native_pdb_path = args.native_pdb.expanduser().resolve()
    if not native_pdb_path.is_file():
        native_pdb_path = (repo_root() / args.native_pdb).resolve()
    native = load_heavy_native_from_pdb(native_pdb_path, atom_keys)
    if native.shape != sample.shape:
        raise RuntimeError(
            f"native/sample shape mismatch after PDB map: {native.shape} vs {sample.shape}",
        )
    sample_use = sample
    # Re-resolve hill indices from the same atom_keys used for the PDB map.
    hill_indices = resolve_chignolin_hill_indices(atom_keys)
    native_cv = native_hill_cv(native, hill_indices)
    aligned, rmsd = kabsch_align_mobile_to_ref(sample_use, native)
    np.savez_compressed(
        out_dir / "iid_sample_near_min_coords.npz",
        sample=sample_use,
        sample_aligned=aligned,
        native=native,
        cv=np.asarray(sample_cv, dtype=np.float64),
        native_cv=np.asarray(native_cv, dtype=np.float64),
        rmsd=np.asarray([rmsd], dtype=np.float64),
    )

    topo_npz = Path(bundle.topo_npz)  # type: ignore[attr-defined]
    if not topo_npz.is_file():
        raise FileNotFoundError(topo_npz)

    # Write PDBs in a shared centered frame (native reference frame after align).
    sample_pdb = out_dir / "iid_sample_near_min.pdb"
    native_pdb = out_dir / "native_1uao.pdb"
    # Pad aligned/native back into full topo width if needed.
    structure, n_struct = load_topo(topo_npz)
    sample_full = np.zeros((n_struct, 3), dtype=np.float64)
    native_full = np.zeros((n_struct, 3), dtype=np.float64)
    n_write = min(n_struct, aligned.shape[0], native.shape[0])
    sample_full[:n_write] = aligned[:n_write]
    native_full[:n_write] = native[:n_write]
    _write_pdb(sample_full, topo_npz, sample_pdb)
    _write_pdb(native_full, topo_npz, native_pdb)

    png = out_dir / "iid_vs_native_overlay.png"
    _plot_overlay(
        sample_aligned=aligned,
        native=native,
        hill_indices=hill_indices,
        sample_cv=sample_cv,
        native_cv=(float(native_cv[0]), float(native_cv[1])),
        rmsd=rmsd,
        out_png=png,
    )

    summary = {
        "target_cv_from_iid_mean": list(target),
        "n_draw": int(args.n_draw),
        "picked_index": int(idx),
        "picked_cv": list(sample_cv),
        "dist_to_target": float(dist),
        "native_cv": [float(native_cv[0]), float(native_cv[1])],
        "cv_delta_sample_minus_native": [
            float(sample_cv[0] - native_cv[0]),
            float(sample_cv[1] - native_cv[1]),
        ],
        "heavy_atom_rmsd_angstrom": float(rmsd),
        "native_pdb_source": str(native_pdb_path),
        "n_atoms_aligned": int(aligned.shape[0]),
        "all_drawn_cvs": cvs[:, :2].tolist(),
        "artifacts": {
            "sample_pdb": str(sample_pdb),
            "native_pdb": str(native_pdb),
            "overlay_png": str(png),
        },
    }
    (out_dir / "iid_vs_native_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    print(f"wrote {png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
