#!/usr/bin/env python3
"""Regenerate MDD TPS+OPES FES plots from saved terminal ensemble + OPES STATE.

Use when TPS sampling is still running or finished without a full re-run, e.g. to
refresh sample hexbins, native X1* markers, or compare panels after rebuilding
the MD reference with ``--cv-reference boltz_x1``.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import torch

from tps_cofolding.evaluation.mdd_fes import (
    collect_model_cv_samples,
    collect_target_cvs_boltz_x1,
    estimate_fes_from_ligand_cv_arrays,
    find_target,
    native_boltz_cv_values,
    native_holo_cv_values,
    resolve_mdd_boltz_topology,
    save_fes_artifacts,
)
from tps_cofolding.evaluation.tps.opes_fes_estimate import (
    estimate_opes_kernel_fes,
    write_opes_fes_plot_artifacts,
)
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.bias.opes_postprocess.state_io import load_plumed_state

logger = logging.getLogger(__name__)

_DEFAULT_KBT = 2.4943398
_DEFAULT_BARRIER = 50.0


def _load_opes_from_plumed(
    path: Path,
    *,
    kbt: float = _DEFAULT_KBT,
    barrier: float = _DEFAULT_BARRIER,
    device: str = "cpu",
) -> TorchOPESBias:
    """Restore OPES bias from a PLUMED STATE file (not JSON checkpoint)."""
    state = load_plumed_state(path)
    bias = TorchOPESBias(
        ndim=int(state["ndim"]),
        kbt=float(state.get("kbt", kbt)),
        barrier=float(state.get("barrier", barrier)),
        biasfactor=float(state["biasfactor"]),
        epsilon=float(state["epsilon"]),
        kernel_cutoff=float(state["kernel_cutoff"]),
        compression_threshold=float(state.get("compression_threshold", 1.0)),
        explore=bool(state.get("explore", False)),
        device=device,
        dtype=torch.float64,
    )
    bias.load_state_dict(state)
    return bias


def _plot_native_cv(
    target_name: str,
    cv_names: tuple[str, str],
    *,
    repo_root: Path,
    topo_npz: Path,
    native_ang: np.ndarray,
) -> tuple[float, float]:
    """Boltz X1* RMSD marker plus a sane contact count for plotting."""
    boltz = native_boltz_cv_values(
        native_ang,
        cv_names,
        topo_npz=topo_npz,
    )
    holo = native_holo_cv_values(target_name, cv_names, repo_root=repo_root)
    name_x, name_y = cv_names
    idx = {name_x: 0, name_y: 1}
    contact = float(boltz[idx[name_y]])
    if not np.isfinite(contact) or contact > 1000.0:
        contact = float(holo[idx[name_y]])
        logger.warning(
            "Native Boltz contact unreliable (%.1f); using deposited holo contact %.1f for plot marker",
            boltz[idx[name_y]],
            contact,
        )
    return (float(boltz[idx[name_x]]), contact)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _compute_sample_cvs(
    coords_ang: np.ndarray,
    native_ang: np.ndarray,
    topo_npz: Path,
    *,
    batch_size: int,
) -> np.ndarray:
    n = int(coords_ang.shape[0])
    if n == 0:
        return np.empty((0, 2), dtype=np.float64)
    parts: list[np.ndarray] = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        chunk = coords_ang[start:end]
        samples = collect_model_cv_samples(
            chunk,
            native_ang,
            "regen",
            topo_npz=topo_npz,
        )
        parts.append(
            np.column_stack(
                [samples.ligand_rmsd.reshape(-1), samples.ligand_contacts.reshape(-1)],
            ),
        )
        logger.info("Computed terminal CVs %d/%d", end, n)
    return np.vstack(parts)


def _build_interim_reference(
    target_name: str,
    out_path: Path,
    *,
    stride: int,
    max_frames: int | None,
    repo_root: Path,
) -> Path:
    target = find_target(target_name, repo_root=repo_root)
    samples = collect_target_cvs_boltz_x1(
        target,
        repo_root=repo_root,
        stride=stride,
        max_frames_per_traj=max_frames,
    )
    result = estimate_fes_from_ligand_cv_arrays(
        samples.ligand_rmsd,
        samples.ligand_contacts,
        target_name,
        output_dir=None,
        plot_title_suffix=f" (interim stride={stride})",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_fes_artifacts(
        result,
        out_path.parent,
        artifact_stem=out_path.stem,
        cv_reference="boltz_x1",
    )
    logger.info(
        "Wrote interim Boltz X1* reference (%d frames, stride=%d) -> %s",
        samples.n_frames,
        stride,
        out_path,
    )
    return out_path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", required=True, help="MDD target id, e.g. 1a9u")
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="TPS output dir (default: outputs/mdd_tps_fes/{target})",
    )
    ap.add_argument(
        "--ensemble",
        type=Path,
        default=None,
        help="Terminal ensemble NPZ (default: {output-dir}/tps_terminal_ensemble.npz)",
    )
    ap.add_argument(
        "--opes-state",
        type=Path,
        default=None,
        help="PLUMED OPES STATE (default: {output-dir}/opes_state.dat)",
    )
    ap.add_argument(
        "--reference-fes",
        type=Path,
        default=None,
        help="MD reference FES NPZ for compare panel",
    )
    ap.add_argument(
        "--build-interim-ref",
        action="store_true",
        help="Build stride-subsampled Boltz X1* reference NPZ before plotting",
    )
    ap.add_argument("--interim-stride", type=int, default=50)
    ap.add_argument("--interim-max-frames", type=int, default=None)
    ap.add_argument(
        "--plot-suffix",
        default="regen",
        help="Insert before .png, e.g. model_fes_x_y_regen.png (default: regen)",
    )
    ap.add_argument("--cv-x", default="ligand_rmsd")
    ap.add_argument("--cv-y", default="ligand_contacts")
    ap.add_argument("--n-grid-points", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    root = _repo_root()
    out_dir = args.output_dir or (root / "outputs" / "mdd_tps_fes" / args.target)
    ensemble_path = args.ensemble or (out_dir / "tps_terminal_ensemble.npz")
    opes_state_path = args.opes_state or (out_dir / "opes_state.dat")

    _, topo_npz, native_ang = resolve_mdd_boltz_topology(args.target, repo_root=root)
    cv_names = (args.cv_x, args.cv_y)
    native_cv = _plot_native_cv(
        args.target,
        cv_names,
        repo_root=root,
        topo_npz=Path(topo_npz),
        native_ang=native_ang,
    )
    logger.info(
        "Native plot marker: %s=%.4f nm, %s=%.1f",
        args.cv_x,
        native_cv[0],
        args.cv_y,
        native_cv[1],
    )

    z = np.load(ensemble_path)
    coords = np.asarray(z["coords"], dtype=np.float64)
    partial = int(z["partial"]) if "partial" in z.files else 0
    logger.info(
        "Loaded terminal ensemble %s: %d frames (partial=%s)",
        ensemble_path,
        coords.shape[0],
        partial,
    )

    sample_cvs = _compute_sample_cvs(
        coords,
        native_ang,
        Path(topo_npz),
        batch_size=args.batch_size,
    )
    logger.info(
        "Terminal CV ranges: rmsd [%.3f, %.3f] nm, contacts [%.0f, %.0f]",
        sample_cvs[:, 0].min(),
        sample_cvs[:, 0].max(),
        sample_cvs[:, 1].min(),
        sample_cvs[:, 1].max(),
    )

    reference_fes = args.reference_fes
    if args.build_interim_ref:
        interim = out_dir / f"interim_ref_boltz_x1_stride{args.interim_stride}.npz"
        reference_fes = _build_interim_reference(
            args.target,
            interim,
            stride=args.interim_stride,
            max_frames=args.interim_max_frames,
            repo_root=root,
        )
    elif reference_fes is None:
        default_ref = root / "outputs" / "mdd_fes" / args.target / "fes_ligand_rmsd_ligand_contacts.npz"
        if default_ref.is_file():
            reference_fes = default_ref

    opes_bias = _load_opes_from_plumed(opes_state_path, device=args.device)
    logger.info("Loaded OPES STATE: %d kernels from %s", int(opes_bias.n_kernels), opes_state_path)

    opes_result = estimate_opes_kernel_fes(
        opes_bias,
        args.target,
        args.cv_x,
        args.cv_y,
        output_dir=None,
        cv_names=(args.cv_x, args.cv_y),
        reference_fes=reference_fes,
        n_grid_points=args.n_grid_points,
        sample_cvs=sample_cvs,
        native_cv=native_cv,
        device=args.device,
    )

    suffix = args.plot_suffix.strip()
    rich_path = out_dir / f"model_fes_{args.cv_x}_{args.cv_y}_{suffix}.png"
    compare_path = out_dir / f"model_fes_{args.cv_x}_{args.cv_y}_{suffix}_compare.png"

    from tps_cofolding.evaluation.tps import opes_fes_estimate as ope

    import matplotlib.pyplot as plt

    ope.plot_opes_tps_fes_rich(
        opes_result,
        rich_path,
        opes_bias=opes_bias,
        sample_cvs=sample_cvs,
        native_cv=native_cv,
        dpi=args.dpi,
    )
    plt.close("all")
    if reference_fes is not None:
        ope.plot_opes_kernel_fes_compare(
            opes_result,
            reference_fes,
            compare_path,
            opes_bias=opes_bias,
            native_cv=native_cv,
            dpi=args.dpi,
        )
        plt.close("all")
        logger.info("Wrote compare plot -> %s", compare_path)
    logger.info("Wrote rich plot -> %s", rich_path)


if __name__ == "__main__":
    main()
