#!/usr/bin/env python3
"""Regenerate GB99dms TPS FES compare plots from saved terminal ensemble or model NPZ.

When ``opes_state.dat`` exists with deposited kernels, writes OPES kernel STATE
compare (``plot_opes_kernel_fes_compare``).  Otherwise falls back to GPR on TPS
terminal CVs (``plot_model_vs_reference_fes_gpr``), which is the usual case when
``--opes-pace`` exceeds ``--n-mc-steps``.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import torch

from tps_cofolding.evaluation.asbs_sampler_evaluator import (
    ca_indices_from_atom_keys,
    compute_generated_cv_samples_nm,
)
from tps_cofolding.evaluation.gb99dms_fes import (
    _KBT_300K_KJ_MOL,
    estimate_fes_from_cv_arrays,
    load_native_coords_angstrom,
    plot_model_vs_reference_fes_gpr,
    target_fes_result_from_npz,
)
from tps_cofolding.evaluation.tps.opes_fes_estimate import (
    estimate_opes_kernel_fes,
    plot_opes_kernel_fes_compare,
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


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _native_cv_nm(
    target: str,
    *,
    repo_root: Path,
    native_cache_dir: Path,
    boltz_prep_dir: Path,
) -> tuple[float, float]:
    from tps_cofolding.backends.boltz.boltz_prep_validation import load_all_atom_inventory

    prep_dir = boltz_prep_dir / f"boltz_prep_{target}" / "processed"
    aa_topo = load_all_atom_inventory(prep_dir)
    if aa_topo is None:
        raise FileNotFoundError(f"all_atom_inventory missing under {prep_dir}")
    ca_indices = ca_indices_from_atom_keys(aa_topo.atom_keys)
    native_ang = load_native_coords_angstrom(
        target,
        cache_dir=native_cache_dir,
        repo_root=repo_root,
    )
    native_np = np.asarray(native_ang, dtype=np.float64)
    if native_np.ndim == 2:
        native_np = native_np[np.newaxis, ...]
    rg_nm, rmsd_nm = compute_generated_cv_samples_nm(native_np, native_ang, ca_indices)
    return float(rg_nm[0]), float(rmsd_nm[0])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", required=True)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--reference-fes", type=Path, default=None)
    ap.add_argument("--model-fes", type=Path, default=None)
    ap.add_argument("--ensemble", type=Path, default=None)
    ap.add_argument("--opes-state", type=Path, default=None)
    ap.add_argument("--native-cache-dir", type=Path, default=Path("cache/bm_targets/gb99dms"))
    ap.add_argument(
        "--boltz-prep-dir",
        type=Path,
        default=Path("cache/boltz_prep/gb99dms"),
    )
    ap.add_argument("--cv-x", choices=("rg", "rmsd"), default="rg")
    ap.add_argument("--cv-y", choices=("rg", "rmsd"), default="rmsd")
    ap.add_argument("--plot-suffix", default="regen")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    root = _repo_root()
    out_dir = args.output_dir or (root / "outputs" / "gb99dms_tps_fes" / args.target)
    model_npz = args.model_fes or (out_dir / f"opes_fes_{args.cv_x}_{args.cv_y}.npz")
    ref_npz = args.reference_fes or (
        root / "outputs" / "gb99dms_fes" / args.target / f"fes_{args.cv_x}_{args.cv_y}.npz"
    )
    opes_state = args.opes_state or (out_dir / "opes_state.dat")
    suffix = args.plot_suffix.strip()
    compare_path = out_dir / f"model_fes_{args.cv_x}_{args.cv_y}_{suffix}_compare.png"

    native_cv = _native_cv_nm(
        args.target,
        repo_root=root,
        native_cache_dir=args.native_cache_dir,
        boltz_prep_dir=args.boltz_prep_dir,
    )
    logger.info("Native X1* marker: rg=%.4f nm, rmsd=%.4f nm", native_cv[0], native_cv[1])

    if opes_state.is_file():
        state = load_plumed_state(opes_state)
        n_kernels = len(state.get("kernels") or [])
        if n_kernels > 0:
            opes_bias = _load_opes_from_plumed(opes_state, device=args.device)
            ensemble = args.ensemble or (out_dir / "tps_terminal_ensemble.npz")
            sample_cvs = None
            if ensemble.is_file():
                z = np.load(ensemble)
                if "rg" in z.files and "rmsd" in z.files:
                    sample_cvs = np.column_stack([z["rg"], z["rmsd"]])
            opes_result = estimate_opes_kernel_fes(
                opes_bias,
                args.target,
                args.cv_x,
                args.cv_y,
                output_dir=None,
                cv_names=(args.cv_x, args.cv_y),
                reference_fes=ref_npz,
                sample_cvs=sample_cvs,
                native_cv=native_cv,
                device=args.device,
            )
            plot_opes_kernel_fes_compare(
                opes_result,
                ref_npz,
                compare_path,
                opes_bias=opes_bias,
                native_cv=native_cv,
                dpi=args.dpi,
            )
            logger.info("Wrote OPES kernel compare (%d kernels) -> %s", n_kernels, compare_path)
            return

    if model_npz.is_file():
        model_result = target_fes_result_from_npz(model_npz)
        logger.info(
            "Loaded model FES NPZ: n_frames=%d methods=%s",
            model_result.n_frames,
            ",".join(model_result.methods),
        )
    else:
        from tps_cofolding.backends.boltz.boltz_prep_validation import load_all_atom_inventory
        from tps_cofolding.evaluation.gb99dms_fes import collect_model_cv_samples

        ensemble = args.ensemble or (out_dir / "tps_terminal_ensemble.npz")
        z = np.load(ensemble)
        coords = np.asarray(z["coords"], dtype=np.float64)
        native_ang = load_native_coords_angstrom(
            args.target,
            cache_dir=args.native_cache_dir,
            repo_root=root,
        )
        prep_dir = args.boltz_prep_dir / f"boltz_prep_{args.target}" / "processed"
        aa_topo = load_all_atom_inventory(prep_dir)
        if aa_topo is None:
            raise FileNotFoundError(f"all_atom_inventory missing under {prep_dir}")
        ca_indices = ca_indices_from_atom_keys(aa_topo.atom_keys)
        samples = collect_model_cv_samples(coords, native_ang, ca_indices, args.target)
        model_result = estimate_fes_from_cv_arrays(
            samples.rg,
            samples.rmsd,
            args.target,
            cv_x=args.cv_x,
            cv_y=args.cv_y,
            kbt=_KBT_300K_KJ_MOL,
        )
        logger.info("Re-estimated model GPR FES from %d terminal frames", samples.n_frames)

    plot_model_vs_reference_fes_gpr(
        model_result,
        ref_npz,
        compare_path,
        native_cv=native_cv,
        dpi=args.dpi,
        model_panel_title=(
            f"{args.target}: TPS terminals (GPR, N={model_result.n_frames})"
        ),
    )
    logger.info("Wrote GPR compare -> %s", compare_path)


if __name__ == "__main__":
    main()
