#!/usr/bin/env python3
"""Model-diagnostic funnel binding FES from a live OneOPES score-tempering checkpoint.

Reweights ``all_replica_samples`` (fallback: ``replica0_samples``) to the model
law ``P_model`` via

    log w = V_explore / kBT + log W_γ

then builds a 1-D FES along ``funnel_proj``, applies the OneOPES / Nat. Protocols
funnel standard-state correction, and overlays real funnel-metadynamics
references:

* OneOPES ``fes_z_natcom.dat`` (geometry-matched quantitative target)
* FM masterclass ``fes.dat`` (context only; different CV / funnel geometry)

Outputs are explicitly labelled as **model diagnostics**, not physical ΔG.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from tps_cofolding.evaluation.tps.funnel_model_fes import (
    align_and_compare,
    funnel_binding_dg_reweight,
    load_plumed_fes,
    load_reference_fes_z,
)
from tps_cofolding.evaluation.tps.oneopes_fes import (
    compute_replica0_reweight_fes,
    filter_replica_samples,
    reweight_log_weights_for_samples,
)
from tps_cofolding.paths import repo_root


def _load_checkpoint_state(checkpoint_dir: Path) -> tuple[dict[str, Any], str]:
    latest = checkpoint_dir / "LATEST"
    if not latest.is_file():
        raise FileNotFoundError(f"Missing {latest}")
    gen = latest.read_text(encoding="utf-8").strip()
    state_path = checkpoint_dir / gen / "rank_000" / "state.pt"
    if not state_path.is_file():
        raise FileNotFoundError(state_path)
    st = torch.load(state_path, map_location="cpu", weights_only=False)
    return st, gen


def _funnel_binding_defaults_from_yaml(yaml_path: Path | None) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "bat_nm": 0.8,
        "uat_nm": 1.8,
        "rfunnel_nm": 0.2,
        "bound_lo_nm": 0.2,
        "bound_hi_nm": 0.8,
        "unbound_lo_nm": 1.5,
        "unbound_hi_nm": 2.0,
        "grid_min": 0.2,
        "grid_max": 2.0,
        "n_bins": 300,
        "sigma": 0.02,
        "burnin_fraction": 0.1,
        "kbt": 2.4943398,
    }
    if yaml_path is None or not yaml_path.is_file():
        return defaults
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    fes = (raw.get("study") or {}).get("fes") or {}
    block = fes.get("funnel_binding") or {}
    for key in list(defaults):
        if key in block and block[key] is not None:
            defaults[key] = block[key]
    if fes.get("burnin_fraction") is not None and "burnin_fraction" not in block:
        defaults["burnin_fraction"] = float(fes["burnin_fraction"])
    bias_kbt = (raw.get("bias") or {}).get("kbt")
    if bias_kbt is not None and "kbt" not in block:
        defaults["kbt"] = float(bias_kbt)
    funnel = (raw.get("study") or {}).get("funnel") or {}
    if "rfunnel_nm" not in block and funnel.get("rcyl_a") is not None:
        defaults["rfunnel_nm"] = float(funnel["rcyl_a"]) * 0.1
    return defaults


def _plot_overlay(
    *,
    z_model: np.ndarray,
    w_model_kj: np.ndarray,
    z_oneopes: np.ndarray | None,
    w_oneopes_kj: np.ndarray | None,
    z_fm: np.ndarray | None,
    w_fm_kj: np.ndarray | None,
    bat_nm: float,
    uat_nm: float,
    unbound_lo_nm: float,
    unbound_hi_nm: float,
    bound_lo_nm: float,
    bound_hi_nm: float,
    title: str,
    output: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)

    def _align(z: np.ndarray, w: np.ndarray) -> np.ndarray:
        mask = (z >= unbound_lo_nm) & (z <= unbound_hi_nm)
        if not mask.any():
            return w - float(np.min(w))
        return w - float(np.mean(w[mask]))

    ax.axvspan(bound_lo_nm, bound_hi_nm, color="#4c72b0", alpha=0.12, label="bound window")
    ax.axvspan(unbound_lo_nm, unbound_hi_nm, color="#55a868", alpha=0.12, label="unbound window")
    ax.axvline(bat_nm, color="#4c72b0", ls="--", lw=1.0, alpha=0.8)
    ax.axvline(uat_nm, color="#55a868", ls="--", lw=1.0, alpha=0.8)

    ax.plot(
        z_model,
        _align(z_model, w_model_kj),
        color="#c44e52",
        lw=2.2,
        label="model (score-tempering)",
    )
    if z_oneopes is not None and w_oneopes_kj is not None:
        ax.plot(
            z_oneopes,
            _align(z_oneopes, w_oneopes_kj),
            color="#4c72b0",
            lw=2.0,
            label="OneOPES ref (fes_z_natcom)",
        )
    if z_fm is not None and w_fm_kj is not None:
        # Context overlay only — clip to the model/OneOPES z-range so the
        # distant FM hard walls do not dominate the y-scale.
        z_lo = float(z_model.min())
        z_hi = float(z_model.max())
        fm_mask = (z_fm >= z_lo) & (z_fm <= z_hi)
        if fm_mask.any():
            ax.plot(
                z_fm[fm_mask],
                _align(z_fm[fm_mask], w_fm_kj[fm_mask]),
                color="#8172b3",
                lw=1.4,
                alpha=0.85,
                label="FM masterclass (context; d1 CV)",
            )

    ax.set_xlim(float(z_model.min()), float(z_model.max()))
    ax.set_xlabel(r"funnel projection $z$ (nm)")
    ax.set_ylabel(r"$W(z) - W_{\mathrm{ref}}$ (kJ/mol)")
    ax.set_title(title, fontsize=10)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.legend(fontsize=8, loc="best")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    root = repo_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=root
        / "outputs/oneopes/trypsin_score_tempering_prod_cuda0/checkpoints",
    )
    parser.add_argument(
        "--campaign-yaml",
        type=Path,
        default=root
        / "data/campaigns/studies/oneopes_trypsin_score_tempering_aggressive.yaml",
    )
    parser.add_argument(
        "--ref-oneopes",
        type=Path,
        default=root / "third_party/OneOPES/Trypsin/fes_z_natcom.dat",
    )
    parser.add_argument(
        "--ref-fm",
        type=Path,
        default=root
        / "third_party/plumed_studies/funnel-masterclass-22-1"
        / "data/post-processing/fes.dat",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--grid-min", type=float, default=None)
    parser.add_argument("--grid-max", type=float, default=None)
    parser.add_argument("--n-bins", type=int, default=None)
    parser.add_argument("--sigma", type=float, default=None)
    parser.add_argument("--bat", type=float, default=None, help="Bound upper edge (nm)")
    parser.add_argument("--uat", type=float, default=None, help="unbound lower edge (nm)")
    parser.add_argument("--rfunnel", type=float, default=None, help="Rcyl (nm)")
    parser.add_argument("--bound-lo", type=float, default=None)
    parser.add_argument("--bound-hi", type=float, default=None)
    parser.add_argument("--unbound-lo", type=float, default=None)
    parser.add_argument("--unbound-hi", type=float, default=None)
    parser.add_argument("--burnin-fraction", type=float, default=None)
    parser.add_argument("--kbt", type=float, default=None)
    parser.add_argument("--cv-index", type=int, default=0)
    args = parser.parse_args(argv)

    defaults = _funnel_binding_defaults_from_yaml(args.campaign_yaml)

    def _pick(cli_val: float | int | None, key: str) -> float | int:
        return defaults[key] if cli_val is None else cli_val

    bat = float(_pick(args.bat, "bat_nm"))
    uat = float(_pick(args.uat, "uat_nm"))
    rfunnel = float(_pick(args.rfunnel, "rfunnel_nm"))
    bound_lo = float(_pick(args.bound_lo, "bound_lo_nm"))
    bound_hi = float(_pick(args.bound_hi, "bound_hi_nm"))
    unbound_lo = float(_pick(args.unbound_lo, "unbound_lo_nm"))
    unbound_hi = float(_pick(args.unbound_hi, "unbound_hi_nm"))
    grid_min = float(_pick(args.grid_min, "grid_min"))
    grid_max = float(_pick(args.grid_max, "grid_max"))
    n_bins = int(_pick(args.n_bins, "n_bins"))
    sigma = float(_pick(args.sigma, "sigma"))
    burnin = float(_pick(args.burnin_fraction, "burnin_fraction"))
    kbt = float(_pick(args.kbt, "kbt"))

    out_dir = args.output_dir or args.checkpoint_dir.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    st, gen = _load_checkpoint_state(args.checkpoint_dir)
    completed_round = int(st.get("completed_round", 0))
    raw_samples = st.get("all_replica_samples") or st.get("replica0_samples") or []
    rows = filter_replica_samples(raw_samples)
    if not rows:
        raise RuntimeError(
            f"no samples in checkpoint {gen} (round={completed_round})",
        )

    log_w = reweight_log_weights_for_samples(
        rows,
        kbt0=kbt,
        tempering_mode="score_tempering",
    )
    fes = compute_replica0_reweight_fes(
        rows,
        cv_index=int(args.cv_index),
        kbt=kbt,
        sigma=sigma,
        grid_min=grid_min,
        grid_max=grid_max,
        n_bins=n_bins,
        burnin_fraction=burnin,
        period=None,
        mintozero=True,
        log_weights=log_w,
    )
    z_model = np.asarray(fes["grid_cv"], dtype=np.float64)
    fes_kbt = np.asarray(fes["fes_kbt"], dtype=np.float64)
    w_model_kj = fes_kbt * kbt
    # Min-shift for plotting / storage (comparison uses unbound alignment).
    w_model_kj_plot = w_model_kj - float(np.min(w_model_kj))

    dg_model = funnel_binding_dg_reweight(
        fes_kbt,
        z_model,
        rfunnel_nm=rfunnel,
        bat_nm=bat,
        uat_nm=uat,
        kbt=kbt,
    )

    compare_oneopes: dict[str, Any] | None = None
    dg_ref_oneopes: dict[str, Any] | None = None
    z_oneopes = w_oneopes = None
    if args.ref_oneopes.is_file():
        z_oneopes, w_oneopes = load_reference_fes_z(args.ref_oneopes)
        dg_ref_oneopes = funnel_binding_dg_reweight(
            w_oneopes / kbt,
            z_oneopes,
            rfunnel_nm=rfunnel,
            bat_nm=bat,
            uat_nm=uat,
            kbt=kbt,
        )
        compare_oneopes = align_and_compare(
            z_model,
            w_model_kj,
            z_oneopes,
            w_oneopes,
            unbound_lo_nm=unbound_lo,
            unbound_hi_nm=unbound_hi,
            bound_lo_nm=bound_lo,
            bound_hi_nm=bound_hi,
            kbt=kbt,
        )
        # Drop large arrays from JSON.
        compare_oneopes = {
            k: v
            for k, v in compare_oneopes.items()
            if k
            not in {
                "w_model_aligned_kj",
                "w_ref_aligned_on_model_kj",
            }
        }

    z_fm = w_fm = None
    fm_caveat = (
        "FM masterclass fes.dat uses ligand–protein distance CV d1 and a "
        "different funnel (Zcc=1.8 nm, Rcyl=0.1 nm); overlay is context-only, "
        "not the quantitative target."
    )
    if args.ref_fm.is_file():
        z_fm, w_fm = load_plumed_fes(args.ref_fm)

    png_path = out_dir / "funnel_model_fes_overlay.png"
    _plot_overlay(
        z_model=z_model,
        w_model_kj=w_model_kj_plot,
        z_oneopes=z_oneopes,
        w_oneopes_kj=w_oneopes,
        z_fm=z_fm,
        w_fm_kj=w_fm,
        bat_nm=bat,
        uat_nm=uat,
        unbound_lo_nm=unbound_lo,
        unbound_hi_nm=unbound_hi,
        bound_lo_nm=bound_lo,
        bound_hi_nm=bound_hi,
        title=(
            f"Model funnel FES diagnostic — round={completed_round}  "
            f"n={fes.get('n_samples', len(rows))}  "
            f"ESS={fes.get('effective_sample_size', float('nan')):.1f}\n"
            f"ΔG_model={dg_model['dg_kcal_mol']:.2f} kcal/mol  "
            "(score-tempering reweight; NOT physical)"
        ),
        output=png_path,
    )

    summary: dict[str, Any] = {
        "diagnostic_only": True,
        "model_law": "P_model via score_tempering (V_explore/kBT + log W_gamma)",
        "checkpoint_gen": gen,
        "completed_round": completed_round,
        "n_samples_total": int(fes.get("n_total", len(rows))),
        "n_samples_used": int(fes.get("n_samples", 0)),
        "effective_sample_size": fes.get("effective_sample_size"),
        "cv_index": int(args.cv_index),
        "cv_name": "funnel_proj",
        "kbt_kj_mol": kbt,
        "grid_min_nm": grid_min,
        "grid_max_nm": grid_max,
        "n_bins": n_bins,
        "sigma_nm": sigma,
        "burnin_fraction": burnin,
        "bat_nm": bat,
        "uat_nm": uat,
        "rfunnel_nm": rfunnel,
        "bound_lo_nm": bound_lo,
        "bound_hi_nm": bound_hi,
        "unbound_lo_nm": unbound_lo,
        "unbound_hi_nm": unbound_hi,
        "z_nm": z_model.tolist(),
        "w_model_kbt": fes_kbt.tolist(),
        "w_model_kj_mol_mintozero": w_model_kj_plot.tolist(),
        "dg_model": dg_model,
        "dg_ref_oneopes": dg_ref_oneopes,
        "compare_vs_oneopes": compare_oneopes,
        "fm_masterclass_caveat": fm_caveat,
        "ref_oneopes_path": str(args.ref_oneopes),
        "ref_fm_path": str(args.ref_fm),
        "overlay_png": str(png_path),
    }
    if (
        dg_ref_oneopes is not None
        and math.isfinite(dg_model["dg_kcal_mol"])
        and math.isfinite(dg_ref_oneopes["dg_kcal_mol"])
    ):
        summary["delta_dg_model_minus_oneopes_kcal"] = (
            float(dg_model["dg_kcal_mol"]) - float(dg_ref_oneopes["dg_kcal_mol"])
        )

    json_path = out_dir / "funnel_model_fes.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"round={completed_round} gen={gen} n={summary['n_samples_used']}")
    print(
        f"ΔG_model={dg_model['dg_kcal_mol']:.3f} kcal/mol "
        f"({dg_model['dg_kj_mol']:.2f} kJ/mol)  [model diagnostic]"
    )
    if dg_ref_oneopes is not None:
        print(
            f"ΔG_OneOPES_ref={dg_ref_oneopes['dg_kcal_mol']:.3f} kcal/mol "
            f"(same integral on fes_z_natcom.dat)"
        )
    if compare_oneopes is not None:
        print(
            f"vs OneOPES: RMSE={compare_oneopes['rmse_kbt']:.3f} kBT  "
            f"MAE={compare_oneopes['mae_kbt']:.3f} kBT  "
            f"Δwell={compare_oneopes['delta_well_depth_kj']:.2f} kJ/mol"
        )
    print(f"Wrote {json_path}")
    print(f"Wrote {png_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
