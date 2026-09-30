#!/usr/bin/env python3
"""Re-derive OPES ``sigma0`` and dump grids for the ground-truth RMSD CVs.

The i.i.d. arms of run sets 1 and 2 dumped their structures, so the CVs of
``GROUND_TRUTH_CVS`` (``scripts/ablation_5x11_campaigns.py``) can be evaluated
on unbiased samples without a GPU: this evaluates the bias CVs of each target
on every ``all_walkers.npz`` of its i.i.d. cells and writes the
``derived_sigma0.json`` records the campaign generator reads (weighted std of
the first two CVs and the sampled box, as
``scripts/derive_oneopes_sigma_from_checkpoints.py`` does from CV dumps).

Example::

    pixi run python scripts/derive_sigma0_from_structure_dumps.py \\
        --targets mek1 1a9u kinase cryptic \\
        --run-roots outputs/ablation_5x11 outputs/ablation_5x11_adaptive_sigma \\
        --out-json data/campaigns/studies/ablation_5x11/derived_sigma0.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from scripts.ablation_5x11_campaigns import GROUND_TRUTH_CVS  # noqa: E402
from scripts.ablation_matrix import TARGET_SLUGS  # noqa: E402
from tps_cofolding.evaluation.tps.fes_bandwidth import (  # noqa: E402
    analysis_grid_from_samples,
    weighted_cv_std,
)

#: Boltz processed structure per target (the live atom layout).
TOPO_NPZ = {
    "mek1": "cache/boltz_prep/hero/boltz_prep_mek1_fzc_7xlp/processed/structures/mek1_fzc_7xlp.npz",
    "1a9u": "cache/boltz_prep/mdd/1a9u/processed/structures/1a9u.npz",
    "kinase": "cache/boltz_prep/pilot/boltz_prep_src_dfg/processed/structures/src_dfg.npz",
    "cryptic": "cache/boltz_prep/pilot/boltz_prep_eftu_cryptic/processed/structures/eftu_cryptic.npz",
}


def bias_cv_names(target: str) -> list[str]:
    spec = GROUND_TRUTH_CVS[target]
    if "bias_cvs" in spec:
        return list(spec["bias_cvs"])
    if target == "kinase":
        return ["rmsd_to_dfg_in", "rmsd_to_dfg_out"]
    if target == "cryptic":
        return ["rmsd_to_apo", "rg"]
    raise KeyError(target)


def build_cv_fn(target: str, *, repo_root: Path = _REPO):
    """The target's bias CVs on ``(B, n_live, 3)`` coordinates, study units (nm)."""
    from tps_cofolding.io.all_atom_topology import boltz_atom_keys_from_topo_npz
    from tps_cofolding.io.boltz_npz_export import load_topo
    from tps_cofolding.physics.bias.cv_registry import make_gpu_cv_fn_from_specs

    spec = GROUND_TRUTH_CVS[target]
    topo = repo_root / TOPO_NPZ[target]
    names = bias_cv_names(target)
    if "xtal_reference" in spec:
        from tps_cofolding.physics.cv.xtal_pose import (
            XtalPoseEvaluator,
            load_xtal_reference,
            make_xtal_cv_functions,
            native_live_coords,
        )

        ref = load_xtal_reference(repo_root / spec["xtal_reference"])
        native = np.nan_to_num(native_live_coords(ref), nan=0.0)
        _structure, n_struct = load_topo(topo)
        evaluator = XtalPoseEvaluator(ref, device="cpu")
        xtal = make_xtal_cv_functions(evaluator, [n for n in names if n.endswith("_xtal")])
        others = [n for n in names if not n.endswith("_xtal")]
        other_fn, _, _ = make_gpu_cv_fn_from_specs(
            others, reference_coords=native[:n_struct], topo_npz=topo, scale_distance_to_nm=True,
        )

        def _cv(coords: torch.Tensor) -> torch.Tensor:
            cols = []
            for name in names:
                if name in xtal:
                    cols.append(xtal[name](coords).reshape(-1))
                else:
                    out = other_fn(coords[:, :n_struct])
                    out = out.reshape(coords.shape[0], -1)
                    cols.append(out[:, others.index(name)])
            return torch.stack(cols, dim=1)

        return _cv, names

    from tps_cofolding.evaluation.tps.studies._kernel_build import (
        _reference_atom_mask_from_npz,
        _selection_masks_from_atom_keys,
    )

    keys = boltz_atom_keys_from_topo_npz(topo)
    n_live = len(keys)
    reference_states: dict[str, Any] = {}
    selections: dict[str, Any] = {}
    for state, ref_spec in spec["reference_states"].items():
        z = np.load(repo_root / ref_spec["native_x1_npz"], allow_pickle=True)
        x1 = np.asarray(z["x1"][0] if z["x1"].ndim == 3 else z["x1"], dtype=np.float64)
        mask = _reference_atom_mask_from_npz(x1, np.asarray(z["atom_mask"]).reshape(-1))
        reference_states[state] = (torch.as_tensor(x1), mask)
        selections[state] = _selection_masks_from_atom_keys(
            {**ref_spec, "chain": ref_spec.get("chain")}, keys, n_live, state=state,
        )
    fn, _, _ = make_gpu_cv_fn_from_specs(
        names,
        reference_states=reference_states,
        reference_state_selections=selections,
        scale_distance_to_nm=True,
    )

    def _cv(coords: torch.Tensor) -> torch.Tensor:
        return fn(coords[:, :n_live]).reshape(coords.shape[0], -1)

    return _cv, names


def iid_structure_dumps(target: str, run_roots: list[Path]) -> list[Path]:
    slug = TARGET_SLUGS[target] if target in TARGET_SLUGS else target
    out: list[Path] = []
    for root in run_roots:
        for cell in (root / target, root / slug):
            out.extend(sorted(cell.glob("iid/checkpoints/step_*/structures/all_walkers.npz")))
    return sorted(set(out))


def sigma0_record(cv: np.ndarray, names: list[str], *, pad_frac: float) -> dict[str, Any]:
    xy = np.asarray(cv[:, :2], dtype=np.float64)
    finite = np.isfinite(xy).all(axis=1)
    xy = xy[finite]
    lw = np.zeros(xy.shape[0])
    sigma0 = weighted_cv_std(xy, lw)
    grid_x, grid_y, n_bins = analysis_grid_from_samples(xy, lw, sigma0, pad_frac=pad_frac)
    return {
        "cv_names": names[:2],
        "sigma0": [float(v) for v in sigma0],
        "sigma_min": [0.2 * float(v) for v in sigma0],
        "grid_min": [float(grid_x[0]), float(grid_y[0])],
        "grid_max": [float(grid_x[1]), float(grid_y[1])],
        "n_bins": [int(n_bins), int(n_bins)],
        "n_samples": int(xy.shape[0]),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", nargs="+", default=sorted(GROUND_TRUTH_CVS))
    ap.add_argument("--run-roots", nargs="+", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True, help="derived_sigma0.json to update in place")
    ap.add_argument("--pad-frac", type=float, default=0.08)
    ap.add_argument("--max-dumps", type=int, default=12, help="most recent structure dumps per target")
    args = ap.parse_args(argv)

    table = json.loads(args.out_json.read_text()) if args.out_json.is_file() else {"targets": {}}
    targets = table.setdefault("targets", {})
    for target in args.targets:
        dumps = iid_structure_dumps(target, [p if p.is_absolute() else _REPO / p for p in args.run_roots])
        if not dumps:
            print(f"{target}: no i.i.d. structure dumps under {args.run_roots}", file=sys.stderr)
            return 1
        dumps = dumps[-args.max_dumps :]
        cv_fn, names = build_cv_fn(target)
        values = []
        for path in dumps:
            coords = torch.as_tensor(np.asarray(np.load(path)["coords"], dtype=np.float64))
            with torch.no_grad():
                values.append(cv_fn(coords).cpu().numpy())
        cv = np.concatenate(values)
        rec = sigma0_record(cv, names, pad_frac=args.pad_frac)
        rec["target"] = target
        rec["run_dir"] = sorted({str(p.parents[3]) for p in dumps})
        rec["source"] = "structure_dumps"
        targets[target] = rec
        print(
            f"{target}: {rec['n_samples']} samples from {len(dumps)} dumps; "
            + "; ".join(
                f"{n} sigma0={s:.4g} box=[{lo:.4g}, {hi:.4g}]"
                for n, s, lo, hi in zip(rec["cv_names"], rec["sigma0"], rec["grid_min"], rec["grid_max"], strict=True)
            ),
        )
    args.out_json.write_text(json.dumps(table, indent=1) + "\n")
    print(f"wrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
