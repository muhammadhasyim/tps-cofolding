"""Optional parity harness against real hero MEK1 artifacts (skips if corrupt)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tps_cofolding.evaluation.asbs_sampler_evaluator import compute_generated_cv_samples
from tps_cofolding.evaluation.tps.fes_runner import make_mdd_ligand_cv_fn
from tps_cofolding.io.npz_safe import NpzLoadError, safe_load_npz

_HERO_NPZ = Path("outputs/hero/mek1_fzc_7xlp/opes_metad_60k/tps_terminal_ensemble.npz")
_TOPO = Path(
    "cache/boltz_prep/hero/boltz_prep_mek1_fzc_7xlp/processed/structures/mek1_fzc_7xlp.npz"
)
_NATIVE = Path("cache/bm_targets/hero/mek1_fzc_7xlp_native_x1.npz")


@pytest.mark.skipif(not _HERO_NPZ.is_file(), reason="hero ensemble artifact missing")
def test_recorded_sample_cvs_match_live_cv_fn_on_hero_subset() -> None:
    if not _TOPO.is_file() or not _NATIVE.is_file():
        pytest.skip("hero topo/native cache missing")

    try:
        with safe_load_npz(_HERO_NPZ) as data:
            coords = data["coords"].astype(np.float64)[:32]
            recorded = data["sample_cvs"].astype(np.float64)[:32]
            cv_names = tuple(str(x) for x in data["cv_names"])
    except NpzLoadError:
        pytest.skip("hero ensemble npz is partial/corrupt (run still writing)")

    from tps_cofolding.data.native_targets.bm_target_pdb import load_x1_cache

    native, _, _, _ = load_x1_cache(_NATIVE)
    native_np = native.detach().cpu().numpy()
    if native_np.ndim == 3:
        native_np = native_np[0]

    if coords.shape[1] != native_np.shape[0]:
        pytest.skip(
            f"atom mismatch coords={coords.shape[1]} native={native_np.shape[0]} "
            "(rebuild all-atom native cache before parity check)"
        )

    cv_fn = make_mdd_ligand_cv_fn(native_np, _TOPO, cv_names=cv_names)
    live = []
    for frame in coords:
        live.append(cv_fn(torch.as_tensor(frame, dtype=torch.float64).unsqueeze(0)).detach().cpu().numpy())
    live_arr = np.asarray(live)

    post = compute_generated_cv_samples(coords, native_np, cv_names, topo_npz=_TOPO)
    post_arr = np.column_stack([post[n] for n in cv_names])

    np.testing.assert_allclose(live_arr, post_arr, rtol=0, atol=1e-4)
    np.testing.assert_allclose(recorded, live_arr, rtol=0, atol=1e-4)
