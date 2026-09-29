"""MDD ``rmsd_to_bound`` references must match the live Boltz atom width."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import torch

from tps_cofolding.evaluation.tps.cv_setup import ensure_mdd_reference_states_match_kernel

_MDD_CAMPAIGN = {
    "system": {
        "benchmark": "mdd",
        "boltz_yaml": "data/boltz_yamls/mdd/tps_panel/1a9u.yaml",
    },
    "study": {
        "native_cache_dir": "cache/bm_targets/mdd",
        "topo_npz": "cache/boltz_prep/mdd/1a9u/processed/structures/1a9u.npz",
        "reference_states": {
            "bound": {
                "native_x1_npz": "cache/bm_targets/mdd/1a9u_native_x1.npz",
            },
        },
    },
}


def test_wide_mdd_holo_reference_is_realigned_to_live_width() -> None:
    """Holo caches built at n_all must be overlaid onto the padded kernel layout."""
    n_live = 2880
    wide = torch.zeros(5664, 3, dtype=torch.float64)
    ref_states = {"bound": (wide, None)}
    sources = {"bound": "mdd_holo"}

    session = MagicMock()
    bundle = MagicMock()
    bundle.atom_mask = torch.ones(1, n_live, dtype=torch.float32)
    session.bundle = bundle

    aligned = torch.randn(n_live, 3, dtype=torch.float64)
    aligned_mask = torch.ones(n_live, dtype=torch.bool)

    with patch(
        "tps_cofolding.evaluation.tps.cv_setup.resolve_all_atom_topology_for_mdd_native",
        return_value=MagicMock(),
    ):
        with patch(
            "tps_cofolding.evaluation.tps.cv_setup._overlay_mdd_holo_reference_on_kernel",
            return_value=(aligned, aligned_mask),
        ) as overlay:
            out = ensure_mdd_reference_states_match_kernel(
                ref_states,
                sources,
                session=session,
                campaign_cfg=_MDD_CAMPAIGN,
                n_live=n_live,
                topo_npz=Path("cache/boltz_prep/mdd/1a9u/processed/structures/1a9u.npz"),
            )
        overlay.assert_called_once()
        _args, kwargs = overlay.call_args
        assert kwargs.get("campaign_cfg") is _MDD_CAMPAIGN
    assert out["bound"][0].shape == (n_live, 3)
    assert out["bound"][1] is not None
    assert int(out["bound"][1].sum()) == n_live


def test_non_mdd_campaign_leaves_references_unchanged() -> None:
    wide = torch.zeros(100, 3, dtype=torch.float64)
    ref_states = {"bound": (wide, None)}
    campaign = {"system": {"benchmark": "hero"}, "study": {}}
    out = ensure_mdd_reference_states_match_kernel(
        ref_states,
        {"bound": "mdd_holo"},
        session=MagicMock(),
        campaign_cfg=campaign,
        n_live=50,
        topo_npz=None,
    )
    assert out is ref_states
    assert out["bound"][0].shape[0] == 100
