"""The live-layout ``bound`` reference of p38alpha with SB203580 (``reproduce/prepare/mdd_bound_reference.py``).

With the reference at the live width the start-up check of the campaign does not re-overlay it, so the p38alpha
campaigns need no ``study.holo_structure``; with the released all-atom reference it does and fails without one.
Data: ``TPS_REPRODUCE_DATA`` (default ``reproduce/data``) holds ``bm_targets/mdd/1a9u_native_x1.npz`` and the
prepared input ``boltz_prep/mdd/1a9u``; ``TPS_MDD_BOUND`` names the built reference (default
``<data>/bm_targets/mdd/1a9u_bound_native_x1.npz``). ``TPS_MDD_DUMP`` (one ``structures/all_walkers.npz`` of the
p38alpha independent-generation cell) and ``TPS_MDD_SAMPLES`` (its ``samples.csv``) enable the comparison with the
values the run recorded. Tests whose data is absent are skipped.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("TPS_REPRODUCE_DATA", ROOT / "reproduce" / "data"))
NATIVE = DATA / "bm_targets" / "mdd" / "1a9u_native_x1.npz"
PREP = DATA / "boltz_prep" / "mdd" / "1a9u"
BOUND = Path(os.environ.get("TPS_MDD_BOUND", DATA / "bm_targets" / "mdd" / "1a9u_bound_native_x1.npz"))
CAMPAIGN = ROOT / "reproduce" / "campaigns" / "matrix" / "oneopes_mdd_1a9u_iid.yaml"

needs_bound = pytest.mark.skipif(not BOUND.is_file(), reason="the live-layout bound reference is not built")


def _mod():
    import importlib

    return importlib.import_module("reproduce.prepare.mdd_bound_reference")


def _campaign(bound: Path) -> dict:
    cfg = yaml.safe_load(CAMPAIGN.read_text())
    cfg = copy.deepcopy(cfg)
    cfg["study"]["reference_states"]["bound"]["native_x1_npz"] = str(bound)
    assert "holo_structure" not in cfg["study"]
    return cfg


def test_rows_follow_the_live_keys():
    src = [("A", 1, "N"), ("A", 1, "H"), ("A", 1, "CA"), ("B", 1, "C1"), ("B", 1, "H1")]
    x1 = np.arange(15, dtype=float).reshape(5, 3)
    mask = np.array([1, 1, 1, 1, 0], dtype=float)
    ref, out = _mod().live_layout_reference(x1, mask, src, [("A", 1, "CA"), ("A", 1, "N"), ("B", 1, "C1")], 4)
    assert ref.tolist() == [[6, 7, 8], [0, 1, 2], [9, 10, 11], [0, 0, 0]]
    assert out.tolist() == [True, True, True, False]
    with pytest.raises(ValueError):
        _mod().live_layout_reference(x1, mask, src, [("A", 2, "CA")], 4)


@needs_bound
def test_the_campaign_needs_no_holo_structure_with_the_live_reference(monkeypatch):
    import tps_cofolding.cvs.campaign_inputs as ci
    import tps_cofolding.cvs.reference_checks as rc
    from tps_cofolding.cvs.reference_states import _load_reference_states, _pad_reference_state

    cfg = _campaign(BOUND)
    states, sources = _load_reference_states(cfg, ["rmsd_to_bound"])
    ref, mask = states["bound"]
    assert tuple(ref.shape) == (2880, 3) and int(mask.sum()) == 2860
    assert sources["bound"] == "mdd_holo_live_layout"
    # a session whose all-atom topology resolves, so the check reaches the width comparison
    monkeypatch.setattr(rc, "resolve_all_atom_topology_for_mdd_native", lambda session, topo: object())

    def no_overlay(*_a, **_k):
        raise AssertionError("the live-width reference must not be re-overlaid")

    monkeypatch.setattr(ci, "_atom_keys_from_kernel_session", no_overlay)
    out = rc.ensure_mdd_reference_states_match_kernel(
        states, sources, session=SimpleNamespace(bundle=None), campaign_cfg=cfg, n_live=2880,
        topo_npz=Path("unused.npz"),
    )
    assert out["bound"][0] is ref
    padded_ref, padded_mask = _pad_reference_state(*out["bound"], 2880, state="bound")
    assert int(padded_mask.sum()) == 2860


@pytest.mark.skipif(not NATIVE.is_file(), reason="the released all-atom reference is not fetched")
def test_the_released_all_atom_reference_needs_the_holo_structure(monkeypatch):
    import tps_cofolding.cvs.campaign_inputs as ci
    import tps_cofolding.cvs.reference_checks as rc
    from tps_cofolding.cvs.reference_states import _load_reference_states

    cfg = _campaign(NATIVE)
    states, sources = _load_reference_states(cfg, ["rmsd_to_bound"])
    assert int(states["bound"][0].shape[0]) == 5664 and sources["bound"] == "mdd_holo"
    monkeypatch.setattr(rc, "resolve_all_atom_topology_for_mdd_native", lambda session, topo: object())
    monkeypatch.setattr(ci, "_atom_keys_from_kernel_session", lambda session, cfg: [("A", 1, "N")])
    with pytest.raises(FileNotFoundError, match="study.holo_structure"):
        rc.ensure_mdd_reference_states_match_kernel(
            states, sources, session=SimpleNamespace(bundle=None), campaign_cfg=cfg, n_live=2880,
            topo_npz=Path("unused.npz"),
        )


@needs_bound
@pytest.mark.skipif(not (NATIVE.is_file() and (PREP / "processed").is_dir()), reason="the inputs are not fetched")
def test_the_rebuild_equals_the_built_reference(tmp_path):
    out = _mod().build(NATIVE, PREP, tmp_path / "bound.npz")
    a, b = np.load(out), np.load(BOUND)
    assert sorted(a.files) == sorted(b.files)
    for key in ("x1", "atom_mask"):
        assert np.array_equal(a[key], b[key])


@needs_bound
@pytest.mark.slow
@pytest.mark.skipif(not (os.environ.get("TPS_MDD_DUMP") and os.environ.get("TPS_MDD_SAMPLES")),
                    reason="set TPS_MDD_DUMP and TPS_MDD_SAMPLES to a structure dump and samples.csv of a 1a9u cell")
def test_the_reference_gives_the_recorded_rmsd_to_bound():
    stats = _mod().check(BOUND, Path(os.environ["TPS_MDD_DUMP"]), Path(os.environ["TPS_MDD_SAMPLES"]))
    # the recorded values carry the GPU's single-precision noise, about 6e-5 nm per sample; no offset
    assert stats["atoms"] == 2860
    assert stats["max_abs"] < 3e-4
    assert abs(stats["mean"]) < 4 * stats["sd"] / np.sqrt(stats["n"])
