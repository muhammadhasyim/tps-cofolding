"""Query-aligned CA natives and manifests for the six PF0708-transfer targets."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tps_cofolding.core.bridge import (
    kabsch_rmsd_aligned_numpy,
    kabsch_rmsd_aligned_torch,
)
from tps_cofolding.data.native_targets.bm_target_pdb import load_x1_cache
from tps_cofolding.data.native_targets.bm_target_holo import X1_CACHE_VERSION
from tps_cofolding.evaluation.suite.basins import compute_case_cv_values, load_case_references
from tps_cofolding.evaluation.suite.config import load_benchmark_case
from tps_cofolding.paths import repo_root
from tps_cofolding.physics.bias.cv_registry import build_cv
from tests.local_data import needs_local

_REPO = repo_root()
_TM0287V2 = _REPO / "cache" / "bm_targets" / "confornets" / "TM_0287v2_state1_native_x1.npz"
CAMPAIGN_IDS = ("PF0708", "OCC_13226", "TSIB_1728", "TM_1701", "mdfA", "ptsG")
CRYPTIC_IDS = ("O74933", "P0AEX9", "P79345")


def _poly_ala(n: int, *, dz: float = 0.0) -> list[tuple[int, str, tuple[float, float, float]]]:
    return [(i + 1, "ALA", (3.8 * i, 0.0, dz if i % 2 == 0 else -dz)) for i in range(n)]


def _ca_pdb(path: Path, residues: list[tuple[int, str, tuple[float, float, float]]]) -> None:
    lines = []
    serial = 1
    for resid, resname, (x, y, z) in residues:
        lines.append(
            f"ATOM  {serial:5d}  CA  {resname:>3s} A{resid:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           C\n"
        )
        serial += 1
    path.write_text("".join(lines) + "END\n", encoding="utf-8")


def _of3p_query(path: Path, tid: str, sequence: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "queries": {
                    tid: {
                        "chains": [
                            {
                                "molecule_type": "protein",
                                "chain_ids": ["A"],
                                "sequence": sequence,
                            }
                        ]
                    }
                }
            }
        )
        + "\n",
        encoding="utf-8",
    )


def test_write_native_pair_matches_tm0287v2_cache_contract(tmp_path: Path) -> None:
    from tps_cofolding.data.membrane_campaign_natives import write_query_aligned_ca_native_pair

    if not _TM0287V2.is_file():
        pytest.skip("TM_0287v2 native cache missing")
    ref_keys = set(np.load(_TM0287V2).files)
    state1 = tmp_path / "s1.pdb"
    state2 = tmp_path / "s2.pdb"
    _ca_pdb(state1, _poly_ala(12, dz=0.0))
    _ca_pdb(state2, _poly_ala(12, dz=2.0))
    out = write_query_aligned_ca_native_pair(
        query_seq="A" * 12,
        state1_pdb=state1,
        state2_pdb=state2,
        cache_dir=tmp_path / "cache",
        stem_prefix="toy",
        state1_pdb_id="S1_A",
        state2_pdb_id="S2_A",
    )
    for path in (out["state1"], out["state2"]):
        payload = np.load(path)
        assert set(payload.files) == ref_keys
        assert payload["x1"].ndim == 3
        assert payload["x1"].shape[0] == 1
        assert payload["x1"].shape[-1] == 3
        assert payload["x1"].dtype == np.float32
        assert payload["atom_mask"].dtype == np.float32
        assert str(payload["cache_version"]) == X1_CACHE_VERSION
    x1, mask, version, _ = load_x1_cache(out["state1"])
    x2, mask2, _, _ = load_x1_cache(out["state2"])
    assert version == X1_CACHE_VERSION
    assert x1.shape == x2.shape
    assert int(mask.sum().item()) == int(x1.shape[1])
    assert int(mask2.sum().item()) == int(x2.shape[1])
    c1 = x1[0].numpy().astype(np.float64)
    c2 = x2[0].numpy().astype(np.float64)
    assert kabsch_rmsd_aligned_numpy(c1, c1) == pytest.approx(0.0, abs=1e-5)
    assert kabsch_rmsd_aligned_numpy(c1, c2) > 1.0


def test_prepare_target_writes_manifest_schema(tmp_path: Path) -> None:
    from tps_cofolding.data.membrane_campaign_natives import prepare_campaign_target

    root = tmp_path / "repo"
    tid = "toyT"
    query = root / "data" / "of3p_queries" / "confornets" / f"{tid}.json"
    _of3p_query(query, tid, "A" * 12)
    ref_dir = root / "third_party" / "confornets" / "assets" / "membrane" / "test_cases" / tid / "reference"
    ref_dir.mkdir(parents=True)
    _ca_pdb(ref_dir / "IF_A.pdb", _poly_ala(12, dz=0.0))
    _ca_pdb(ref_dir / "OF_A.pdb", _poly_ala(12, dz=2.0))
    paths = prepare_campaign_target(
        tid,
        state1_ref="IF_A",
        state2_ref="OF_A",
        root=root,
        description="unit-test transporter",
    )
    case = load_benchmark_case(paths["manifest"])
    assert case.id == f"confornets_membrane_{tid}"
    assert case.tier == "multistate"
    assert case.cv == ("rmsd_to_state1", "rmsd_to_state2")
    assert case.cv_reference_state == "state1"
    assert "state1" in case.references and "state2" in case.references
    refs = load_case_references(case, repo_root=root)
    cvs = compute_case_cv_values(refs["state1"][None], case, refs)
    assert float(cvs["rmsd_to_state1"][0]) == pytest.approx(0.0, abs=1e-5)
    assert float(cvs["rmsd_to_state2"][0]) > 0.1


@needs_local("cache/bm_targets/confornets")
@pytest.mark.parametrize("tid", CAMPAIGN_IDS)
def test_campaign_manifest_and_natives_exist(tid: str) -> None:
    from tps_cofolding.data.membrane_campaign_natives import CAMPAIGN_MEMBRANE_IDS

    assert tid in CAMPAIGN_MEMBRANE_IDS
    manifest = _REPO / "data" / "benchmarks" / "confornets" / "membrane" / f"{tid}.yaml"
    assert manifest.is_file(), f"missing {manifest}"
    case = load_benchmark_case(manifest)
    assert case.id == f"confornets_membrane_{tid}"
    assert set(case.references) == {"state1", "state2"}
    for state, spec in case.references.items():
        path = _REPO / spec.native_x1_npz
        assert path.is_file(), f"missing {path}"
        payload = np.load(path)
        assert "x1" in payload.files and "atom_mask" in payload.files
        assert payload["x1"].shape[0] == 1
        assert payload["x1"].shape[-1] == 3


@needs_local("cache/bm_targets/confornets")
@pytest.mark.parametrize("tid", CAMPAIGN_IDS)
def test_campaign_cvs_evaluate_on_state1_native(tid: str) -> None:
    """The two-state separation the campaign's own CV sees, which is masked.

    The references carry one row per query residue and a mask marking the
    residues both reference PDBs resolve, with the rest zeroed. Those zeros sit
    at the origin, tens to hundreds of Å from the protein, so a superposition
    that ignores the mask is dominated by them: ptsG reads 93 Å unmasked against
    7.3 Å masked. This goes through ``build_cv``, which is what the study path
    builds, rather than through the deprecated suite scorer, which drops the mask
    on load and so cannot compute this quantity at all.
    """
    manifest = _REPO / "data" / "benchmarks" / "confornets" / "membrane" / f"{tid}.yaml"
    if not manifest.is_file():
        pytest.fail(f"missing manifest {manifest}")
    case = load_benchmark_case(manifest)
    states = {}
    for name, spec in case.references.items():
        x1, mask, _version, _prov = load_x1_cache(_REPO / spec.native_x1_npz)
        states[name] = (x1[0].double(), mask.reshape(1, -1).double())
    assert states["state1"][0].shape == states["state2"][0].shape
    assert torch.equal(states["state1"][1], states["state2"][1])

    # build_cv returns the Kabsch RMSD in the coordinates' own units, so Å here;
    # the nm scaling the study path applies lives in make_gpu_cv_fn_from_specs.
    live = states["state1"][0]
    kwargs = {"reference_states": states}
    rmsd1_a = float(build_cv("rmsd_to_state1", **kwargs)(live))
    rmsd2_a = float(build_cv("rmsd_to_state2", **kwargs)(live))
    sep_a = float(
        kabsch_rmsd_aligned_torch(
            states["state1"][0].unsqueeze(0),
            states["state2"][0].unsqueeze(0),
            mask=states["state1"][1].float(),
        ),
    )
    assert rmsd1_a == pytest.approx(0.0, abs=0.05)
    assert 2.0 <= sep_a <= 15.0
    assert rmsd2_a == pytest.approx(sep_a, abs=0.05)


def _load_rank():
    path = _REPO / "scripts" / "rank_membrane_vs_pf0708.py"
    spec = importlib.util.spec_from_file_location("rank_membrane_vs_pf0708", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@needs_local("cache/bm_targets/confornets")
def test_cryptic_uniprot_caches_are_not_the_six_membrane_targets() -> None:
    rank = _load_rank()
    from tps_cofolding.data.membrane_campaign_natives import query_sequence_from_of3p_json

    campaign_seqs = {
        tid: query_sequence_from_of3p_json(
            _REPO / "data" / "of3p_queries" / "confornets" / f"{tid}.json", tid
        )
        for tid in CAMPAIGN_IDS
    }
    for acc in CRYPTIC_IDS:
        cryptic = query_sequence_from_of3p_json(
            _REPO / "data" / "of3p_queries" / "confornets" / f"{acc}.json", acc
        )
        for tid, seq in campaign_seqs.items():
            ident = rank.global_identity(seq, cryptic)
            same_len = len(seq) == len(cryptic)
            assert ident < 0.50 or not same_len, (
                f"{acc} looks like {tid}: identity={ident:.3f} lens={len(cryptic)}/{len(seq)}"
            )
            assert cryptic != seq
    native_dir = _REPO / "cache" / "bm_targets" / "confornets"
    p0 = np.load(native_dir / "P0AEX9_state1_native_x1.npz")["x1"]
    # mdfA must not reuse the cryptic-pocket MBP cache (different atom width).
    mdfa = native_dir / "mdfA_state1_native_x1.npz"
    if mdfa.is_file():
        assert np.load(mdfa)["x1"].shape[1] != p0.shape[1]
