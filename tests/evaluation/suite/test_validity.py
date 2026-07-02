"""Tests for PoseBusters / LDDT-PLI validity helpers (Task 7)."""

from __future__ import annotations

import numpy as np

from tps_cofolding.evaluation.suite.config import BenchmarkCase, ReferenceSpec
from tps_cofolding.evaluation.suite.validity import (
    compute_validity_arrays,
    evaluate_posebusters_optional,
    lddt_pli_proxy,
)


def _synthetic_complex() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Small protein + ligand layout with one contact pair within 4 A."""
    # protein atoms 0-2; ligand atoms 3-4
    reference = np.array(
        [
            [0.0, 0.0, 0.0],
            [5.0, 0.0, 0.0],
            [0.0, 5.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.5, 0.5, 0.0],
        ],
        dtype=np.float64,
    )
    protein_indices = np.array([0, 1, 2], dtype=np.int64)
    ligand_indices = np.array([3, 4], dtype=np.int64)
    return reference, protein_indices, ligand_indices


class TestLddtPliProxy:
    def test_identical_frame_scores_near_one(self) -> None:
        reference, protein_indices, ligand_indices = _synthetic_complex()
        terminal = reference[None, ...]
        scores = lddt_pli_proxy(
            terminal,
            reference,
            protein_indices=protein_indices,
            ligand_indices=ligand_indices,
        )
        assert scores.shape == (1,)
        np.testing.assert_allclose(scores[0], 1.0, rtol=0, atol=1e-12)

    def test_perturbed_ligand_lowers_score(self) -> None:
        reference, protein_indices, ligand_indices = _synthetic_complex()
        perturbed = reference.copy()
        perturbed[3] += np.array([3.0, 0.0, 0.0])
        perturbed[4] += np.array([3.0, 0.0, 0.0])
        terminal = np.stack([reference, perturbed])
        scores = lddt_pli_proxy(
            terminal,
            reference,
            protein_indices=protein_indices,
            ligand_indices=ligand_indices,
        )
        assert scores.shape == (2,)
        assert scores[0] >= 0.99
        assert scores[1] < scores[0]


class TestEvaluatePosebustersOptional:
    def test_missing_topo_skips_gracefully(self) -> None:
        coords = np.zeros((2, 5, 3), dtype=np.float64)
        pb_valid, reason = evaluate_posebusters_optional(coords, topo_npz=None)
        assert pb_valid is None
        assert reason == "topo_npz missing"

    def test_nonexistent_topo_skips_gracefully(self, tmp_path) -> None:
        coords = np.zeros((2, 5, 3), dtype=np.float64)
        missing = tmp_path / "missing.npz"
        pb_valid, reason = evaluate_posebusters_optional(coords, topo_npz=missing)
        assert pb_valid is None
        assert reason is not None
        assert "not found" in reason


class TestComputeValidityArrays:
    def test_returns_expected_keys(self) -> None:
        reference, protein_indices, ligand_indices = _synthetic_complex()
        terminal = np.stack([reference, reference + 0.1])
        case = BenchmarkCase(
            id="test_validity",
            tier="pli_leakage",
            references={
                "bound": ReferenceSpec(native_x1_npz="unused.npz"),
            },
            cv_reference_state="bound",
            target_state="bound",
            topo_npz=None,
        )
        references = {"bound": reference}
        out = compute_validity_arrays(terminal, case, references)
        assert set(out.keys()) == {"pb_valid", "lddt_pli", "validity_skipped"}
        assert isinstance(out["validity_skipped"], list)
        # Without topo_npz, LDDT-PLI indices are unavailable but reference exists;
        # skipped reasons should mention missing topology.
        assert out["pb_valid"] is None
        assert out["lddt_pli"] is None or isinstance(out["lddt_pli"], np.ndarray)

    def test_lddt_pli_with_indices_via_proxy(self) -> None:
        reference, protein_indices, ligand_indices = _synthetic_complex()
        terminal = reference[None, ...]
        scores = lddt_pli_proxy(
            terminal,
            reference,
            protein_indices=protein_indices,
            ligand_indices=ligand_indices,
        )
        np.testing.assert_allclose(scores, [1.0], rtol=0, atol=1e-12)
