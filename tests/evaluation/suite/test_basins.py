"""Tests for reference loading, CV computation, and basin membership (Section 3)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tps_cofolding.backends.boltz.reactivity import check_reactive_sigma
from tps_cofolding.evaluation.suite.basins import (
    basin_membership,
    compute_case_cv_values,
    load_case_references,
    load_reference_coords,
    rmsd_by_state_matrix,
    sigma_reactivity_fn_from_thresholds,
)
from tps_cofolding.evaluation.suite.config import BenchmarkCase, ReferenceSpec


def _write_x1_cache(path: Path, coords: np.ndarray) -> None:
    """Write a minimal native_x1 npz matching load_x1_cache expectations."""
    x1 = coords.astype(np.float32)
    atom_mask = np.ones(len(coords), dtype=np.float32)
    np.savez(
        path,
        x1=x1,
        atom_mask=atom_mask,
        cache_version="test",
        x1_source="test",
        pdb_id="test",
        target_name="test",
        h_provenance="test",
    )


class TestLoadReferenceCoords:
    def test_loads_synthetic_cache(self, tmp_path: Path) -> None:
        coords = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        cache_path = tmp_path / "ref.npz"
        _write_x1_cache(cache_path, coords)

        spec = ReferenceSpec(native_x1_npz=str(cache_path))
        loaded = load_reference_coords(spec, repo_root=tmp_path)
        np.testing.assert_allclose(loaded, coords, rtol=0, atol=1e-6)
        assert loaded.shape == (4, 3)
        assert loaded.dtype == np.float64

    def test_batch_dim_squeezed(self, tmp_path: Path) -> None:
        coords = np.random.randn(4, 3).astype(np.float32)
        cache_path = tmp_path / "ref_batched.npz"
        x1_batched = coords[None, ...]
        atom_mask = np.ones(4, dtype=np.float32)
        np.savez(cache_path, x1=x1_batched, atom_mask=atom_mask)

        spec = ReferenceSpec(native_x1_npz=str(cache_path))
        loaded = load_reference_coords(spec, repo_root=tmp_path)
        np.testing.assert_allclose(loaded, coords.astype(np.float64), rtol=0, atol=1e-5)

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        spec = ReferenceSpec(native_x1_npz=str(tmp_path / "missing.npz"))
        with pytest.raises(FileNotFoundError, match="native_x1_npz"):
            load_reference_coords(spec, repo_root=tmp_path)


class TestLoadCaseReferences:
    def test_loads_all_states(self, tmp_path: Path) -> None:
        ref_a = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
        ref_b = ref_a + 10.0
        path_a = tmp_path / "a.npz"
        path_b = tmp_path / "b.npz"
        _write_x1_cache(path_a, ref_a)
        _write_x1_cache(path_b, ref_b)

        case = BenchmarkCase(
            id="test",
            tier="multistate",
            references={
                "A": ReferenceSpec(native_x1_npz=str(path_a)),
                "B": ReferenceSpec(native_x1_npz=str(path_b)),
            },
        )
        refs = load_case_references(case, repo_root=tmp_path)
        np.testing.assert_allclose(refs["A"], ref_a)
        np.testing.assert_allclose(refs["B"], ref_b)


def _ref_a() -> np.ndarray:
    return np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _ref_b() -> np.ndarray:
    """Distinct geometry (not a pure translation of A — Kabsch RMSD would be ~0).

    Scaled by 5x relative to A so the Kabsch RMSD(A, B) is ~3.0 Angstrom
    (~0.3 nm after the Angstrom->nm conversion applied by
    ``compute_case_cv_values``), comfortably above the 0.1 nm basin
    threshold used below, while per-state noise (~0.002 nm) stays well
    inside it — this keeps the synthetic basin separation meaningful in nm.
    """
    return np.array(
        [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        dtype=np.float64,
    )
def _make_two_state_case(
    ref_a: np.ndarray,
    ref_b: np.ndarray,
    *,
    path_a: str,
    path_b: str,
) -> BenchmarkCase:
    return BenchmarkCase(
        id="synthetic",
        tier="multistate",
        references={
            "A": ReferenceSpec(native_x1_npz=path_a),
            "B": ReferenceSpec(native_x1_npz=path_b),
        },
        basins={
            "A": {"rmsd_to_A": (0.0, 0.1)},
            "B": {"rmsd_to_B": (0.0, 0.1)},
        },
        target_state="A",
    )


class TestComputeCaseCvValues:
    def test_padded_terminal_truncated_to_reference_width(self, tmp_path: Path) -> None:
        ref_a = _ref_a()
        path_a = tmp_path / "a.npz"
        _write_x1_cache(path_a, ref_a)
        n_ref = ref_a.shape[0]
        n_pad = n_ref + 9
        padded = np.zeros((n_pad, 3), dtype=np.float64)
        padded[:n_ref] = ref_a
        rng = np.random.default_rng(7)
        terminal = padded[None] + 0.02 * rng.standard_normal((4, n_pad, 3))
        case = _make_two_state_case(ref_a, ref_a, path_a=str(path_a), path_b=str(path_a))
        references = {"A": ref_a}
        cv_values = compute_case_cv_values(terminal, case, references)
        assert np.all(np.isfinite(cv_values["rmsd_to_A"]))

    def test_narrow_terminal_padded_to_reference_width(self, tmp_path: Path) -> None:
        ref_a = _ref_a()
        path_a = tmp_path / "a.npz"
        _write_x1_cache(path_a, ref_a)
        n_ref = ref_a.shape[0]
        n_term = n_ref - 2
        rng = np.random.default_rng(11)
        terminal = ref_a[:n_term][None] + 0.02 * rng.standard_normal((3, n_term, 3))
        case = _make_two_state_case(ref_a, ref_a, path_a=str(path_a), path_b=str(path_a))
        references = {"A": ref_a}
        cv_values = compute_case_cv_values(terminal, case, references)
        assert np.all(np.isfinite(cv_values["rmsd_to_A"]))

    def test_per_state_rmsd_ranks_frames(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(42)
        ref_a = _ref_a()
        ref_b = _ref_b()
        path_a = tmp_path / "a.npz"
        path_b = tmp_path / "b.npz"
        _write_x1_cache(path_a, ref_a)
        _write_x1_cache(path_b, ref_b)

        n = 8
        noise = 0.02
        frames_a = ref_a[None] + noise * rng.standard_normal((n // 2, 4, 3))
        frames_b = ref_b[None] + noise * rng.standard_normal((n // 2, 4, 3))
        terminal = np.concatenate([frames_a, frames_b], axis=0)

        case = _make_two_state_case(ref_a, ref_b, path_a=str(path_a), path_b=str(path_b))
        references = {"A": ref_a, "B": ref_b}
        cv_values = compute_case_cv_values(terminal, case, references)

        rmsd_a = cv_values["rmsd_to_A"]
        rmsd_b = cv_values["rmsd_to_B"]
        assert rmsd_a.shape == (n,)
        assert rmsd_b.shape == (n,)

        # First half close to A, second half close to B.
        assert np.mean(rmsd_a[: n // 2]) < np.mean(rmsd_a[n // 2 :])
        assert np.mean(rmsd_b[n // 2 :]) < np.mean(rmsd_b[: n // 2])
        assert np.all(rmsd_a[: n // 2] < 0.1)
        assert np.all(rmsd_b[n // 2 :] < 0.1)


class TestComputeCaseCvValuesGenericAndPerStateIntegration:
    def test_generic_and_per_state_cvs_coexist_on_nm_scale(self, tmp_path: Path) -> None:
        """Locks in the "both nm-scale, safe to mix" contract from the docstring.

        Exercises ``case.cv`` (generic CVs via ``compute_generated_cv_samples``,
        using ``rg``/``rmsd`` which only need ``ca_indices``, no ``topo_npz``)
        together with the per-state Kabsch RMSD path in the same call.
        """
        rng = np.random.default_rng(3)
        ref_a = _ref_a()
        ref_b = _ref_b()
        path_a = tmp_path / "a.npz"
        path_b = tmp_path / "b.npz"
        _write_x1_cache(path_a, ref_a)
        _write_x1_cache(path_b, ref_b)

        n = 4
        noise = 0.02
        terminal = ref_a[None] + noise * rng.standard_normal((n, 4, 3))

        case = BenchmarkCase(
            id="generic_and_per_state",
            tier="multistate",
            references={
                "A": ReferenceSpec(native_x1_npz=str(path_a)),
                "B": ReferenceSpec(native_x1_npz=str(path_b)),
            },
            cv=("rg", "rmsd"),
            cv_reference_state="A",
            ca_indices=(0, 1, 2, 3),
        )
        references = {"A": ref_a, "B": ref_b}
        cv_values = compute_case_cv_values(terminal, case, references)

        # Generic CVs from compute_generated_cv_samples (already nm).
        assert "rg" in cv_values
        assert "rmsd" in cv_values
        assert cv_values["rg"].shape == (n,)
        assert cv_values["rmsd"].shape == (n,)
        assert np.all(np.isfinite(cv_values["rg"]))
        assert np.all(np.isfinite(cv_values["rmsd"]))
        assert np.all(cv_values["rg"] >= 0.0)
        assert np.all(cv_values["rmsd"] >= 0.0)
        # Sanity bound for our small-noise synthetic construction: nm-scale,
        # not accidentally 10x off (Angstrom-scale) due to a unit bug.
        assert np.all(cv_values["rg"] < 10.0)
        assert np.all(cv_values["rmsd"] < 10.0)

        # Per-state RMSD CVs from the Kabsch path (also nm) coexist in the
        # same flat dict without key collisions or unit mismatches.
        assert "rmsd_to_A" in cv_values
        assert "rmsd_to_B" in cv_values
        assert cv_values["rmsd_to_A"].shape == (n,)
        assert np.all(np.isfinite(cv_values["rmsd_to_A"]))
        assert np.all(cv_values["rmsd_to_A"] >= 0.0)
        assert np.all(cv_values["rmsd_to_A"] < 10.0)
        assert np.all(cv_values["rmsd_to_B"] < 10.0)

        # Both the generic "rmsd" (Ca-index Kabsch RMSD to cv_reference_state
        # "A") and "rmsd_to_A" (per-state Kabsch RMSD) should be small for
        # these near-A synthetic frames -- comparable order of magnitude,
        # even though they need not be numerically identical in general.
        assert cv_values["rmsd"].mean() < 0.1
        assert cv_values["rmsd_to_A"].mean() < 0.1


class TestBasinMembership:
    def test_separates_basins(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(0)
        ref_a = _ref_a()
        ref_b = _ref_b()
        n = 6
        noise = 0.02
        frames_a = ref_a[None] + noise * rng.standard_normal((n // 2, 4, 3))
        frames_b = ref_b[None] + noise * rng.standard_normal((n // 2, 4, 3))
        terminal = np.concatenate([frames_a, frames_b], axis=0)

        case = _make_two_state_case(ref_a, ref_b, path_a="a.npz", path_b="b.npz")
        references = {"A": ref_a, "B": ref_b}
        cv_values = compute_case_cv_values(terminal, case, references)
        masks = basin_membership(
            cv_values,
            {"A": {"rmsd_to_A": (0.0, 0.1)}, "B": {"rmsd_to_B": (0.0, 0.1)}},
        )

        np.testing.assert_array_equal(masks["A"][: n // 2], True)
        np.testing.assert_array_equal(masks["A"][n // 2 :], False)
        np.testing.assert_array_equal(masks["B"][: n // 2], False)
        np.testing.assert_array_equal(masks["B"][n // 2 :], True)

    def test_unknown_cv_raises(self) -> None:
        cv_values = {"rmsd_to_A": np.array([0.01, 0.5])}
        with pytest.raises(ValueError, match="unknown CV"):
            basin_membership(cv_values, {"A": {"missing_cv": (0.0, 1.0)}})


class TestRmsdByStateMatrix:
    def test_stacks_columns(self) -> None:
        cv_values = {
            "rmsd_to_A": np.array([0.1, 0.2]),
            "rmsd_to_B": np.array([0.5, 0.3]),
        }
        mat = rmsd_by_state_matrix(cv_values, ["A", "B"])
        expected = np.array([[0.1, 0.5], [0.2, 0.3]])
        np.testing.assert_allclose(mat, expected)

    def test_missing_state_raises(self) -> None:
        cv_values = {"rmsd_to_A": np.array([0.1])}
        with pytest.raises(KeyError, match="rmsd_to_B"):
            rmsd_by_state_matrix(cv_values, ["A", "B"])


class TestSigmaReactivityFn:
    def test_matches_check_reactive_sigma(self) -> None:
        thresholds = {
            "sigma_a_range": [0.8, 1.0],
            "sigma_b_range": [0.0, 0.2],
        }
        fn = sigma_reactivity_fn_from_thresholds(thresholds)
        assert fn is not None
        assert fn([0.9, 0.5, 0.1]) == check_reactive_sigma(
            [0.9, 0.5, 0.1], 0.8, 1.0, 0.0, 0.2
        )
        assert fn([0.5, 0.1]) == check_reactive_sigma(
            [0.5, 0.1], 0.8, 1.0, 0.0, 0.2
        )

    def test_returns_none_when_key_missing(self) -> None:
        assert sigma_reactivity_fn_from_thresholds({}) is None
        assert sigma_reactivity_fn_from_thresholds({"sigma_a_range": [0.0, 1.0]}) is None
        assert sigma_reactivity_fn_from_thresholds({"sigma_b_range": [0.0, 1.0]}) is None
