"""Tests for per-case metrics orchestration and JSON export (Section 3)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from tps_cofolding.evaluation.suite import basins as basins_mod
from tps_cofolding.evaluation.suite import precision as precision_mod
from tps_cofolding.evaluation.suite.config import BenchmarkCase, ReferenceSpec
from tps_cofolding.evaluation.suite.recall import success_at_b
from tps_cofolding.evaluation.suite import report


def _synthetic_terminal_and_refs() -> tuple[np.ndarray, dict[str, np.ndarray], int, int]:
    rng = np.random.default_rng(7)
    ref_a = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
        dtype=np.float64,
    )
    # Scaled 5x relative to A: Kabsch RMSD(A, B) ~3.0 Angstrom (~0.3 nm after
    # the Angstrom->nm conversion in compute_case_cv_values), comfortably
    # above both the 0.25 nm recall tau and the 0.1 nm basin threshold used
    # below, while per-state noise (~0.002 nm) stays well inside both.
    ref_b = np.array(
        [[0, 0, 0], [5, 0, 0], [0, 5, 0], [0, 0, 5]],
        dtype=np.float64,
    )
    n = 6
    noise = 0.02
    frames_a = ref_a[None] + noise * rng.standard_normal((n // 2, 4, 3))
    frames_b = ref_b[None] + noise * rng.standard_normal((n // 2, 4, 3))
    terminal = np.concatenate([frames_a, frames_b], axis=0)
    references = {"A": ref_a, "B": ref_b}
    tau = 0.25
    from tps_cofolding.evaluation.suite import basins as basins_mod

    cv_values = basins_mod.compute_case_cv_values(terminal, _dummy_case(), references)
    k_expected = int(np.sum(cv_values["rmsd_to_A"] <= tau))
    return terminal, references, n, k_expected


def _dummy_case() -> BenchmarkCase:
    return BenchmarkCase(
        id="dummy",
        tier="multistate",
        references={
            "A": ReferenceSpec(native_x1_npz="dummy/a.npz"),
            "B": ReferenceSpec(native_x1_npz="dummy/b.npz"),
        },
    )


class TestComputeCaseMetrics:
    def test_synthetic_case_metrics(self, monkeypatch: pytest.MonkeyPatch) -> None:
        terminal, references, n, k_expected = _synthetic_terminal_and_refs()

        case = BenchmarkCase(
            id="synthetic_multistate",
            tier="multistate",
            references={
                "A": ReferenceSpec(native_x1_npz="dummy/a.npz"),
                "B": ReferenceSpec(native_x1_npz="dummy/b.npz"),
            },
            basins={"A": {"rmsd_to_A": (0.0, 0.1)}},
            target_state="A",
            budget={"b": 3, "n_boot": 200},
            thresholds={"tau_rmsd_nm": 0.25},
        )

        monkeypatch.setattr(
            report._basins,
            "load_case_references",
            lambda _case, repo_root=None: references,
        )

        opes_weights = np.ones(n, dtype=np.float64)
        metrics = report.compute_case_metrics(
            case,
            terminal,
            opes_weights=opes_weights,
            opes_fes=None,
            scores=None,
            pb_valid=None,
            lddt_pli=None,
        )

        assert metrics["case_id"] == "synthetic_multistate"
        assert metrics["tier"] == "multistate"
        assert metrics["n_terminal_samples"] == n
        assert metrics["budget"] == {"b": 3, "b_precision": 3, "n_boot": 200}
        assert metrics["stratification"] == {}
        assert metrics["ranking"] is None
        assert metrics["landscape"] is None

        recall = metrics["recall"]
        assert recall is not None
        assert recall["k"] == k_expected
        assert recall["n"] == n
        assert recall["tau"] == 0.25
        assert recall["success_at_b"] == success_at_b(k_expected, n, 3)

        precision = metrics["precision"]
        assert precision["basin_membership_counts"]["A"] == recall["k"]
        assert precision["per_state_precision"] == pytest.approx(recall["k"] / n)


    def test_per_state_precision_populated_without_matching_basin(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Regression test: precision's target-state resolution must mirror recall's.

        Reproduces the bug where ``per_state_precision`` was gated on
        ``case.target_state in basin_masks`` in addition to the RMSD-CV
        check, so it went missing whenever a case had a valid
        ``rmsd_to_{target_state}`` CV but no basin literally named after
        the target state (a common, valid manifest shape for e.g.
        ``multistate``/``transfer`` tiers that don't define basins at all).
        """
        terminal, references, n, k_expected = _synthetic_terminal_and_refs()

        case = BenchmarkCase(
            id="no_basin_for_target",
            tier="multistate",
            references={
                "A": ReferenceSpec(native_x1_npz="dummy/a.npz"),
                "B": ReferenceSpec(native_x1_npz="dummy/b.npz"),
            },
            basins={},  # no basin named "A" -> target_state not in basin_masks
            target_state="A",
            budget={"b": 3, "n_boot": 200},
            thresholds={"tau_rmsd_nm": 0.25},
        )

        monkeypatch.setattr(
            report._basins,
            "load_case_references",
            lambda _case, repo_root=None: references,
        )

        metrics = report.compute_case_metrics(case, terminal)

        recall = metrics["recall"]
        assert recall is not None
        assert recall["k"] == k_expected

        precision = metrics["precision"]
        assert precision["basin_membership_counts"] == {}
        assert "per_state_precision" in precision
        assert precision["per_state_precision"] == pytest.approx(k_expected / n)

    def test_ranking_block_populated_with_scores(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Confirms report.py wires scores through to ranking_decomposition/ranking_auroc."""
        terminal, references, n, _k_expected = _synthetic_terminal_and_refs()

        case = BenchmarkCase(
            id="ranking_case",
            tier="multistate",
            references={
                "A": ReferenceSpec(native_x1_npz="dummy/a.npz"),
                "B": ReferenceSpec(native_x1_npz="dummy/b.npz"),
            },
            basins={"A": {"rmsd_to_A": (0.0, 0.1)}},
            target_state="A",
            budget={"b": 3, "n_boot": 50},
            thresholds={"tau_rmsd_nm": 0.25},
        )
        monkeypatch.setattr(
            report._basins,
            "load_case_references",
            lambda _case, repo_root=None: references,
        )

        scores = np.arange(n, dtype=np.float64)
        metrics = report.compute_case_metrics(case, terminal, scores=scores)

        ranking = metrics["ranking"]
        assert ranking is not None
        for key in ("best", "top", "random", "gap", "auroc"):
            assert key in ranking
        assert math.isfinite(ranking["best"])
        assert math.isfinite(ranking["top"])
        assert math.isfinite(ranking["random"])
        assert math.isfinite(ranking["auroc"])
        assert 0.0 <= ranking["auroc"] <= 1.0

    def test_thermodynamic_populations_populated(self, monkeypatch: pytest.MonkeyPatch) -> None:
        terminal, references, n, _k_expected = _synthetic_terminal_and_refs()

        case = BenchmarkCase(
            id="thermo_case",
            tier="multistate",
            references={
                "A": ReferenceSpec(native_x1_npz="dummy/a.npz"),
                "B": ReferenceSpec(native_x1_npz="dummy/b.npz"),
            },
            basins={
                "A": {"rmsd_to_A": (0.0, 0.1)},
                "B": {"rmsd_to_B": (0.0, 0.1)},
            },
            target_state="A",
            budget={"b": 3},
        )
        monkeypatch.setattr(
            report._basins,
            "load_case_references",
            lambda _case, repo_root=None: references,
        )

        opes_weights = np.ones(n, dtype=np.float64)
        metrics = report.compute_case_metrics(case, terminal, opes_weights=opes_weights)

        pops = metrics["precision"]["thermodynamic_populations"]
        assert set(pops) == {"A", "B"}

        cv_values = basins_mod.compute_case_cv_values(terminal, case, references)
        masks = basins_mod.basin_membership(cv_values, case.basins)
        # All-ones weights -> weighted population reduces to the plain basin
        # membership fraction.
        assert pops["A"] == pytest.approx(float(masks["A"].mean()))
        assert pops["B"] == pytest.approx(float(masks["B"].mean()))

    def test_pb_valid_precision_populated(self, monkeypatch: pytest.MonkeyPatch) -> None:
        terminal, references, n, _k_expected = _synthetic_terminal_and_refs()

        case = BenchmarkCase(
            id="pbvalid_case",
            tier="multistate",
            references={
                "A": ReferenceSpec(native_x1_npz="dummy/a.npz"),
                "B": ReferenceSpec(native_x1_npz="dummy/b.npz"),
            },
            basins={"A": {"rmsd_to_A": (0.0, 0.1)}},
            target_state="A",
            budget={"b": 3},
            thresholds={"lddt_pli_min": 0.8},
        )
        monkeypatch.setattr(
            report._basins,
            "load_case_references",
            lambda _case, repo_root=None: references,
        )

        assert n == 6
        pb_valid = np.array([True, False, True, True, False, True])
        lddt_pli = np.array([0.9, 0.9, 0.5, 0.85, 0.9, 0.2])
        metrics = report.compute_case_metrics(
            case, terminal, pb_valid=pb_valid, lddt_pli=lddt_pli
        )

        precision = metrics["precision"]
        assert "pb_valid_precision" in precision

        cv_values = basins_mod.compute_case_cv_values(terminal, case, references)
        tau = float(
            case.thresholds.get(
                "tau_rmsd_nm",
                case.thresholds.get("tau_rmsd", 0.25),
            )
        )
        tau_mask = cv_values["rmsd_to_A"] <= tau
        expected = precision_mod.pb_valid_precision(tau_mask, pb_valid, lddt_pli, thr=0.8)
        assert precision["pb_valid_precision"] == pytest.approx(expected)

    def test_landscape_block_populated(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Confirms report.py resolves md_reference_fes via repo_root and wires fes_rmse_kbt."""
        from tps_cofolding.evaluation.tps.opes_fes_estimate import OpesKernelFesResult

        terminal, references, _n, _k_expected = _synthetic_terminal_and_refs()

        x = np.linspace(0.0, 1.0, 5)
        y = np.linspace(0.0, 1.0, 5)
        xx, yy = np.meshgrid(x, y, indexing="xy")
        fes = 0.5 * (xx - 0.3) ** 2 + 0.5 * (yy - 0.7) ** 2
        fes -= np.min(fes)
        fes_x = np.min(fes, axis=0)
        fes_y = np.min(fes, axis=1)

        rel_ref_path = Path("ref_fes.npz")
        np.savez(
            tmp_path / rel_ref_path,
            x_centres=x,
            y_centres=y,
            fes_2d=fes,
            fes_x=fes_x,
            fes_y=fes_y,
            kbt=1.0,
        )

        opes_fes = OpesKernelFesResult(
            target_name="test",
            cv_x="cv_x",
            cv_y="cv_y",
            x_centres=x,
            y_centres=y,
            fes_2d_kbt=fes.copy(),
            fes_x_kbt=fes_x,
            fes_y_kbt=fes_y,
            kbt=1.0,
            n_kernels=10,
        )

        case = BenchmarkCase(
            id="landscape_case",
            tier="multistate",
            references={
                "A": ReferenceSpec(native_x1_npz="dummy/a.npz"),
                "B": ReferenceSpec(native_x1_npz="dummy/b.npz"),
            },
            target_state="A",
            budget={"b": 3},
            md_reference_fes=str(rel_ref_path),
        )
        monkeypatch.setattr(
            report._basins,
            "load_case_references",
            lambda _case, repo_root=None: references,
        )

        metrics = report.compute_case_metrics(
            case, terminal, opes_fes=opes_fes, repo_root=tmp_path
        )

        landscape = metrics["landscape"]
        assert landscape is not None
        assert "fes_rmse_kbt" in landscape
        assert math.isfinite(landscape["fes_rmse_kbt"])
        assert landscape["fes_rmse_kbt"] >= 0.0

    def test_recall_and_precision_fall_back_to_basin_mask(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """target_state names a basin, not a reference state -> no rmsd_to_{target}.

        Both recall and precision must fall back to the basin-mask-based
        computation (basin "bound" is defined here via the "rmsd_to_A" CV,
        not via a reference state literally named "bound").
        """
        terminal, references, n, _k_expected = _synthetic_terminal_and_refs()

        case = BenchmarkCase(
            id="basin_only_target",
            tier="pli_leakage",
            references={
                "A": ReferenceSpec(native_x1_npz="dummy/a.npz"),
                "B": ReferenceSpec(native_x1_npz="dummy/b.npz"),
            },
            basins={"bound": {"rmsd_to_A": (0.0, 0.1)}},
            target_state="bound",
            budget={"b": 3, "n_boot": 50},
        )
        monkeypatch.setattr(
            report._basins,
            "load_case_references",
            lambda _case, repo_root=None: references,
        )

        metrics = report.compute_case_metrics(case, terminal)

        cv_values = basins_mod.compute_case_cv_values(terminal, case, references)
        masks = basins_mod.basin_membership(cv_values, case.basins)
        k_hand = int(masks["bound"].sum())

        recall = metrics["recall"]
        assert recall is not None
        assert recall["k"] == k_hand
        assert recall["n"] == n
        assert "tau" not in recall  # basin-mask path, not the RMSD-tau path
        assert recall["success_at_b"] == success_at_b(k_hand, n, 3)

        precision = metrics["precision"]
        assert precision["basin_membership_counts"]["bound"] == k_hand
        assert precision["per_state_precision"] == pytest.approx(k_hand / n)

    def test_weighted_metrics_with_stored_cvs(self, monkeypatch: pytest.MonkeyPatch) -> None:
        terminal, references, n, k_expected = _synthetic_terminal_and_refs()
        sample_cvs = np.column_stack(
            [
                np.linspace(0.0, 1.0, n),
                np.linspace(2.0, 3.0, n),
            ]
        )
        weights = np.linspace(1.0, 2.0, n)

        case = BenchmarkCase(
            id="weighted_stored_cv",
            tier="multistate",
            references={
                "A": ReferenceSpec(native_x1_npz="dummy/a.npz"),
                "B": ReferenceSpec(native_x1_npz="dummy/b.npz"),
            },
            basins={
                "low_x": {"cv_x": (0.0, 0.5)},
                "high_x": {"cv_x": (0.5, 1.0)},
            },
            target_state="A",
            budget={"b": 3, "n_boot": 100},
            thresholds={"tau_rmsd_nm": 0.25},
        )
        monkeypatch.setattr(
            report._basins,
            "load_case_references",
            lambda _case, repo_root=None: references,
        )

        metrics = report.compute_case_metrics(
            case,
            terminal,
            opes_weights=weights,
            sample_cvs=sample_cvs,
            cv_names=["cv_x", "cv_y"],
            reweighting={
                "method": "metad_tiwary_parrinello",
                "bias_method": "metad",
                "bias_engine": "plumed",
            },
        )

        recall = metrics["recall"]
        assert recall is not None
        assert "weighted_success_at_b" in recall
        assert math.isfinite(recall["weighted_success_at_b"])

        precision = metrics["precision"]
        assert "weighted_per_state_precision" in precision
        assert "thermodynamic_populations" in precision
        assert set(precision["thermodynamic_populations"]) == {"high_x", "low_x"}
        assert metrics["reweighting"]["method"] == "metad_tiwary_parrinello"

    def test_thermodynamic_populations_without_explicit_weights(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        terminal, references, n, _k_expected = _synthetic_terminal_and_refs()

        case = BenchmarkCase(
            id="implicit_weights_thermo",
            tier="multistate",
            references={
                "A": ReferenceSpec(native_x1_npz="dummy/a.npz"),
                "B": ReferenceSpec(native_x1_npz="dummy/b.npz"),
            },
            basins={
                "A": {"rmsd_to_A": (0.0, 0.1)},
                "B": {"rmsd_to_B": (0.0, 0.1)},
            },
            target_state="A",
            budget={"b": 3},
        )
        monkeypatch.setattr(
            report._basins,
            "load_case_references",
            lambda _case, repo_root=None: references,
        )

        metrics = report.compute_case_metrics(case, terminal)
        assert "thermodynamic_populations" in metrics["precision"]


class TestWriteCaseMetricsJson:
    def test_round_trip(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        terminal, references, n, k_expected = _synthetic_terminal_and_refs()

        case = BenchmarkCase(
            id="json_test",
            tier="multistate",
            references={
                "A": ReferenceSpec(native_x1_npz="dummy/a.npz"),
                "B": ReferenceSpec(native_x1_npz="dummy/b.npz"),
            },
            basins={"A": {"rmsd_to_A": (0.0, 0.1)}},
            target_state="A",
            budget={"b": 3},
        )
        monkeypatch.setattr(
            report._basins,
            "load_case_references",
            lambda _case, repo_root=None: references,
        )

        metrics = report.compute_case_metrics(case, terminal)
        out_path = report.write_case_metrics_json(metrics, tmp_path)
        assert out_path.is_file()

        loaded = json.loads(out_path.read_text(encoding="utf-8"))
        assert loaded["case_id"] == "json_test"
        assert loaded["n_terminal_samples"] == n
        assert loaded["recall"]["k"] == k_expected
        assert loaded["precision"]["basin_membership_counts"]["A"] == k_expected
