"""Tests for benchmark-case bias CV builder and rmsd_to_* registry parity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from tps_cofolding.evaluation.suite import basins as basins_mod
from tps_cofolding.evaluation.suite.config import BenchmarkCase, ReferenceSpec, load_benchmark_case
from tps_cofolding.evaluation.suite.cv_builder import (
    build_reference_state_tensors,
    make_benchmark_case_cv_fn,
    native_case_cv_values,
    validate_case_cv_entries,
)
from tps_cofolding.physics.bias.cv_registry import (
    is_rmsd_to_state_cv_name,
)


def _ref_a() -> np.ndarray:
    return np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
        dtype=np.float64,
    )


def _ref_b() -> np.ndarray:
    return np.array(
        [[0, 0, 0], [5, 0, 0], [0, 5, 0], [0, 0, 5]],
        dtype=np.float64,
    )


def _two_state_case(*, cv: tuple[str, ...]) -> BenchmarkCase:
    return BenchmarkCase(
        id="two_state",
        tier="multistate",
        references={
            "A": ReferenceSpec(native_x1_npz="dummy/a.npz"),
            "B": ReferenceSpec(native_x1_npz="dummy/b.npz"),
        },
        cv=cv,
        cv_reference_state="A" if any(not is_rmsd_to_state_cv_name(c) for c in cv) else None,
        target_state="A",
        thresholds={"tau_rmsd_nm": 0.25},
    )


class TestRmsdToStateCvRegistry:
    def test_gpu_matches_basins_numpy_on_synthetic_frames(self) -> None:
        rng = np.random.default_rng(3)
        ref_a = _ref_a()
        ref_b = _ref_b()
        n = 8
        noise = 0.02
        frames_a = ref_a[None] + noise * rng.standard_normal((n // 2, 4, 3))
        frames_b = ref_b[None] + noise * rng.standard_normal((n // 2, 4, 3))
        terminal = np.concatenate([frames_a, frames_b], axis=0)
        references = {"A": ref_a, "B": ref_b}
        case = _two_state_case(cv=("rmsd_to_A", "rmsd_to_B"))

        cv_fn, names, ndim = make_benchmark_case_cv_fn(case, references)
        assert names == ("rmsd_to_A", "rmsd_to_B")
        assert ndim == 2

        gpu_cvs = []
        for frame in terminal:
            t = torch.as_tensor(frame, dtype=torch.float64)
            gpu_cvs.append(cv_fn(t).detach().cpu().numpy())
        gpu_mat = np.stack(gpu_cvs, axis=0)

        computed = basins_mod.compute_case_cv_values(terminal, case, references)
        np.testing.assert_allclose(gpu_mat[:, 0], computed["rmsd_to_A"], rtol=0, atol=1e-6)
        np.testing.assert_allclose(gpu_mat[:, 1], computed["rmsd_to_B"], rtol=0, atol=1e-6)

    def test_native_self_rmsd_near_zero(self) -> None:
        ref_a = _ref_a()
        references = {"A": ref_a}
        case = BenchmarkCase(
            id="single",
            tier="multistate",
            references={"A": ReferenceSpec(native_x1_npz="dummy/a.npz")},
            cv=("rmsd_to_A",),
            target_state="A",
        )
        values = native_case_cv_values(case, references, ref_a)
        assert len(values) == 1
        assert values[0] < 0.01

    def test_region_atom_indices_match_basins(self) -> None:
        ref_a = _ref_a()
        references = {"A": ref_a}
        case = BenchmarkCase(
            id="region",
            tier="multistate",
            references={
                "A": ReferenceSpec(
                    native_x1_npz="dummy/a.npz",
                    region_atom_indices=(0, 1),
                ),
            },
            cv=("rmsd_to_A",),
        )
        terminal = ref_a[None] + 0.05 * np.random.default_rng(0).standard_normal((1, 4, 3))
        cv_fn, _, _ = make_benchmark_case_cv_fn(case, references)
        gpu_val = float(cv_fn(torch.as_tensor(terminal[0], dtype=torch.float64)).item())
        computed = basins_mod.compute_case_cv_values(terminal, case, references)
        assert gpu_val == pytest.approx(float(computed["rmsd_to_A"][0]), abs=1e-6)


class TestValidateCaseCvEntries:
    def test_rejects_unknown_rmsd_to_state(self) -> None:
        case = BenchmarkCase(
            id="bad",
            tier="multistate",
            references={"A": ReferenceSpec(native_x1_npz="a.npz")},
            cv=("rmsd_to_missing",),
        )
        with pytest.raises(ValueError, match="unknown state"):
            validate_case_cv_entries(case)

    def test_rmsd_to_only_does_not_require_cv_reference_state(self) -> None:
        case = BenchmarkCase(
            id="ok",
            tier="multistate",
            references={"A": ReferenceSpec(native_x1_npz="a.npz")},
            cv=("rmsd_to_A",),
        )
        validate_case_cv_entries(case)

    def test_mixed_cv_requires_cv_reference_state(self) -> None:
        case = BenchmarkCase(
            id="mixed",
            tier="pli_leakage",
            references={"bound": ReferenceSpec(native_x1_npz="b.npz")},
            cv=("rmsd_to_bound", "ligand_contacts"),
        )
        with pytest.raises(ValueError, match="cv_reference_state"):
            validate_case_cv_entries(case)

    def test_ligand_cv_requires_topo_npz(self) -> None:
        case = BenchmarkCase(
            id="lig",
            tier="pli_leakage",
            references={"bound": ReferenceSpec(native_x1_npz="b.npz")},
            cv=("ligand_rmsd",),
            cv_reference_state="bound",
        )
        with pytest.raises(ValueError, match="topo_npz"):
            validate_case_cv_entries(case)


class TestLoadBenchmarkCaseRmsdToValidation:
    def test_loader_rejects_invalid_rmsd_to_state(self, tmp_path: Path) -> None:
        manifest = {
            "id": "bad_manifest",
            "tier": "multistate",
            "references": {"A": {"native_x1_npz": "a.npz"}},
            "cv": ["rmsd_to_B"],
        }
        path = tmp_path / "case.yaml"
        path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
        with pytest.raises(ValueError, match="unknown state"):
            load_benchmark_case(path)


class TestMakeGpuCvFnReferenceStates:
    def test_build_reference_state_tensors(self) -> None:
        ref_a = _ref_a()
        specs = {"A": ReferenceSpec(native_x1_npz="a.npz", region_atom_indices=(0, 1))}
        tensors = build_reference_state_tensors({"A": ref_a}, specs)
        ref_t, mask = tensors["A"]
        assert ref_t.shape == (4, 3)
        assert mask is not None
        assert int(mask.sum()) == 2
