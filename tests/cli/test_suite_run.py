"""Unit tests for ``tps_cofolding.cli.suite_run`` (mocked; no GPU/Boltz run)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import typer
import yaml
from typer.testing import CliRunner

from tps_cofolding.backends.boltz.reactivity import check_reactive_sigma
from tps_cofolding.cli.suite_run import (
    build_reactivity_fn_from_case,
    infer_target_from_case,
    register_run_command,
    run_benchmark_case_mdd,
)
from tps_cofolding.evaluation.suite.config import BenchmarkCase, ReferenceSpec
from tps_cofolding.evaluation.tps.fes_runner import TpsFesCollection
from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.opes_fes_estimate import OpesKernelFesResult


def _write_x1_cache(path: Path, coords: np.ndarray) -> None:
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


def _reference_coords() -> np.ndarray:
    return np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _mdd_case(
    *,
    thresholds: dict | None = None,
    case_id: str = "mdd_1a9u_pli_leakage",
    native_x1_npz: str = "cache/bm_targets/mdd/1a9u_native_x1.npz",
) -> BenchmarkCase:
    return BenchmarkCase(
        id=case_id,
        tier="pli_leakage",
        references={
            "bound": ReferenceSpec(native_x1_npz=native_x1_npz),
        },
        cv=("ligand_rmsd", "ligand_contacts"),
        cv_reference_state="bound",
        topo_npz="cache/boltz_prep/mdd/1a9u/processed/structures/1a9u.npz",
        basins={
            "bound": {
                "ligand_rmsd": (0.0, 0.25),
                "ligand_contacts": (8.0, 999.0),
            },
        },
        thresholds=thresholds or {"tau_rmsd_nm": 0.25},
        target_state="bound",
        budget={"b": 10, "n_boot": 1000},
    )


def _synthetic_collection(n: int = 4) -> TpsFesCollection:
    ref = _reference_coords()
    coords = np.tile(ref[None], (n, 1, 1))
    weights = np.ones(n, dtype=np.float64)
    traj = torch.zeros(2, 1, ref.shape[0], 3)
    sigmas = torch.tensor([1.0, 0.1])
    path = TPSPath(trajectory=traj, sigmas=sigmas)
    opes_fes = OpesKernelFesResult(
        target_name="1a9u",
        cv_x="ligand_rmsd",
        cv_y="ligand_contacts",
        x_centres=np.linspace(0.0, 1.0, 5),
        y_centres=np.linspace(0.0, 10.0, 5),
        fes_2d_kbt=np.zeros((5, 5)),
        fes_x_kbt=np.zeros(5),
        fes_y_kbt=np.zeros(5),
        kbt=0.593,
        n_kernels=3,
        method="opes_state",
    )
    return TpsFesCollection(
        terminal_coords_ang=coords,
        opes_weights=weights,
        stats=[{"accepted": True}],
        final_path=path,
        opes_fes=opes_fes,
    )


class TestBuildReactivityFnFromCase:
    def test_with_sigma_ranges(self) -> None:
        case = _mdd_case(
            thresholds={
                "sigma_a_range": [0.8, 1.0],
                "sigma_b_range": [0.0, 0.2],
            },
        )
        fn = build_reactivity_fn_from_case(case)
        assert fn is not None
        assert fn([0.9, 0.5, 0.1]) == check_reactive_sigma(
            [0.9, 0.5, 0.1], 0.8, 1.0, 0.0, 0.2
        )

    def test_without_sigma_ranges_returns_none(self) -> None:
        case = _mdd_case(thresholds={"tau_rmsd_nm": 0.25})
        assert build_reactivity_fn_from_case(case) is None


class TestInferTargetFromCase:
    def test_from_case_id(self) -> None:
        case = _mdd_case()
        assert infer_target_from_case(case) == "1a9u"

    def test_from_reference_path_fallback(self) -> None:
        case = _mdd_case(
            case_id="custom_case",
            native_x1_npz="cache/bm_targets/mdd/2nq6_native_x1.npz",
        )
        assert infer_target_from_case(case) == "2nq6"


class TestRunBenchmarkCaseMdd:
    def test_passes_reactivity_fn_to_run_mdd_tps_fes(self) -> None:
        case = _mdd_case(
            thresholds={
                "sigma_a_range": [0.8, 1.0],
                "sigma_b_range": [0.0, 0.2],
            },
        )
        collection = _synthetic_collection()
        kernel = MagicMock()
        opes_bias = MagicMock()
        cv_fn = MagicMock()
        topo_npz = Path("/tmp/topo.npz")
        output_dir = Path("/tmp/out")

        with patch(
            "tps_cofolding.cli.suite_run.run_mdd_tps_fes",
            return_value=(None, None, collection),
        ) as mock_run:
            result = run_benchmark_case_mdd(
                case,
                kernel,
                _reference_coords(),
                topo_npz=topo_npz,
                output_dir=output_dir,
                opes_bias=opes_bias,
                cv_fn=cv_fn,
                n_mc_steps=50,
            )

        assert result is collection
        mock_run.assert_called_once()
        _, kwargs = mock_run.call_args
        assert kwargs["reactivity_fn"] is not None
        assert kwargs["reactivity_fn"]([0.9, 0.1]) == check_reactive_sigma(
            [0.9, 0.1], 0.8, 1.0, 0.0, 0.2
        )
        assert mock_run.call_args[0][2] == "1a9u"


class TestSuiteRunCli:
    def _build_manifest(self, tmp_path: Path) -> tuple[Path, Path]:
        ref = _reference_coords()
        cache_path = tmp_path / "1a9u_native_x1.npz"
        _write_x1_cache(cache_path, ref)

        manifest_path = tmp_path / "case.yaml"
        manifest = {
            "id": "mdd_1a9u_pli_leakage",
            "tier": "pli_leakage",
            "references": {
                "bound": {"native_x1_npz": str(cache_path)},
            },
            "cv": [],
            "cv_reference_state": "bound",
            "target_state": "bound",
            "thresholds": {"tau_rmsd_nm": 0.25},
            "budget": {"b": 10, "n_boot": 200},
        }
        manifest_path.write_text(yaml.safe_dump(manifest), encoding="utf-8")

        topo_path = tmp_path / "topo.npz"
        np.savez(topo_path, atom_names=np.array(["C"]))

        campaign_yaml = tmp_path / "campaign.yaml"
        campaign_yaml.write_text("system:\n  name: test\n", encoding="utf-8")
        return manifest_path, campaign_yaml

    def test_cli_run_writes_metrics_json(self, tmp_path: Path) -> None:
        manifest_path, campaign_yaml = self._build_manifest(tmp_path)
        output_dir = tmp_path / "run_out"
        collection = _synthetic_collection(n=6)

        ref = _reference_coords()
        session = SimpleNamespace(
            device="cpu",
            atom_mask=np.ones((1, len(ref)), dtype=np.float32),
            controller=SimpleNamespace(
                enable_boltz_denoiser_compile=MagicMock(),
            ),
            bundle=SimpleNamespace(
                all_atom_topology=SimpleNamespace(topo_npz=tmp_path / "topo.npz"),
                topo_npz=tmp_path / "topo.npz",
            ),
            n_sde_steps=32,
            cfg={"system": {"diffusion_steps": 32}},
        )

        app = typer.Typer()

        @app.command("score")
        def _score_stub() -> None:
            """Stub so Typer keeps run as a named subcommand."""

        register_run_command(app)

        with (
            patch(
                "tps_cofolding.cli.suite_run._lazy_build_boltz_eval_session",
                return_value=session,
            ) as mock_session,
            patch(
                "tps_cofolding.cli.suite_run.run_benchmark_case_mdd",
                return_value=collection,
            ) as mock_case_run,
            patch(
                "tps_cofolding.cli.suite_run.make_mdd_ligand_cv_fn",
                return_value=MagicMock(),
            ),
            patch(
                "tps_cofolding.cli.suite_run.build_bias_from_config",
                return_value=MagicMock(),
            ) as mock_bias,
            patch(
                "tps_cofolding.cli.suite_run._lazy_build_tps_kernel",
                return_value=MagicMock(),
            ),
            patch(
                "tps_cofolding.cli.suite_run._lazy_resolve_eval_n_sde_steps",
                return_value=32,
            ),
            patch(
                "tps_cofolding.cli.suite_run._lazy_native_boltz_cv_values",
                return_value=(0.1, 8.0),
            ),
            patch(
                "tps_cofolding.cli.suite_run._lazy_boltz_yaml_for_mdd_target",
                return_value=tmp_path / "boltz.yaml",
            ),
            patch(
                "tps_cofolding.cli.suite_run.compute_case_metrics",
                return_value={
                    "case_id": "mdd_1a9u_pli_leakage",
                    "tier": "pli_leakage",
                    "n_terminal_samples": 6,
                    "recall": {"success_at_b": 1.0, "k": 6, "n": 6, "tau": 0.25},
                    "precision": {"basin_membership_counts": {"bound": 6}},
                    "ranking": None,
                    "landscape": None,
                    "budget": {"b": 10, "b_precision": 10, "n_boot": 200},
                    "stratification": {},
                },
            ),
            patch(
                "tps_cofolding.cli.suite_run.save_opes_kernel_fes_npz",
            ) as mock_save_fes,
        ):
            result = CliRunner().invoke(
                app,
                [
                    "run",
                    "--manifest",
                    str(manifest_path),
                    "--yaml",
                    str(campaign_yaml),
                    "--output",
                    str(output_dir),
                    "--device",
                    "cpu",
                    "--n-mc-steps",
                    "10",
                ],
            )

        if result.exit_code != 0:
            raise AssertionError(
                f"CLI failed (exit={result.exit_code}): "
                f"output={result.output!r} exception={result.exception!r}"
            )

        mock_session.assert_called_once()
        mock_case_run.assert_called_once()
        mock_save_fes.assert_called_once()

        metrics_path = output_dir / "metrics.json"
        assert metrics_path.is_file(), result.output
        with metrics_path.open(encoding="utf-8") as fh:
            metrics = json.load(fh)
        assert metrics["case_id"] == "mdd_1a9u_pli_leakage"
        assert metrics["n_terminal_samples"] == 6
        assert metrics["recall"] is not None

    def test_missing_manifest_exits_nonzero(self, tmp_path: Path) -> None:
        _, campaign_yaml = self._build_manifest(tmp_path)
        app = typer.Typer()

        @app.command("score")
        def _score_stub() -> None:
            """Stub so Typer keeps run as a named subcommand."""

        register_run_command(app)

        result = CliRunner().invoke(
            app,
            [
                "run",
                "--manifest",
                str(tmp_path / "missing.yaml"),
                "--yaml",
                str(campaign_yaml),
                "--output",
                str(tmp_path / "out"),
            ],
        )
        assert result.exit_code != 0
