"""WS-H15: behavioral tests for workflows/viz/opes_fes.py."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
import torch

from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.bias.opes_postprocess.fes_state import fes_state_grid_cpu
from tps_cofolding.workflows.viz import opes_fes


def _explore_state_dict(*, ndim: int = 2) -> dict:
    bias = TorchOPESBias(
        ndim=ndim,
        kbt=1.0,
        barrier=5.0,
        biasfactor=10.0,
        explore=True,
        device="cpu",
        dtype=torch.float64,
    )
    if ndim == 1:
        cv_a = torch.tensor([7.0], dtype=torch.float64)
        cv_b = torch.tensor([9.5], dtype=torch.float64)
    else:
        cv_a = torch.tensor([7.0, 10.0], dtype=torch.float64)
        cv_b = torch.tensor([9.0, 12.0], dtype=torch.float64)
    bias.batch_update(torch.stack([cv_a, cv_b]), torch.ones(2), base_height=1.0)
    return bias.state_dict()


def _pool_checkpoint(tmp_path: Path, *, outer_round: int = 2) -> Path:
    state = _explore_state_dict()
    path = tmp_path / "pool.pt"
    torch.save(
        {
            "outer_round": outer_round,
            "per_target_opes_state": {
                "biases": {
                    "targets/b.yaml": state,
                    "targets/a.yaml": state,
                },
            },
        },
        path,
    )
    return path


# --- target_label ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("target_key", "expected"),
    [
        ("targets/ubiquitin.yaml", "ubiquitin"),
        ("/abs/path/foo.bar.yaml", "foo.bar"),
        ("plain_name", "plain_name"),
    ],
)
def test_target_label_uses_path_stem(target_key: str, expected: str) -> None:
    assert opes_fes.target_label(target_key) == expected


# --- cv_axes_from_bias_state -----------------------------------------------------


def test_cv_axes_from_bias_state_spans_kernel_centers_with_padding() -> None:
    state = _explore_state_dict()
    rmsd, rg, names = opes_fes.cv_axes_from_bias_state(state, n_points=10, padding_frac=0.15)
    centers = np.asarray([k["center"] for k in state["kernels"]], dtype=np.float64)
    assert names == ["rmsd", "rg"]
    assert rmsd[0] <= centers[:, 0].min()
    assert rmsd[-1] >= centers[:, 0].max()
    assert rg[0] <= centers[:, 1].min()
    assert rg[-1] >= centers[:, 1].max()
    assert len(rmsd) == len(rg) == 10


def test_cv_axes_from_bias_state_defaults_when_no_kernels() -> None:
    state = {"ndim": 2, "kernels": []}
    rmsd, rg, names = opes_fes.cv_axes_from_bias_state(state, n_points=5)
    assert names == ["rmsd", "rg"]
    assert rmsd[0] == pytest.approx(5.0)
    assert rmsd[-1] == pytest.approx(12.0)
    assert rg[0] == pytest.approx(8.0)
    assert rg[-1] == pytest.approx(14.0)


# --- evaluate_pmf_1d -------------------------------------------------------------


def test_evaluate_pmf_1d_matches_cpu_reference_for_1d_bias() -> None:
    state = _explore_state_dict(ndim=1)
    axis, fes = opes_fes.evaluate_pmf_1d(state, cv_index=0, n_points=12)
    ref = fes_state_grid_cpu(state, axis.reshape(-1, 1))
    np.testing.assert_allclose(fes, ref, rtol=0.0, atol=1e-12)


def test_evaluate_pmf_1d_mintozero_minimum_is_zero_for_2d_marginal() -> None:
    state = _explore_state_dict(ndim=2)
    axis, fes = opes_fes.evaluate_pmf_1d(
        state, cv_index=0, n_points=20, n_marginal_points=25, mintozero=True,
    )
    assert float(np.min(fes)) == pytest.approx(0.0, abs=1e-10)


def test_cv_axis_1d_from_bias_state_respects_explicit_range() -> None:
    state = _explore_state_dict()
    axis = opes_fes.cv_axis_1d_from_bias_state(
        state, cv_index=0, axis_range=(1.0, 2.0), n_points=4,
    )
    assert axis.tolist() == pytest.approx([1.0, 1.0 + 1.0 / 3.0, 1.0 + 2.0 / 3.0, 2.0])


# --- grid evaluation -----------------------------------------------------------


def test_evaluate_fes_kbt_grid_shape_matches_axes() -> None:
    state = _explore_state_dict()
    rmsd = np.linspace(7.0, 9.0, 4)
    rg = np.linspace(10.0, 12.0, 5)
    grid = opes_fes.evaluate_fes_kbt_grid(state, rmsd, rg)
    assert grid.shape == (len(rg), len(rmsd))
    assert float(np.min(grid)) == pytest.approx(0.0, abs=1e-8)


def test_evaluate_v_kbt_grid_matches_bias_grid() -> None:
    state = _explore_state_dict()
    bias = TorchOPESBias.from_state_dict(state, device="cpu", dtype=torch.float64)
    rmsd = np.linspace(7.0, 9.0, 3)
    rg = np.linspace(10.0, 12.0, 4)
    vkbt = opes_fes.evaluate_v_kbt_grid(bias, rmsd, rg)
    assert vkbt.shape == (len(rg), len(rmsd))
    assert np.all(np.isfinite(vkbt))


def test_prob_at_cv_from_state_is_positive_at_kernel_support() -> None:
    state = _explore_state_dict()
    prob = opes_fes.prob_at_cv_from_state(state, np.array([8.0, 11.0]))
    assert prob > 0.0


# --- checkpoint loading --------------------------------------------------------


def test_load_any_opes_biases_from_single_target_checkpoint(tmp_path: Path) -> None:
    ckpt = tmp_path / "single.pt"
    state = _explore_state_dict()
    torch.save({"opes_bias_state": state}, ckpt)
    biases = opes_fes.load_any_opes_biases_from_checkpoint(ckpt)
    assert list(biases) == ["single"]
    assert len(biases["single"]["kernels"]) >= 1


def test_load_any_opes_biases_falls_back_when_pool_biases_empty(tmp_path: Path) -> None:
    ckpt = tmp_path / "empty_pool.pt"
    state = _explore_state_dict()
    torch.save(
        {"per_target_opes_state": {"biases": {}}, "opes_bias_state": state},
        ckpt,
    )
    biases = opes_fes.load_any_opes_biases_from_checkpoint(ckpt)
    assert list(biases) == ["single"]


def test_load_any_opes_biases_raises_when_no_opes_state(tmp_path: Path) -> None:
    ckpt = tmp_path / "missing.pt"
    torch.save({"outer_round": 0}, ckpt)
    with pytest.raises(ValueError, match="No opes_bias_state or per_target_opes_state"):
        opes_fes.load_any_opes_biases_from_checkpoint(ckpt)


def test_load_pool_biases_from_checkpoint_returns_targets_and_round(tmp_path: Path) -> None:
    ckpt = _pool_checkpoint(tmp_path, outer_round=4)
    biases, outer_round = opes_fes.load_pool_biases_from_checkpoint(ckpt)
    assert set(biases) == {"targets/a.yaml", "targets/b.yaml"}
    assert outer_round == 4


def test_load_pool_biases_from_checkpoint_rejects_empty_pool(tmp_path: Path) -> None:
    ckpt = tmp_path / "empty.pt"
    torch.save({"per_target_opes_state": {"biases": {}}}, ckpt)
    with pytest.raises(ValueError, match="empty OPES biases"):
        opes_fes.load_pool_biases_from_checkpoint(ckpt)


# --- plotting -------------------------------------------------------------------


def test_plot_opes_pmf_1d_writes_sorted_target_artifacts(tmp_path: Path) -> None:
    ckpt = _pool_checkpoint(tmp_path)
    out_dir = tmp_path / "pmf_out"
    written = opes_fes.plot_opes_pmf_1d(
        checkpoint=ckpt,
        output_dir=out_dir,
        cv_names=("rmsd", "rg"),
        cv_index=0,
        n_points=15,
        device="cpu",
    )
    assert out_dir.is_dir()
    assert (out_dir / "pmf_a.txt").is_file()
    assert (out_dir / "pmf_a.png").is_file()
    assert (out_dir / "pmf_b.txt").is_file()
    assert len(written) == 4
    header = (out_dir / "pmf_a.txt").read_text(encoding="utf-8").splitlines()[0]
    assert "rmsd" in header and "F_per_kBT" in header


def test_plot_opes_pmf_1d_labels_both_rg_and_rmsd_with_angstrom(tmp_path: Path) -> None:
    ckpt = tmp_path / "single.pt"
    torch.save({"opes_bias_state": _explore_state_dict()}, ckpt)
    out_dir = tmp_path / "pmf_rg"
    captured: dict[str, str] = {}

    import matplotlib.pyplot as plt

    real_xlabel = plt.Axes.set_xlabel

    def _capture_xlabel(self, xlabel, *args, **kwargs):  # noqa: ANN001
        captured["xlabel"] = str(xlabel)
        return real_xlabel(self, xlabel, *args, **kwargs)

    with patch.object(plt.Axes, "set_xlabel", _capture_xlabel):
        opes_fes.plot_opes_pmf_1d(
            checkpoint=ckpt,
            output_dir=out_dir,
            cv_names=("rg", "rmsd"),
            cv_index=0,
            n_points=10,
            device="cpu",
        )

    assert captured["xlabel"] == "rg (Å)"


def test_plot_opes_bias_landscapes_rejects_invalid_surface(tmp_path: Path) -> None:
    ckpt = _pool_checkpoint(tmp_path)
    with pytest.raises(ValueError, match="surface must be fes, bias, or both"):
        opes_fes.plot_opes_bias_landscapes(
            checkpoint=ckpt,
            output=tmp_path / "out.png",
            surface="potato",
        )


def test_plot_opes_bias_landscapes_writes_png_and_per_target_files(tmp_path: Path) -> None:
    ckpt = _pool_checkpoint(tmp_path)
    out_png = tmp_path / "landscape.png"
    per_target = tmp_path / "panels"
    result = opes_fes.plot_opes_bias_landscapes(
        checkpoint=ckpt,
        output=out_png,
        cv_names=("rmsd", "rg"),
        n_points=12,
        per_target_dir=per_target,
        surface="both",
        device="cpu",
    )
    assert result == out_png
    assert out_png.is_file()
    assert (per_target / "a_opes_fes.png").is_file()
    assert (per_target / "a_opes_bias.png").is_file()


def test_plot_opes_bias_landscapes_axis_labels_use_angstrom_for_rg_and_rmsd(
    tmp_path: Path,
) -> None:
    """Both CV names should get Å suffix on whichever axis they label."""
    ckpt = _pool_checkpoint(tmp_path)
    captured: dict[str, str] = {}

    import matplotlib.pyplot as plt

    real_set_xlabel = plt.Axes.set_xlabel
    real_set_ylabel = plt.Axes.set_ylabel

    def _capture_xlabel(self, xlabel, *args, **kwargs):  # noqa: ANN001
        captured.setdefault("xlabels", []).append(str(xlabel))
        return real_set_xlabel(self, xlabel, *args, **kwargs)

    def _capture_ylabel(self, ylabel, *args, **kwargs):  # noqa: ANN001
        captured.setdefault("ylabels", []).append(str(ylabel))
        return real_set_ylabel(self, ylabel, *args, **kwargs)

    with (
        patch.object(plt.Axes, "set_xlabel", _capture_xlabel),
        patch.object(plt.Axes, "set_ylabel", _capture_ylabel),
    ):
        opes_fes.plot_opes_bias_landscapes(
            checkpoint=ckpt,
            output=tmp_path / "swap.png",
            cv_names=("rg", "rmsd"),
            n_points=8,
            surface="fes",
            device="cpu",
        )

    assert "rg (Å)" in captured.get("xlabels", [])
    assert "rmsd (Å)" in captured.get("ylabels", [])


def test_plot_opes_bias_landscapes_title_uses_one_based_outer_round(tmp_path: Path) -> None:
    ckpt = _pool_checkpoint(tmp_path, outer_round=4)
    captured: dict[str, str] = {}

    import matplotlib.pyplot as plt

    real_suptitle = plt.Figure.suptitle

    def _capture_suptitle(self, t, *args, **kwargs):  # noqa: ANN001
        captured["title"] = str(t)
        return real_suptitle(self, t, *args, **kwargs)

    with patch.object(plt.Figure, "suptitle", _capture_suptitle):
        opes_fes.plot_opes_bias_landscapes(
            checkpoint=ckpt,
            output=tmp_path / "titled.png",
            surface="fes",
            device="cpu",
        )

    assert "outer_round=5" in captured["title"]


def test_main_writes_default_output_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt = _pool_checkpoint(tmp_path)
    out = tmp_path / "custom.png"
    monkeypatch.chdir(tmp_path)
    opes_fes.main(["-c", str(ckpt), "-o", str(out)])
    assert out.is_file()


def test_pmf_main_writes_default_output_dir(tmp_path: Path) -> None:
    ckpt = tmp_path / "single.pt"
    torch.save({"opes_bias_state": _explore_state_dict()}, ckpt)
    out_dir = tmp_path / "pmf_cli"
    opes_fes.pmf_main(["-c", str(ckpt), "-o", str(out_dir)])
    assert (out_dir / "pmf_single.txt").is_file()
    assert (out_dir / "pmf_single.png").is_file()
