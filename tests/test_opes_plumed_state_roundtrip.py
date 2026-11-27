"""Tests for PLUMED STATE/KERNELS round-trip from TorchOPESBias."""

from __future__ import annotations

from pathlib import Path

import torch

from tps_cofolding.enhanced.opes.serialization import dump_plumed_state
from tps_cofolding.enhanced.opes.bias import TorchOPESBias



def _drive_bias(*, adaptive: bool = False) -> TorchOPESBias:
    kwargs: dict = {
        "ndim": 1,
        "kbt": 2.4943398,
        "barrier": 5.0,
        "biasfactor": 8.0,
        "pace": 1,
        "explore": True,
    }
    if adaptive:
        kwargs["adaptive_sigma"] = True
        kwargs["adaptive_sigma_stride"] = 5
    else:
        kwargs["fixed_sigma"] = 0.08
    bias = TorchOPESBias(**kwargs)
    stream = (0.12, 0.18, 0.22, 0.15, 0.28, 0.31, 0.25, 0.33)
    for step, cv in enumerate(stream, start=2):
        bias.update(torch.tensor([cv], dtype=torch.float64), step)
    return bias


def test_dump_plumed_state_header_order(tmp_path: Path) -> None:
    bias = _drive_bias()
    path = tmp_path / "state"
    dump_plumed_state(bias, path, cv_names=["phi"])
    text = path.read_text(encoding="utf-8").splitlines()
    assert text[0] == "#! FIELDS time phi sigma_phi height"
    assert text[1] == "#! SET action OPES_METAD_EXPLORE_state"
    keys = [line.split()[2] for line in text if line.startswith("#! SET")]
    assert keys[:9] == [
        "action",
        "biasfactor",
        "epsilon",
        "kernel_cutoff",
        "compression_threshold",
        "zed",
        "sum_weights",
        "sum_weights2",
        "counter",
    ]
    assert "kbt" not in keys
    assert any(line.startswith("# tps_cofolding kbt ") for line in text)


def test_dump_plumed_state_adaptive_fields(tmp_path: Path) -> None:
    bias = _drive_bias(adaptive=True)
    path = tmp_path / "state_adaptive"
    dump_plumed_state(bias, path, cv_names=["phi"])
    text = path.read_text(encoding="utf-8")
    assert "#! SET adaptive_counter" in text
    assert "#! SET sigma0_phi" in text
    assert "#! SET av_cv_phi" in text
    assert "#! SET av_M2_phi" in text


