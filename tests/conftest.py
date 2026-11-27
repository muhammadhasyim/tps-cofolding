"""Pytest configuration for tps-cofolding."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[1]

# The repository root makes ``tests`` importable as a package; ``src`` makes the package importable from a checkout
# that was not installed.
for path in (_ROOT, _ROOT / "src"):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)


@pytest.fixture
def device() -> torch.device:
    """Default compute device for tensor tests (CUDA if available, else CPU).

    When CUDA is used, the device includes the device index (e.g. ``cuda:0``) so
    equality with :attr:`torch.Tensor.device` matches PyTorch's canonical form.
    """
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


@pytest.fixture
def requires_cuda(device: torch.device) -> torch.device:
    """Use in tests that must exercise the CUDA stack."""
    if device.type != "cuda":
        pytest.skip("CUDA not available")
    return device


@pytest.fixture
def mock_boltz_core(device: torch.device):
    """Small :class:`BoltzSamplerCore` over :class:`tests.mock_boltz_diffusion.MockDiffusion`."""
    from tps_cofolding.backends.boltz2.sampler_core import BoltzSamplerCore

    from tests.mock_boltz_diffusion import MockDiffusion

    n_atom = 4
    mock = MockDiffusion(device=device)
    atom_mask = torch.ones(1, n_atom, dtype=torch.float32, device=device)
    core = BoltzSamplerCore(mock, atom_mask, {}, multiplicity=1)
    core.build_schedule(3)
    return core
