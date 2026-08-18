"""Pytest configuration for tps-cofolding."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS = _ROOT / "scripts"
_SRC = _ROOT / "src"
_BOLTZ_SRC = _ROOT / "third_party" / "boltz" / "src"

for path in (_ROOT, _SRC, _SCRIPTS):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

if _BOLTZ_SRC.is_dir():
    boltz_src = str(_BOLTZ_SRC)
    if boltz_src not in sys.path:
        sys.path.insert(0, boltz_src)


def require_repo_path(*relative: str) -> Path:
    """Skip the calling test when a repo-local fixture is not present."""
    for rel in relative:
        path = _ROOT / rel
        if not path.exists():
            pytest.skip(f"missing repo fixture: {rel}")
    return _ROOT / relative[0]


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
    from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore

    from tests.mock_boltz_diffusion import MockDiffusion

    n_atom = 4
    mock = MockDiffusion(device=device)
    atom_mask = torch.ones(1, n_atom, dtype=torch.float32, device=device)
    core = BoltzSamplerCore(mock, atom_mask, {}, multiplicity=1)
    core.build_schedule(3)
    return core
