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

DEPRECATED_FEATURE_REASON = (
    "deprecated feature (not part of the supported TPS+OPES core)"
)

# Path fragments relative to the repo tests/ tree. Matching files are skipped.
_DEPRECATED_TEST_PATH_PARTS = (
    "/evaluation/suite/",
    "/cli/test_suite_",
    "/cli/test_study_vmetad.py",
    "/test_funnel_metad_campaign.py",
    "/test_vmetad_campaign.py",
    "/test_opes_explore_compare.py",
    "/test_particle_gibbs_reductions.py",
    "/test_msa_fetch.py",
    "/test_landscape_basin_metrics.py",
    "/evaluation/test_paper_rescore_landscape.py",
    "/bugfix_r4/test_ws3_studies.py",
    "/bugfix_r4/test_ws16_suite_",
    "/bugfix_r4/test_ws2_report_",
    "/bugfix_r4/test_ws2_recall_zero_weights.py",
    "/bugfix_r4/test_ws2_basins_rmsd_to.py",
    "/bugfix_r4/test_ws14_prep_common.py",
    "/bugfix_r4/test_ws14_msa_backends.py",
    "/bugfix/test_ws_d_suite_precision.py",
    "/bugfix/test_ws_a_landscape.py",
)

# Node-id fragments for mixed files that still contain supported tests.
_DEPRECATED_TEST_NODE_PARTS = (
    "test_ws_h3_cli.py::test_suite_score_",
    "test_ws_h3_cli.py::test_study_rejects_unsupported_benchmark",
    "test_ws_h3_cli.py::test_study_vmetad_",
    "test_ws_h3_cli.py::test_study_opes_explore_",
)


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Skip tests that cover retired studies, suite scoring, and data-prep paths."""
    del config
    skip_deprecated = pytest.mark.skip(reason=DEPRECATED_FEATURE_REASON)
    for item in items:
        path = item.path.as_posix()
        nodeid = item.nodeid
        if any(part in path for part in _DEPRECATED_TEST_PATH_PARTS):
            item.add_marker(skip_deprecated)
            continue
        if any(part in nodeid for part in _DEPRECATED_TEST_NODE_PARTS):
            item.add_marker(skip_deprecated)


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
