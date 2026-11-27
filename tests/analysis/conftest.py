"""Fixtures of the analysis tests: the mock runs, made once per session."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from tests.analysis import mock_runs

#: the paper package (``tps_cofolding_paper``) lives beside the reproduction inputs, outside ``src``
PAPER_ANALYSIS = Path(__file__).resolve().parents[2] / "reproduce" / "paper_analysis"
if str(PAPER_ANALYSIS) not in sys.path:
    sys.path.insert(0, str(PAPER_ANALYSIS))


@pytest.fixture(scope="session")
def runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, tuple[Path, Path]]:
    """``{name: (run folder, campaign file)}`` of every mock run (``mock_runs.py``).

    The runs are made in a temporary folder, each in its own interpreter, which takes about a minute. Set
    ``ANALYSIS_MOCK_RUNS`` to a folder to keep them between sessions.
    """
    kept = os.environ.get("ANALYSIS_MOCK_RUNS")
    root = Path(kept) if kept else tmp_path_factory.mktemp("mock_runs")
    return mock_runs.build(root)
