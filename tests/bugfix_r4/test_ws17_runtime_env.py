"""Round 4 WS17: runtime env allocator key precedence."""

from __future__ import annotations

import os

import pytest

from tps_cofolding.backends.boltz2 import runtime_env


def test_configure_runtime_defaults_skips_cuda_alloc_when_pytorch_alloc_conf_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bug: PYTORCH_ALLOC_CONF alone did not block PYTORCH_CUDA_ALLOC_CONF default."""
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "from_alloc_conf")
    monkeypatch.delenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", raising=False)

    applied = runtime_env.configure_runtime_defaults()
    assert "PYTORCH_CUDA_ALLOC_CONF" not in applied
    assert "PYTORCH_CUDA_ALLOC_CONF" not in os.environ
    assert os.environ["PYTORCH_ALLOC_CONF"] == "from_alloc_conf"
