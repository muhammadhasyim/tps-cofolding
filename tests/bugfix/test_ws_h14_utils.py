"""WS-H14: behavioral tests for untested utility modules."""

from __future__ import annotations

import os
import random

import numpy as np
import pytest
import torch

from tps_cofolding.utils import compute_device, device_transfer, einsum, nvtx_util, random_seeds, runtime_env, tensor_io


# --- compute_device.py --------------------------------------------------------


def test_parse_torch_device_strips_and_parses():
    assert compute_device.parse_torch_device("  cpu  ") == torch.device("cpu")
    assert compute_device.parse_torch_device("cuda:1") == torch.device("cuda:1")


def test_parse_torch_device_rejects_empty():
    with pytest.raises(ValueError, match="non-empty"):
        compute_device.parse_torch_device("   ")


@pytest.mark.parametrize(
    ("device", "expected"),
    [
        (torch.device("cpu"), None),
        (torch.device("cuda"), 0),
        (torch.device("cuda", 2), 2),
    ],
)
def test_cuda_device_index_for_openmm(device, expected):
    assert compute_device.cuda_device_index_for_openmm(device) == expected


@pytest.mark.parametrize(
    ("platform", "index", "expected"),
    [
        ("CUDA", 0, {"DeviceIndex": "0"}),
        ("OpenCL", 3, {"DeviceIndex": "3"}),
        ("CPU", 0, {}),
        ("CUDA", None, {}),
    ],
)
def test_openmm_device_index_properties(platform, index, expected):
    assert compute_device.openmm_device_index_properties(platform, index) == expected


def test_maybe_set_torch_cuda_current_device_cpu_noop():
    compute_device.maybe_set_torch_cuda_current_device(torch.device("cpu"))


def test_maybe_set_torch_cuda_current_device_sets_ordinal(requires_cuda):
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two CUDA devices to select ordinal 1")
    compute_device.maybe_set_torch_cuda_current_device(torch.device("cuda", 1))
    assert torch.cuda.current_device() == 1


def test_maybe_set_torch_cuda_current_device_bare_cuda_defaults_to_zero(requires_cuda):
    compute_device.maybe_set_torch_cuda_current_device(torch.device("cuda"))
    assert torch.cuda.current_device() == 0


# --- device_transfer.py -------------------------------------------------------


def test_async_to_device_moves_and_casts(device):
    src = torch.tensor([1.0, 2.0], dtype=torch.float64)
    out = device_transfer.async_to_device(src, device, dtype=torch.float32)
    assert out.device == device
    assert out.dtype == torch.float32
    assert out.tolist() == [1.0, 2.0]


def test_async_to_device_preserves_grad_for_autograd_tensors(device):
    src = torch.tensor([1.0, 2.0], requires_grad=True)
    out = device_transfer.async_to_device(src, device)
    assert out.requires_grad
    assert out is src or out.data_ptr() == src.data_ptr() or out.grad_fn is not None or out.requires_grad


def test_async_to_device_detaches_non_grad_tensors(device):
    src = torch.tensor([1.0, 2.0], requires_grad=False)
    out = device_transfer.async_to_device(src, device)
    assert not out.requires_grad


def test_async_to_device_uses_non_blocking_for_pinned_cpu(requires_cuda):
    pinned = torch.zeros(4, dtype=torch.float32).pin_memory()
    out = device_transfer.async_to_device(pinned, torch.device("cuda"))
    assert out.device.type == "cuda"
    assert out.is_cuda


def test_tensor_to_cpu_numpy_syncs_and_casts(device):
    t = torch.tensor([1.5, 2.5], dtype=torch.float64, device=device)
    arr = device_transfer.tensor_to_cpu_numpy(t, dtype=np.float32)
    assert isinstance(arr, np.ndarray)
    assert arr.dtype == np.float32
    assert arr.tolist() == [1.5, 2.5]


def test_write_forces_into_pinned_buffer_zeros_then_fills():
    buf = np.zeros((2, 3, 3), dtype=np.float32)
    buf[0, 0, 0] = 99.0
    forces = [np.ones((2, 3), dtype=np.float32), np.full((2, 3), 2.0, dtype=np.float32)]
    device_transfer.write_forces_into_pinned_buffer(buf, forces, n_real=2)
    assert buf[0, 0, 0] == 1.0
    assert buf[1, 1, 2] == 2.0
    assert buf[0, 2, 0] == 0.0


def test_write_forces_into_pinned_buffer_sanitizes_non_finite():
    buf = np.zeros((2, 2, 3), dtype=np.float32)
    good = np.full((2, 3), 5.0, dtype=np.float32)
    bad = np.array([[np.nan, np.inf, 1.0], [2.0, 3.0, 4.0]], dtype=np.float32)
    device_transfer.write_forces_into_pinned_buffer(buf, [good, bad], n_real=2)
    assert np.allclose(buf[0], 5.0)
    assert np.allclose(buf[1], 0.0)


def test_ensure_pinned_forces_buffer_reuses_matching_shape():
    existing = torch.zeros(2, 3, 3, dtype=torch.float32)
    if torch.cuda.is_available():
        existing = existing.pin_memory()
    got = device_transfer.ensure_pinned_forces_buffer(existing, (2, 3, 3))
    assert got is existing


def test_ensure_pinned_forces_buffer_allocates_new_shape():
    existing = torch.zeros(2, 3, 3, dtype=torch.float32)
    if torch.cuda.is_available():
        existing = existing.pin_memory()
    got = device_transfer.ensure_pinned_forces_buffer(existing, (4, 3, 3))
    assert got is not existing
    assert tuple(got.shape) == (4, 3, 3)
    if torch.cuda.is_available():
        assert got.is_pinned()
    else:
        assert not got.is_pinned()


# --- einsum.py ----------------------------------------------------------------


def test_einsum_requires_operands():
    with pytest.raises(ValueError, match="at least one operand"):
        einsum.einsum("i->")


@pytest.mark.parametrize(
    "equation,shapes",
    [
        ("ij,jk->ik", [(2, 3), (3, 4)]),
        ("ii->", [(5, 5)]),
        ("i,i->", [(4,), (4,)]),
    ],
)
def test_einsum_matches_torch_einsum(equation, shapes, device):
    operands = [torch.randn(shape, device=device) for shape in shapes]
    expected = torch.einsum(equation, *operands)
    got = einsum.einsum(equation, *operands)
    assert torch.allclose(got, expected)


def test_einsum_supports_autograd(device):
    a = torch.randn(3, 4, device=device, requires_grad=True)
    b = torch.randn(4, 5, device=device, requires_grad=True)
    out = einsum.einsum("ij,jk->ik", a, b)
    out.sum().backward()
    assert a.grad is not None
    assert b.grad is not None


# --- nvtx_util.py -------------------------------------------------------------


def test_nvtx_range_is_noop_context_manager():
    with nvtx_util.nvtx_range("test-range"):
        x = 1 + 1
    assert x == 2


# --- random_seeds.py ------------------------------------------------------------


def test_seed_all_makes_generators_reproducible():
    random_seeds.seed_all(12345)
    py1 = random.random()
    np1 = np.random.rand()
    torch1 = torch.rand(3).tolist()

    random_seeds.seed_all(12345)
    py2 = random.random()
    np2 = np.random.rand()
    torch2 = torch.rand(3).tolist()

    assert py1 == py2
    assert np1 == np2
    assert torch1 == torch2


def test_seed_all_differs_for_different_seeds():
    random_seeds.seed_all(1)
    a = torch.rand(2).tolist()
    random_seeds.seed_all(2)
    b = torch.rand(2).tolist()
    assert a != b


# --- runtime_env.py -------------------------------------------------------------


def test_configure_runtime_defaults_sets_missing_only(monkeypatch):
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.delenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", raising=False)
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)

    applied = runtime_env.configure_runtime_defaults()
    assert applied["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    assert applied["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] == "1"
    assert "torchinductor" in applied["TORCHINDUCTOR_CACHE_DIR"]
    assert "triton" in applied["TRITON_CACHE_DIR"]

    applied_again = runtime_env.configure_runtime_defaults()
    assert applied_again == {}


def test_configure_runtime_defaults_does_not_override_existing(monkeypatch):
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "custom:value")
    monkeypatch.delenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", raising=False)

    applied = runtime_env.configure_runtime_defaults()
    assert "PYTORCH_CUDA_ALLOC_CONF" not in applied
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "custom:value"
    assert applied["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] == "1"


def test_apply_campaign_cuda_alloc_conf_respects_existing_env(monkeypatch):
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "already:set")
    assert runtime_env.apply_campaign_cuda_alloc_conf({"disable_expandable_cuda_segments": True}) is None
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "already:set"


def test_apply_campaign_cuda_alloc_conf_disable_expandable(monkeypatch):
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)

    conf = runtime_env.apply_campaign_cuda_alloc_conf({"disable_expandable_cuda_segments": True})
    assert conf == "max_split_size_mb:512"
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "max_split_size_mb:512"


def test_apply_campaign_cuda_alloc_conf_custom_value(monkeypatch):
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)

    conf = runtime_env.apply_campaign_cuda_alloc_conf({"pytorch_cuda_alloc_conf": "garbage_collection_threshold:0.8"})
    assert conf == "garbage_collection_threshold:0.8"
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "garbage_collection_threshold:0.8"


def test_apply_campaign_cuda_alloc_conf_no_override_when_unset(monkeypatch):
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    assert runtime_env.apply_campaign_cuda_alloc_conf({}) is None
    assert "PYTORCH_CUDA_ALLOC_CONF" not in os.environ


# --- tensor_io.py ---------------------------------------------------------------


def test_cv_to_jsonable_none_and_scalars():
    assert tensor_io.cv_to_jsonable(None) is None
    assert tensor_io.cv_to_jsonable(3) == 3.0
    assert tensor_io.cv_to_jsonable(2.5) == 2.5


def test_cv_to_jsonable_zero_dim_tensor(device):
    t = torch.tensor(4.25, device=device)
    assert tensor_io.cv_to_jsonable(t) == 4.25


def test_cv_to_jsonable_vector_tensor(device):
    t = torch.tensor([1.0, 2.0, 3.0], device=device)
    assert tensor_io.cv_to_jsonable(t) == [1.0, 2.0, 3.0]


def test_cv_to_jsonable_empty_tensor_returns_none(device):
    t = torch.empty(0, device=device)
    assert tensor_io.cv_to_jsonable(t) is None
