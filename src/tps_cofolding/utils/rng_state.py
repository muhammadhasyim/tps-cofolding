"""Capture and restore RNG state for continuation-equivalent checkpointing."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from tps_cofolding.utils.random_seeds import derive_rank_seed

__all__ = [
    "RNGSnapshot",
    "capture_rng",
    "restore_rng",
    "derive_rank_seed",
    "configure_exact_runtime",
    "ExactRuntimeConfig",
]
@dataclass
class ExactRuntimeConfig:
    """Recorded deterministic backend flags for compatibility checks."""

    torch_deterministic: bool = False
    cudnn_deterministic: bool = False
    cudnn_benchmark: bool = True
    torch_use_deterministic_algorithms: bool = False
    cublas_workspace_config: str | None = None
    compile_model: bool = False
    compile_mode: str | None = None


@dataclass
class RNGSnapshot:
    """Versioned snapshot of all stochastic streams used by OneOPES."""

    schema_version: int = 1
    master_seed: int | None = None
    rank_seed: int | None = None
    rank: int = 0
    python_random_state: tuple[Any, ...] | None = None
    global_python_random_state: tuple[Any, ...] | None = None
    numpy_random_state: tuple[Any, ...] | None = None
    torch_cpu_state: torch.Tensor | None = None
    torch_cuda_states: list[torch.Tensor] = field(default_factory=list)
    exact_runtime: ExactRuntimeConfig | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a checkpoint-friendly dict (CPU tensors only)."""
        out: dict[str, Any] = {
            "schema_version": self.schema_version,
            "master_seed": self.master_seed,
            "rank_seed": self.rank_seed,
            "rank": self.rank,
            "python_random_state": self.python_random_state,
            "global_python_random_state": self.global_python_random_state,
            "numpy_random_state": self.numpy_random_state,
        }
        if self.torch_cpu_state is not None:
            out["torch_cpu_state"] = self.torch_cpu_state.detach().cpu()
        if self.torch_cuda_states:
            out["torch_cuda_states"] = [s.detach().cpu() for s in self.torch_cuda_states]
        if self.exact_runtime is not None:
            out["exact_runtime"] = {
                "torch_deterministic": self.exact_runtime.torch_deterministic,
                "cudnn_deterministic": self.exact_runtime.cudnn_deterministic,
                "cudnn_benchmark": self.exact_runtime.cudnn_benchmark,
                "torch_use_deterministic_algorithms": (
                    self.exact_runtime.torch_use_deterministic_algorithms
                ),
                "cublas_workspace_config": self.exact_runtime.cublas_workspace_config,
                "compile_model": self.exact_runtime.compile_model,
                "compile_mode": self.exact_runtime.compile_mode,
            }
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RNGSnapshot":
        """Restore from a checkpoint dict."""
        exact_raw = data.get("exact_runtime")
        exact: ExactRuntimeConfig | None = None
        if isinstance(exact_raw, dict):
            exact = ExactRuntimeConfig(**exact_raw)

        cpu_state = data.get("torch_cpu_state")
        if cpu_state is not None and not isinstance(cpu_state, torch.Tensor):
            cpu_state = torch.as_tensor(cpu_state)

        cuda_states: list[torch.Tensor] = []
        for item in data.get("torch_cuda_states") or []:
            cuda_states.append(item if isinstance(item, torch.Tensor) else torch.as_tensor(item))

        return cls(
            schema_version=int(data.get("schema_version", 1)),
            master_seed=data.get("master_seed"),
            rank_seed=data.get("rank_seed"),
            rank=int(data.get("rank", 0)),
            python_random_state=data.get("python_random_state"),
            global_python_random_state=data.get("global_python_random_state"),
            numpy_random_state=data.get("numpy_random_state"),
            torch_cpu_state=cpu_state,
            torch_cuda_states=cuda_states,
            exact_runtime=exact,
        )


def _numpy_state_to_tuple() -> tuple[Any, ...]:
    state = np.random.get_state()
    key = state[1]
    if isinstance(key, np.ndarray):
        key = key.tolist()
    return (state[0], key, int(state[2]), int(state[3]), float(state[4]))


def _numpy_state_from_tuple(state: tuple[Any, ...]) -> None:
    key = state[1]
    if isinstance(key, list):
        key = np.asarray(key, dtype=np.uint32)
    np.random.set_state((state[0], key, state[2], state[3], state[4]))


def capture_rng(
    driver_rng: random.Random | None = None,
    *,
    master_seed: int | None = None,
    rank_seed: int | None = None,
    rank: int = 0,
    include_exact_runtime: bool = False,
) -> RNGSnapshot:
    """Capture all RNG streams without advancing them."""
    cuda_states: list[torch.Tensor] = []
    if torch.cuda.is_available():
        for state in torch.cuda.get_rng_state_all():
            cuda_states.append(state.detach().cpu().clone())

    exact: ExactRuntimeConfig | None = None
    if include_exact_runtime:
        import os

        exact = ExactRuntimeConfig(
            torch_deterministic=bool(getattr(torch, "are_deterministic_algorithms_enabled", lambda: False)()),
            cudnn_deterministic=bool(torch.backends.cudnn.deterministic),
            cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
            torch_use_deterministic_algorithms=bool(
                getattr(torch, "are_deterministic_algorithms_enabled", lambda: False)(),
            ),
            cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        )

    return RNGSnapshot(
        master_seed=master_seed,
        rank_seed=rank_seed,
        rank=rank,
        python_random_state=driver_rng.getstate() if driver_rng is not None else None,
        global_python_random_state=random.getstate(),
        numpy_random_state=_numpy_state_to_tuple(),
        torch_cpu_state=torch.get_rng_state().detach().cpu().clone(),
        torch_cuda_states=cuda_states,
        exact_runtime=exact,
    )


def restore_rng(
    snapshot: RNGSnapshot,
    driver_rng: random.Random | None = None,
    *,
    validate_cuda_device_count: bool = True,
) -> None:
    """Restore all captured RNG streams."""
    if snapshot.python_random_state is not None:
        if driver_rng is None:
            raise ValueError("driver_rng required to restore python_random_state")
        driver_rng.setstate(snapshot.python_random_state)

    if snapshot.global_python_random_state is not None:
        random.setstate(snapshot.global_python_random_state)

    if snapshot.numpy_random_state is not None:
        _numpy_state_from_tuple(snapshot.numpy_random_state)

    if snapshot.torch_cpu_state is not None:
        torch.set_rng_state(snapshot.torch_cpu_state)

    if snapshot.torch_cuda_states:
        if not torch.cuda.is_available():
            raise ValueError("checkpoint contains CUDA RNG states but CUDA is unavailable")
        current = torch.cuda.get_rng_state_all()
        if validate_cuda_device_count and len(current) != len(snapshot.torch_cuda_states):
            raise ValueError(
                f"CUDA device count mismatch: checkpoint has {len(snapshot.torch_cuda_states)} "
                f"states, runtime has {len(current)}",
            )
        for idx, state in enumerate(snapshot.torch_cuda_states):
            torch.cuda.set_rng_state(state, idx)


def configure_exact_runtime(
    *,
    strict: bool = True,
    compile_model: bool = False,
    compile_mode: str | None = None,
) -> ExactRuntimeConfig:
    """Configure PyTorch/cuDNN for exact continuation mode."""
    import os

    if strict:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if hasattr(torch, "use_deterministic_algorithms"):
            try:
                torch.use_deterministic_algorithms(True)
            except RuntimeError as exc:
                raise RuntimeError(
                    "exact continuation requires deterministic algorithms; "
                    "disable unsupported nondeterministic ops or set exact=false",
                ) from exc

    return ExactRuntimeConfig(
        torch_deterministic=bool(getattr(torch, "are_deterministic_algorithms_enabled", lambda: False)()),
        cudnn_deterministic=bool(torch.backends.cudnn.deterministic),
        cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
        torch_use_deterministic_algorithms=bool(
            getattr(torch, "are_deterministic_algorithms_enabled", lambda: False)(),
        ),
        cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        compile_model=bool(compile_model),
        compile_mode=compile_mode,
    )
