"""Shared runtime helpers for OpenMM CUDA bridge energy teachers."""

from __future__ import annotations

import importlib
import importlib.util
import logging
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

logger = logging.getLogger(__name__)

# CUDA + CPU plugins from a single OpenMM build. HIP/OpenCL .so files from conda
# often share a plugin directory with fork-built CUDA libs; loading them together
# can corrupt the process (segfault / invalid pointer).
_CUDA_PLUGIN_PREFIXES: tuple[str, ...] = (
    "libOpenMMCUDA.so",
    "libOpenMMCPU.so",
    "libOpenMMAmoebaCUDA.so",
    "libOpenMMAmoebaReference.so",
    "libOpenMMDrudeCUDA.so",
    "libOpenMMDrudeReference.so",
    "libOpenMMRPMDCUDA.so",
    "libOpenMMRPMDReference.so",
    "libOpenMMPME.so",
)

# Reference + CPU plugins only (no CUDA .so) — used when platform is CPU.
_CPU_PLUGIN_PREFIXES: tuple[str, ...] = (
    "libOpenMMCPU.so",
    "libOpenMMAmoebaReference.so",
    "libOpenMMDrudeReference.so",
    "libOpenMMRPMDReference.so",
    "libOpenMMPME.so",
)


def resolve_cuda_device_index(device: torch.device | str) -> int | None:
    """Return OpenMM's CUDA device ordinal for a torch device."""
    torch_device = torch.device(device)
    if torch_device.type != "cuda":
        return None
    return 0 if torch_device.index is None else int(torch_device.index)


def prepare_openmm_cuda_bridge_context(*, enabled: bool, platform: str) -> None:
    """Hook before constructing bridged OpenMM contexts (env is set in runtime_bootstrap)."""
    _ = (enabled, platform)


def _plugin_dir_from_python_prefix() -> Path | None:
    """Resolve ``$CONDA_PREFIX/lib/plugins`` from ``sys.executable`` without importing openmm."""
    bindir = Path(sys.executable).resolve().parent
    if bindir.name != "bin":
        return None
    candidate = bindir.parent / "lib" / "plugins"
    if candidate.is_dir():
        return candidate.resolve()
    return None


def expected_openmm_plugin_dir() -> Path | None:
    """Return the plugin directory for the OpenMM build tied to the active Python env.

    Must not import ``openmm`` (importing the package loads plugins from the current
    ``OPENMM_PLUGIN_DIR`` once per process).
    """
    prefix_plugins = _plugin_dir_from_python_prefix()
    if prefix_plugins is not None:
        return prefix_plugins
    try:
        import openmm.version as omm_version  # noqa: PLC0415

        candidate = Path(omm_version.openmm_library_path) / "plugins"
        if candidate.is_dir():
            return candidate.resolve()
    except Exception:
        pass
    return None


def _openmm_cuda_platform_available() -> bool:
    """Return True if the CUDA platform registered after the first ``import openmm``."""
    if "openmm" not in sys.modules:
        return False
    import openmm as mm  # noqa: PLC0415

    for index in range(mm.Platform.getNumPlatforms()):
        if mm.Platform.getPlatform(index).getName() == "CUDA":
            return True
    return False


def normalize_openmm_plugin_dir(*, require_cuda: bool = False) -> Path | None:
    """Align ``OPENMM_PLUGIN_DIR`` with the active pixi env before ``import openmm``.

    A stale value pointing to a different env's plugins directory causes
    undefined-symbol errors when CUDA Amoeba plugins are dlopen'd against a
    mismatched ``libOpenMM.so``.  With pixi, ``OPENMM_PLUGIN_DIR`` is set by
    ``[feature.gpu.activation.env]`` in pixi.toml; this function is a safety net
    for shells where pixi activation env-vars are unavailable.

    Parameters
    ----------
    require_cuda:
        When ``True``, raise ``RuntimeError`` if the CUDA platform is
        unavailable after correcting the directory (e.g. because OpenMM was
        imported earlier in the process with the wrong dir).  When ``False``
        (the default), only emit a warning — appropriate for CPU-only callers
        that don't need the CUDA platform.
    """
    expected = expected_openmm_plugin_dir()
    if expected is None:
        return None
    current = os.environ.get("OPENMM_PLUGIN_DIR", "").strip()
    needs_update = True
    if current:
        try:
            needs_update = Path(current).resolve() != expected
        except OSError:
            needs_update = True
    if needs_update:
        if current:
            logger.warning(
                "OPENMM_PLUGIN_DIR=%r does not match the active OpenMM install at %s; "
                "using the install plugins directory to avoid ABI mismatches.",
                current,
                expected,
            )
        os.environ["OPENMM_PLUGIN_DIR"] = str(expected)
    if needs_update and "openmm" in sys.modules and not _openmm_cuda_platform_available():
        if require_cuda:
            raise RuntimeError(
                "OpenMM was imported before OPENMM_PLUGIN_DIR could be corrected; the CUDA "
                "platform is unavailable in this process. Unset the stale shell variable and "
                "restart Python after: export OPENMM_PLUGIN_DIR=\"${CONDA_PREFIX}/lib/plugins\" "
                f"(expected plugins under {expected})"
            )
        logger.warning(
            "OPENMM_PLUGIN_DIR was corrected but OpenMM is already loaded; the CUDA platform "
            "may be unavailable. CPU-only operations will proceed normally."
        )
    return expected


def filter_cuda_plugin_paths(plugin_dir: Path) -> list[Path]:
    """Return CUDA/CPU plugin paths, excluding HIP/OpenCL from mixed install dirs."""
    allowed = {plugin_dir / name for name in _CUDA_PLUGIN_PREFIXES}
    present = sorted(p for p in allowed if p.is_file())
    if present:
        return present
    # Fallback: all top-level .so except known non-CUDA platforms.
    skip = ("HIP", "OpenCL")
    return sorted(
        p
        for p in plugin_dir.iterdir()
        if p.is_file() and p.suffix == ".so" and not any(s in p.name for s in skip)
    )


def filter_cpu_plugin_paths(plugin_dir: Path) -> list[Path]:
    """Return CPU/Reference plugin paths only (no CUDA platform plugins)."""
    allowed = {plugin_dir / name for name in _CPU_PLUGIN_PREFIXES}
    present = sorted(p for p in allowed if p.is_file())
    if present:
        return present
    skip = ("CUDA", "HIP", "OpenCL")
    return sorted(
        p
        for p in plugin_dir.iterdir()
        if p.is_file() and p.suffix == ".so" and not any(s in p.name for s in skip)
    )


def filter_plugin_paths(plugin_dir: Path, platform: str | None = None) -> list[Path]:
    """Select OpenMM plugins to load for *platform* (``CUDA`` vs ``CPU``)."""
    if (platform or "CUDA").strip().upper() == "CPU":
        return filter_cpu_plugin_paths(plugin_dir)
    return filter_cuda_plugin_paths(plugin_dir)


def load_openmm_plugins_from_env(mm_module: Any, *, platform: str | None = None) -> None:
    """Load OpenMM plugins from ``OPENMM_PLUGIN_DIR`` when set (CUDA/CPU only)."""
    require_cuda = (platform or "CUDA").strip().upper() != "CPU"
    normalize_openmm_plugin_dir(require_cuda=require_cuda)
    plugin_dir = os.environ.get("OPENMM_PLUGIN_DIR")
    if not plugin_dir:
        return
    root = Path(plugin_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"OPENMM_PLUGIN_DIR does not exist: {plugin_dir}")
    stray_dirs = sorted(p.name for p in root.iterdir() if p.is_dir())
    if stray_dirs:
        raise RuntimeError(
            "OPENMM_PLUGIN_DIR must contain only plugin shared libraries (*.so). "
            "Subdirectories break OpenMM::Platform::loadPluginsFromDirectory (it tries "
            f"to dlopen each entry). Remove or move: {stray_dirs}"
        )
    plugin_paths = filter_plugin_paths(root, platform)
    if not plugin_paths:
        label = "CPU" if (platform or "").strip().upper() == "CPU" else "CUDA"
        raise RuntimeError(f"No loadable OpenMM {label} plugins under {plugin_dir}")
    skipped = sorted(
        p.name
        for p in root.iterdir()
        if p.is_file() and p.suffix == ".so" and p not in set(plugin_paths)
    )
    if skipped:
        logger.debug(
            "Skipping OpenMM plugins in %s for platform=%s: %s",
            plugin_dir,
            platform or "CUDA",
            skipped[:8],
        )
    for path in plugin_paths:
        mm_module.Platform.loadPluginLibrary(str(path))


def _load_cuda_bridge_module() -> Any:
    """Import the compiled ``openmm_cuda_bridge`` extension (site-packages .so first)."""
    import site

    if "openmm_cuda_bridge" in sys.modules:
        existing = sys.modules["openmm_cuda_bridge"]
        if existing is None:
            raise ImportError(
                "The openmm_cuda_bridge extension is required for OpenMM CUDA bridge "
                "mode. Build it with: pixi run -e gpu-full build-native, or disable "
                "the teacher's use_cuda_bridge option for the host-API fallback."
            )
        return existing

    for sp in site.getsitepackages():
        for so_path in sorted(Path(sp).glob("openmm_cuda_bridge*.so")):
            spec = importlib.util.spec_from_file_location("openmm_cuda_bridge", so_path)
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            sys.modules["openmm_cuda_bridge"] = module
            spec.loader.exec_module(module)
            return module
    try:
        return importlib.import_module("openmm_cuda_bridge")
    except ImportError as exc:
        sys.modules.pop("openmm_cuda_bridge", None)
        raise ImportError(
            "The openmm_cuda_bridge extension is required for OpenMM CUDA bridge "
            "mode. Build it with: pixi run -e gpu-full build-native, or disable "
            "the teacher's use_cuda_bridge option for the host-API fallback."
        ) from exc


def load_cuda_bridge_class() -> type[Any]:
    """Import and return ``openmm_cuda_bridge.CudaBridge`` with a clear error."""
    module = _load_cuda_bridge_module()
    bridge = getattr(module, "CudaBridge", None)
    if bridge is None:
        raise ImportError("openmm_cuda_bridge extension does not expose CudaBridge")
    return bridge


def validate_heavy_atom_order(
    input_atomic_numbers: np.ndarray | torch.Tensor | None,
    expected_heavy_z: np.ndarray,
    *,
    backend_name: str,
) -> None:
    """Fail fast if OpenMM heavy-atom order differs from the Boltz tensor order."""
    if input_atomic_numbers is None:
        return
    arr = (
        input_atomic_numbers.detach().cpu().numpy()
        if torch.is_tensor(input_atomic_numbers)
        else np.asarray(input_atomic_numbers)
    )
    arr = np.asarray(arr, dtype=np.int64)
    if arr.ndim == 2:
        arr = arr[0]
    arr = arr[: expected_heavy_z.shape[0]]
    if arr.shape != expected_heavy_z.shape or not np.array_equal(arr, expected_heavy_z):
        raise ValueError(
            f"{backend_name}: atomic-number order differs from OpenMM topology; "
            "refusing to map forces without an explicit atom-order map."
        )


def scatter_heavy_forces(forces_heavy: torch.Tensor, *, n_padded: int) -> torch.Tensor:
    """Place real heavy-atom forces into a padded Boltz-shaped force tensor."""
    if forces_heavy.ndim != 3 or forces_heavy.shape[-1] != 3:
        raise ValueError(f"forces_heavy must have shape (B, N, 3), got {tuple(forces_heavy.shape)}")
    out = forces_heavy.new_zeros((forces_heavy.shape[0], n_padded, 3))
    out[:, : forces_heavy.shape[1], :] = forces_heavy
    return out


def _force_groups_mask_as_signed_int(groups: int) -> int:
    """PyBind passes force-group masks as C++ ``int``; normalize unsigned32 → signed."""
    g = int(groups) & 0xFFFFFFFF
    return g - (1 << 32) if g >= (1 << 31) else g


def build_cuda_bridge(context: Any, *, groups: int) -> Any:
    """Construct a bridge for an initialized OpenMM CUDA Context."""
    return load_cuda_bridge_class()(context, _force_groups_mask_as_signed_int(groups))


def build_cuda_bridges_per_group(
    context: Any,
    force_group_map: dict[str, int],
) -> dict[str, Any]:
    """Build one CudaBridge per force group for Tier A decomposed evaluation.

    Parameters
    ----------
    context : openmm.Context
        Initialized OpenMM CUDA context.
    force_group_map : dict[str, int]
        Mapping from term name to OpenMM force group index.
        E.g. {"bonded": 0, "torsion": 1, "nonbond": 2, "pol": 3, "gb": 4}

    Returns
    -------
    dict[str, CudaBridge]
        One bridge per group, using single-group bitmasks.
    """
    bridges = {}
    for name, group_idx in force_group_map.items():
        mask = 1 << group_idx
        bridges[name] = build_cuda_bridge(context, groups=mask)
    return bridges
