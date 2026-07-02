"""Process-wide OpenMM runtime setup before the first ``import openmm``."""

from __future__ import annotations

import os
import sys
import warnings

from tps_cofolding.physics.openmm.cuda_bridge_runtime import normalize_openmm_plugin_dir


def sanitize_ld_library_path_for_openmm() -> None:
    """Drop stray OpenMM install prefixes from ``LD_LIBRARY_PATH`` that poison dlopen.

    A CMake build directory or an old ``/usr/local/openmm`` tree on ``LD_LIBRARY_PATH``
    can load mismatched plugins alongside ``$CONDA_PREFIX/lib/libOpenMM.so``, which
    manifests as immediate segfaults inside ``OpenMM::ContextImpl``.
    """
    key = "LD_LIBRARY_PATH"
    try:
        bindir = os.path.dirname(os.path.realpath(sys.executable))
        if os.path.basename(bindir) != "bin":
            return
        prefix = os.path.dirname(bindir)
        env_lib = os.path.join(prefix, "lib")
        env_plugins = os.path.join(prefix, "lib", "plugins")
        markers = (
            "native-cuda-opes-installed-openmm",
            "/third_party/openmm/build",
            "/usr/local/openmm",
        )
        raw = os.environ.get(key, "")
        tail: list[str] = []
        for p in raw.split(os.pathsep):
            if not p:
                continue
            norm = p.replace("\\", "/")
            if any(m in norm for m in markers):
                continue
            if p not in tail:
                tail.append(p)
        front = [env_lib, env_plugins]
        merged: list[str] = []
        for p in front + tail:
            if p not in merged:
                merged.append(p)
        os.environ[key] = os.pathsep.join(merged)
    except Exception:
        pass


def clear_openmm_plugin_dir_if_cmake_build_root() -> None:
    """Unset ``OPENMM_PLUGIN_DIR`` when it points at a raw CMake build tree."""
    plug = os.environ.get("OPENMM_PLUGIN_DIR", "").strip()
    if not plug:
        return
    if os.path.isfile(os.path.join(plug, "CMakeCache.txt")):
        os.environ.pop("OPENMM_PLUGIN_DIR", None)
        warnings.warn(
            "Ignoring OPENMM_PLUGIN_DIR pointing at a CMake build directory (found CMakeCache.txt); "
            "OpenMM loads plugins from openmm/version.py / defaults instead.",
            RuntimeWarning,
            stacklevel=2,
        )


def bootstrap_openmm_runtime() -> None:
    """Sanitize env and plugin paths before any ``import openmm`` in the process."""
    sanitize_ld_library_path_for_openmm()
    clear_openmm_plugin_dir_if_cmake_build_root()
    normalize_openmm_plugin_dir()


def bootstrap_openmm_for_cuda(
    *,
    use_cuda_bridge: bool = True,
    platform: str = "CUDA",
    set_primary_context: bool = False,
) -> None:
    """Prepare OpenMM CUDA + plugin paths; call before the first ``import openmm``.

    ``set_primary_context`` opts into ``OPENMM_CUDA_USE_PRIMARY_CONTEXT=1`` for sharing
    one GPU with PyTorch without offloading. On some drivers that breaks Context
    creation after ``torch`` has initialized CUDA; prefer Boltz CPU offload instead.
    """
    bootstrap_openmm_runtime()
    if set_primary_context and (platform.strip().upper() == "CUDA" or use_cuda_bridge):
        os.environ["OPENMM_CUDA_USE_PRIMARY_CONTEXT"] = "1"
    elif not set_primary_context:
        os.environ.pop("OPENMM_CUDA_USE_PRIMARY_CONTEXT", None)
