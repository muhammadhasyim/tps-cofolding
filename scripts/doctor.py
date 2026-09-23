#!/usr/bin/env python3
"""Environment sanity check for tps-cofolding.

Verifies the pieces that ``pixi run doctor`` used to skip silently:
required git submodules, the ``tps_cofolding`` package itself, and (best
effort, non-fatal) the PLUMED kernel that backs the enhanced-sampling bias.

Exit code is non-zero only for required-tier failures so CI / setup scripts
can gate on it; PLUMED / CUDA are reported but do not fail the check unless
``--strict`` is passed, since not every workflow needs them (e.g. CPU-only
doctor runs before Boltz extras are installed).
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path

_BACKEND_CHOICES = (
    "default",
    "gpu",
    "mpi",
    "plumed-build",
    "of3p",
    "decaf",
    "protenix",
    "conformix",
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _check_submodule(name: str, marker: str) -> tuple[bool, str]:
    path = _repo_root() / marker
    if path.exists():
        return True, f"third_party/{name}: OK ({marker})"
    return False, (
        f"third_party/{name}: MISSING marker {marker} "
        f"-- run: git submodule update --init third_party/{name}"
    )


def _check_import(module: str, *, label: str | None = None) -> tuple[bool, str]:
    label = label or module
    try:
        mod = importlib.import_module(module)
    except Exception as exc:  # noqa: BLE001 - report any import failure
        return False, f"{label}: FAILED to import ({exc})"
    version = getattr(mod, "__version__", None)
    suffix = f" version={version}" if version else ""
    return True, f"{label}: OK{suffix}"


def _check_plumed_kernel() -> tuple[bool, str]:
    try:
        import plumed
    except Exception as exc:  # noqa: BLE001
        return False, f"plumed (python bindings): FAILED to import ({exc})"
    try:
        p = plumed.Plumed()
        del p
    except Exception as exc:  # noqa: BLE001
        kernel_env = os.environ.get("PLUMED_KERNEL", "<unset>")
        return False, (
            "plumed kernel: FAILED to load "
            f"(PLUMED_KERNEL={kernel_env}): {exc}. "
            "Install conda-forge 'plumed' (sets PLUMED_KERNEL on activation) "
            "or point PLUMED_KERNEL at libplumedKernel.so from a source build."
        )
    return True, "plumed kernel: OK (plumed.Plumed() constructed)"


def _check_opes_plugin() -> tuple[bool, str]:
    from tps_cofolding.physics.bias.plumed_md import (
        PlumedMDSession,
        default_opes_module_path,
    )

    path = default_opes_module_path()
    if not path.is_file():
        return False, (
            f"plumed OPES plugin: MISSING at {path}. "
            "Build once with: pixi run build-plumed-opes-serial"
        )
    try:
        session = PlumedMDSession(("cv",), kbt=2.5, n_atoms=0)
        session.load_module(path)
        session.finalize()
    except Exception as exc:  # noqa: BLE001
        return False, (
            f"plumed OPES plugin: present at {path} but failed to load ({exc}). "
            "Rebuild with: pixi run build-plumed-opes-serial "
            "(must link against the same serial kernel as pixi gpu env)"
        )
    return True, f"plumed OPES plugin: OK (loads from {path})"


def _check_cuda() -> tuple[bool, str]:
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        return False, f"torch: FAILED to import ({exc})"
    if torch.cuda.is_available():
        return True, f"torch/cuda: OK ({torch.cuda.get_device_name(0)})"
    return False, "torch/cuda: unavailable (CPU-only torch or no GPU visible)"


def _backend_requirements(
    backend: str,
) -> tuple[
    tuple[tuple[str, str], ...],
    tuple[tuple[str, str | None], ...],
    bool,
]:
    """Return required submodules, imports, and PLUMED-check policy."""
    if backend in {"default", "gpu", "mpi", "plumed-build"}:
        return (
            (
                ("boltz", "third_party/boltz/pyproject.toml"),
                ("plumed2", "third_party/plumed2/VERSION.txt"),
            ),
            (("boltz", "boltz (editable submodule package)"),),
            True,
        )
    if backend == "of3p":
        return (
            (
                ("openfold-3", "third_party/openfold-3/pyproject.toml"),
                ("confornets", "third_party/confornets/pyproject.toml"),
            ),
            (("openfold3", None), ("confornet", None)),
            False,
        )
    if backend == "decaf":
        return (
            (("decaf", "third_party/decaf/pyproject.toml"),),
            (("boltz", "DeCAF boltz package"),),
            False,
        )
    if backend == "protenix":
        return (
            (("protenix", "third_party/Protenix/setup.py"),),
            (("protenix", None),),
            False,
        )
    return (
        (("conformix", "third_party/conformix/pyproject.toml"),),
        (("boltz", "ConforMix boltz package"),),
        False,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        choices=_BACKEND_CHOICES,
        default="default",
        help="Runtime stack to validate (defaults to the Boltz/PLUMED environment).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail (non-zero exit) if PLUMED or CUDA checks fail, not just required checks.",
    )
    args = parser.parse_args(argv)

    required_ok = True
    optional_ok = True
    lines: list[str] = []

    ok, msg = _check_import("tps_cofolding")
    required_ok &= ok
    lines.append(("REQUIRED", ok, msg))

    required_submodules, required_imports, check_plumed = _backend_requirements(
        args.backend
    )
    for name, marker in required_submodules:
        ok, msg = _check_submodule(name, marker)
        required_ok &= ok
        lines.append(("REQUIRED", ok, msg))

    for module, label in required_imports:
        ok, msg = _check_import(module, label=label)
        required_ok &= ok
        lines.append(("REQUIRED", ok, msg))

    # Physical-energy Boltzmann (AMARO / AmberGB artifacts) lives on the
    # boltzmann-reweighting branch; doctor no longer gates on those deps.
    lines.append((
        "NOTE",
        True,
        "physical-energy Boltzmann CLI/artifacts not checked (OPES-only tree)",
    ))

    if check_plumed:
        ok, msg = _check_plumed_kernel()
        optional_ok &= ok
        lines.append(("PLUMED", ok, msg))

        ok, msg = _check_opes_plugin()
        optional_ok &= ok
        lines.append(("OPES", ok, msg))

    ok, msg = _check_cuda()
    optional_ok &= ok
    lines.append(("GPU", ok, msg))

    width = max(len(tier) for tier, _, _ in lines)
    for tier, ok, msg in lines:
        status = "OK  " if ok else "FAIL"
        print(f"[{status}] {tier:<{width}}  {msg}")

    if not required_ok:
        print("\ntps_cofolding doctor: REQUIRED checks failed.")
        return 1
    if args.strict and not optional_ok:
        print("\ntps_cofolding doctor: optional checks failed (--strict).")
        return 1

    print("\ntps_cofolding doctor: required checks OK" + ("" if optional_ok else " (some optional checks failed, see above)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
