"""What ``tps-cofolding doctor`` prints: versions, optional parts, where the Boltz-2 weights are looked for."""

from __future__ import annotations

import importlib
import importlib.metadata as metadata
import importlib.util
import os
import platform
import sys

#: Python the package needs (``requires-python`` of the project)
MIN_PYTHON = (3, 11)
#: imported by the sampler on every path, the mock model included
CORE_MODULES = (("numpy", "numpy"), ("scipy", "scipy"), ("yaml", "pyyaml"), ("torch", "torch"), ("typer", "typer"))
CORE_MODULES += (("pandas", "pandas"), ("matplotlib", "matplotlib"), ("opt_einsum", "opt-einsum"))
#: optional parts: extra of the project -> (module, distribution) pairs it adds (as in pyproject.toml)
EXTRAS = {
    "boltz2": (("boltz", "boltz"),),
    "structures": (
        ("gemmi", "gemmi"), ("rdkit", "rdkit"), ("biotite", "biotite"), ("Bio", "biopython"), ("numba", "numba"),
    ),
    "forcefields": (
        ("openmm", "openmm"), ("openmmforcefields", "openmmforcefields"), ("openff.toolkit", "openff-toolkit"),
        ("rdkit", "rdkit"), ("gemmi", "gemmi"),
    ),
    "amaro": (("torchmdnet", "torchmd-net"),),
    "mpi": (("mpi4py", "mpi4py"),),
    "fetch": (("huggingface_hub", "huggingface_hub"), ("pyarrow", "pyarrow")),
}


def _version(distribution: str) -> str | None:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def _present(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def report() -> tuple[list[str], list[str]]:
    """``(lines, problems)``: the report, and what keeps the sampler from running at all."""
    import tps_cofolding
    from tps_cofolding.backends.boltz2.cache_dir import BOLTZ_CACHE_ENV, BOLTZ_VERSION, boltz_cache_dir

    lines: list[str] = []
    problems: list[str] = []
    lines.append(f"tps-cofolding  {tps_cofolding.__version__}  ({os.path.dirname(tps_cofolding.__file__)})")
    py = sys.version_info
    lines.append(f"python         {platform.python_version()}  ({sys.executable})")
    if (py.major, py.minor) < MIN_PYTHON:
        problems.append(f"Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} or newer is needed; this is {platform.python_version()}")

    for module, distribution in CORE_MODULES:
        if module == "torch":
            continue
        version = _version(distribution)
        lines.append(f"{distribution:<14} {version or 'MISSING'}")
        if not _present(module):
            problems.append(f"{distribution} is not installed")

    try:
        torch = importlib.import_module("torch")
    except Exception as exc:  # noqa: BLE001 - a broken install fails in many ways; all of them are reported
        lines.append("torch          MISSING")
        problems.append(f"torch cannot be imported: {exc}")
    else:
        lines.append(f"torch          {torch.__version__}")
        built = torch.version.cuda
        if built is None:
            lines.append("cuda           torch is a CPU build")
        elif torch.cuda.is_available():
            names = ", ".join(torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count()))
            lines.append(f"cuda           {built}; {torch.cuda.device_count()} device(s): {names}")
        else:
            lines.append(f"cuda           {built} (torch build); no device visible, runs go to the CPU")

    lines.append("")
    boltz = _version("boltz")
    if boltz is None:
        lines.append(f"boltz          not installed (needed to sample Boltz-2; the pin is boltz=={BOLTZ_VERSION})")
    elif boltz == BOLTZ_VERSION:
        lines.append(f"boltz          {boltz}  (the pinned version)")
    else:
        lines.append(f"boltz          {boltz}  WARNING: the paper's runs used boltz=={BOLTZ_VERSION}")

    lines.append("")
    lines.append("optional parts (extras):")
    for extra, parts in EXTRAS.items():
        have = [f"{dist} {_version(dist) or ''}".strip() for module, dist in parts if _present(module)]
        missing = [dist for module, dist in parts if not _present(module)]
        state = "present" if not missing else ("absent" if not have else "partial")
        detail = ", ".join(have) if have else ""
        if missing:
            detail += ("; " if detail else "") + "missing: " + ", ".join(missing)
        lines.append(f"  {extra:<12} {state:<8} {detail}")

    lines.append("")
    cache = boltz_cache_dir()
    env = (os.environ.get(BOLTZ_CACHE_ENV) or "").strip()
    source = f"{BOLTZ_CACHE_ENV}={env}" if env else f"~/.boltz, Boltz's default; {BOLTZ_CACHE_ENV} is not set"
    lines.append(f"Boltz-2 weights are looked for in {cache}  ({source})")
    for name in ("boltz2_conf.ckpt", "boltz2_aff.ckpt", "ccd.pkl", "mols"):
        path = cache / name
        lines.append(f"  {name:<18} {'found' if path.exists() else 'absent (Boltz downloads it on the first run)'}")
    amaro = (os.environ.get("TPS_AMARO_CKPT") or "").strip()
    lines.append(f"AMARO weights (TPS_AMARO_CKPT): {amaro if amaro else 'not set (needed only by AMARO energies)'}")
    return lines, problems
