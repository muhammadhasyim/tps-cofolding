#!/usr/bin/env python3
"""Report multi-model environment / third_party / weight readiness."""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _ok(msg: str) -> None:
    print(f"  OK  {msg}")


def _warn(msg: str) -> None:
    print(f" WARN {msg}")


def _fail(msg: str) -> None:
    print(f" FAIL {msg}")


def check_submodule(name: str) -> bool:
    path = ROOT / "third_party" / name
    if not path.is_dir() or not any(path.iterdir()):
        _fail(f"third_party/{name} missing or empty")
        return False
    _ok(f"third_party/{name}")
    return True


def check_import(mod: str) -> bool:
    spec = importlib.util.find_spec(mod)
    if spec is None:
        _warn(f"import {mod}: not found in this env")
        return False
    _ok(f"import {mod}: {spec.origin}")
    return True


def check_weight(label: str, path: Path) -> bool:
    if path.is_file() and path.stat().st_size > 0:
        _ok(f"{label}: {path} ({path.stat().st_size} bytes)")
        return True
    _warn(f"{label} missing: {path}")
    return False


def check_pixi_env(name: str) -> bool:
    py = ROOT / ".pixi" / "envs" / name / "bin" / "python"
    if py.is_file():
        _ok(f"pixi env {name}: {py}")
        return True
    _warn(f"pixi env {name} missing (pixi install -e {name} && pixi run bootstrap-{name})")
    return False


def smoke_import_in_env(env: str, code: str) -> bool:
    py = ROOT / ".pixi" / "envs" / env / "bin" / "python"
    if not py.is_file():
        return False
    try:
        subprocess.run(
            [str(py), "-c", code],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
        _ok(f"smoke import in -e {env}")
        return True
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        _warn(f"smoke import in -e {env} failed: {exc}")
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any weight or pixi env check fails",
    )
    args = parser.parse_args(argv)

    failures = 0

    print("=== third_party submodules ===")
    for name in (
        "boltz",
        "openfold-3",
        "Protenix",
        "decaf",
        "confornets",
        "conformix",
        "afsample3",
        "GB99dms",
    ):
        if not check_submodule(name):
            failures += 1

    print("\n=== current-env imports ===")
    check_import("tps_cofolding")
    for mod in ("boltz", "openfold3", "confornet", "protenix"):
        check_import(mod)

    print("\n=== boltz collision check ===")
    try:
        import boltz

        loc = Path(boltz.__file__).resolve()
        print(f"  boltz resolves to: {loc}")
        if "decaf" in str(loc):
            _warn("this env has DeCAF's boltz (expected only in -e decaf)")
        elif "conformix" in str(loc):
            _warn("this env has ConforMix boltz (expected only in -e conformix)")
        else:
            _ok("real Boltz (or symlink) in this env")
    except ImportError:
        _ok("boltz not installed here (ok for of3p/protenix envs)")

    print("\n=== checkpoints ===")
    of3_cache = ROOT / ".cache" / "openfold"
    if not check_weight("OF3p2", of3_cache / "of3-p2-155k.pt"):
        failures += 1
    protenix_root = ROOT / ".cache" / "protenix"
    if not check_weight(
        "Protenix",
        protenix_root / "checkpoint" / "protenix_base_default_v1.0.0.pt",
    ):
        failures += 1
    common_marker = protenix_root / "common" / ".tps_inference_cache_ok"
    components = protenix_root / "common" / "components.cif"
    if common_marker.is_file() and components.is_file():
        _ok(f"Protenix common cache: {protenix_root / 'common'}")
    else:
        _warn(
            f"Protenix common cache missing under {protenix_root / 'common'} "
            "(pixi run fetch-model-weights --stacks protenix)"
        )
        failures += 1
    if not check_weight("DeCAF", ROOT / ".cache" / "decaf" / "decaf_ckpt.ckpt"):
        failures += 1
    if not check_weight("ConforMix Boltz-1", ROOT / ".cache" / "boltz1" / "boltz1_conf.ckpt"):
        failures += 1

    usalign = ROOT / "third_party" / "confornets" / "packages" / "USalign"
    if usalign.is_file() and os.access(usalign, os.X_OK):
        _ok(f"USalign: {usalign}")
    else:
        _warn(f"USalign missing: {usalign} (pixi run setup-of3p-assets)")

    print("\n=== pixi multi-model environments ===")
    for env in ("of3p", "conformix", "decaf", "protenix"):
        if not check_pixi_env(env):
            failures += 1

    print("\n=== per-env smoke imports ===")
    smoke_import_in_env(
        "of3p",
        "import openfold3, confornet, tps_cofolding",
    )
    smoke_import_in_env(
        "decaf",
        "import boltz; assert 'decaf' in boltz.__file__",
    )
    smoke_import_in_env(
        "protenix",
        "import protenix, tps_cofolding",
    )
    smoke_import_in_env(
        "conformix",
        "import boltz; assert 'conformix' in boltz.__file__",
    )

    print(
        "\nBootstrap / weights:\n"
        "  pixi install -e of3p -e decaf -e protenix -e conformix\n"
        "  pixi run bootstrap-multimodel\n"
        "  pixi run fetch-model-weights\n"
        "  pixi run setup-of3p-assets\n"
    )
    if args.strict and failures:
        _fail(f"{failures} check(s) failed (--strict)")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
