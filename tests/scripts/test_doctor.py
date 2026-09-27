"""Backend-aware environment checks for Slurm campaign bootstrapping."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO / "scripts" / "doctor.py"
_BOOTSTRAP = _REPO / "scripts" / "slurm" / "lib" / "bootstrap_repo.sh"


def _load_doctor():
    spec = importlib.util.spec_from_file_location("tps_doctor", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def doctor():
    return _load_doctor()


def _stub_optional_checks(monkeypatch: pytest.MonkeyPatch, doctor) -> None:
    monkeypatch.setattr(doctor, "_check_plumed_kernel", lambda: (True, "plumed"))
    monkeypatch.setattr(doctor, "_check_opes_plugin", lambda: (True, "opes"))
    monkeypatch.setattr(doctor, "_check_cuda", lambda: (True, "cuda"))


def test_of3p_backend_requires_its_stack_without_boltz(
    monkeypatch: pytest.MonkeyPatch,
    doctor,
) -> None:
    imports: list[str] = []
    submodules: list[str] = []

    def check_import(module: str, *, label: str | None = None) -> tuple[bool, str]:
        imports.append(module)
        return True, label or module

    def check_submodule(name: str, marker: str) -> tuple[bool, str]:
        submodules.append(name)
        return True, marker

    monkeypatch.setattr(doctor, "_check_import", check_import)
    monkeypatch.setattr(doctor, "_check_submodule", check_submodule)
    _stub_optional_checks(monkeypatch, doctor)

    assert doctor.main(["--backend", "of3p"]) == 0
    assert imports == ["tps_cofolding", "openfold3", "confornet"]
    assert submodules == ["openfold-3", "confornets"]
    assert "boltz" not in imports


def test_default_backend_keeps_boltz_requirement(
    monkeypatch: pytest.MonkeyPatch,
    doctor,
) -> None:
    imports: list[str] = []

    def check_import(module: str, *, label: str | None = None) -> tuple[bool, str]:
        imports.append(module)
        return True, label or module

    monkeypatch.setattr(doctor, "_check_import", check_import)
    monkeypatch.setattr(
        doctor,
        "_check_submodule",
        lambda name, marker: (True, marker),
    )
    _stub_optional_checks(monkeypatch, doctor)

    assert doctor.main(["--backend", "default"]) == 0
    assert imports == ["tps_cofolding", "boltz"]


def test_slurm_bootstrap_passes_selected_backend_to_doctor() -> None:
    text = _BOOTSTRAP.read_text(encoding="utf-8")
    assert (
        '"${ROOT}/scripts/doctor.py" --backend "${TPS_COFOLDING_PIXI_ENV}"'
        in text
    )
