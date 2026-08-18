"""Guardrails for the GitHub Actions CPU workflow.

CI has never been green on this repo for two independent reasons that
show up on every branch:

1. ``actions/checkout`` with ``submodules: recursive`` clones
   ``third_party/boltz-tps-paper``, a private repo. ``GITHUB_TOKEN``
   cannot see it, so checkout dies with "Repository not found".
2. ``setup-micromamba`` has no ``environment`` input, so the conda
   env (Python + PLUMED kernel) is never created. Collection then
   fails on ``import torch`` in ``tests/conftest.py``.
"""

from __future__ import annotations

from pathlib import Path

import yaml

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "ci.yml"


def _ci() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _steps() -> list[dict]:
    return list(_ci()["jobs"]["test"]["steps"])


def _step_matching(*, uses_prefix: str | None = None, name: str | None = None) -> dict:
    for step in _steps():
        if uses_prefix is not None and str(step.get("uses", "")).startswith(uses_prefix):
            return step
        if name is not None and step.get("name") == name:
            return step
    raise AssertionError(f"no step matching uses={uses_prefix!r} name={name!r}")


def test_ci_checkout_does_not_recurse_private_submodules() -> None:
    checkout = _step_matching(uses_prefix="actions/checkout")
    submodules = (checkout.get("with") or {}).get("submodules")
    assert submodules in (None, False, "false"), (
        "Recursive submodule checkout fails every run: "
        "third_party/boltz-tps-paper is private and GITHUB_TOKEN cannot clone it."
    )


def test_ci_does_not_init_private_paper_submodule() -> None:
    for step in _steps():
        script = str(step.get("run") or "")
        assert "boltz-tps-paper" not in script, (
            "CI must not clone the private boltz-tps-paper submodule"
        )


def test_ci_micromamba_uses_supported_inputs() -> None:
    mamba = _step_matching(uses_prefix="mamba-org/setup-micromamba")
    with_ = mamba.get("with") or {}
    assert "environment" not in with_, (
        "setup-micromamba has no 'environment' input; it warns and skips "
        "env creation. Use environment-name + create-args, or environment-file."
    )
    assert with_.get("environment-file") or with_.get("environment-name")
    create_args = str(with_.get("create-args") or "")
    env_file = with_.get("environment-file")
    spec = create_args if not env_file else Path(env_file).read_text(encoding="utf-8")
    assert "python" in spec
    assert "plumed" in spec


def test_ci_activates_conda_env_in_run_steps() -> None:
    defaults = _ci().get("defaults") or {}
    shell = str((defaults.get("run") or {}).get("shell") or "")
    if "bash -el" in shell or "bash -l" in shell:
        return
    for step in _steps():
        if "run" not in step:
            continue
        step_shell = str(step.get("shell") or "")
        assert "bash -el" in step_shell or "bash -l" in step_shell, (
            f"step {step.get('name')!r} must use a login shell so micromamba "
            "activates CONDA_PREFIX / PLUMED_KERNEL"
        )


def test_ci_installs_cpu_torch() -> None:
    install = "\n".join(str(step.get("run") or "") for step in _steps())
    assert "torch" in install, (
        "tests/conftest.py imports torch at collection time; CI must install "
        "a CPU torch wheel"
    )
    assert "opt_einsum" in install or "opt-einsum" in install, (
        "tps_cofolding.utils.einsum imports opt_einsum at module load"
    )
    assert "mashumaro" in install, (
        "Boltz data models import mashumaro; several unit tests load those types"
    )
    assert "pytorch-lightning" in install, (
        "Boltz runtime imports pytorch_lightning; CPU CI must install it"
    )


def test_ci_fetches_boltz_because_tree_entry_is_a_local_symlink() -> None:
    """``third_party/boltz`` is mode 120000 (absolute local symlink), not a gitlink."""
    script = "\n".join(str(step.get("run") or "") for step in _steps())
    assert "jwohlwend/boltz" in script, (
        "CI must clone public Boltz sources; git submodule update is a no-op "
        "because the tree records a machine-local symlink"
    )
