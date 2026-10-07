"""The OF3p study path must import without ``boltz`` installed.

``pixi.toml`` builds the ``of3p`` environment with ``no-default-feature``, and
``scripts/bootstrap_pixi_stack.sh`` actively asserts that ``boltz`` is *not*
importable there -- OpenFold3 and Boltz-2 pin incompatible dependencies, so
they cannot share an environment. The ConforNet arm of the ablation campaign
runs entirely in that environment.

Nothing enforced this, and a module-level
``from boltz.model.layers.confidence_utils import compute_aggregated_metric``
in ``backends/boltz/cv_pose.py`` made the whole OF3p study path unimportable:
``evaluation.tps.__init__`` -> ``loop`` -> ``opes_steer`` -> ``opes_steer_rn``
-> ``backends.boltz.cv_factory`` -> ``cv_pose`` -> ``boltz``. The failure mode
is a hard ``ModuleNotFoundError`` at launch, so every ConforNet cell dies
before round 1.

These tests run in the default environment (where ``boltz`` *is* installed) by
blocking the import in a subprocess, so the invariant is checked on every test
run rather than only when someone tries the other environment.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest

#: Import targets that the ``of3p`` environment must be able to reach.
OF3P_ENTRY_POINTS = [
    "tps_cofolding.backends.of3p.session",
    "tps_cofolding.backends.of3p.trunk",
    "tps_cofolding.backends.of3p.denoiser_accel",
    "tps_cofolding.evaluation.tps.studies.oneopes",
    "tps_cofolding.evaluation.tps.reverse_sde_kernel",
    "tps_cofolding.backends.af3",
    "tps_cofolding.evaluation.tps.af3_replay",
    "tps_cofolding.evaluation.tps.replica_exchange",
    "tps_cofolding.backends.af3.segment",
    "tps_cofolding.evaluation.tps.af3_kernel",
    "tps_cofolding.backends.of3p.kernel",
]

_BLOCKER = '''
import sys

class _BlockBoltz:
    """Make ``import boltz`` fail the way the of3p environment does."""

    def find_module(self, name, path=None):
        return self.find_spec(name, path)

    def find_spec(self, name, path=None, target=None):
        if name == "boltz" or name.startswith("boltz."):
            raise ImportError(
                f"boltz is not installed in the of3p environment (blocked {name})"
            )
        return None

sys.meta_path.insert(0, _BlockBoltz())

import importlib
importlib.import_module("__TARGET__")
print("OK")
'''


def _import_with_boltz_blocked(target: str) -> subprocess.CompletedProcess[str]:
    # Plain substitution, not ``str.format``: the snippet above contains its
    # own f-string braces.
    source = textwrap.dedent(_BLOCKER).replace("__TARGET__", target)
    return subprocess.run(  # noqa: S603 - fixed argv, no shell
        [sys.executable, "-c", source],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )


@pytest.mark.parametrize("target", OF3P_ENTRY_POINTS)
def test_of3p_entry_point_imports_without_boltz(target: str) -> None:
    """No OF3p entry point may require ``boltz`` at module import time."""
    result = _import_with_boltz_blocked(target)
    if result.returncode != 0:
        pytest.fail(
            f"{target} cannot be imported without boltz, which breaks every "
            f"ConforNet cell at launch.\n"
            f"Move the offending import inside the function that uses it.\n"
            f"--- stderr ---\n{result.stderr[-4000:]}",
        )
    assert "OK" in result.stdout


def test_the_blocker_itself_works() -> None:
    """Guard against a vacuous pass: blocked ``boltz`` must really fail.

    If the meta-path hook stopped working, every test above would pass for the
    wrong reason.
    """
    result = _import_with_boltz_blocked("boltz")
    assert result.returncode != 0, "the boltz blocker is not blocking anything"


_CALL_BLOCKER = _BLOCKER.replace(
    'importlib.import_module("__TARGET__")',
    '''from types import SimpleNamespace
from tps_cofolding.evaluation.tps.af3_kernel import AF3Kernel
from tps_cofolding.evaluation.tps.af3_replay import af3_core_of
core = SimpleNamespace(name="of3p core")
assert af3_core_of(AF3Kernel(core, n_steps=4)) is core''',
)


def test_af3_replay_finds_an_of3p_core_without_boltz() -> None:
    """``af3_core_of`` runs at the first pCN move of every ConforNet composite cell.

    Importing the module is not enough: the function itself reached for the
    Boltz core's solver names and died with ModuleNotFoundError in the of3p
    environment, after the cell had seeded its 148 paths.
    """
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", textwrap.dedent(_CALL_BLOCKER)],
        capture_output=True, text=True, timeout=600, check=False,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    assert "OK" in result.stdout
