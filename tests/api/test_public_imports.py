"""Tests for public namespace exports."""


def test_core_namespace_exports() -> None:
    from tps_cofolding import (
        Model,
        System,
        TPSIntegrator,
    )

    assert Model and System and TPSIntegrator


def test_every_advertised_name_resolves() -> None:
    import tps_cofolding

    assert tps_cofolding.__version__
    for name in tps_cofolding.__all__:
        assert getattr(tps_cofolding, name) is not None, name
        assert name in dir(tps_cofolding)


def test_importing_the_package_loads_no_heavy_dependency() -> None:
    """torch, Boltz, OpenMM and matplotlib are imported when a name that needs them is first used."""
    import subprocess
    import sys

    code = (
        "import sys\n"
        "import tps_cofolding\n"
        "import tps_cofolding.campaign.files\n"
        "import tps_cofolding.cli.main\n"
        "heavy = [m for m in ('torch', 'boltz', 'openmm', 'matplotlib', 'numpy') if m in sys.modules]\n"
        "assert not heavy, heavy\n"
        "tps_cofolding.TorchOPESBias\n"
        "assert 'torch' in sys.modules\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
