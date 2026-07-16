"""OneOPES Boltzmann / AMARO energy wiring (cv-tempering path)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from tps_cofolding.backends.base import CofoldBackendCapability
from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig, ReplicaExchangeConfig
from tps_cofolding.evaluation.tps.studies import _kernel_build


def test_build_oneopes_boltzmann_energy_fn_none() -> None:
    fn, meta = _kernel_build.build_oneopes_boltzmann_energy_fn(
        {"system": {"energy_backend": "none"}},
        kernel_context={"session": object()},
    )
    assert fn is None
    assert meta["energy_backend_resolved"] is None


def test_build_oneopes_boltzmann_energy_fn_requires_session() -> None:
    with pytest.raises(ValueError, match="kernel_context"):
        _kernel_build.build_oneopes_boltzmann_energy_fn(
            {"system": {"energy_backend": "amaro"}},
            kernel_context=None,
        )


def test_build_study_energy_fn_still_none_without_multithermal() -> None:
    rep_cfg = ReplicaExchangeConfig(replicas=(ReplicaConfig(kbt=1.0),))
    assert (
        _kernel_build.build_study_energy_fn(
            {"system": {"energy_backend": "amaro"}},
            rep_cfg,
        )
        is None
    )


def test_build_oneopes_boltzmann_energy_fn_amaro_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    session = MagicMock()
    session.device = "cuda:0"
    session.bundle.batch = {"atom_pad_mask": None}
    session.bundle.all_atom_topology = None

    fake_beads = object()
    monkeypatch.setattr(
        "tps_cofolding.evaluation.tps.backend_setup.assign_amaro_bead_types_from_boltz_feats",
        lambda feats: fake_beads,
    )
    monkeypatch.setattr(
        "tps_cofolding.evaluation.tps.backend_setup.capability_for_eval_session",
        lambda session, backend: CofoldBackendCapability(
            name="boltz2",
            n_atoms=10,
            has_explicit_hydrogens=False,
        ),
    )

    captured: dict = {}

    def _fake_build(capability, **kwargs):
        captured.update(kwargs)
        return (lambda x: x.sum()), {
            "energy_backend_resolved": "amaro",
            "amaro_device": str(kwargs.get("amaro_device") or kwargs.get("device")),
        }

    monkeypatch.setattr(
        "tps_cofolding.evaluation.tps.backend_setup.build_boltzmann_energy_fn",
        _fake_build,
    )

    fn, meta = _kernel_build.build_oneopes_boltzmann_energy_fn(
        {
            "system": {
                "energy_backend": "amaro",
                "amaro_device": "cuda:0",
            },
        },
        kernel_context={"session": session},
        device="cuda:0",
    )
    assert fn is not None
    assert meta["energy_backend_resolved"] == "amaro"
    assert captured.get("amaro_device") == "cuda:0"
    assert captured.get("device") == "cuda:0"
