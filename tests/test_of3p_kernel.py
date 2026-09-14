"""Protocol-compliance tests for the OF3p TPS kernel."""

from __future__ import annotations

from typing import Any

import torch

from tps_cofolding.backends.factory import BackendName, build_tps_kernel_from_session, capability_for_session
from tps_cofolding.backends.of3p.kernel import OF3pEvalSession, OF3pKernel, build_of3p_session_from_modules
from tps_cofolding.backends.of3p.sampler_core import OF3pConditioning
from tps_cofolding.backends.score_provider import DenoiserScoreProvider, score_from_denoiser
from tps_cofolding.evaluation.tps.backend_setup import resolve_cli_backend
from tps_cofolding.evaluation.tps.kernel import TPSForwardKernel


def _of3p_session(n_atoms: int = 6, n_steps: int = 4) -> OF3pEvalSession:
    cond = OF3pConditioning(
        batch={},
        s_inputs=torch.zeros(1, 4),
        s=torch.zeros(1, 4),
        z=torch.zeros(1, 4, 4),
        n_atoms=n_atoms,
    )

    def _denoise(**kwargs: Any) -> torch.Tensor:
        return kwargs["x_noisy"] * 0.97

    keys = [("A", i + 1, "CA") for i in range(n_atoms)]
    return build_of3p_session_from_modules(
        _denoise,
        cond,
        n_atoms=n_atoms,
        num_sampling_steps=n_steps,
        backend_atom_keys=keys,
        boltz_atom_keys=keys,
    )


def test_of3p_kernel_protocol() -> None:
    session = _of3p_session()
    kernel = OF3pKernel(session, n_steps=4)
    assert isinstance(kernel, TPSForwardKernel)
    path = kernel.generate_path(batch_size=1)
    assert path.trajectory.ndim == 4
    assert path.trajectory.shape[0] == 5  # L+1
    suffix = kernel.generate_suffix(path.trajectory[2], start_step=2)
    assert suffix.trajectory.shape[0] == 3


def test_factory_of3p_registration() -> None:
    session = _of3p_session()
    backend: BackendName = "of3p"
    cap = capability_for_session(session, backend)
    assert cap.name == "of3p"
    assert cap.n_atoms == 6
    kernel = build_tps_kernel_from_session(session, backend, n_sde_steps=4)
    path = kernel.generate_path(batch_size=1)
    assert path.sigmas.shape[0] == path.trajectory.shape[0]


def test_factory_of3p_accepts_backend_keys_only() -> None:
    """ConforNet sessions may lack boltz_prep topo; backend keys suffice."""
    keys = [("A", i + 1, "CA") for i in range(4)]
    cond = OF3pConditioning(
        batch={},
        s_inputs=torch.zeros(1, 4),
        s=torch.zeros(1, 4),
        z=torch.zeros(1, 4, 4),
        n_atoms=4,
    )
    session = build_of3p_session_from_modules(
        lambda **kwargs: kwargs["x_noisy"] * 0.97,
        cond,
        backend_atom_keys=keys,
    )
    assert session.boltz_atom_keys == keys
    kernel = build_tps_kernel_from_session(session, "of3p", n_sde_steps=2)
    assert kernel.generate_path(batch_size=1).trajectory.shape[-2] == 4


def test_resolve_cli_backend_of3p() -> None:
    assert resolve_cli_backend(backend="of3p") == "of3p"
    assert resolve_cli_backend(backend="openfold3") == "of3p"


def test_of3p_core_is_score_provider() -> None:
    session = _of3p_session()
    core = session.core
    assert isinstance(core, DenoiserScoreProvider)
    x = torch.randn(1, 6, 3)
    score = score_from_denoiser(core, x, sigma=1.0)
    assert score.shape == x.shape
