"""Build cofolding TPS kernels for eval drivers."""

from __future__ import annotations

from tps_cofolding.backends.base import CofoldBackendCapability
from tps_cofolding.backends.factory import BackendName, build_tps_kernel_from_session, capability_for_session
from tps_cofolding.evaluation.tps.kernel import TPSForwardKernel

__all__ = [
    "BackendName",
    "build_eval_tps_kernel",
    "capability_for_eval_session",
    "resolve_cli_backend",
]


def resolve_cli_backend(
    *,
    backend: str | None = None,
    kernel: str | None = None,
) -> BackendName:
    """Map legacy ``--kernel boltz`` or explicit ``--backend`` to a backend name."""
    if backend is not None:
        name = str(backend).strip().lower()
        if name in {"boltz", "boltz2"}:
            return "boltz2"
        if name in {"decaf", "decaf_boltz1"}:
            return "decaf_boltz1"
        if name == "protenix":
            return "protenix"
        if name in {"of3p", "openfold3", "openfold-3"}:
            return "of3p"
        raise ValueError(
            f"unknown backend {backend!r}; expected boltz2, decaf_boltz1, protenix, or of3p"
        )
    if kernel is not None and str(kernel).strip().lower() == "boltz":
        return "boltz2"
    if kernel is not None and str(kernel).strip().lower() == "controller":
        raise ValueError("controller kernel is not supported in tps-cofolding v1; use --backend boltz2")
    return "boltz2"


def capability_for_eval_session(session: object, backend: BackendName) -> CofoldBackendCapability:
    return capability_for_session(session, backend)


def build_eval_tps_kernel(
    session: object,
    backend: BackendName,
    *,
    n_sde_steps: int | None = None,
) -> TPSForwardKernel:
    return build_tps_kernel_from_session(session, backend, n_sde_steps=n_sde_steps)
