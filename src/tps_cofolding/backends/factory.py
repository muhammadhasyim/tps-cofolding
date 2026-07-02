"""Backend factory: session + kernel + capability for cofolding models."""

from __future__ import annotations

from typing import Literal

from tps_cofolding.backends.base import CofoldBackendCapability
from tps_cofolding.evaluation.tps.boltz_heun_kernel import BoltzHeunKernel
from tps_cofolding.evaluation.tps.generic_kernel import GenericSamplerKernel, capability_from_core
from tps_cofolding.evaluation.tps.kernel import TPSForwardKernel

BackendName = Literal["boltz2", "decaf_boltz1", "protenix"]

__all__ = [
    "BackendName",
    "build_tps_kernel_from_session",
    "capability_for_session",
]


def capability_for_session(session: object, backend: BackendName) -> CofoldBackendCapability:
    """Infer capability metadata from a loaded eval session."""
    if backend == "boltz2":
        bundle = session.bundle  # type: ignore[attr-defined]
        n_atoms = int(bundle.atom_mask.shape[-1])
        return CofoldBackendCapability(
            name="boltz2",
            n_atoms=n_atoms,
            has_explicit_hydrogens=getattr(bundle, "all_atom_topology", None) is not None,
        )
    if backend == "decaf_boltz1":
        inner = getattr(session, "session", session)
        cap = getattr(inner, "capability", None) or getattr(session, "capability", None)
        if cap is not None:
            return cap
        n_atoms = int(getattr(inner, "n_atoms", getattr(session, "n_atoms", 0)))
        return CofoldBackendCapability(
            name="decaf_boltz1",
            n_atoms=n_atoms,
            has_explicit_hydrogens=False,
        )
    if backend == "protenix":
        cap = getattr(session, "capability", None)
        if cap is not None:
            return cap
        n_atoms = int(getattr(session, "n_atoms", 0))
        return CofoldBackendCapability(
            name="protenix",
            n_atoms=n_atoms,
            has_explicit_hydrogens=False,
        )
    raise ValueError(f"unknown backend: {backend!r}")


def build_tps_kernel_from_session(
    session: object,
    backend: BackendName,
    *,
    n_sde_steps: int | None = None,
) -> TPSForwardKernel:
    """Construct a :class:`TPSForwardKernel` for the requested cofolding backend."""
    if backend == "boltz2":
        bundle = session.bundle  # type: ignore[attr-defined]
        return BoltzHeunKernel(bundle.core, n_steps=n_sde_steps)

    if backend == "decaf_boltz1":
        from tps_cofolding.backends.decaf.kernel import DeCAFKernel

        inner = getattr(session, "session", session)
        return DeCAFKernel(inner, n_steps=n_sde_steps)  # type: ignore[arg-type]

    if backend == "protenix":
        from tps_cofolding.backends.protenix.kernel import ProtenixKernel

        return ProtenixKernel(session, n_steps=n_sde_steps)  # type: ignore[arg-type]

    raise ValueError(f"unknown backend: {backend!r}")
