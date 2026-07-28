"""DeCAF eval session + TPS kernel."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tps_cofolding.backends.base import CofoldBackendCapability
from tps_cofolding.backends.decaf.sampler_core import DeCAFConditioning, DeCAFSamplerCore
from tps_cofolding.evaluation.tps.generic_kernel import GenericSamplerKernel

__all__ = ["DeCAFEvalSession", "DeCAFKernel"]


@dataclass
class DeCAFEvalSession:
    """Loaded Boltz1+DeCAF trunk and sampler core for one target."""

    core: DeCAFSamplerCore
    capability: CofoldBackendCapability
    n_atoms: int
    cfg: dict[str, Any] | None = None
    backend_atom_keys: list[tuple[str, int, str]] | None = None
    boltz_atom_keys: list[tuple[str, int, str]] | None = None
    use_reverse_sde: bool = False


class DeCAFKernel(GenericSamplerKernel):
    """TPS kernel for DeCAF-Boltz1 (heavy-atom-only)."""

    def __init__(self, session: DeCAFEvalSession, *, n_steps: int | None = None) -> None:
        super().__init__(
            session.core,
            capability=session.capability,
            n_steps=n_steps,
        )
        self.session = session


def build_decaf_session_from_modules(
    decaf_module: Any,
    network_condition_kwargs: dict[str, Any],
    *,
    n_atoms: int,
    num_sampling_steps: int = 10,
    multiplicity: int = 1,
    backend_atom_keys: list[tuple[str, int, str]] | None = None,
    boltz_atom_keys: list[tuple[str, int, str]] | None = None,
) -> DeCAFEvalSession:
    """Build a session from an already-loaded DeCAF module + trunk conditioning."""
    core = DeCAFSamplerCore(
        decaf_module=decaf_module,
        conditioning=DeCAFConditioning(network_condition_kwargs=network_condition_kwargs),
        multiplicity=multiplicity,
        num_sampling_steps=num_sampling_steps,
    )
    cap = CofoldBackendCapability(
        name="decaf_boltz1",
        n_atoms=n_atoms,
        has_explicit_hydrogens=False,
    )
    return DeCAFEvalSession(
        core=core,
        capability=cap,
        n_atoms=n_atoms,
        backend_atom_keys=backend_atom_keys,
        boltz_atom_keys=boltz_atom_keys or backend_atom_keys,
    )
