"""OF3p eval session + TPS kernel."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tps_cofolding.backends.base import CofoldBackendCapability
from tps_cofolding.backends.of3p.sampler_core import OF3pConditioning, OF3pSamplerCore
from tps_cofolding.evaluation.tps.generic_kernel import GenericSamplerKernel

__all__ = ["OF3pEvalSession", "OF3pKernel", "build_of3p_session_from_modules"]


@dataclass
class OF3pEvalSession:
    """Loaded OF3p trunk + diffusion module for one target."""

    core: OF3pSamplerCore
    capability: CofoldBackendCapability
    n_atoms: int
    cfg: dict[str, Any] | None = None
    query_json: str | None = None
    backend_atom_keys: list[tuple[str, int, str]] | None = None
    boltz_atom_keys: list[tuple[str, int, str]] | None = None
    #: Layout for viewable structure output. Deliberately not named
    #: ``all_atom_topology``: that attribute is read off the session during CV
    #: construction and carries Boltz semantics there, so reusing the name would
    #: change which CV branch an OF3p cell takes.
    backend_all_atom_topology: Any | None = None
    use_reverse_sde: bool = False


class OF3pKernel(GenericSamplerKernel):
    """TPS kernel for OpenFold3-preview."""

    def __init__(self, session: OF3pEvalSession, *, n_steps: int | None = None) -> None:
        super().__init__(
            session.core,
            capability=session.capability,
            n_steps=n_steps,
        )
        self.session = session


def build_of3p_session_from_modules(
    denoise_net: Any,
    conditioning: OF3pConditioning,
    *,
    n_atoms: int | None = None,
    num_sampling_steps: int = 32,
    multiplicity: int = 1,
    backend_atom_keys: list[tuple[str, int, str]] | None = None,
    boltz_atom_keys: list[tuple[str, int, str]] | None = None,
    backend_all_atom_topology: Any | None = None,
) -> OF3pEvalSession:
    """Build an OF3p session from an injected denoiser (tests / thin adapters)."""
    n = int(n_atoms if n_atoms is not None else conditioning.n_atoms)
    core = OF3pSamplerCore(
        denoise_net=denoise_net,
        conditioning=conditioning,
        multiplicity=multiplicity,
        num_sampling_steps=num_sampling_steps,
    )
    cap = CofoldBackendCapability(
        name="of3p",
        n_atoms=n,
        has_explicit_hydrogens=False,
    )
    keys = backend_atom_keys or getattr(conditioning, "backend_atom_keys", None)
    boltz = boltz_atom_keys if boltz_atom_keys is not None else keys
    topology = backend_all_atom_topology or getattr(
        conditioning, "backend_all_atom_topology", None,
    )
    return OF3pEvalSession(
        core=core,
        capability=cap,
        n_atoms=n,
        backend_atom_keys=keys,
        boltz_atom_keys=boltz,
        backend_all_atom_topology=topology,
    )
