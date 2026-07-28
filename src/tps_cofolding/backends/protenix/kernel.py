"""Protenix eval session + TPS kernel."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tps_cofolding.backends.base import CofoldBackendCapability
from tps_cofolding.backends.protenix.sampler_core import ProtenixConditioning, ProtenixSamplerCore
from tps_cofolding.evaluation.tps.generic_kernel import GenericSamplerKernel

__all__ = ["ProtenixEvalSession", "ProtenixKernel", "build_protenix_session_from_modules"]


@dataclass
class ProtenixEvalSession:
    """Loaded Protenix trunk + diffusion module for one target."""

    core: ProtenixSamplerCore
    capability: CofoldBackendCapability
    n_atoms: int
    cfg: dict[str, Any] | None = None
    backend_atom_keys: list[tuple[str, int, str]] | None = None
    boltz_atom_keys: list[tuple[str, int, str]] | None = None
    use_reverse_sde: bool = False


class ProtenixKernel(GenericSamplerKernel):
    """TPS kernel for Protenix (heavy-atom-only)."""

    def __init__(self, session: ProtenixEvalSession, *, n_steps: int | None = None) -> None:
        super().__init__(
            session.core,
            capability=session.capability,
            n_steps=n_steps,
        )
        self.session = session


def build_protenix_session_from_modules(
    denoise_net: Any,
    conditioning: ProtenixConditioning,
    *,
    n_atoms: int,
    num_sampling_steps: int = 32,
    multiplicity: int = 1,
    backend_atom_keys: list[tuple[str, int, str]] | None = None,
    boltz_atom_keys: list[tuple[str, int, str]] | None = None,
) -> ProtenixEvalSession:
    core = ProtenixSamplerCore(
        denoise_net=denoise_net,
        conditioning=conditioning,
        multiplicity=multiplicity,
        num_sampling_steps=num_sampling_steps,
    )
    cap = CofoldBackendCapability(
        name="protenix",
        n_atoms=n_atoms,
        has_explicit_hydrogens=False,
    )
    return ProtenixEvalSession(
        core=core,
        capability=cap,
        n_atoms=n_atoms,
        backend_atom_keys=backend_atom_keys,
        boltz_atom_keys=boltz_atom_keys,
    )
