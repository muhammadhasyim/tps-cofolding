"""The two model ids and the kernel of each: session, kernel and capability of a cofolding model."""

from __future__ import annotations

from typing import Literal


from tps_cofolding.backends.base import CofoldBackendCapability
from tps_cofolding.backends.boltz2.kernel import BoltzHeunKernel
from tps_cofolding.tps.path import TPSForwardKernel
from dataclasses import dataclass
from typing import Any

BackendName = Literal["boltz2"]

__all__ = [
    "BackendName",
    "build_tps_kernel_from_session",
    "capability_for_session",
    "ModelSpec",
    "READY_MODEL_IDS",
    "get_model",
    "resolve_cli_backend",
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
    raise ValueError(f"unknown backend: {backend!r}; the supported backend is 'boltz2'")


def _use_reverse_sde(session: object) -> bool:
    if bool(getattr(session, "use_reverse_sde", False)):
        return True
    cfg = getattr(session, "cfg", None) or {}
    return bool(cfg.get("use_reverse_sde", False))


def build_tps_kernel_from_session(
    session: object,
    backend: BackendName,
    *,
    n_sde_steps: int | None = None,
) -> TPSForwardKernel:
    """Construct a :class:`TPSForwardKernel` for the requested cofolding backend."""
    kernel: TPSForwardKernel
    if backend == "boltz2":
        bundle = session.bundle  # type: ignore[attr-defined]
        if _use_reverse_sde(session):
            raise ValueError(
                "use_reverse_sde is not supported: this release does not include the reverse-SDE Euler kernel",
            )
        kernel = BoltzHeunKernel(bundle.core, n_steps=n_sde_steps)
        return kernel

    raise ValueError(f"unknown backend: {backend!r}; the supported backend is 'boltz2'")


@dataclass(frozen=True)
class ModelSpec:
    """One entry in the perturbation-as-model axis."""

    model_id: str
    backend: str
    conditioning_id: str
    ready: bool
    description: str
    pixi_env: str = "default"

    def launch_kwargs(self) -> dict[str, Any]:
        """Kwargs for ``build_live_boltz_score_tempering_kernel`` / study CLI."""
        out: dict[str, Any] = {"model_id": self.model_id}
        return out


def _build_registry() -> dict[str, ModelSpec]:
    return {
        "boltz2": ModelSpec(
            model_id="boltz2",
            backend="boltz2",
            conditioning_id="full_msa",
            ready=True,
            description="Vanilla Boltz-2 (full MSA)",
            pixi_env="default",
        ),
        "toy_double_well": ModelSpec(
            model_id="toy_double_well",
            backend="toy",
            conditioning_id="none",
            ready=True,
            description="Analytic double well with a closed-form denoiser (no weights)",
            pixi_env="default",
        ),
    }


MODEL_REGISTRY: dict[str, ModelSpec] = _build_registry()


READY_MODEL_IDS: tuple[str, ...] = tuple(
    mid for mid, spec in MODEL_REGISTRY.items() if spec.ready
)


def get_model(model_id: str) -> ModelSpec:
    key = str(model_id).strip().lower()
    if key not in MODEL_REGISTRY:
        # Refused by name, so that a run definition written for another model cannot run as plain Boltz-2.
        raise ValueError(
            f"model_id={model_id!r} is not supported: this release samples pretrained Boltz-2 and the analytic double well "
            f"(model ids {list(MODEL_REGISTRY)})"
        )
    return MODEL_REGISTRY[key]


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
        raise ValueError(
            f"unknown backend {backend!r}; the supported backend is 'boltz2'"
        )
    if kernel is not None and str(kernel).strip().lower() == "boltz":
        return "boltz2"
    if kernel is not None and str(kernel).strip().lower() == "controller":
        raise ValueError("controller kernel is not supported in tps-cofolding v1; use --backend boltz2")
    return "boltz2"
