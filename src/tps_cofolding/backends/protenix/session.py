"""Protenix YAML/JSON → eval session builder.

Production loading requires the ``protenix`` pixi environment. Prefer
:func:`~tps_cofolding.backends.protenix.kernel.build_protenix_session_from_modules`
for unit tests.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from tps_cofolding.backends.protenix.kernel import (
    ProtenixEvalSession,
    build_protenix_session_from_modules,
)
from tps_cofolding.backends.protenix.sampler_core import ProtenixConditioning

logger = logging.getLogger(__name__)

__all__ = [
    "build_protenix_session",
    "build_protenix_session_from_modules",
    "build_protenix_session_stub_for_tests",
]


def build_protenix_session(
    input_yaml: Path | str,
    *,
    checkpoint: Path | str | None = None,
    device: str = "cuda:0",
    num_sampling_steps: int = 32,
    multiplicity: int = 1,
    cfg: dict[str, Any] | None = None,
) -> ProtenixEvalSession:
    """Build a :class:`ProtenixEvalSession` from a Protenix JSON input."""
    input_path = Path(input_yaml)
    if not input_path.is_file():
        raise FileNotFoundError(f"Protenix input not found: {input_path}")

    try:
        import protenix  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "Protenix session builder requires the protenix package. "
            "Install with: pixi run -e protenix bootstrap-protenix"
        ) from exc

    from tps_cofolding.backends.protenix.trunk import load_protenix_trunk_and_conditioning

    denoise_net, conditioning, n_atoms, atom_keys = load_protenix_trunk_and_conditioning(
        input_json=input_path,
        checkpoint=Path(checkpoint) if checkpoint is not None else None,
        device=device,
        num_sampling_steps=num_sampling_steps,
        cfg=cfg,
    )
    boltz_keys = (cfg or {}).get("boltz_atom_keys")
    session = build_protenix_session_from_modules(
        denoise_net,
        conditioning,
        n_atoms=n_atoms,
        num_sampling_steps=num_sampling_steps,
        multiplicity=multiplicity,
        backend_atom_keys=atom_keys,
        boltz_atom_keys=list(boltz_keys) if boltz_keys is not None else None,
    )
    session.cfg = dict(cfg or {})
    if bool((cfg or {}).get("use_reverse_sde", True)):
        session.use_reverse_sde = True
        session.cfg["use_reverse_sde"] = True
    return session


def build_protenix_session_stub_for_tests(
    *,
    n_atoms: int = 8,
    num_sampling_steps: int = 4,
    device: str = "cpu",
) -> ProtenixEvalSession:
    """Deterministic stub session for protocol tests (no protenix install)."""
    import torch

    cond = ProtenixConditioning(
        input_feature_dict={},
        s_inputs=torch.zeros(1, 4, device=device),
        s_trunk=torch.zeros(1, 4, device=device),
        z_trunk=torch.zeros(1, 4, 4, device=device),
        pair_z=torch.zeros(1, 4, 4, device=device),
        p_lm=torch.zeros(1, n_atoms, device=device),
        c_l=torch.zeros(1, n_atoms, device=device),
    )

    def _denoise(**kwargs: Any) -> torch.Tensor:
        return kwargs["x_noisy"] * 0.98

    keys = [("A", i + 1, "CA") for i in range(n_atoms)]
    return build_protenix_session_from_modules(
        _denoise,
        cond,
        n_atoms=n_atoms,
        num_sampling_steps=num_sampling_steps,
        backend_atom_keys=keys,
        boltz_atom_keys=keys,
    )
