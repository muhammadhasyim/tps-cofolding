"""OF3p YAML/JSON → eval session builder.

Full production loading requires the ``of3p`` pixi environment (openfold3 +
checkpoint). This module provides:

1. ``build_of3p_session_from_modules`` re-export for tests.
2. ``build_of3p_session`` — best-effort loader that raises a clear error when
   openfold3 is not installed, and a thin trunk adapter when it is.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from tps_cofolding.backends.of3p.kernel import OF3pEvalSession, build_of3p_session_from_modules

logger = logging.getLogger(__name__)

__all__ = ["build_of3p_session", "build_of3p_session_from_modules"]


def build_of3p_session(
    query_json: Path | str,
    *,
    checkpoint: Path | str | None = None,
    device: str = "cuda:0",
    num_sampling_steps: int = 32,
    multiplicity: int = 1,
    cfg: dict[str, Any] | None = None,
) -> OF3pEvalSession:
    """Load an OF3p model + query into an :class:`OF3pEvalSession`.

    Requires ``openfold3`` to be importable (isolated ``of3p`` environment).
    """
    try:
        from tps_cofolding.backends.of3p.trunk import load_of3p_trunk_and_conditioning
    except Exception as exc:  # noqa: BLE001
        raise ImportError(
            "OF3p session builder requires openfold3. "
            "Install with: pixi run -e of3p install-of3p-stack"
        ) from exc

    denoise_net, conditioning, n_atoms = load_of3p_trunk_and_conditioning(
        query_json=Path(query_json),
        checkpoint=Path(checkpoint) if checkpoint is not None else None,
        device=device,
        cfg=cfg,
    )
    backend_keys = getattr(conditioning, "backend_atom_keys", None)
    boltz_keys = (cfg or {}).get("boltz_atom_keys")
    # ConforNet cells often have no boltz_prep topo on disk; the trunk already
    # attaches query-order keys on conditioning. Using them for both sides is the
    # identity layout the CV reference states expect (see test_confornet_live_layout).
    if boltz_keys is None and backend_keys is not None:
        boltz_keys = list(backend_keys)
    session = build_of3p_session_from_modules(
        denoise_net,
        conditioning,
        n_atoms=n_atoms,
        num_sampling_steps=num_sampling_steps,
        multiplicity=multiplicity,
        backend_atom_keys=backend_keys,
        boltz_atom_keys=list(boltz_keys) if boltz_keys is not None else None,
        backend_all_atom_topology=getattr(
            conditioning, "backend_all_atom_topology", None,
        ),
    )
    session.query_json = str(query_json)
    session.cfg = cfg or {}
    if bool((cfg or {}).get("use_reverse_sde", False)):
        session.use_reverse_sde = True
        session.cfg["use_reverse_sde"] = True
    return session
