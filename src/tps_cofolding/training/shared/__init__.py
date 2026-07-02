"""Shared training utilities decoupled from trainer god-modules."""

from tps_cofolding.training.shared.atom_mask import expand_atom_mask

__all__ = [
    "expand_atom_mask",
]

try:
    from tps_cofolding.config.yaml_config import load_yaml
    from tps_cofolding.training.shared.rng_state import capture_rng_state, restore_rng_state
    from tps_cofolding.training.shared.teacher_scoring_lock import teacher_scoring_lock
except ModuleNotFoundError:
    pass
else:
    __all__ += [
        "capture_rng_state",
        "load_yaml",
        "restore_rng_state",
        "teacher_scoring_lock",
    ]
