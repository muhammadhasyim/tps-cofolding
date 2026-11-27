"""Walkers and replicas as slots: groups, walkers per replica."""

from __future__ import annotations

from collections.abc import Sequence

from tps_cofolding.tps.state import ReplicaState
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tps_cofolding.campaign.replicas import ReplicaConfig

__all__ = [
    "group_slots",
    "slot_group_indices",
    "expand_mw_slots",
    "mw_group_sizes",
    "mw_slot_group_indices",
]


def slot_group_indices(replicas: Sequence[ReplicaState]) -> tuple[int, ...]:
    """Ladder replica of each walker, in slot order.

    A walker with no ``group_idx`` is its own replica, so the fallback is the slot
    position. That keeps every single-walker mode on exactly the indices it used
    before groups existed.
    """
    return tuple(
        int(rep.group_idx) if rep.group_idx is not None else int(i)
        for i, rep in enumerate(replicas)
    )


def group_slots(replicas: Sequence[ReplicaState]) -> tuple[tuple[int, ...], ...]:
    """Slot indices belonging to each replica, in ladder order.

    Raises when the layout is not group-major and contiguous. That ordering is
    not cosmetic: neighbour exchange walks the replica index, and the checkpoint
    layout guard compares walker counts positionally, so a scrambled slot order
    would silently pair the wrong replicas.
    """
    groups = slot_group_indices(replicas)
    if not groups:
        return ()
    n_groups = max(groups) + 1
    buckets: list[list[int]] = [[] for _ in range(n_groups)]
    for slot, g in enumerate(groups):
        if g < 0:
            raise ValueError(f"replica group_idx must be >= 0; got {g} at slot {slot}")
        buckets[g].append(slot)
    empty = [g for g, slots in enumerate(buckets) if not slots]
    if empty:
        raise ValueError(
            f"replica group indices must be contiguous from 0; groups {empty} are empty "
            f"(layout {groups})",
        )
    if list(groups) != sorted(groups):
        raise ValueError(
            f"replica slots must be laid out group-major; got group order {groups}",
        )
    return tuple(tuple(slots) for slots in buckets)


def mw_group_sizes(replicas: Sequence[ReplicaConfig]) -> tuple[int, ...]:
    """Walkers per group, in ladder order."""
    return tuple(int(rep.n_walkers) for rep in replicas)


def mw_slot_group_indices(replicas: Sequence[ReplicaConfig]) -> tuple[int, ...]:
    """Group index of each slot, in slot order.

    Slots are laid out group-major: group 0's walkers first, then group 1's, and
    so on. This is the mapping every downstream consumer needs in order to talk
    about replicas (``replica_idx``) while the sampler talks about walkers.
    """
    out: list[int] = []
    for group_idx, rep in enumerate(replicas):
        out.extend([int(group_idx)] * int(rep.n_walkers))
    return tuple(out)


def expand_mw_slots(replicas: Sequence[ReplicaConfig]) -> tuple[ReplicaConfig, ...]:
    """Repeat each group's config once per walker, group-major.

    The sampler holds one path per walker, so it wants one config per slot. The
    repeated entries are the *same* thermodynamic target on purpose: that is
    what makes an intra-group swap free and lets walkers be permuted at will.
    """
    out: list[ReplicaConfig] = []
    for rep in replicas:
        out.extend([rep] * int(rep.n_walkers))
    return tuple(out)
