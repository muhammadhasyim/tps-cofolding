"""PLUMED native STATE archival, replay, and continuation-equivalent restart."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from tps_cofolding.evaluation.tps.replica_exchange import ReplicaState

__all__ = [
    "PlumedReplayEntry",
    "PlumedSessionCheckpoint",
    "archive_plumed_states",
    "collect_plumed_biases",
    "pack_plumed_checkpoint_payload",
    "prime_plumed_bias",
    "replay_plumed_commits",
    "restore_plumed_biases_from_checkpoint",
    "session_checkpoint_from_bias",
]


@dataclass
class PlumedReplayEntry:
    """One normal PLUMED commit for observation-phase replay."""

    mc_step: int
    values: list[float]
    energy: float | None = None
    aux_values: dict[str, float] | None = None


@dataclass
class PlumedSessionCheckpoint:
    """Checkpoint metadata for one PLUMED session (composite or standalone)."""

    session_id: str
    replica_index: int
    mode: str  # "native" or "replay"
    action_labels: tuple[str, ...] = ()
    artifact_paths: dict[str, str] = field(default_factory=dict)
    last_committed_step: int | None = None
    last_committed_values: list[float] | None = None
    replay_log: list[PlumedReplayEntry] = field(default_factory=list)
    mc_step: int = 0


def collect_plumed_biases(explore_biases: Sequence[Any] | None) -> list[Any]:
    from tps_cofolding.physics.bias.plumed_bias import PlumedBias
    from tps_cofolding.physics.bias.plumed_composite import PlumedCompositeBias
    from tps_cofolding.evaluation.tps.replica_exchange import ScaledExploreBias

    found: list[Any] = []
    for bias in explore_biases or []:
        if isinstance(bias, (PlumedBias, PlumedCompositeBias)):
            found.append(bias)
        elif isinstance(bias, ScaledExploreBias) and isinstance(
            bias.inner, (PlumedBias, PlumedCompositeBias),
        ):
            found.append(bias.inner)
    return found


def _session_id(bias: Any) -> str:
    rep = int(getattr(bias, "replica_index", 0))
    work = str(getattr(bias, "work_dir", "session"))
    return f"replica_{rep}_{Path(work).name}"


def session_checkpoint_from_bias(bias: Any) -> PlumedSessionCheckpoint:
    """Capture live PLUMED session metadata for ``state.pt``."""
    from tps_cofolding.physics.bias.plumed_composite import PlumedCompositeBias

    labels: tuple[str, ...] = ()
    if isinstance(bias, PlumedCompositeBias):
        labels = (bias.spec.explore_label, *bias.auxiliary_labels)
        if bias._has_multithermal:
            labels = (*labels, bias._multithermal_label)
    else:
        labels = (getattr(bias, "label", "opes"),)

    replay_raw = getattr(bias, "_replay_log", [])
    replay = [
        PlumedReplayEntry(
            mc_step=int(e["mc_step"]),
            values=[float(v) for v in e["values"]],
            energy=e.get("energy"),
            aux_values=e.get("aux_values"),
        )
        for e in replay_raw
    ]
    mode = "replay" if replay else "native"
    last_vals = getattr(bias, "last_committed_values", None)
    if last_vals is None and hasattr(bias, "session"):
        last_vals = bias.session.last_committed_values
    last_step = getattr(bias, "last_committed_step", None)
    if last_step is None and hasattr(bias, "session"):
        last_step = bias.session.last_committed_step

    return PlumedSessionCheckpoint(
        session_id=_session_id(bias),
        replica_index=int(getattr(bias, "replica_index", 0)),
        mode=mode,
        action_labels=labels,
        last_committed_step=int(last_step) if last_step is not None else None,
        last_committed_values=list(last_vals) if last_vals is not None else None,
        replay_log=replay,
        mc_step=int(getattr(bias, "_mc_step", 0)),
    )


def pack_plumed_checkpoint_payload(explore_biases: Sequence[Any] | None) -> list[dict[str, Any]]:
    """Serialize PLUMED session descriptors for ``state.pt``."""
    payload: list[dict[str, Any]] = []
    for bias in collect_plumed_biases(explore_biases):
        ckpt = session_checkpoint_from_bias(bias)
        payload.append(
            {
                "session_id": ckpt.session_id,
                "replica_index": ckpt.replica_index,
                "mode": ckpt.mode,
                "action_labels": list(ckpt.action_labels),
                "last_committed_step": ckpt.last_committed_step,
                "last_committed_values": ckpt.last_committed_values,
                "mc_step": ckpt.mc_step,
                "replay_log": [
                    {
                        "mc_step": e.mc_step,
                        "values": e.values,
                        "energy": e.energy,
                        "aux_values": e.aux_values,
                    }
                    for e in ckpt.replay_log
                ],
            },
        )
    return payload


def archive_plumed_states(
    explore_biases: Sequence[Any] | None,
    generation_dir: Path,
    *,
    rank: int = 0,
) -> dict[str, str]:
    """Copy immutable per-action STATE files into a generation directory."""
    from tps_cofolding.physics.bias.plumed_state import write_plumed_checkpoint

    artifacts: dict[str, str] = {}
    for bias in collect_plumed_biases(explore_biases):
        session_id = _session_id(bias)
        dest_root = generation_dir / "plumed" / session_id
        dest_root.mkdir(parents=True, exist_ok=True)

        if hasattr(bias, "save_state"):
            if hasattr(bias, "_action_state_files"):
                copied = bias.save_state(dest_root)
                for label, path in copied.items():
                    rel = f"plumed/{session_id}/{path.name}"
                    artifacts[rel] = rel
            else:
                out = dest_root / f"{getattr(bias, 'label', 'opes')}.state"
                write_plumed_checkpoint(
                    bias.session,
                    bias.state_wfile,
                    dest=out,
                )
                rel = f"plumed/{session_id}/{out.name}"
                artifacts[rel] = rel
    return artifacts


def _deserialize_replay_log(raw: list[dict[str, Any]]) -> list[PlumedReplayEntry]:
    return [
        PlumedReplayEntry(
            mc_step=int(item["mc_step"]),
            values=[float(v) for v in item["values"]],
            energy=item.get("energy"),
            aux_values=item.get("aux_values"),
        )
        for item in raw
    ]


def replay_plumed_commits(bias: Any, entries: Sequence[PlumedReplayEntry]) -> None:
    """Replay normal commits in order (Expanded observation phase)."""
    from tps_cofolding.physics.bias.plumed_composite import PlumedCompositeBias

    for entry in entries:
        if isinstance(bias, PlumedCompositeBias):
            bias.update(
                entry.values[: len(bias._explore_cvs)],
                entry.mc_step,
                energy=entry.energy,
                aux_values=entry.aux_values,
            )
        else:
            bias.update(entry.values[0] if entry.values else 0.0, entry.mc_step)


def prime_plumed_bias(
    bias: Any,
    *,
    completed_round: int,
    last_committed_values: Sequence[float] | None,
    last_committed_step: int | None = None,
) -> None:
    """Prime native-restart session with a no-op commit at saved step."""
    if last_committed_values is None:
        bias._mc_step = int(completed_round)
        return

    step = int(last_committed_step if last_committed_step is not None else completed_round)
    from tps_cofolding.physics.bias.plumed_composite import PlumedCompositeBias

    if isinstance(bias, PlumedCompositeBias):
        bias._session.commit(list(last_committed_values), step)
    else:
        bias._session.commit(list(last_committed_values), step)
    bias._mc_step = int(completed_round)


def restore_plumed_biases_from_checkpoint(
    explore_biases: Sequence[Any],
    generation_dir: Path,
    plumed_payload: Sequence[dict[str, Any]],
    *,
    completed_round: int,
) -> None:
    """Restore or replay PLUMED sessions from checkpoint artifacts."""
    by_rep = {int(getattr(b, "replica_index", i)): b for i, b in enumerate(explore_biases)}
    plumed_root = generation_dir / "plumed"

    for item in plumed_payload:
        rep_idx = int(item["replica_index"])
        bias = by_rep.get(rep_idx)
        if bias is None:
            continue

        mode = str(item.get("mode", "native"))
        replay_log = _deserialize_replay_log(list(item.get("replay_log", [])))
        last_vals = item.get("last_committed_values")
        last_step = item.get("last_committed_step")

        if mode == "replay" and replay_log:
            replay_plumed_commits(bias, replay_log)
            bias._mc_step = int(completed_round)
            continue

        session_id = str(item.get("session_id", _session_id(bias)))
        state_dir = plumed_root / session_id
        if state_dir.is_dir() and any(state_dir.glob("*.state")):
            prime_plumed_bias(
                bias,
                completed_round=completed_round,
                last_committed_values=last_vals,
                last_committed_step=last_step,
            )
        elif replay_log:
            replay_plumed_commits(bias, replay_log)
            bias._mc_step = int(completed_round)


def attach_plumed_to_replicas(
    replicas: list[ReplicaState],
    explore_biases: Sequence[Any],
) -> None:
    """Attach rebuilt PLUMED biases to replica slots by index."""
    for idx, rep in enumerate(replicas):
        if idx < len(explore_biases):
            rep.explore_bias = explore_biases[idx]
