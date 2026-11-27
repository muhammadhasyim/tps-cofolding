"""When a round writes a checkpoint."""

from __future__ import annotations

import inspect
import os
import random
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

from tps_cofolding.io.checkpoint.payload import RunState
from tps_cofolding.io.checkpoint.manager import (
    CheckpointRuntime,
    CheckpointManager,
    reduce_checkpoint_signal_flags,
    synchronize_used_cuda_devices,
)

__all__ = [
    "CheckpointRoundHooks",
]


class CheckpointRoundHooks:
    """Runner hooks that publish atomic checkpoints."""

    def __init__(
        self,
        manager: "CheckpointManager",
        runtime: CheckpointRuntime,
        *,
        interval_rounds: int,
        target_rounds: int,
        on_checkpoint: Any | None = None,
    ) -> None:
        self.manager = manager
        self.runtime = runtime
        self.interval_rounds = max(0, int(interval_rounds))
        self.target_rounds = int(target_rounds)
        self.on_checkpoint = on_checkpoint
        self._async = os.environ.get("TPS_ASYNC_CHECKPOINT", "").strip().lower() in {
            "1", "true", "yes", "on",
        }
        self._executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="checkpoint-save")
            if self._async
            else None
        )
        self._pending_save: Future | None = None
        self._save_lock = threading.Lock()

    def _wait_for_pending_save(self) -> None:
        if self._pending_save is not None:
            self._pending_save.result()
            self._pending_save = None

    def close(self) -> None:
        """Finish the last asynchronous save and stop its thread.

        ``after_round`` returns as soon as the final round's save is submitted,
        so the study must call this before anything else touches the run
        directory. Without it the final generation's terminal export (on the
        save thread) and the end-of-run export (on the main thread) wrote the
        same temporary archive at once; on 29 Oct 2026 that left 13 GB of one
        writer's compressed stream inside the other's uncompressed coordinates
        in five EF-Tu cells, while ``state.pt`` stayed intact.
        """
        try:
            with self._save_lock:
                self._wait_for_pending_save()
        finally:
            if self._executor is not None:
                self._executor.shutdown(wait=True)
                self._executor = None

    def _snapshot_state(self, state: "RunState") -> "RunState":
        """CPU clone of replica paths so the next round can mutate GPU state."""
        replicas = [
            replace(rep, path=rep.path.to("cpu")) for rep in state.replicas
        ]
        return replace(state, replicas=replicas)

    def _save_sync(
        self,
        state: "RunState",
        rng: random.Random,
        *,
        completed: int,
        is_final: bool,
    ) -> None:
        self.runtime.driver_rng = rng
        gen_dir = self.manager.save_generation(
            state, self.runtime, borrow_compact_cpu_terminals=not self._async,
        )
        # The generation is complete and LATEST already points at it; what
        # follows is diagnostics. A USR1 that arrived while saving is
        # satisfied by this generation. One that arrives during the
        # diagnostics (or a TERM/INT) must not wait for them -- on composite
        # cells they ran for hours, during which no signal was honoured -- so
        # the hook is told to stop, and a USR1 keeps its request: the next
        # round boundary then writes the generation the sender is waiting on.
        CheckpointManager.request_checkpoint = False
        if self.on_checkpoint is not None:
            self._run_on_checkpoint(gen_dir, state)
        if CheckpointManager.request_exit:
            raise SystemExit(130)

    @staticmethod
    def stop_requested() -> bool:
        """True once a checkpoint or exit signal arrived after the save."""
        return bool(
            CheckpointManager.request_exit
            or CheckpointManager.request_checkpoint,
        )

    def _run_on_checkpoint(self, gen_dir: Path, state: "RunState") -> None:
        """Call ``on_checkpoint``, handing it ``should_stop`` when it takes one."""
        assert self.on_checkpoint is not None
        try:
            takes_stop = "should_stop" in inspect.signature(self.on_checkpoint).parameters
        except (TypeError, ValueError):
            takes_stop = False
        if takes_stop:
            self.on_checkpoint(gen_dir, state, should_stop=self.stop_requested)
        else:
            self.on_checkpoint(gen_dir, state)

    def _should_checkpoint(self, completed_round: int, *, is_final: bool) -> bool:
        if CheckpointManager.request_checkpoint:
            return True
        if is_final or completed_round == self.target_rounds:
            return True
        if self.interval_rounds > 0 and completed_round % self.interval_rounds == 0:
            return True
        return False

    def before_round(self, mc_step: int, is_final: bool) -> None:
        if self._async:
            self._wait_for_pending_save()
        ckpt, exit_req = reduce_checkpoint_signal_flags(
            world_size=int(self.manager.world_size),
        )
        CheckpointManager.request_checkpoint = ckpt
        CheckpointManager.request_exit = exit_req

    def after_round(self, state: RunState, rng: random.Random) -> None:
        completed = int(state.completed_round)
        is_final = completed >= self.target_rounds
        if not self._should_checkpoint(completed, is_final=is_final):
            return
        if self._async and self._executor is not None:
            synchronize_used_cuda_devices()
            snapshot = self._snapshot_state(state)
            rng_copy = random.Random()
            rng_copy.setstate(rng.getstate())
            with self._save_lock:
                self._wait_for_pending_save()
                self._pending_save = self._executor.submit(
                    self._save_sync,
                    snapshot,
                    rng_copy,
                    completed=completed,
                    is_final=is_final,
                )
            return
        self._save_sync(state, rng, completed=completed, is_final=is_final)
