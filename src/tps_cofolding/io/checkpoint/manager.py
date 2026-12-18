"""Generations on disk: write, find, validate, prune; signals."""

from __future__ import annotations

import hashlib
import json
import os
import random
import signal
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence
import torch

from tps_cofolding.io.journal import (
    save_deposit_journal_jsonl,
    save_expanded_journal_jsonl,
    save_multithermal_journal_jsonl,
)
from tps_cofolding.io.checkpoint.bias_graph import build_bias_graph_checkpoint
from tps_cofolding.io.checkpoint.rng_state import capture_rng, restore_rng
from tps_cofolding.io.checkpoint.compatibility import CheckpointError, CompatibilitySpec
from tps_cofolding.io.checkpoint.payload import SCHEMA_VERSION, RunState, pack_run_state_payload

__all__ = [
    "CheckpointRuntime",
    "CheckpointManager",
    "synchronize_used_cuda_devices",
    "reduce_checkpoint_signal_flags",
]


FORMAT_ID = "oneopes_checkpoint_v1"


LATEST_FILENAME = "LATEST"


STAGING_PREFIX = ".staging-"


def synchronize_used_cuda_devices() -> None:
    """Flush CUDA device state before checkpoint capture."""
    if torch.cuda.is_available():
        for idx in range(torch.cuda.device_count()):
            torch.cuda.synchronize(idx)


def _get_mpi_comm() -> Any | None:
    try:
        from mpi4py import MPI  # noqa: PLC0415

        return MPI.COMM_WORLD
    except ImportError:
        return None


def reduce_checkpoint_signal_flags(*, world_size: int = 1) -> tuple[bool, bool]:
    """Combine checkpoint/exit flags across MPI ranks (OR reduction)."""
    ckpt = CheckpointManager.request_checkpoint
    exit_req = CheckpointManager.request_exit
    if world_size <= 1:
        return ckpt, exit_req
    comm = _get_mpi_comm()
    if comm is None:
        return ckpt, exit_req
    import numpy as np  # noqa: PLC0415

    flags = np.array([int(ckpt), int(exit_req)], dtype=np.int32)
    comm.Allreduce(flags, flags, op=comm.Get_op("sum"))
    return bool(flags[0]), bool(flags[1])


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    dir_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    encoded = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
    _atomic_write_bytes(path, encoded)


def _atomic_write_text(path: Path, text: str) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"))


def _generation_dir_name(completed_round: int, generation_id: str) -> str:
    return f"step_{int(completed_round):012d}-{generation_id}"


@dataclass
class CheckpointRuntime:
    """Live runtime context passed to :meth:`CheckpointManager.save_generation`."""

    driver_rng: random.Random | None = None
    rank: int = 0
    world_size: int = 1
    master_seed: int | None = None
    rank_seed: int | None = None
    target_rounds: int | None = None
    evaluator_caches: Sequence[dict[str, Any]] | None = None
    exact_runtime: bool = False


class CheckpointManager:
    """Atomic generation-based checkpoint publisher of a run."""

    request_checkpoint: bool = False
    request_exit: bool = False

    def __init__(
        self,
        output_dir: Path,
        *,
        compatibility: CompatibilitySpec,
        rank: int = 0,
        world_size: int = 1,
        keep_last: int = 3,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.checkpoint_root = self.output_dir / "checkpoints"
        self.compatibility = compatibility
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.keep_last = max(1, int(keep_last))

    @classmethod
    def install_signal_handlers(cls) -> None:
        """Install handlers that set class-level request flags only."""

        def _usr1_handler(_signum: int, _frame: object | None) -> None:
            cls.request_checkpoint = True

        def _term_handler(_signum: int, _frame: object | None) -> None:
            cls.request_checkpoint = True
            cls.request_exit = True

        signal.signal(signal.SIGUSR1, _usr1_handler)
        signal.signal(signal.SIGTERM, _term_handler)
        signal.signal(signal.SIGINT, _term_handler)

    @classmethod
    def reset_signal_flags(cls) -> None:
        cls.request_checkpoint = False
        cls.request_exit = False

    @staticmethod
    def build_compatibility_fingerprint(spec: CompatibilitySpec) -> str:
        canonical = json.dumps(spec.canonical_dict(), sort_keys=True, separators=(",", ":"))
        return _sha256_bytes(canonical.encode("utf-8"))

    @property
    def latest_path(self) -> Path:
        return self.checkpoint_root / LATEST_FILENAME

    def discover_latest(self) -> Path | None:
        """Return the newest fully valid generation directory, or ``None``.

        A readable ``LATEST`` pointer is only a hint. Publishing a generation
        and rewriting that pointer are separate writes, so a quota failure can
        leave ``LATEST`` on an older valid generation. The newest valid
        generation wins, and rank 0 rewrites ``LATEST`` to match it.
        """
        if not self.checkpoint_root.is_dir():
            return None

        candidates: list[tuple[int, str, Path]] = []
        for child in self.checkpoint_root.iterdir():
            if not child.is_dir():
                continue
            if child.name.startswith(STAGING_PREFIX):
                continue
            manifest = child / "manifest.json"
            if not manifest.is_file():
                continue
            try:
                manifest_data = self.validate_manifest(child)
            except CheckpointError:
                continue
            candidates.append(
                (
                    int(manifest_data.get("completed_round", -1)),
                    child.name,
                    child,
                ),
            )

        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], item[1]))
        newest = candidates[-1][2]
        if self.rank == 0:
            current = ""
            if self.latest_path.is_file():
                current = self.latest_path.read_text(encoding="utf-8").strip()
            if current != newest.name:
                _atomic_write_text(self.latest_path, newest.name)
        return newest

    def discover_generation(self, generation_name: str) -> Path:
        gen_dir = self.checkpoint_root / generation_name
        if not gen_dir.is_dir():
            raise CheckpointError(f"generation directory not found: {gen_dir}")
        self.validate_manifest(gen_dir)
        return gen_dir

    def validate_manifest(
        self,
        generation_dir: Path,
        *,
        runtime_spec: CompatibilitySpec | None = None,
    ) -> dict[str, Any]:
        manifest_path = generation_dir / "manifest.json"
        if not manifest_path.is_file():
            raise CheckpointError(f"missing manifest.json in {generation_dir}")

        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise CheckpointError(f"invalid manifest JSON: {manifest_path}") from exc

        if manifest.get("format_id") != FORMAT_ID:
            raise CheckpointError(
                f"unsupported format_id={manifest.get('format_id')!r}",
            )
        if int(manifest.get("schema_version", 0)) != SCHEMA_VERSION:
            raise CheckpointError(
                f"unsupported schema_version={manifest.get('schema_version')}",
            )

        for entry in manifest.get("files", []):
            rel = entry.get("path")
            expected_hash = entry.get("sha256")
            expected_bytes = entry.get("bytes")
            if not rel or not expected_hash:
                raise CheckpointError("manifest file entry missing path or sha256")
            file_path = generation_dir / rel
            if not file_path.is_file():
                raise CheckpointError(f"manifest references missing file: {rel}")
            actual_bytes = file_path.stat().st_size
            if expected_bytes is not None and int(expected_bytes) != actual_bytes:
                raise CheckpointError(
                    f"byte count mismatch for {rel}: "
                    f"expected {expected_bytes}, got {actual_bytes}",
                )
            actual_hash = _sha256_file(file_path)
            if actual_hash != expected_hash:
                raise CheckpointError(
                    f"checksum mismatch for {rel}: expected {expected_hash}, got {actual_hash}",
                )

        if runtime_spec is not None:
            stored = manifest.get("compatibility")
            if stored is None:
                raise CheckpointError("manifest missing compatibility block")
            checkpoint_spec = CompatibilitySpec.from_canonical_dict(stored)
            checkpoint_spec.validate_against(runtime_spec)

        return manifest

    def save_generation(
        self,
        run_state: RunState,
        runtime: CheckpointRuntime | dict[str, Any],
        hooks_context: dict[str, Any] | None = None,
        *,
        borrow_compact_cpu_terminals: bool = False,
        pre_captured_rng: Any | None = None,
        pre_captured_bias_graph: Any | None = None,
        already_synced: bool = False,
    ) -> Path:
        """Publish one immutable generation with atomic staging."""
        if isinstance(runtime, dict):
            runtime = CheckpointRuntime(**runtime)

        if not already_synced:
            synchronize_used_cuda_devices()
        comm = _get_mpi_comm()
        generation_id: str
        if self.rank == 0:
            generation_id = uuid.uuid4().hex[:12]
        else:
            generation_id = ""
        if comm is not None and self.world_size > 1:
            generation_id = comm.bcast(generation_id if self.rank == 0 else None, root=0)
        elif self.rank == 0:
            generation_id = generation_id or uuid.uuid4().hex[:12]
        else:
            generation_id = uuid.uuid4().hex[:12]

        completed_round = int(run_state.completed_round)
        final_name = _generation_dir_name(completed_round, generation_id)
        staging_dir = self.checkpoint_root / f"{STAGING_PREFIX}{generation_id}"
        final_dir = self.checkpoint_root / final_name

        frozen_rng = (
            pre_captured_rng
            if pre_captured_rng is not None
            else capture_rng(
                runtime.driver_rng,
                master_seed=runtime.master_seed,
                rank_seed=runtime.rank_seed,
                rank=self.rank,
                include_exact_runtime=runtime.exact_runtime,
            )
        )
        try:
            if self.rank == 0:
                # Free generations past keep_last before the new copy is
                # staged. A full disk then fails this write and leaves the
                # previous generation in place, instead of publishing one more
                # copy and dying before prune.
                self.prune_old_generations(self.keep_last)
            staging_dir.mkdir(parents=True, exist_ok=True)

            rng_snapshot = frozen_rng
            bias_graph = (
                pre_captured_bias_graph
                if pre_captured_bias_graph is not None
                else build_bias_graph_checkpoint(run_state.replicas)
            )
            payload = pack_run_state_payload(
                run_state,
                rng_snapshot=rng_snapshot,
                bias_graph=bias_graph,
                evaluator_caches=runtime.evaluator_caches,
                borrow_compact_cpu_terminals=borrow_compact_cpu_terminals,
            )

            rank_dir = staging_dir / f"rank_{self.rank:03d}"
            rank_dir.mkdir(parents=True, exist_ok=True)
            state_path = rank_dir / "state.pt"
            tmp_state = state_path.with_suffix(".pt.tmp")
            torch.save(payload, tmp_state)
            os.replace(tmp_state, state_path)
            with state_path.open("rb") as fh:
                os.fsync(fh.fileno())

            journal = getattr(run_state, "deposit_journal", None) or []
            if journal:
                journal_path = rank_dir / "deposit_journal.jsonl"
                save_deposit_journal_jsonl(journal_path, journal)

            expanded_journal = getattr(run_state, "expanded_journal", None) or []
            if expanded_journal:
                expanded_journal_path = rank_dir / "expanded_journal.jsonl"
                save_expanded_journal_jsonl(expanded_journal_path, expanded_journal)

            multithermal_journal = getattr(run_state, "multithermal_journal", None) or []
            if multithermal_journal:
                multithermal_journal_path = rank_dir / "multithermal_journal.jsonl"
                save_multithermal_journal_jsonl(multithermal_journal_path, multithermal_journal)

            file_entries: list[dict[str, Any]] = []
            rel_state = f"rank_{self.rank:03d}/state.pt"
            file_entries.append(
                {
                    "path": rel_state,
                    "bytes": state_path.stat().st_size,
                    "sha256": _sha256_file(state_path),
                    "rank": self.rank,
                },
            )
            if journal:
                file_entries.append(
                    {
                        "path": f"rank_{self.rank:03d}/deposit_journal.jsonl",
                        "bytes": journal_path.stat().st_size,
                        "sha256": _sha256_file(journal_path),
                        "rank": self.rank,
                    },
                )
            if expanded_journal:
                file_entries.append(
                    {
                        "path": f"rank_{self.rank:03d}/expanded_journal.jsonl",
                        "bytes": expanded_journal_path.stat().st_size,
                        "sha256": _sha256_file(expanded_journal_path),
                        "rank": self.rank,
                    },
                )
            if multithermal_journal:
                file_entries.append(
                    {
                        "path": f"rank_{self.rank:03d}/multithermal_journal.jsonl",
                        "bytes": multithermal_journal_path.stat().st_size,
                        "sha256": _sha256_file(multithermal_journal_path),
                        "rank": self.rank,
                    },
                )

            if hooks_context:
                hooks_path = rank_dir / "hooks.json"
                hooks_payload = json.dumps(hooks_context, sort_keys=True).encode("utf-8")
                _atomic_write_bytes(hooks_path, hooks_payload)
                file_entries.append(
                    {
                        "path": f"rank_{self.rank:03d}/hooks.json",
                        "bytes": hooks_path.stat().st_size,
                        "sha256": _sha256_file(hooks_path),
                        "rank": self.rank,
                    },
                )

            if comm is not None and self.world_size > 1:
                gathered = comm.allgather(file_entries)
                if self.rank == 0:
                    merged_files: list[dict[str, Any]] = []
                    for rank_entries in gathered:
                        merged_files.extend(rank_entries)
                    file_entries = merged_files
                comm.Barrier()

            if self.rank == 0:
                manifest: dict[str, Any] = {
                    "format_id": FORMAT_ID,
                    "schema_version": SCHEMA_VERSION,
                    "generation_id": generation_id,
                    "generation_name": final_name,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "completed_round": completed_round,
                    "exchange_round": int(run_state.exchange_round),
                    "move_schedule": str(run_state.move_schedule),
                    "exchange_prob": float(run_state.exchange_prob),
                    "deposit_timing": str(run_state.deposit_timing),
                    "target_rounds": runtime.target_rounds,
                    "world_size": self.world_size,
                    "master_seed": runtime.master_seed,
                    "compatibility": self.compatibility.canonical_dict(),
                    "compatibility_fingerprint": self.compatibility.fingerprint(),
                    "files": file_entries,
                }
                _atomic_write_json(staging_dir / "manifest.json", manifest)
                os.replace(staging_dir, final_dir)
                _atomic_write_text(self.latest_path, final_name)
                self.prune_old_generations(self.keep_last)
                if comm is not None and self.world_size > 1:
                    comm.Barrier()
                return final_dir

            if comm is not None and self.world_size > 1:
                comm.Barrier()
            if staging_dir.exists() and self.rank != 0:
                import shutil

                shutil.rmtree(staging_dir, ignore_errors=True)
            return staging_dir
        except Exception:
            if staging_dir.exists() and self.rank == 0:
                import shutil

                shutil.rmtree(staging_dir, ignore_errors=True)
            raise
        finally:
            restore_rng(frozen_rng, runtime.driver_rng)

    def load_rank_state(
        self,
        rank: int,
        *,
        generation: Path | None = None,
    ) -> dict[str, Any]:
        """Load one rank shard with ``weights_only=True``."""
        gen_dir = generation or self.discover_latest()
        if gen_dir is None:
            raise CheckpointError("no valid checkpoint generation found")
        self.validate_manifest(gen_dir, runtime_spec=self.compatibility)

        state_path = gen_dir / f"rank_{int(rank):03d}" / "state.pt"
        if not state_path.is_file():
            raise CheckpointError(f"missing rank state: {state_path}")

        payload = torch.load(state_path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict):
            raise CheckpointError(f"rank state must be a dict, got {type(payload)!r}")
        return payload

    def prune_old_generations(self, keep_last: int) -> None:
        """Remove old valid generations, keeping the newest ``keep_last``."""
        if self.rank != 0:
            return
        if not self.checkpoint_root.is_dir():
            return

        valid: list[tuple[int, str, Path]] = []
        for child in self.checkpoint_root.iterdir():
            if not child.is_dir() or child.name.startswith(STAGING_PREFIX):
                continue
            manifest_path = child / "manifest.json"
            if not manifest_path.is_file():
                continue
            try:
                manifest = self.validate_manifest(child)
            except CheckpointError:
                continue
            valid.append(
                (
                    int(manifest.get("completed_round", -1)),
                    child.name,
                    child,
                ),
            )

        valid.sort(key=lambda item: (item[0], item[1]))
        to_remove = valid[:-max(1, int(keep_last))] if valid else []
        import shutil

        for _, _, path in to_remove:
            shutil.rmtree(path, ignore_errors=True)


OneOPESCheckpointManager = CheckpointManager  # old name, kept for the tests
