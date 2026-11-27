"""Warning when CPU threads are oversubscribed."""

from __future__ import annotations

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)


def _parse_cpu_list(raw: str) -> int:
    """Parse Linux CPU list syntax (``0-3,8``) into a core count."""
    n = 0
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            n += int(hi) - int(lo) + 1
        else:
            n += 1
    return n


def _effective_cpu_budget() -> int:
    """Best-effort CPU count for this process (cgroup / affinity, else os.cpu_count).

    Note: ``/proc/self/cpuset`` is a *cgroup path*, not a CPU list. Prefer
    ``Cpus_allowed_list`` from ``/proc/self/status`` and cgroup v2
    ``cpuset.cpus.effective``.
    """
    try:
        status = Path("/proc/self/status")
        if status.is_file():
            for line in status.read_text(encoding="utf-8").splitlines():
                if line.startswith("Cpus_allowed_list:"):
                    n = _parse_cpu_list(line.split(":", 1)[1].strip())
                    if n > 0:
                        return n
    except (OSError, ValueError):
        pass

    try:
        cgroup_path = Path("/proc/self/cpuset")
        if cgroup_path.is_file():
            rel = cgroup_path.read_text(encoding="utf-8").strip()
            for base in (Path("/sys/fs/cgroup"), Path("/sys/fs/cgroup/cpuset")):
                for name in ("cpuset.cpus.effective", "cpuset.cpus"):
                    candidate = base / rel.lstrip("/") / name if rel else base / name
                    if not candidate.is_file():
                        candidate = base / name
                    if candidate.is_file():
                        text = candidate.read_text(encoding="utf-8").strip()
                        if text:
                            n = _parse_cpu_list(text)
                            if n > 0:
                                return n
    except (OSError, ValueError):
        pass

    return int(os.cpu_count() or 1)


def _warn_cpu_oversubscription(n_replicas: int, n_walkers: int) -> None:
    cpus = _effective_cpu_budget()
    workers = max(1, int(n_replicas)) * max(1, int(n_walkers))
    if cpus < workers:
        logger.warning(
            "CPU budget (%d cores in cpuset/cpu_count) is smaller than the "
            "parallelism (%d replicas × %d walkers). Set OMP_NUM_THREADS=1 and "
            "run a single study per GPU to avoid livelock.",
            cpus,
            n_replicas,
            n_walkers,
        )
