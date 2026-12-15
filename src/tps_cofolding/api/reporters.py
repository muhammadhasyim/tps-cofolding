"""Reporters (OpenMM StateDataReporter analogue)."""

from __future__ import annotations

import json
from typing import Any, Protocol

__all__ = ["Reporter", "StateDataReporter"]


class Reporter(Protocol):
    def report(self, simulation: Any, record: dict[str, Any]) -> None: ...


class StateDataReporter:
    def __init__(self, file: str, report_interval: int = 1, *, step: bool = True) -> None:
        self._fh = open(file, "a")
        self._interval = max(1, int(report_interval))
        self._step = step

    def report(self, simulation: Any, record: dict[str, Any]) -> None:
        del simulation
        if int(record.get("step", 0)) % self._interval != 0:
            return
        payload = record if self._step else {k: v for k, v in record.items() if k != "step"}
        self._fh.write(json.dumps(payload) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()

    def __del__(self) -> None:
        try:
            self._fh.close()
        except Exception:
            pass
