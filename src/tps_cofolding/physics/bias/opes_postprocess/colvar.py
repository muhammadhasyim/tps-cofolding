"""PLUMED COLVAR I/O and GPU ring-buffer recorder for OPES reweighting."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch


def write_plumed_colvar_header(
    path: Path,
    cv_names: list[str],
    *,
    extra_fields: list[str] | None = None,
) -> None:
    """Write PLUMED ``#! FIELDS`` header line."""
    fields = ["time"] + list(cv_names)
    if extra_fields:
        fields.extend(extra_fields)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write("#! FIELDS " + " ".join(fields) + "\n")


def append_plumed_colvar_rows(
    path: Path,
    rows: np.ndarray,
    *,
    append: bool = True,
) -> None:
    """Append numeric rows to COLVAR (no header)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with path.open(mode, encoding="utf-8") as f:
        for row in rows:
            f.write(" ".join(f"{x:.8g}" for x in row) + "\n")


def read_plumed_colvar(
    path: Path,
    *,
    cv_names: list[str] | None = None,
    bias_field: str = "opes.bias",
    kbt: float | None = None,
    bias_in_energy_units: bool = False,
) -> dict[str, Any]:
    """Read PLUMED COLVAR into arrays for reweighting."""
    with path.open(encoding="utf-8") as f:
        header = f.readline().split()
        if len(header) < 3 or header[1] != "FIELDS":
            raise ValueError(f"No FIELDS in {path}")
        names = header[2:]
        meta_lines: list[str] = []
        line = f.readline()
        while line.startswith("#!"):
            meta_lines.append(line)
            line = f.readline()
        data = []
        if line.strip():
            data.append([float(x) for x in line.split()])
        for line in f:
            if line.strip() and not line.startswith("#"):
                data.append([float(x) for x in line.split()])
    arr = np.asarray(data, dtype=np.float64)
    if arr.size == 0:
        raise ValueError(f"No data rows in {path}")
    out: dict[str, Any] = {"field_names": names, "data": arr}
    name_to_col = {n: i for i, n in enumerate(names)}
    if cv_names is None:
        cv_names = [n for n in names if n not in ("time", bias_field)]
    missing = [n for n in cv_names if n not in name_to_col]
    if missing:
        raise ValueError(
            f"missing COLVAR fields {missing!r} in {path}; available: {names}",
        )
    cv_cols = [name_to_col[n] for n in cv_names]
    out["cv_names"] = cv_names
    out["cv"] = arr[:, cv_cols]
    if bias_field in name_to_col:
        raw_bias = arr[:, name_to_col[bias_field]]
    elif "bias" in name_to_col and bias_field == "opes.bias":
        raw_bias = arr[:, name_to_col["bias"]]
    else:
        raise ValueError(
            f"bias column {bias_field!r} not found in {path}; "
            f"available columns: {names}",
        )
    out["bias_kbt"] = raw_bias
    if bias_in_energy_units:
        if kbt is None or kbt <= 0:
            raise ValueError("bias_in_energy_units requires positive kbt")
        out["bias_kbt"] = raw_bias / float(kbt)
    if "time" in name_to_col:
        out["time"] = arr[:, name_to_col["time"]]
    return out


@dataclass
class OpesColvarRecorder:
    """GPU ring buffer for COLVAR rows; periodic flush to disk.

    Columns: ``time, cv_0, cv_1, ..., opes.bias`` (+ optional extras on flush).
    """

    path: Path
    cv_names: list[str]
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    dtype: torch.dtype = torch.float64
    capacity: int = 8192
    flush_stride: int = 256
    extra_scalar_names: list[str] = field(default_factory=list)

    _cv_ring: torch.Tensor | None = field(default=None, init=False, repr=False)
    _bias_ring: torch.Tensor | None = field(default=None, init=False, repr=False)
    _time_ring: torch.Tensor | None = field(default=None, init=False, repr=False)
    _write: int = field(default=0, init=False)
    _count: int = field(default=0, init=False)
    _total_rows: int = field(default=0, init=False)
    _header_written: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        self.device = torch.device(self.device)
        self.path = Path(self.path)
        ndim = len(self.cv_names)
        self._cv_ring = torch.empty(
            self.capacity, ndim, device=self.device, dtype=self.dtype,
        )
        self._bias_ring = torch.empty(
            self.capacity, device=self.device, dtype=self.dtype,
        )
        self._time_ring = torch.empty(
            self.capacity, device=self.device, dtype=self.dtype,
        )

    def append_batch(
        self,
        cv_batch: torch.Tensor,
        bias_kbt_batch: torch.Tensor,
        *,
        time_offset: float | None = None,
    ) -> None:
        """Append ``(B, ndim)`` CVs and ``(B,)`` dimensionless bias — stays on device."""
        cv_batch = cv_batch.to(device=self.device, dtype=self.dtype)
        bias_kbt_batch = bias_kbt_batch.reshape(-1).to(
            device=self.device, dtype=self.dtype,
        )
        B = cv_batch.shape[0]
        if B == 0:
            return
        if time_offset is None:
            times = torch.arange(
                self._total_rows,
                self._total_rows + B,
                device=self.device,
                dtype=self.dtype,
            )
        else:
            times = time_offset + torch.arange(
                B, device=self.device, dtype=self.dtype,
            )
        for i in range(B):
            slot = self._write
            assert self._cv_ring is not None
            self._cv_ring[slot] = cv_batch[i]
            assert self._bias_ring is not None
            self._bias_ring[slot] = bias_kbt_batch[i]
            assert self._time_ring is not None
            self._time_ring[slot] = times[i]
            self._write = (slot + 1) % self.capacity
            self._count = min(self._count + 1, self.capacity)
            self._total_rows += 1
            if self._count >= self.flush_stride:
                self.flush()

    def _ensure_header(self) -> None:
        if self._header_written:
            return
        extra = ["opes.bias"] + list(self.extra_scalar_names)
        write_plumed_colvar_header(self.path, self.cv_names, extra_fields=extra)
        self._header_written = True

    def flush(self) -> int:
        """Copy ring contents to COLVAR on host; returns rows written."""
        if self._count == 0:
            return 0
        self._ensure_header()
        n = self._count
        assert self._cv_ring is not None
        assert self._bias_ring is not None
        assert self._time_ring is not None
        if n < self.capacity:
            cv = self._cv_ring[:n].detach().cpu().numpy()
            bias = self._bias_ring[:n].detach().cpu().numpy()
            times = self._time_ring[:n].detach().cpu().numpy()
        else:
            # Full ring: oldest at _write
            idx = torch.arange(n, device=self.device)
            slots = (self._write + idx) % self.capacity
            cv = self._cv_ring[slots].detach().cpu().numpy()
            bias = self._bias_ring[slots].detach().cpu().numpy()
            times = self._time_ring[slots].detach().cpu().numpy()
        rows = np.column_stack([times, cv, bias])
        append_plumed_colvar_rows(self.path, rows, append=True)
        self._count = 0
        self._write = 0
        return n

    def finalize(self) -> int:
        """Flush remaining rows."""
        return self.flush()

    def export_jsonl_snapshot(self, jsonl_path: Path) -> None:
        """Optional JSONL mirror of last flushed chunk metadata."""
        meta = {
            "path": str(self.path),
            "cv_names": self.cv_names,
            "total_rows": self._total_rows,
        }
        jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(meta) + "\n")
