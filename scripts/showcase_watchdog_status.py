"""Collect showcase watchdog status + kernel/FES gates for one track.

Two showcase tracks run side by side and must never be confused: score
tempering (``sp_*`` under ``outputs/showcase_prod``) and variance/FDT tempering
(``sp_nt_*`` under ``outputs/showcase_noise_prod``). Select one with
``WATCHDOG_MODE=prod|noise``.

CRITICAL: never recommend cancelling job 15262054 (gl048) or 15569008 (wrap/gl003).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

# Jobs / nodes that must never be cancelled (interactive session hosts).
SCANCEL_DENYLIST_JOBIDS = frozenset({"15262054", "15569008"})
SCANCEL_DENYLIST_NODES = frozenset({"gl048", "gl003"})

EXPECTED_PACE = 10
PHASE_A_END = 50_000
PHASE_B_TOTAL = 100_000
PHASE_B_JOB_PREFIX = "spb"
PHASE_B_SUBMIT_SCRIPT = "scripts/slurm/submit_showcase_prod_phase_b.sh"
SCORE_FES_NAME = "all_replicas_score_reweight_fes.json"

#: DeCAF is absent on purpose: those showcase jobs were cancelled, and listing
#: them here would make the watchdog resubmit them on the next tick.
SHOWCASE_MODELS: tuple[str, ...] = ("boltz2", "confornet_phi")
SHOWCASE_TARGETS: tuple[str, ...] = ("chignolin", "cryptic", "1a9u", "kinase", "mek1")


@dataclass(frozen=True)
class ModeConfig:
    """One showcase track: where its cells live and what its jobs are called."""

    name: str
    tree: str
    job_prefix: str
    submit_script: str


@dataclass(frozen=True)
class CellSpec:
    """One model/target cell within a track."""

    path: str
    model: str
    target: str


MODE_CONFIGS: dict[str, ModeConfig] = {
    "prod": ModeConfig(
        name="prod",
        tree="outputs/showcase_prod",
        job_prefix="sp",
        submit_script="scripts/slurm/submit_showcase_prod.sh",
    ),
    "noise": ModeConfig(
        name="noise",
        tree="outputs/showcase_noise_prod",
        job_prefix="sp_nt",
        submit_script="scripts/slurm/submit_showcase_noise_prod.sh",
    ),
}


def resolve_mode(name: str | None) -> ModeConfig:
    """Track config by name; empty or unset selects the score track."""
    key = (name or "prod").strip() or "prod"
    if key not in MODE_CONFIGS:
        raise ValueError(
            f"unknown watchdog mode {key!r}; expected one of {sorted(MODE_CONFIGS)}",
        )
    return MODE_CONFIGS[key]


def cells_for_mode(cfg: ModeConfig) -> list[CellSpec]:
    """Every model/target cell belonging to a track."""
    return [
        CellSpec(f"{cfg.tree}/{model}/{target}/opes_pt", model, target)
        for model in SHOWCASE_MODELS
        for target in SHOWCASE_TARGETS
    ]


def job_name(cfg: ModeConfig, model: str, target: str) -> str:
    """SLURM job name the track's submit script uses for a cell."""
    return f"{cfg.job_prefix}_{model}_{target}"


def phase_b_job_name(model: str, target: str) -> str:
    """SLURM job name for Phase B prod-resume cells."""
    return f"{PHASE_B_JOB_PREFIX}_{model}_{target}"


def is_phase_b_job_queued(
    queued_names: list[str] | tuple[str, ...],
    model: str,
    target: str,
) -> bool:
    return phase_b_job_name(model, target) in set(queued_names)


def is_job_queued(
    queued_names: list[str] | tuple[str, ...],
    cfg: ModeConfig,
    model: str,
    target: str,
) -> bool:
    """Exact job-name membership.

    Substring matching is wrong here: ``sp_`` is a prefix of ``sp_nt_``, and
    ``confornet`` is a prefix of ``confornet_phi``, so a loose test makes each
    track look queued whenever the other one is and suppresses real resubmits.
    """
    return job_name(cfg, model, target) in set(queued_names)


def _latest_step(cell: Path) -> int:
    step_re = re.compile(r"step_0*(\d+)")
    latest = cell / "checkpoints" / "LATEST"
    if latest.is_file():
        match = step_re.search(latest.read_text().strip())
        if match:
            return int(match.group(1))
    best = 0
    ck = cell / "checkpoints"
    if ck.is_dir():
        for path in ck.iterdir():
            match = step_re.search(path.name)
            if match:
                best = max(best, int(match.group(1)))
    return best


def _cell_status(cell: Path) -> str:
    meta = cell / "cell_meta.json"
    if meta.is_file():
        return json.loads(meta.read_text()).get("status", "?")
    return "?"


def _n_kernels_from_checkpoint(cell: Path) -> int | None:
    """Count live OPES kernels in the latest rank_000/state.pt bias_graph."""
    step_re = re.compile(r"step_0*(\d+)")
    ck = cell / "checkpoints"
    if not ck.is_dir():
        return None
    latest = ck / "LATEST"
    gen = None
    if latest.is_file():
        gen = latest.read_text().strip()
    else:
        gens = sorted(
            [p for p in ck.iterdir() if p.is_dir() and step_re.search(p.name)],
            key=lambda p: int(step_re.search(p.name).group(1)),
        )
        if gens:
            gen = gens[-1].name
    if not gen:
        return None
    state_path = ck / gen / "rank_000" / "state.pt"
    frozen = ck / gen / "frozen_opes_bias.json"
    try:
        import torch

        if state_path.is_file():
            st = torch.load(state_path, map_location="cpu", weights_only=False)
            nodes = (st.get("bias_graph") or {}).get("nodes") or {}
            total = 0
            for node in nodes.values():
                if not isinstance(node, dict):
                    continue
                state = node.get("state") or {}
                kernels = state.get("kernels") or []
                total += len(kernels)
            if total > 0:
                return int(total)
        if frozen.is_file():
            data = json.loads(frozen.read_text())
            return len(data.get("kernels") or [])
    except Exception:
        return None
    return None


def _pace_and_update_until(cell: Path) -> tuple[int | None, int | None]:
    """Read leading_pace / update_until from latest manifest or frozen bias."""
    ck = cell / "checkpoints"
    if not ck.is_dir():
        return None, None
    latest = ck / "LATEST"
    gen = latest.read_text().strip() if latest.is_file() else None
    if gen is None:
        return None, None
    manifest = ck / gen / "manifest.json"
    pace = None
    update_until = None
    if manifest.is_file():
        try:
            data = json.loads(manifest.read_text())
            compat = data.get("compatibility") or {}
            if "leading_pace" in compat:
                pace = int(compat["leading_pace"])
        except Exception:
            pass
    frozen = ck / gen / "frozen_opes_bias.json"
    if frozen.is_file():
        try:
            data = json.loads(frozen.read_text())
            if data.get("update_until") is not None:
                update_until = int(data["update_until"])
            if pace is None and data.get("pace") is not None:
                pace = int(data["pace"])
        except Exception:
            pass
    if update_until is None:
        state_path = ck / gen / "rank_000" / "state.pt"
        try:
            import torch

            if state_path.is_file():
                st = torch.load(state_path, map_location="cpu", weights_only=False)
                nodes = (st.get("bias_graph") or {}).get("nodes") or {}
                for node in nodes.values():
                    if not isinstance(node, dict):
                        continue
                    state = node.get("state") or {}
                    if state.get("update_until") is not None:
                        update_until = int(state["update_until"])
                        break
        except Exception:
            pass
    return pace, update_until


def _frac_supported_from_qc(model: str, target: str, tree: str) -> float | None:
    """Read frac_supported from the latest kernel-state 4panel JSON if present."""
    qc = Path("outputs/analysis/fes_qc") / Path(tree).name / model / target / "kernel_state"
    # Prefer model_cv_fes_summary or any *4panel companion; fall back to summary.
    for path in qc.glob("*.json"):
        try:
            data = json.loads(path.read_text())
        except Exception:
            continue
        # Walk nested profiles
        for prof in data.get("profiles_2d") or []:
            # summary itself may not have frac; look for sidecar meta
            pass
        if "frac_supported" in data:
            return float(data["frac_supported"])
    # Also check baseline-style json next to 4panel
    meta = qc / "fes_state_latest_4panel.json"
    if meta.is_file():
        try:
            return float(json.loads(meta.read_text()).get("frac_supported"))
        except Exception:
            return None
    return None


def _ess_over_n(cell: Path) -> float | None:
    step_re = re.compile(r"step_0*(\d+)")
    ck = cell / "checkpoints"
    if not ck.is_dir():
        return None
    dumps = sorted(
        ck.glob("step_*/all_replicas_cv_dump.json"),
        key=lambda p: int(step_re.search(p.parent.name).group(1)),
    )
    if not dumps:
        return None
    try:
        data = json.loads(dumps[-1].read_text())
        val = data.get("ess_over_n_pooled")
        return float(val) if val is not None else None
    except Exception:
        return None


def _latest_cv_dump(cell: Path) -> dict | None:
    step_re = re.compile(r"step_0*(\d+)")
    ck = cell / "checkpoints"
    if not ck.is_dir():
        return None
    dumps = sorted(
        ck.glob("step_*/all_replicas_cv_dump.json"),
        key=lambda p: int(step_re.search(p.parent.name).group(1)),
    )
    if not dumps:
        return None
    try:
        return json.loads(dumps[-1].read_text())
    except Exception:
        return None


def _latest_pooled_fes(cell: Path) -> dict | None:
    step_re = re.compile(r"step_0*(\d+)")
    ck = cell / "checkpoints"
    if not ck.is_dir():
        return None
    fes_paths = sorted(
        ck.glob(f"step_*/{SCORE_FES_NAME}"),
        key=lambda p: int(step_re.search(p.parent.name).group(1)),
    )
    if not fes_paths:
        root_fes = cell / SCORE_FES_NAME
        if root_fes.is_file():
            try:
                return json.loads(root_fes.read_text())
            except Exception:
                return None
        return None
    try:
        return json.loads(fes_paths[-1].read_text())
    except Exception:
        return None


def _dump_has_mbar_path_stats(dump: dict | None) -> bool:
    if not dump:
        return False
    samples = dump.get("samples") or []
    if not samples:
        return False
    return any(row.get("path_eps_quadratic") is not None for row in samples)


def _phase_b_mbar_gates(
    *,
    model: str,
    target: str,
    step: int,
    dump: dict | None,
    fes: dict | None,
    update_until: int | None,
) -> tuple[list[str], list[str]]:
    """Return (failures, warnings) for Phase B MBAR QC."""
    failures: list[str] = []
    warnings: list[str] = []
    if step < PHASE_A_END:
        return failures, warnings

    if update_until != PHASE_A_END:
        failures.append(
            f"FAIL {model}/{target}: Phase B expects update_until={PHASE_A_END}, "
            f"got {update_until!r} at step={step}",
        )
    if dump is None:
        warnings.append(f"WARN {model}/{target}: no CV dump for Phase B QC at step={step}")
        return failures, warnings
    if dump.get("replica_ladder") is None:
        failures.append(
            f"FAIL {model}/{target}: missing replica_ladder in CV dump at step={step}",
        )
    if not _dump_has_mbar_path_stats(dump):
        failures.append(
            f"FAIL {model}/{target}: CV dump lacks path_eps_quadratic at step={step}",
        )
    if fes is None:
        return failures, warnings
    if fes.get("estimator") != "mbar":
        warnings.append(
            f"WARN {model}/{target}: pooled FES estimator={fes.get('estimator')!r} "
            f"(expected mbar) at step={step}",
        )
    overlap = fes.get("mbar_overlap_min")
    if overlap is not None and float(overlap) <= 0.0:
        failures.append(
            f"FAIL {model}/{target}: mbar_overlap_min={overlap} at step={step}",
        )
    adiabatic = fes.get("adiabaticity") or {}
    if adiabatic and adiabatic.get("adiabatic_ok") is False:
        failures.append(
            f"FAIL {model}/{target}: adiabatic_ok=False at step={step} "
            f"(epsilon_max={adiabatic.get('epsilon_max')})",
        )
    return failures, warnings


def main() -> int:
    root = Path(".")
    stamp = os.environ.get("WATCHDOG_STAMP", "")
    tick = int(os.environ.get("WATCHDOG_TICK", "0"))
    mode = resolve_mode(os.environ.get("WATCHDOG_MODE"))
    cells_cfg = cells_for_mode(mode)

    failures: list[str] = []
    try:
        out = subprocess.check_output(
            [
                "sacct",
                "-u",
                os.environ.get("USER", ""),
                "--starttime",
                "now-1day",
                "-X",
                "-o",
                "JobID,JobName%45,State,ExitCode,Elapsed",
                "-n",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        for line in out.splitlines():
            if "sp_" in line or "fp_showcase" in line or " sb_" in line:
                parts = line.split()
                if len(parts) >= 3 and parts[2] in {
                    "FAILED",
                    "TIMEOUT",
                    "OUT_OF_MEMORY",
                    "CANCELLED",
                }:
                    failures.append(line.strip())
    except Exception:
        pass

    queued_jobs: list[str] = []
    job_nodes: dict[str, str] = {}
    try:
        sq = subprocess.check_output(
            ["squeue", "-u", os.environ.get("USER", ""), "-h", "-o", "%i %j %R"],
            text=True,
        )
        for line in sq.splitlines():
            parts = line.split(None, 2)
            if len(parts) >= 2:
                jid, jname = parts[0], parts[1]
                node = parts[2] if len(parts) > 2 else ""
                queued_jobs.append(jname)
                job_nodes[jid] = node
    except Exception:
        pass

    rows = []
    needs_resubmit = []
    ready_for_phase_b: list[dict[str, object]] = []
    gate_failures = []
    gate_warnings = []

    for spec in cells_cfg:
        path_s, model, target = spec.path, spec.model, spec.target
        cell = root / path_s
        # Resolve symlinks for boltz2/chignolin -> prod_cuda1
        resolved = cell.resolve() if cell.exists() else cell
        step = latest_step(resolved) if resolved.is_dir() else 0
        status = _cell_status(resolved) if resolved.is_dir() else "missing"
        has_dump = (
            bool(list((resolved / "checkpoints").glob("step_*/all_replicas_cv_dump.json")))
            if (resolved / "checkpoints").is_dir()
            else False
        )
        queued = is_job_queued(queued_jobs, mode, model, target)
        phase_b_queued = is_phase_b_job_queued(queued_jobs, model, target)
        n_kernels = _n_kernels_from_checkpoint(resolved) if resolved.is_dir() else None
        pace, update_until = _pace_and_update_until(resolved) if resolved.is_dir() else (None, None)
        frac_supported = _frac_supported_from_qc(model, target, mode.tree)
        ess_n = _ess_over_n(resolved) if resolved.is_dir() else None
        cv_dump = _latest_cv_dump(resolved) if resolved.is_dir() else None
        pooled_fes = _latest_pooled_fes(resolved) if resolved.is_dir() else None
        phase_b_active = (
            mode.name == "prod"
            and step >= PHASE_A_END
            and (phase_b_queued or update_until == PHASE_A_END)
        )

        gates: list[str] = []
        # Kernel gates
        if step >= 5000 and n_kernels is not None and n_kernels < 100:
            msg = f"FAIL {model}/{target}: n_kernels={n_kernels} < 100 at step={step}"
            gates.append(msg)
            gate_failures.append(msg)
        elif step >= 15000 and n_kernels is not None and n_kernels < 500:
            msg = f"WARN {model}/{target}: n_kernels={n_kernels} < 500 at step={step}"
            gates.append(msg)
            gate_warnings.append(msg)
        if frac_supported is not None and frac_supported < 0.90:
            msg = f"WARN {model}/{target}: frac_supported={frac_supported:.3f} < 0.90"
            gates.append(msg)
            gate_warnings.append(msg)
        if pace is not None and pace != EXPECTED_PACE:
            msg = f"FAIL {model}/{target}: pace={pace} != {EXPECTED_PACE}"
            gates.append(msg)
            gate_failures.append(msg)
        if mode.name == "prod" and phase_b_active:
            pb_fails, pb_warns = _phase_b_mbar_gates(
                model=model,
                target=target,
                step=step,
                dump=cv_dump,
                fes=pooled_fes,
                update_until=update_until,
            )
            for msg in pb_fails:
                gates.append(msg)
                gate_failures.append(msg)
            for msg in pb_warns:
                gates.append(msg)
                gate_warnings.append(msg)
        elif update_until is not None and step > update_until:
            msg = (
                f"FAIL {model}/{target}: update_until={update_until} reached "
                f"(step={step}); bias frozen (prod expects update_until=null)"
            )
            gates.append(msg)
            gate_failures.append(msg)
        elif update_until is None and step >= 8000 and n_kernels is not None:
            # Never-freeze prod: expect kernel count to keep rising with step/pace.
            expected_min = max(100, (step // EXPECTED_PACE) // 2)
            if n_kernels < expected_min:
                msg = (
                    f"WARN {model}/{target}: n_kernels={n_kernels} low for "
                    f"never-freeze run at step={step} (expected >~{expected_min})"
                )
                gates.append(msg)
                gate_warnings.append(msg)
        if ess_n is not None and ess_n < 0.2 and step >= 15000:
            msg = f"WARN {model}/{target}: ess/n={ess_n:.3f} < 0.2"
            gates.append(msg)
            gate_warnings.append(msg)

        ready = (
            mode.name == "prod"
            and step >= PHASE_A_END
            and step < PHASE_B_TOTAL
            and not phase_b_queued
            and status != "done"
        )
        if ready:
            ready_for_phase_b.append(
                {
                    "model": model,
                    "target": target,
                    "step": step,
                    "submit_script": PHASE_B_SUBMIT_SCRIPT,
                }
            )

        action = None
        if status in {"failed", "pending_resubmit"}:
            action = "resubmit_slurm"
            needs_resubmit.append(
                {
                    "model": model,
                    "target": target,
                    "tree": mode.tree,
                    "mode": mode.name,
                    "reason": status,
                    "step": step,
                }
            )
        elif step == 0 and not queued and status not in {"missing"}:
            action = "resubmit_slurm"
            needs_resubmit.append(
                {
                    "model": model,
                    "target": target,
                    "tree": mode.tree,
                    "mode": mode.name,
                    "reason": "no_progress",
                    "step": step,
                }
            )

        rows.append(
            {
                "path": path_s,
                "model": model,
                "target": target,
                "tree": mode.tree,
                "step": step,
                "status": status,
                "has_cv_dump": has_dump,
                "queued": queued,
                "phase_b_queued": phase_b_queued,
                "phase_b_active": phase_b_active,
                "ready_for_phase_b": ready,
                "action": action,
                "n_kernels": n_kernels,
                "pace": pace,
                "update_until": update_until,
                "frac_supported": frac_supported,
                "ess_over_n_pooled": ess_n,
                "mbar_overlap_min": (
                    float(pooled_fes["mbar_overlap_min"])
                    if pooled_fes and pooled_fes.get("mbar_overlap_min") is not None
                    else None
                ),
                "adiabatic_ok": (
                    (pooled_fes.get("adiabaticity") or {}).get("adiabatic_ok")
                    if pooled_fes
                    else None
                ),
                "gates": gates,
            }
        )

    # Only this track's own job names. A QOS-blocked job from the other track
    # is not ours to report on, let alone to cancel.
    own_job_names = {job_name(mode, s.model, s.target) for s in cells_cfg}
    pending_qos: list[str] = []
    try:
        sq = subprocess.check_output(
            ["squeue", "-u", os.environ.get("USER", ""), "-t", "PENDING", "-o", "%i %j %M %R", "-h"],
            text=True,
        )
        for line in sq.splitlines():
            parts = line.split(None, 2)
            if len(parts) < 2 or parts[1] not in own_job_names:
                continue
            if "QOS" not in line:
                continue
            jid = parts[0]
            node = job_nodes.get(jid, "")
            if jid in SCANCEL_DENYLIST_JOBIDS or any(
                n in node for n in SCANCEL_DENYLIST_NODES
            ):
                continue
            pending_qos.append(line.strip())
    except Exception:
        pass

    payload = {
        "timestamp": stamp,
        "tick": tick,
        "mode": mode.name,
        "tree": mode.tree,
        "job_prefix": mode.job_prefix,
        "submit_script": mode.submit_script,
        "phase_a_end": PHASE_A_END,
        "phase_b_total": PHASE_B_TOTAL,
        "phase_b_job_prefix": PHASE_B_JOB_PREFIX,
        "phase_b_submit_script": PHASE_B_SUBMIT_SCRIPT,
        "cells": rows,
        "ready_for_phase_b": ready_for_phase_b,
        "needs_resubmit": needs_resubmit,
        "gate_failures": gate_failures,
        "gate_warnings": gate_warnings,
        "recent_failures": failures[-20:],
        "pending_qos_blocked": pending_qos,
        "scancel_denylist_jobids": sorted(SCANCEL_DENYLIST_JOBIDS),
        "scancel_denylist_nodes": sorted(SCANCEL_DENYLIST_NODES),
        "n_running_showcase": int(os.environ.get("WATCHDOG_RUNNING", "0") or 0),
    }
    out_path = Path(os.environ.get("WATCHDOG_STATUS_OUT", "logs/showcase_watchdog_status.json"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"status[{mode.name}]: cells={len(rows)} gate_fail={len(gate_failures)} "
        f"gate_warn={len(gate_warnings)} resubmit={len(needs_resubmit)} "
        f"ready_phase_b={len(ready_for_phase_b)}"
    )
    return 0


# Keep helper name used by older call sites
def latest_step(cell: Path) -> int:
    return _latest_step(cell)


if __name__ == "__main__":
    sys.exit(main())
