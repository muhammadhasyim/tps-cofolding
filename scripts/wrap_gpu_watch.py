#!/usr/bin/env python3
"""Watch the GPUs and the local runs of a wrap allocation; fill idle GPU time with a light ``gpu_burn``.

Every ``--sample-sec`` the watcher reads each GPU's utilization (``nvidia-smi``) and the SM share of every
process on it (``nvidia-smi pmon``). A GPU whose mean utilization over ``--window-sec`` is below ``--low``
gets a ``gpu_burn`` (default environment, ``--max-vram-mb`` operands) whose duty cycle fills the shortfall::

    duty = target_total - u_real        u_real = SM share of the non-burn processes

A burner competes with the real runs for time slices, so it must not outlive the need for it. While one is
active the watcher pauses it (SIGSTOP) every ``--probe-every-sec`` for ``--probe-sec`` and measures what the real
runs use alone: at ``--release`` % or more the burner is stopped, if the shortfall moved by ``--retune-delta``
it is relaunched with a new duty, otherwise it resumes. Only burners this watcher started (recorded in the
state file) are ever touched; a burner someone else started on a GPU is left alone and counted as present.

The runs in ``--runs`` (JSON, re-read every cycle) are checked for liveness and progress: a run that was alive
and is gone is reported with the last error lines of its log; a live run whose ``occupancy.json`` has not
advanced for ``--stall-min`` minutes is flagged. ``--restart-dead`` relaunches a dead run from its launcher
(``--resume auto``), at most twice an hour and never in a crash loop; it is off by default.

``--runs`` entries: ``{"name", "match" (regex on the python command line), "gpu", "output", "log", "launcher" (argv)}``.

    python3 scripts/wrap_gpu_watch.py --runs logs/local/rnp_8cjg/wrap_runs.json
    python3 scripts/wrap_gpu_watch.py --once --dry-run        # one cycle, decisions only
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ONEOPES = re.compile(r"\S*python\S* -m tps_cofolding\.evaluation\.tps\.studies\.oneopes\b")
BURN_ARG = re.compile(r"scripts/gpu_burn\.py --device (\d+)")


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str) -> None:
    print(f"{now()} {msg}", flush=True)


def sh(cmd: list[str], timeout: float = 20.0) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


# --------------------------------------------------------------------------- pure helpers (unit-tested)
def duty_for(u_real: float, target_total: float, floor: float) -> float:
    """Burner duty cycle (%) that fills the gap between ``u_real`` % (real runs) and ``target_total`` %."""
    gap = target_total - min(max(u_real, 0.0), 100.0)
    if gap <= 0:
        return 0.0
    return min(100.0, max(floor, gap))


def probe_decision(real_mean: float, release: float, duty: float, target: float, delta: float) -> str:
    """After a probe (burner paused): ``stop`` when the real runs fill the GPU alone, ``retune`` when the
    shortfall moved by ``delta`` points or more, else ``keep``."""
    if real_mean >= release:
        return "stop"
    if duty > 0 and abs(duty - target) >= delta:
        return "retune"
    return "keep"


def parse_pmon(text: str) -> list[tuple[int, int, float]]:
    """``(gpu, pid, sm%)`` per compute process; ``-`` (no sample) counts as 0."""
    out = []
    for line in text.splitlines():
        p = line.split()
        if len(p) < 4 or line.lstrip().startswith("#") or not p[0].isdigit() or not p[1].isdigit():
            continue
        out.append((int(p[0]), int(p[1]), float(p[3]) if p[3].replace(".", "", 1).isdigit() else 0.0))
    return out


def parse_ps(text: str) -> dict[int, str]:
    out = {}
    for line in text.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) == 3 and parts[0].isdigit():
            out[int(parts[0])] = parts[2]
    return out


def parse_timeleft(text: str) -> float | None:
    """squeue ``%L`` ([D-]HH:MM:SS or MM:SS) to minutes."""
    t = text.strip()
    if not t or not re.match(r"^(\d+-)?\d+(:\d+){1,2}$", t):
        return None
    days = 0
    if "-" in t:
        d, t = t.split("-", 1)
        days = int(d)
    p = [int(x) for x in t.split(":")]
    p = [0] * (3 - len(p)) + p
    return days * 1440 + p[0] * 60 + p[1] + p[2] / 60.0


def split_burners(pids: list[int], pgid_of: dict[int, int], spawned: set[int]) -> tuple[list[int], list[int]]:
    """``(mine, foreign)``: a burner is ours when its process group is one this watcher started."""
    mine = [p for p in pids if pgid_of.get(p) in spawned]
    return mine, [p for p in pids if p not in mine]


def target_of(args: str, default: int) -> int:
    m = re.search(r"--target-util (\d+)", args)
    return int(m.group(1)) if m else int(default)


def is_run_process(args: str, match: re.Pattern[str]) -> bool:
    return bool(ONEOPES.match(args)) and bool(match.search(args))


# --------------------------------------------------------------------------- GPU state
class Gpu:
    def __init__(self, idx: int, window: int) -> None:
        self.idx = idx
        self.total: deque[float] = deque(maxlen=window)
        self.real: deque[float] = deque(maxlen=window)
        self.burner: dict | None = None  # {"pid", "pgid", "target", "started"}
        self.next_probe = 0.0
        self.probe_until: float | None = None
        self.probe_real: list[float] = []
        self.foreign_noted = False
        self.restarts: deque[float] = deque(maxlen=20)

    @staticmethod
    def mean(d: deque[float]) -> float | None:
        return sum(d) / len(d) if d else None


class Watcher:
    def __init__(self, a: argparse.Namespace) -> None:
        self.a = a
        self.gpus = {g: Gpu(g, max(3, int(a.window_sec / a.sample_sec))) for g in a.gpus}
        self.min_samples = max(3, int(a.window_sec / a.sample_sec) // 2)
        self.state_path = Path(a.state)
        self.runs: dict[str, dict] = {}
        self.run_state: dict[str, dict] = {}
        self.wrap_left: float | None = None
        self.stop = False
        self.spawned_pgids: set[int] = set()

    # ----- state file
    def load_state(self) -> None:
        try:
            st = json.loads(self.state_path.read_text())
        except (OSError, ValueError):
            return
        self.spawned_pgids = {int(x) for x in (st.get("pgids") or [])}
        for g, b in (st.get("burners") or {}).items():
            gpu = self.gpus.get(int(g))
            if gpu and self.pid_is_burner(b.get("pid"), gpu.idx):
                gpu.burner = b
                gpu.next_probe = time.time() + self.a.probe_first_sec
                log(f"adopted burner on GPU {g} (pid {b['pid']}, duty {b.get('target')}%)")

    def save_state(self, extra: dict) -> None:
        st = {"updated": now(), "burners": {str(g.idx): g.burner for g in self.gpus.values() if g.burner}, "pgids": sorted(self.spawned_pgids), **extra}
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(st, indent=1, default=str))
        tmp.replace(self.state_path)

    # ----- process table
    def ps_rows(self) -> list[tuple[int, int, str]]:
        rows = []
        for line in sh(["ps", "-ww", "-u", os.environ.get("USER", ""), "-o", "pid=,pgid=,args="]).splitlines():
            p = line.strip().split(None, 2)
            if len(p) == 3 and p[0].isdigit() and p[1].isdigit():
                rows.append((int(p[0]), int(p[1]), p[2]))
        return rows

    def pid_is_burner(self, pid: int | None, gpu: int) -> bool:
        if not pid:
            return False
        args = sh(["ps", "-ww", "-p", str(pid), "-o", "args="]).strip()
        m = BURN_ARG.search(args)
        return bool(m) and int(m.group(1)) == gpu and "pixi run" not in args

    # ----- burner control
    def burner_pids(self, rows: list[tuple[int, int, str]]) -> dict[int, list[int]]:
        out: dict[int, list[int]] = {}
        for pid, _pgid, args in rows:
            m = BURN_ARG.search(args)
            if m and "pixi run" not in args and "bash -c" not in args:
                out.setdefault(int(m.group(1)), []).append(pid)
        return out

    def start_burner(self, gpu: Gpu, duty: float, why: str) -> None:
        a = self.a
        if len([t for t in gpu.restarts if time.time() - t < 3600]) >= a.max_burn_restarts_per_hour:
            log(f"GPU {gpu.idx}: burner restart limit reached ({a.max_burn_restarts_per_hour}/h); not starting")
            return
        target = int(round(duty))
        if a.dry_run:
            log(f"[dry-run] GPU {gpu.idx}: would start gpu_burn duty {target}% ({why})")
            return
        before = set(self.burner_pids(self.ps_rows()).get(gpu.idx, []))  # a burner that is still dying must not be taken for the new one
        logf = Path(a.log_dir) / f"gpu_burn_device{gpu.idx}.log"
        script = (f'export ROOT="{REPO}"; export PATH="{a.pixi_bin}:$PATH"; cd "{REPO}"; '
                  f'source scripts/slurm/lib/pixi_env.sh; unset CUDA_VISIBLE_DEVICES; '
                  f'exec pixi run --frozen -e {a.burn_env} python scripts/gpu_burn.py --device {gpu.idx} '
                  f'--max-vram-mb {a.max_vram_mb} --target-util {target}')
        with open(logf, "ab") as fh:
            proc = subprocess.Popen(["bash", "-c", script], stdout=fh, stderr=subprocess.STDOUT,
                                    start_new_session=True, stdin=subprocess.DEVNULL)
        self.spawned_pgids.add(proc.pid)
        pid = None
        for _ in range(60):  # the python child appears after pixi resolves the environment
            time.sleep(0.5)
            found = [q for q in self.burner_pids(self.ps_rows()).get(gpu.idx, []) if q not in before]
            if found:
                pid = found[-1]
                break
        gpu.burner = {"pid": pid or proc.pid, "pgid": proc.pid, "target": target, "started": now()}
        gpu.restarts.append(time.time())
        gpu.total.clear()
        gpu.next_probe, gpu.probe_until, gpu.probe_real = time.time() + a.probe_first_sec, None, []
        log(f"GPU {gpu.idx}: started gpu_burn duty {target}% pid {gpu.burner['pid']} ({why})")

    def signal_burner(self, gpu: Gpu, sig: int) -> bool:
        if self.a.dry_run or not gpu.burner:
            return False
        try:
            os.kill(int(gpu.burner["pid"]), sig)
            return True
        except (ProcessLookupError, PermissionError):
            return False

    def stop_burner(self, gpu: Gpu, why: str) -> None:
        b = gpu.burner
        if not b:
            return
        if self.a.dry_run:
            log(f"[dry-run] GPU {gpu.idx}: would stop burner pid {b['pid']} ({why})")
            return
        for target in (("pg", b.get("pgid")), ("pid", b.get("pid"))):
            try:
                if target[0] == "pg" and target[1]:
                    os.killpg(int(target[1]), signal.SIGTERM)
                elif target[1]:
                    os.kill(int(target[1]), signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
        for target in (b.get("pgid"), b.get("pid")):  # a paused (SIGSTOP) process handles SIGTERM only once continued
            try:
                os.killpg(int(target), signal.SIGCONT) if target == b.get("pgid") else os.kill(int(target), signal.SIGCONT)
            except (ProcessLookupError, PermissionError, TypeError):
                pass
        for _ in range(20):
            if not self.pid_is_burner(b.get("pid"), gpu.idx):
                break
            time.sleep(0.5)
        gpu.probe_until, gpu.probe_real = None, []
        log(f"GPU {gpu.idx}: stopped burner pid {b['pid']} ({why})")
        gpu.burner = None
        gpu.total.clear()

    # ----- one GPU cycle
    def cycle_gpus(self) -> dict:
        a = self.a
        util = {}
        for line in sh(["nvidia-smi", "--query-gpu=index,utilization.gpu", "--format=csv,noheader,nounits"]).splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) == 2 and p[0].isdigit() and p[1].isdigit():
                util[int(p[0])] = float(p[1])
        pm = parse_pmon(sh(["nvidia-smi", "pmon", "-c", "1", "-s", "u"]))
        rows = self.ps_rows()
        burn_by_gpu = self.burner_pids(rows)
        burn_pids = {p for ps in burn_by_gpu.values() for p in ps}
        pgid_of = {pid_: pg_ for pid_, pg_, _ in rows}
        info = {}
        for g, gpu in self.gpus.items():
            if g not in util:
                continue
            gpu.total.append(util[g])
            gpu.real.append(min(100.0, sum(sm for gg, pid, sm in pm if gg == g and pid not in burn_pids)))
            m_tot, m_real = Gpu.mean(gpu.total), Gpu.mean(gpu.real)
            managed_alive = bool(gpu.burner) and self.pid_is_burner(gpu.burner.get("pid"), g)
            if gpu.burner and not managed_alive:
                log(f"GPU {g}: managed burner (pid {gpu.burner['pid']}) is gone")
                gpu.burner = None
            mine, foreign = split_burners(burn_by_gpu.get(g, []), pgid_of, self.spawned_pgids)
            if not gpu.burner and mine:  # ours, but the bookkeeping lost it: probe and release it like any other
                args = next(a_ for p_, _pg, a_ in rows if p_ == mine[0])
                gpu.burner = {"pid": mine[0], "pgid": pgid_of[mine[0]], "target": target_of(args, int(a.target_total)), "started": now()}
                gpu.next_probe = time.time()
                log(f"GPU {g}: re-adopted a burner of mine that was untracked (pid {mine[0]}); it will be probed now")
            if foreign and not gpu.burner:
                if not gpu.foreign_noted:
                    log(f"GPU {g}: gpu_burn already running (pid {foreign[0]}, not mine); leaving it alone")
                    gpu.foreign_noted = True
            else:
                gpu.foreign_noted = False
                full = len(gpu.total) >= self.min_samples
                if not gpu.burner:
                    if full and m_tot is not None and m_tot < a.low:
                        duty = duty_for(m_real or 0.0, a.target_total, a.min_duty)
                        if duty > 0:
                            self.start_burner(gpu, duty, f"mean util {m_tot:.0f}% < {a.low:.0f}%, real runs use {m_real:.0f}%")
                elif gpu.probe_until is not None:  # burner paused: collect the real runs' share alone
                    gpu.probe_real.append(gpu.real[-1])
                    if time.time() >= gpu.probe_until:
                        samples = gpu.probe_real[1:] or gpu.probe_real  # the first sample straddles the pause
                        m = sum(samples) / len(samples)
                        duty = duty_for(m, a.target_total, a.min_duty)
                        verdict = probe_decision(m, a.release, duty, float(gpu.burner["target"]), a.retune_delta)
                        gpu.probe_until, gpu.probe_real = None, []
                        if verdict == "stop":
                            self.stop_burner(gpu, f"probe: real runs alone use {m:.0f}% >= {a.release:.0f}%")
                        elif verdict == "retune":
                            self.stop_burner(gpu, f"probe: retune {gpu.burner['target']}% -> {duty:.0f}%")
                            self.start_burner(gpu, duty, f"real runs alone use {m:.0f}%")
                        else:
                            self.signal_burner(gpu, signal.SIGCONT)
                            gpu.next_probe = time.time() + a.probe_every_sec
                            log(f"GPU {g}: probe: real runs alone use {m:.0f}%, burner resumes (duty {gpu.burner['target']}%)")
                elif time.time() >= gpu.next_probe:
                    if self.signal_burner(gpu, signal.SIGSTOP):
                        gpu.probe_until, gpu.probe_real = time.time() + a.probe_sec, []
            info[g] = {"util": util[g], "util_mean": m_tot, "real_mean": m_real, "burner": gpu.burner}
        return info

    # ----- runs
    def cycle_runs(self) -> dict:
        a = self.a
        try:
            specs = json.loads(Path(a.runs).read_text())
        except (OSError, ValueError):
            specs = []
        rows = self.ps_rows()
        report = {}
        for s in specs:
            name = s["name"]
            rs = self.run_state.setdefault(name, {"alive": None, "round": None, "progress_ts": time.time(), "stalled": False,
                                                  "restarts": deque(maxlen=10), "gave_up": False, "last_start": time.time()})
            match = re.compile(s["match"])
            pids = [p for p, _pg, args in rows if is_run_process(args, match)]
            alive = bool(pids)
            occ = Path(s["output"]) / "occupancy.json"
            rnd, mt = None, None
            try:
                rnd, mt = json.loads(occ.read_text()).get("completed_round"), occ.stat().st_mtime
            except (OSError, ValueError):
                ck = Path(s["output"]) / "checkpoints"
                try:
                    mt = max(p.stat().st_mtime for p in ck.rglob("*") if p.is_file())
                except (OSError, ValueError):
                    mt = None
            if rnd != rs["round"] or (mt and mt > rs["progress_ts"]):
                rs["progress_ts"] = max(rs["progress_ts"], mt or 0.0, time.time() if rnd != rs["round"] else 0.0)
                if rs["stalled"]:
                    log(f"run {name}: progress resumed (round {rnd})")
                rs["stalled"] = False
            rs["round"] = rnd
            if rs["alive"] is None and not alive:
                log(f"run {name}: not running at watcher start")
            if rs["alive"] and not alive:
                tail = sh(["tail", "-n", "60", s.get("log", "/dev/null")]) if s.get("log") else ""
                errs = [l for l in tail.splitlines() if re.search(r"Traceback|Error|Killed|out of memory|OutOfMemory", l)][-3:]
                log(f"run {name}: DIED (last round {rnd}). " + (" | ".join(e.strip()[:160] for e in errs) or "no error lines in its log"))
            if not rs["alive"] and alive and rs["alive"] is not None:
                log(f"run {name}: running again (pid {pids[0]})")
            if alive and not rs["stalled"] and time.time() - rs["progress_ts"] > a.stall_min * 60:
                rs["stalled"] = True
                log(f"run {name}: STALL? no round completed for {a.stall_min:.0f} min (round {rnd}); alive pid {pids[0]}")
            if not alive and a.restart_dead and s.get("launcher") and not rs["gave_up"] and rs["alive"] is not None:
                recent = [t for t in rs["restarts"] if time.time() - t < 3600]
                if time.time() - rs["last_start"] < 300 and recent:
                    rs["gave_up"] = True
                    log(f"run {name}: died again within 5 min of a restart; giving up (crash loop)")
                elif len(recent) >= 2:
                    rs["gave_up"] = True
                    log(f"run {name}: already restarted twice this hour; giving up")
                elif a.dry_run:
                    log(f"[dry-run] run {name}: would restart via {s['launcher']}")
                else:
                    with open(s.get("log", "/dev/null"), "ab") as fh:
                        subprocess.Popen(s["launcher"], stdout=fh, stderr=subprocess.STDOUT, start_new_session=True, stdin=subprocess.DEVNULL)
                    rs["restarts"].append(time.time())
                    rs["last_start"] = time.time()
                    log(f"run {name}: restarted (--resume auto) via {s['launcher'][-1]}")
            rs["alive"] = alive
            report[name] = {"alive": alive, "round": rnd, "gpu": s.get("gpu"), "stalled": rs["stalled"], "gave_up": rs["gave_up"],
                            "since_progress_min": round((time.time() - rs["progress_ts"]) / 60, 1)}
        return report

    def cycle_wrap(self) -> None:
        job = os.environ.get("SLURM_JOB_ID")
        if not job:
            return
        left = parse_timeleft(sh(["squeue", "-h", "-j", job, "-o", "%L"], timeout=60))
        if left is None:
            return
        for lim in (60, 15):
            if (self.wrap_left is None or self.wrap_left > lim) and left <= lim:
                log(f"WRAP ENDS in {left:.0f} min (job {job}); runs resume from their last checkpoint in the next allocation")
        self.wrap_left = left

    # ----- main loop
    def run(self) -> int:
        a = self.a
        Path(a.log_dir).mkdir(parents=True, exist_ok=True)
        lock = Path(a.pidfile)
        if lock.exists():
            try:
                old = int(lock.read_text().strip())
                if old != os.getpid() and Path(f"/proc/{old}").exists() and "wrap_gpu_watch" in Path(f"/proc/{old}/cmdline").read_text():
                    log(f"watcher already running (pid {old}); exiting")
                    return 0
            except (OSError, ValueError):
                pass
        if not a.dry_run:
            lock.write_text(str(os.getpid()))
        self.load_state()
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "stop", True))
        signal.signal(signal.SIGINT, lambda *_: setattr(self, "stop", True))
        log(f"watch start: gpus {a.gpus} low<{a.low}% -> burn to ~{a.target_total}% (min duty {a.min_duty}%, {a.max_vram_mb} MB), "
            f"window {a.window_sec}s, sample {a.sample_sec}s, restart-dead={a.restart_dead}, dry-run={a.dry_run}")
        t_run = t_wrap = t_hb = 0.0
        while not self.stop:
            t0 = time.time()
            gpus = self.cycle_gpus()
            if t0 - t_run >= a.run_check_sec or a.once:
                runs = self.cycle_runs(); t_run = t0
            else:
                runs = {k: {"alive": v["alive"], "round": v["round"]} for k, v in self.run_state.items()}
            if t0 - t_wrap >= 600 or a.once:
                self.cycle_wrap(); t_wrap = t0
            if t0 - t_hb >= a.heartbeat_sec or a.once:
                g = " | ".join(f"GPU{i} util {d['util']:.0f}% (mean {d['util_mean'] or 0:.0f}, real {d['real_mean'] or 0:.0f}) burn "
                               + (f"{d['burner']['target']}%" if d["burner"] else "-") for i, d in gpus.items())
                r = " | ".join(f"{n} {'alive' if v['alive'] else 'DEAD'} r={v['round']}" for n, v in runs.items())
                left = f" | wrap left {self.wrap_left:.0f} min" if self.wrap_left is not None else ""
                log(f"HB {g} || {r}{left}")
                t_hb = t0
            if not a.dry_run:
                self.save_state({"gpus": gpus, "runs": runs, "wrap_left_min": self.wrap_left})
            if a.once:
                break
            time.sleep(max(0.0, a.sample_sec - (time.time() - t0)))
        for gpu in self.gpus.values():  # a clean exit takes the burners it started with it
            if gpu.burner and not a.leave_burners:
                self.stop_burner(gpu, "watcher exiting")
        if not a.dry_run:
            lock.unlink(missing_ok=True)
            self.save_state({"stopped": now()})
        return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ld = REPO / "logs" / "local" / "rnp_8cjg"
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpus", type=lambda s: [int(x) for x in s.split(",")], default=[0, 1])
    p.add_argument("--runs", default=str(ld / "wrap_runs.json"))
    p.add_argument("--sample-sec", type=float, default=5.0)
    p.add_argument("--window-sec", type=float, default=60.0)
    p.add_argument("--low", type=float, default=50.0, help="start a burner when the window-mean utilization is below this %%")
    p.add_argument("--target-total", type=float, default=98.0, help="utilization %% the burner should lift the GPU to")
    p.add_argument("--min-duty", type=float, default=20.0)
    p.add_argument("--release", type=float, default=90.0, help="a probe that finds the real runs alone at this %% SM or more stops the burner")
    p.add_argument("--retune-delta", type=float, default=15.0)
    p.add_argument("--probe-first-sec", type=float, default=45.0, help="first probe this long after a burner starts")
    p.add_argument("--probe-every-sec", type=float, default=120.0, help="then probe this often")
    p.add_argument("--probe-sec", type=float, default=20.0, help="burner paused this long per probe")
    p.add_argument("--max-burn-restarts-per-hour", type=int, default=12)
    p.add_argument("--max-vram-mb", type=int, default=512)
    p.add_argument("--burn-env", default="default", help="pixi environment for gpu_burn (this repo has no gpu-light environment)")
    p.add_argument("--pixi-bin", default="/scratch/mh7373/.pixi/bin")
    p.add_argument("--stall-min", type=float, default=100.0, help="minutes without a completed round before a live run is flagged")
    p.add_argument("--run-check-sec", type=float, default=30.0)
    p.add_argument("--heartbeat-sec", type=float, default=300.0)
    p.add_argument("--restart-dead", action="store_true", help="relaunch a dead run from its launcher (--resume auto); off by default")
    p.add_argument("--leave-burners", action="store_true", help="do not stop the burners this watcher started when it exits")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--once", action="store_true")
    p.add_argument("--log-dir", default=str(ld))
    p.add_argument("--state", default=str(ld / "wrap_watch_state.json"))
    p.add_argument("--pidfile", default=str(ld / "wrap_watch.pid"))
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(Watcher(parse_args()).run())
