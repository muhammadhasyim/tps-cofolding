#!/usr/bin/env python
"""Antibody work queue for a wrap allocation: probes first, then the Fv production cells, keeping each GPU busy.

Runs as one long-lived ``srun --overlap`` step of the wrap job, next to whatever else holds the GPUs (the hand-run
EF-Tu i.i.d. cells on 20 Oct 2026). Every job is launched the way ``logs/local/antibody_probe/run_probe.sh`` launches
one (the env's python with pixi's activation variables set by hand, code and data from the main checkout), at most
``--per-gpu`` of them on a GPU at a time.

1. Probes, in parallel: the IgG memory probe (OPES Explore, 40 walkers, ``--igg-rounds`` rounds) on ``--igg-gpu``,
   and the six Fv smoke runs (``--smoke-rounds`` rounds each) one after another on ``--smoke-gpu``.
2. Production: each Fv cell whose smoke run reached its last round with exit code 0 is queued for
   ``--prod-rounds`` rounds in ``outputs/antibody_af3/<system>/<method>`` (the antibody run set's root), and starts
   on the first GPU with a free slot and enough memory (its smoke peak plus 25%, plus the guard).

Memory guard: whenever a GPU's free memory falls below ``--guard-mib``, the most recently started job of this queue
on that GPU is stopped (SIGTERM, then SIGKILL), so a growing job can never take memory from the EF-Tu runs. The
state of every job is written to ``logs/local/antibody_wrap/status.json`` once a minute.

    python scripts/antibody_wrap_queue.py [--per-gpu 1] [--igg-rounds 40] [--smoke-rounds 20] [--prod-rounds 5000]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path

ROOT = Path("/scratch/mh7373/tps-cofolding")
ENV = ROOT / ".pixi/envs/default"
CAMP = ROOT / "data/campaigns/studies/antibody"
LOGS = ROOT / "logs/local/antibody_wrap"
FV = [("rituximab_fv", "iid", "oneopes_rituximab_fv_iid.yaml"),
      ("rituximab_fv", "opes_explore", "oneopes_rituximab_fv_opes_explore.yaml"),
      ("nistmab_fv", "iid", "oneopes_nistmab_fv_iid.yaml"),
      ("nistmab_fv", "opes_explore", "oneopes_nistmab_fv_opes_explore.yaml"),
      ("rituximab_fv", "composite_explore", "oneopes_rituximab_fv_opes_composite_pt_explore.yaml"),
      ("nistmab_fv", "composite_explore", "oneopes_nistmab_fv_opes_composite_pt_explore.yaml")]
ROUND_RE = re.compile(r"OneOPES MC round (\d+) done in ([0-9.]+)s")


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def log(msg: str) -> None:
    print(f"[{now()}] {msg}", flush=True)


def gpu_free_mib(gpu: int) -> int:
    out = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=60).stdout.strip()
    return int(out.splitlines()[0]) if out else 0


def proc_mem_mib() -> dict[int, int]:
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=60).stdout
    mem = {}
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit():
            mem[int(parts[0])] = int(parts[1])
    return mem


def job_env(gpu: int, name: str, batch: int) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not re.match(r"^(PMIX|PMI|SLURM_MPI|OMPI)", k)}
    env.update({
        "CONDA_PREFIX": str(ENV), "PATH": f"{ENV}/bin:{env.get('PATH', '')}",
        "TPS_COFOLDING_REPO_ROOT": str(ROOT), "TPS_COFOLDING_CACHE_ROOT": str(ROOT / ".cache"),
        "PLUMED_KERNEL": str(ENV / "lib/libplumedKernel.so"), "BOLTZ_CACHE": str(ROOT / ".cache/boltz"),
        "XDG_CACHE_HOME": str(ROOT / ".cache/xdg"), "TORCH_HOME": str(ROOT / ".cache/torch"),
        "HF_HOME": str(ROOT / ".cache/huggingface"), "TORCH_EXTENSIONS_DIR": str(ROOT / ".cache/torch_extensions"),
        "WANDB_DIR": str(ROOT / ".cache/wandb"),
        "TRITON_CACHE_DIR": f"{os.environ.get('TMPDIR', '/tmp')}/tps_triton_ab_{name}",
        "CUDA_VISIBLE_DEVICES": str(gpu), "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_MAX_THREADS": "1", "PYTHONUNBUFFERED": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TPS_CROSS_REPLICA_SHOOT_BATCH": str(batch), "TPS_COMPILE_BATCH_PAD": str(batch),
        "TPS_COMPILE_BATCH_BUCKETS": "4", "TPS_ASYNC_CHECKPOINT": "1", "TPS_PHASE_TIMING": "1",
        "PYTHONPATH": str(ROOT / "src"),
    })
    return env


class Job:
    def __init__(self, name: str, kind: str, yaml: Path, out: Path, rounds: int, batch: int, mem_est: int,
                 gpu: int | None = None, interval: int | None = None):
        self.name, self.kind, self.yaml, self.out, self.rounds = name, kind, yaml, out, rounds
        self.batch, self.mem_est, self.gpu, self.interval = batch, mem_est, gpu, interval
        self.proc: subprocess.Popen | None = None
        self.state, self.rc, self.peak, self.round, self.s_round = "queued", None, 0, None, None
        self.started = self.ended = None
        self.note = ""
        self.mem_trace: list[tuple[float, int]] = []

    @property
    def logfile(self) -> Path:
        return LOGS / f"{self.name}.log"

    def start(self, gpu: int) -> None:
        self.gpu = gpu
        self.out.mkdir(parents=True, exist_ok=True)
        tdir = Path(job_env(gpu, self.name, self.batch)["TRITON_CACHE_DIR"])
        tdir.mkdir(parents=True, exist_ok=True)
        cmd = [str(ENV / "bin/python"), "-m", "tps_cofolding.evaluation.tps.studies.oneopes", "--yaml", str(self.yaml),
               "--output", str(self.out), "--n-rounds", str(self.rounds), "--device", "cuda:0", "--n-walkers", "1",
               "--resume", "auto", "--checkpoint-keep-last", "1", "--model-id", "boltz2"]
        if self.interval:
            cmd += ["--checkpoint-interval", str(self.interval)]
        fh = open(self.logfile, "a")
        fh.write(f"\n=== start {now()} gpu={gpu} cmd={' '.join(cmd)}\n")
        fh.flush()
        self.proc = subprocess.Popen(cmd, cwd=str(ROOT), env=job_env(gpu, self.name, self.batch), stdout=fh,
                                     stderr=subprocess.STDOUT, start_new_session=True)
        self.state, self.started = "running", time.time()
        log(f"started {self.name} on GPU{gpu} pid={self.proc.pid}")

    def poll(self, mem: dict[int, int]) -> None:
        if self.proc is None or self.state != "running":
            return
        used = mem.get(self.proc.pid, 0)
        self.peak = max(self.peak, used)
        self.mem_trace.append((time.time(), used))
        try:
            text = self.logfile.read_text(errors="ignore")[-200000:]
            hits = ROUND_RE.findall(text)
            if hits:
                self.round, self.s_round = int(hits[-1][0]), float(hits[-1][1])
        except OSError:
            pass
        rc = self.proc.poll()
        if rc is not None:
            self.rc, self.ended = rc, time.time()
            self.state = "passed" if rc == 0 and (self.round or 0) >= self.rounds else ("failed" if rc else "ended")
            if self.note:
                self.state = "stopped"
            log(f"{self.name} exited rc={rc} round={self.round} peak={self.peak} MiB -> {self.state}")

    def stop(self, why: str) -> None:
        if self.proc is None or self.proc.poll() is not None:
            return
        self.note = why
        log(f"stopping {self.name}: {why}")
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
            self.proc.wait(timeout=120)
        except Exception:  # noqa: BLE001 - escalate when the job does not leave in time
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except Exception:  # noqa: BLE001
                pass

    def record(self) -> dict:
        trace = self.mem_trace[::max(1, len(self.mem_trace) // 400)]
        return {"name": self.name, "kind": self.kind, "gpu": self.gpu, "state": self.state, "rc": self.rc,
                "round": self.round, "target_rounds": self.rounds, "last_s_per_round": self.s_round,
                "peak_mib": self.peak, "mem_est_mib": self.mem_est, "note": self.note,
                "started": self.started, "ended": self.ended, "output": str(self.out), "log": str(self.logfile),
                "mem_trace": [(round(t), m) for t, m in trace]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--igg-gpu", type=int, default=1)
    ap.add_argument("--smoke-gpu", type=int, default=0)
    ap.add_argument("--per-gpu", type=int, default=1, help="jobs of this queue per GPU at a time")
    ap.add_argument("--guard-mib", type=int, default=6000)
    ap.add_argument("--igg-rounds", type=int, default=40)
    ap.add_argument("--smoke-rounds", type=int, default=20)
    ap.add_argument("--prod-rounds", type=int, default=5000)
    ap.add_argument("--prod-interval", type=int, default=50, help="checkpoint interval of the production cells")
    ap.add_argument("--settle-s", type=int, default=600, help="wait after a launch before another on the same GPU")
    a = ap.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    gpus = [int(g) for g in a.gpus.split(",")]
    igg = Job("probe_igg1_opes_explore_w40", "probe", ROOT / "logs/local/antibody_probe/probe_igg1_opes_explore_w40.yaml",
              ROOT / "outputs/antibody_probe/rituximab_igg1/opes_explore_w40_long", a.igg_rounds, 40, 46000)
    smokes = [Job(f"smoke_{s}_{m}", "smoke", CAMP / y, ROOT / f"outputs/antibody_probe/{s}/{m}_smoke", a.smoke_rounds,
                  148, 20000) for s, m, y in FV]
    prods: list[Job] = []
    jobs: list[Job] = [igg] + smokes
    last_launch = {g: 0.0 for g in gpus}
    queued_prod = False
    log(f"queue up: gpus={gpus} per_gpu={a.per_gpu} guard={a.guard_mib} MiB")
    igg.start(a.igg_gpu)
    last_launch[a.igg_gpu] = time.time()
    while True:
        ctl = LOGS / "control.json"  # live overrides, so the queue never has to restart (its jobs die with it)
        if ctl.is_file():
            try:
                c = json.loads(ctl.read_text())
                a.per_gpu = int(c.get("per_gpu", a.per_gpu))
                a.guard_mib = int(c.get("guard_mib", a.guard_mib))
            except (ValueError, OSError):
                pass
        mem = proc_mem_mib()
        for j in jobs:
            j.poll(mem)
        free = {g: gpu_free_mib(g) for g in gpus}
        for g in gpus:  # memory guard
            if free[g] < a.guard_mib:
                mine = [j for j in jobs if j.state == "running" and j.gpu == g]
                if mine:
                    newest = max(mine, key=lambda j: j.started or 0)
                    newest.stop(f"GPU{g} free memory {free[g]} MiB < guard {a.guard_mib} MiB")
                    newest.poll(proc_mem_mib())
        running = {g: sum(1 for j in jobs if j.state == "running" and j.gpu == g) for g in gpus}
        # smoke runs, one after another on the smoke GPU
        nxt = next((j for j in smokes if j.state == "queued"), None)
        if nxt and running[a.smoke_gpu] < a.per_gpu and time.time() - last_launch[a.smoke_gpu] > 60:
            nxt.start(a.smoke_gpu)
            last_launch[a.smoke_gpu] = time.time()
        # production: once every smoke run has finished, queue the cells that passed
        if not queued_prod and all(j.state not in ("queued", "running") for j in smokes):
            for s, m, y in FV:
                sm = next(j for j in smokes if j.name == f"smoke_{s}_{m}")
                if sm.state == "passed":
                    est = int(max(sm.peak, 4000) * 1.25)
                    prods.append(Job(f"prod_{s}_{m}", "production", CAMP / y, ROOT / f"outputs/antibody_af3/{s}/{m}",
                                     a.prod_rounds, 148, est, interval=a.prod_interval))
                else:
                    log(f"not queueing production of {s}/{m}: smoke {sm.state} (rc={sm.rc}, round={sm.round})")
            jobs += prods
            queued_prod = True
            log(f"production queued: {[p.name for p in prods]}")
        for p in [p for p in prods if p.state == "queued"]:
            for g in sorted(gpus, key=lambda g: -free[g]):
                if (running[g] < a.per_gpu and free[g] - p.mem_est > a.guard_mib
                        and time.time() - last_launch[g] > a.settle_s):
                    p.start(g)
                    last_launch[g] = time.time()
                    running[g] += 1
                    free[g] -= p.mem_est
                    break
        status = {"updated": now(), "free_mib": free, "per_gpu": a.per_gpu, "guard_mib": a.guard_mib,
                  "jobs": [j.record() for j in jobs]}
        (LOGS / "status.json").write_text(json.dumps(status, indent=1))
        if queued_prod and all(j.state not in ("queued", "running") for j in jobs):
            log("every job has finished; queue exits")
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
