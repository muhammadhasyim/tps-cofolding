"""Golden runs: the five methods of the paper on a mock model, reduced to a digest that must not change.

Each run drives the real study driver, round loop, shooting moves, OPES deposits, replica exchange, checkpointing
and estimators on CPU. The model is the analytic Gaussian denoiser of ``tests/mock_boltz_diffusion.py`` behind the
real Boltz sampler core and Algorithm-18 step, so no weights are needed and the arithmetic is deterministic. The
campaigns are the paper's chignolin cells with the walker counts, replica ladder and grids shrunk.

A refactor step is behaviour-preserving when ``digest`` of every run is unchanged. Each run must be started in a
fresh interpreter (``python -m tests.golden.harness run ...``): the study sets process-wide state (seeds,
deterministic algorithms, signal handlers) that would leak from one run into the next.

    python -m tests.golden.harness run METHOD OUT_DIR      # one run, digest printed as JSON
    python -m tests.golden.harness capture [METHOD ...]    # each run twice; writes tests/golden/expected/
    python -m tests.golden.harness check [METHOD ...]      # runs against tests/golden/expected/
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPECTED = HERE / "expected"
METHODS = ("iid", "opes_metad", "opes_explore", "composite_metad", "composite_explore", "single_walker")
#: ``single_walker`` is OPES MetaD with one walker: with fewer than two slots the driver leaves the batched moves
#: of the paper's runs and goes through ``loop.tps_step``, which the other five never reach.
SEED = 20260724
N_ATOMS, N_STEPS, N_ROUNDS = 6, 8, 40
KBT = 2.49434
#: keys whose values differ between two identical runs (clock, host, identifiers, locations)
VOLATILE = re.compile(r"(time|seconds|elapsed|wall|duration|timestamp|date|host|pid|uuid|generation_id|"
                      r"generation_name|path|dir|file|sha256|hash|nfe_per_s|rate_per)", re.I)
NODE_ID = re.compile(r"obj_\d+")
GENERATION = re.compile(r"(step_\d{12})-[0-9a-f]+")  # the suffix is a random identifier


def campaign(method: str) -> dict:
    """The paper's chignolin cell of ``method``, shrunk to a few walkers and a mock coordinate."""
    fes = {
        "reweight_cv": "d01", "cv_names": ["d01", "d02"], "dump_cvs": ["d01", "d02"],
        "dump_grid_min": [0.0, 0.0], "dump_grid_max": [9.0, 9.0], "dump_n_bins": [24, 24], "dump_sigma": [0.3, 0.3],
        "grid_min": 0.0, "grid_max": 9.0, "n_bins": 60, "burnin_fraction": 0.4,
        "estimators": ["per_replica", "opes", "mbar"],
    }
    c: dict = {
        "name": f"golden_{method}",
        "system": {"benchmark": "golden", "diffusion_steps": N_STEPS, "energy_backend": "none"},
        "rollout": {"n_sde_steps": N_STEPS, "integrator": "af3"},
        "adjoint_sde": {"sigma_max": 1.0, "schedule_type": "geometric", "schedule_sigma_min": 0.032,
                        "schedule_power": 0.0},
        "study": {
            "seed": SEED, "reshuffle_prob": 0.0, "shoot_min_frac": 0.0,
            "checkpoint": {"enabled": True, "interval_rounds": 10, "keep_last": 1, "resume": "never",
                           "exact": True},
            "fes": fes, "collect_replica0_interval": 1,
            "occupancy_freeze": {"enabled": True, "n_bins": 20, "r0_threshold": 0.75, "all_rung_threshold": 0.15,
                                 "check_interval": 1},
            "opes_convergence_freeze": {"enabled": False},
            "pcn_prob": 1.0, "shoot_index_mode": "edm", "shoot_p_zero": 0.0, "independent_shoot_index": False,
            "opes_steer_lambda": 0.0, "move_schedule": "composed",
            "pcn": {"rho": 0.8, "full_seed": False, "augmentation": "keep"},
        },
        "bias": {"engine": "torch", "method": "none", "kbt": KBT, "pace": 1, "cvs": ["d01", "d02"], "params": {}},
        "replicas": {"mode": "mw", "bias_sharing": "global", "exchange_interval": 0,
                     "configs": [{"kbt": KBT, "score_scale": 1.0, "n_walkers": 6}]},
    }
    opes = {"barrier": 250.0, "biasfactor": 10.0, "update_until": None, "max_bias_height_kbt": 1.0,
            "sigma": "ADAPTIVE", "sigma_min": [0.05, 0.05], "nlist": True, "nlist_parameters": [3.0, 0.5],
            "compression_threshold": 1.0, "recursive_merge_off": True, "deposit_weight_mode": "path_weight",
            "adaptive_sigma_stride": 10}
    if method == "iid":
        c["study"].update(reshuffle_prob=1.0, pcn_prob=0.0, cv_be_prob=0.0, particle_gibbs_n=0)
    elif method in ("opes_metad", "opes_explore"):
        c["bias"].update(method=method, params={**opes, "barrier": 250.0 if method == "opes_metad" else 30.0})
    elif method == "single_walker":
        c["bias"].update(method="opes_metad", params={**opes, "barrier": 250.0})
        c["replicas"]["configs"][0]["n_walkers"] = 1
    else:  # the composite methods: a score ladder, an OPES bank per replica, the multithermal bias on the hot end
        kernel_method = "opes_metad" if method == "composite_metad" else "opes_explore"
        c["adjoint_sde"]["tempering_direction"] = "prefix_velocity"
        c["bias"].update(method="opes_composite", params={
            **opes, "barrier": 250.0 if kernel_method == "opes_metad" else 30.0, "observation_steps": N_STEPS,
            "kernel_method": kernel_method, "multithermal_start_replica": 2})
        c["replicas"] = {"preset": "score", "mode": "mw", "bias_sharing": "per_group", "exchange_interval": 1,
                         "configs": [
                             {"kbt": KBT, "score_scale": 1.0, "bias_scale": 1.0, "n_walkers": 3},
                             {"kbt": KBT, "score_scale": 0.95, "bias_scale": 1.0},
                             {"kbt": KBT, "score_scale": 0.90, "bias_scale": 1.0, "multithermal_temp_max": 350.0},
                             {"kbt": KBT, "score_scale": 0.85, "bias_scale": 1.0, "multithermal_temp_max": 400.0},
                         ]}
        c["study"]["fes"]["model_fes"] = {"tempering_mode": "score", "burnin_fraction": 0.4}
    return c


def build_kernel(c: dict):
    """The real sampler core and kernel over the analytic Gaussian denoiser."""
    import torch

    from tps_cofolding.backends.boltz2.sampler_core import BoltzSamplerCore
    from tps_cofolding.backends.boltz2.kernel import BoltzHeunKernel
    from tps_cofolding.enhanced.tempering.options import enable_tilt_recording

    from tests.mock_boltz_diffusion import GaussianPosteriorMockDiffusion

    diffusion = GaussianPosteriorMockDiffusion(mode_variance=4.0)
    diffusion.gamma_0 = 0.8
    core = BoltzSamplerCore(diffusion, torch.ones(1, N_ATOMS), {}, multiplicity=1, sampling_solver="af3")
    core.build_schedule(N_STEPS)
    direction = c["adjoint_sde"].get("tempering_direction")
    if direction:
        core.tempering_direction = direction
    enable_tilt_recording(c, core)
    return BoltzHeunKernel(core, n_steps=N_STEPS, schedule_power=0.0)


def cv_fn(x):
    """Two interatomic distances: invariant under the rigid motions the sampler applies."""
    import torch

    x = x.reshape(x.shape[0], -1, 3).double()
    cv = torch.stack([(x[:, 0] - x[:, 1]).norm(dim=-1), (x[:, 0] - x[:, 2]).norm(dim=-1)], dim=-1)
    return cv[0] if cv.shape[0] == 1 else cv  # one structure gives one CV vector, as the study's own CVs do


def run(method: str, out: Path) -> dict:
    """One golden run in this process; returns its digest."""
    import torch

    torch.set_num_threads(1)
    from tps_cofolding.campaign.driver import run_oneopes_study

    import yaml

    c = campaign(method)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    yaml_path = out.parent / f"{out.name}.campaign.yaml"  # the driver wants the file the campaign came from
    yaml_path.write_text(yaml.safe_dump(c, sort_keys=True))
    run_oneopes_study(copy.deepcopy(c), kernel=build_kernel(c), cv_fn=cv_fn, n_rounds=N_ROUNDS, output_dir=out,
                      device="cpu", seed=SEED, integrator="af3", n_sde_steps=N_STEPS, yaml_path=yaml_path)
    return digest(out)


def _canon(obj, ids: dict):
    """A JSON-able form of a payload: tensors as (dtype, shape, hash); memory addresses renumbered."""
    import numpy as np
    import torch

    if isinstance(obj, torch.Tensor):
        t = obj.detach().cpu().contiguous()
        return {"tensor": str(t.dtype), "shape": list(t.shape), "sha256": hashlib.sha256(t.numpy().tobytes()).hexdigest()}
    if isinstance(obj, np.ndarray):
        return {"array": str(obj.dtype), "shape": list(obj.shape),
                "sha256": hashlib.sha256(np.ascontiguousarray(obj).tobytes()).hexdigest()}
    if isinstance(obj, dict):
        return {_canon_key(k, ids): _canon(v, ids) for k, v in obj.items() if not VOLATILE.search(str(k))}
    if isinstance(obj, (list, tuple)):
        return [_canon(v, ids) for v in obj]
    if isinstance(obj, str):
        for pattern, repl in ids.get("__scrub__", ()):
            obj = pattern.sub(repl, obj)
        return NODE_ID.sub(lambda m: ids.setdefault(m.group(0), f"node{len(ids)}"), obj)
    if isinstance(obj, float):
        return repr(obj)
    if isinstance(obj, (int, bool)) or obj is None:
        return obj
    if hasattr(obj, "item"):
        return repr(obj.item())
    return repr(obj)


def _canon_key(k, ids: dict):
    return NODE_ID.sub(lambda m: ids.setdefault(m.group(0), f"node{len(ids)}"), str(k))


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest(out: Path) -> dict:
    """Everything a run wrote that must be reproduced: the last checkpoint, the journals and the estimators."""
    import torch

    import numpy as np

    out = Path(out)
    d: dict = {}

    def fresh() -> dict:  # one renumbering table per document; the run directory and generation id removed
        return {"__scrub__": ((re.compile(re.escape(str(out))), "<out>"), (GENERATION, r"\1"))}

    latest = (out / "checkpoints" / "LATEST").read_text().strip()
    gen = out / "checkpoints" / latest
    d["completed_round_dir"] = latest.split("-")[0]
    payload = torch.load(gen / "rank_000" / "state.pt", map_location="cpu", weights_only=True)
    d["state"] = _sha(json.dumps(_canon(payload, fresh()), sort_keys=True).encode())
    d["state_keys"] = sorted(payload)
    manifest = json.loads((gen / "manifest.json").read_text())
    d["compatibility_fingerprint"] = manifest.get("compatibility_fingerprint")
    d["compatibility"] = _sha(json.dumps(manifest.get("compatibility"), sort_keys=True).encode())
    files: dict[str, str] = {}
    for f in sorted(p for p in out.rglob("*") if p.is_file()):
        rel = str(f.relative_to(out)).replace(latest, "LATEST")
        if f.name in ("state.pt", "manifest.json", "LATEST") or "/structures/" in rel or f.suffix == ".log":
            continue
        if f.suffix == ".jsonl":
            files[rel] = _sha(f.read_bytes())
        elif f.suffix == ".json":
            files[rel] = _sha(json.dumps(_canon(json.loads(f.read_text()), fresh()), sort_keys=True).encode())
        elif f.suffix == ".npz":
            with np.load(f, allow_pickle=False) as z:
                files[rel] = _sha(json.dumps(_canon({k: z[k] for k in sorted(z.files)}, fresh()),
                                             sort_keys=True).encode())
        elif f.suffix == ".csv":
            files[rel] = _sha(f.read_bytes())
    d["files"] = files
    return d


def _spawn(method: str) -> dict:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TPS_CROSS_REPLICA_SHOOT_BATCH="64", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONHASHSEED="0")
    env.pop("TPS_ASYNC_CHECKPOINT", None)
    env.pop("TPS_MASTER_SEED", None)
    with tempfile.TemporaryDirectory() as tmp:
        res = subprocess.run([sys.executable, "-m", "tests.golden.harness", "run", method, tmp], env=env,
                             cwd=HERE.parents[1], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"golden run {method} failed:\n{res.stderr[-3000:]}")
        return json.loads(res.stdout.strip().splitlines()[-1])


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else "check"
    if cmd == "run":
        print(json.dumps(run(argv[1], Path(argv[2])), sort_keys=True))
        return 0
    bad = 0
    for method in (argv[1:] or METHODS):
        got = _spawn(method)
        target = EXPECTED / f"{method}.json"
        if cmd == "capture":
            again = _spawn(method)
            if again != got:
                diff = [k for k in got["files"] if got["files"][k] != again["files"].get(k)]
                print(f"{method}: NOT reproducible between two runs (state equal: {got['state'] == again['state']}; "
                      f"files that differ: {diff})")
                bad += 1
                continue
            EXPECTED.mkdir(exist_ok=True)
            target.write_text(json.dumps(got, indent=1, sort_keys=True) + "\n")
            print(f"{method}: captured ({len(got['files'])} files, round dir {got['completed_round_dir']})")
        else:
            want = json.loads(target.read_text())
            if got != want:
                diff = sorted(set(k for k in want["files"] if want["files"][k] != got["files"].get(k))
                              | set(k for k in got["files"] if k not in want["files"]))
                print(f"{method}: CHANGED (state equal: {got['state'] == want['state']}; files: {diff})")
                bad += 1
            else:
                print(f"{method}: identical")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
