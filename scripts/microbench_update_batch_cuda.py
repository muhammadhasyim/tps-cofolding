"""Microbench: ``update_batch`` of 148 CVs into a ~3k-kernel bank, on CUDA.

Verification step from the "Vectorize OPES hot loops" plan: confirm the
vectorized ``update_batch`` / full-recompute ``_update_zed`` stay well under
1 second per deposit call on the target hardware (L40S), matching or beating
the live ``journal_v2`` survey's already-observed ~0.13 s/deposit.

Caveat: if the live ``journal_v2`` survey processes are running (they should
not be killed for this work -- see the plan), both GPUs on this box are
typically saturated, and *every* host sync this process issues (even a
single ``.item()``) queues behind that job's own kernels. That inflates
wall-clock numbers here by orders of magnitude (~20 ms/sync instead of
~10 us/sync observed on an idle GPU) without reflecting a real regression.
The op-count-based tests (``tests/test_opes_update_batch_no_item.py``,
``tests/test_wall_batch_vectorized.py``) are contention-immune and are the
primary correctness/performance signal; this script is a best-effort
wall-clock sanity check on top of those, best trusted when the GPU is idle.

Usage: ``.pixi/envs/default/bin/python scripts/microbench_update_batch_cuda.py``
"""

from __future__ import annotations

import time

import torch

from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias


def _build_bank(bias: TorchOPESBias, n_kernels: int, *, ndim: int) -> None:
    """Pre-populate ``bias`` with ``n_kernels`` widely spaced kernels."""
    device = bias.device
    pts = torch.arange(n_kernels, dtype=torch.float64, device=device).reshape(-1, 1)
    pts = pts.expand(-1, ndim) * 5.0
    bias.update_batch(pts[:1], mc_step=0)  # prime past the first-step no-op
    for start in range(0, n_kernels, 500):
        chunk = pts[start : start + 500]
        bias.update_batch(chunk, mc_step=start + 1)


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; this microbench targets the L40S survey GPU.")
    device = "cuda"
    ndim = 2
    r = 148
    target_kernels = 3000

    bias = TorchOPESBias(
        ndim=ndim,
        kbt=2.4943398,
        barrier=250.0,
        biasfactor=50.0,
        pace=1,
        fixed_sigma=[0.05, 0.02],
        explore=True,
        recursive_merge=False,
        deposit_weight_mode="path_weight",
        device=device,
        dtype=torch.float64,
    )
    _build_bank(bias, target_kernels, ndim=ndim)
    torch.cuda.synchronize()
    print(f"pre-deposit bank size: {bias.n_kernels} kernels")

    # Widely spaced, mutually non-mergeable points: isolates deposit-loop
    # cost (finite mask, calc_work batch eval, sequential add) from
    # PLUMED-merge cost, which is a separate, expected O(1)-per-merge cost
    # already covered by tests/test_opes_update_batch_no_item.py.
    rng = torch.Generator(device="cpu").manual_seed(0)
    height_scales = (0.5 + torch.rand(r, generator=rng, dtype=torch.float64)).to(device)

    # Warmup call (first CUDA kernel launches pay a one-time init cost).
    warmup = (torch.arange(r, dtype=torch.float64) * 5.0).reshape(-1, 1).expand(-1, ndim).to(device)
    bias.update_batch(warmup + 1.0e6, mc_step=99998, height_scales=height_scales)
    torch.cuda.synchronize()

    n_reps = 5
    elapsed = []
    for i in range(n_reps):
        rep_batch = warmup + float(i) * 1.0e4
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        bias.update_batch(rep_batch, mc_step=100000 + i, height_scales=height_scales)
        torch.cuda.synchronize()
        elapsed.append(time.perf_counter() - t0)

    print(f"post-deposit bank size: {bias.n_kernels} kernels")
    print(f"update_batch({r} CVs, no merges) timings over {n_reps} reps: {elapsed}")
    print(f"mean: {sum(elapsed) / len(elapsed):.4f} s, max: {max(elapsed):.4f} s")
    if max(elapsed) >= 1.0:
        print(
            "WARNING: exceeded the 1 s target -- check `nvidia-smi` for GPU "
            "contention (e.g. the live journal_v2 survey) before treating "
            "this as a regression; see the module docstring.",
        )


if __name__ == "__main__":
    main()
