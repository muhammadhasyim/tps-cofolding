"""All-rung FES estimators of the composite cells, as a function of how many rungs are pooled.

For every composite cell of a run set (newest checkpoint) and every rung cut ``K`` in
:func:`rung_stops`, four surfaces on the page's 2-D view of the target:

``snis_rw``  SNIS REWEIGHT: samples of rungs ``0..K`` after each rung's burn-in, log weight
             ``a_r beta V_recorded + log W_r`` (policy ``opes_global``, the page's default
             estimator at ``K = 0``), weighted histogram.
``mbar_rw``  MBAR REWEIGHT: the same samples, MBAR over the rung states ``0..K`` with every
             state's reduced potential evaluated with that rung's own (checkpointed) kernel
             bank and multithermal bias (``bias_sharing = per_group``), weights to the base
             state, weighted histogram.
``snis_st``  SNIS STATE: the deposit journal as an unmerged Gaussian mixture (one kernel per
             deposit, the deposit's own sigma) with SNIS heights replayed against the
             checkpointed biases, ``a_r beta V_kernel + beta V_mt + log W_r``
             (``composite_reference_log_weights``).
``mbar_st``  MBAR STATE: the same mixture with the MBAR weights of ``mbar_rw`` as heights.

The mixture is integrated over each bin (product of normal CDF differences), so kernels narrower
than a bin are not aliased. ESS/N is reported for every ``K`` (SNIS, both kinds) and at every
stop (MBAR). The expensive per-checkpoint part (bias replay, MBAR solves) is cached as ``.npz``
keyed by the checkpoint directory; surfaces are then drawn for whatever view the page uses.

The library's per-sample MBAR callback loops in Python over rungs x samples; here every rung's
bias is evaluated in one batch, and the reduced potentials ``u_kn = log W_k + a_k (beta V_k +
beta V_mt,k)`` are assembled exactly as in ``mbar_states.build_reduced_potential_matrix``
(checked against it by ``--check``).
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from scipy.special import ndtr

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.progress_report.common import ensure_paths  # noqa: E402

ensure_paths()

from tps_cofolding.evaluation.tps.oneopes_checkpoint import unpack_run_state_payload  # noqa: E402
from tps_cofolding.evaluation.tps.oneopes_fes import (  # noqa: E402
    _post_burnin_indices,
    filter_replica_samples,
    reweight_log_weights_pooled,
)
from tps_cofolding.physics.bias.checkpoint import (  # noqa: E402
    attach_bias_graph_to_replicas,
    restore_bias_graph_checkpoint,
)
from tps_cofolding.physics.bias.introspection import as_composite_oneopes_bias  # noqa: E402
from tps_cofolding.physics.mbar import mbar_log_weights, solve_mbar_free_energies  # noqa: E402
from tps_cofolding.physics.tilt import joint_tempering_log_weight_from_sum_tensors  # noqa: E402

COMPOSITE = ("composite_metad", "composite_explore")
ESTIMATORS = ("snis_rw", "mbar_rw", "snis_st", "mbar_st")
STOPS = (0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96)
QSTEP = 0.05  # kBT per quantisation level; 0..240 covers 0..12 kBT, 255 = no estimate / above 12
FCAP = 12.0
QSTEP16 = 0.05  # full-extent surfaces: uint16, 0..65534 levels (to 3277 kBT), 65535 = no estimate
CACHE_VERSION = 1


def rung_stops(n_rungs: int) -> list[int]:
    last = n_rungs - 1
    return sorted({k for k in STOPS if k < last} | {last})


def _ess_over_n(log_w: np.ndarray) -> float:
    lw = log_w[np.isfinite(log_w)]
    if lw.size == 0:
        return float("nan")
    w = np.exp(lw - lw.max())
    return float(w.sum() ** 2 / (w @ w) / lw.size)


def _prefix_ess(log_w: np.ndarray, rid: np.ndarray, n_rungs: int) -> list[float]:
    """ESS/N of the samples of rungs 0..K, for every K (weights independent of K)."""
    ok = np.isfinite(log_w)
    m = log_w[ok].max()
    w = np.exp(log_w[ok] - m)
    r = rid[ok]
    s1 = np.bincount(r, weights=w, minlength=n_rungs).cumsum()
    s2 = np.bincount(r, weights=w * w, minlength=n_rungs).cumsum()
    n = np.bincount(r, minlength=n_rungs).cumsum()
    with np.errstate(invalid="ignore", divide="ignore"):
        out = s1 * s1 / s2 / n
    return [float(f"{v:.3g}") if np.isfinite(v) else None for v in out]


# ---------------------------------------------------------------------------- per checkpoint
def _load_composites(state_pt: Path, device: str) -> dict[int, Any]:
    payload = torch.load(state_pt, map_location="cpu", weights_only=False)
    run_state, graph = unpack_run_state_payload(payload)
    del payload
    try:
        built = restore_bias_graph_checkpoint(graph, device=device)
    except Exception:  # noqa: BLE001 - fall back to CPU when the device cannot hold it
        built = restore_bias_graph_checkpoint(graph, device="cpu")
    attach_bias_graph_to_replicas(run_state.replicas, graph, built)
    out: dict[int, Any] = {}
    for slot, rep in enumerate(run_state.replicas):
        comp = as_composite_oneopes_bias(rep.explore_bias)
        if comp is None:
            continue
        rid = int(rep.group_idx) if getattr(rep, "group_idx", None) is not None else slot
        out.setdefault(rid, comp)
    return out


def _mt_kbt(comp: Any, u: torch.Tensor) -> torch.Tensor:
    """Batched ``V_mt(u) / kBT`` of a rung's multithermal bias (0 when not initialised)."""
    if not comp._multithermal_ready():
        return torch.zeros_like(u)
    mt = comp.multithermal
    der = mt.der_ecv.to(dtype=torch.float64, device="cpu")
    df = mt.delta_f.to(dtype=torch.float64, device="cpu")
    kbt = float(mt.kbt)
    diff = -der[None, :] * u[:, None] + df[None, :] / kbt
    lse = torch.logsumexp(diff, dim=1)
    return -(lse - math.log(float(mt.delta_f_size)))  # V/kBT = -(lse - log n)


def rung_reduced_potentials(
    state_pt: Path,
    rows: list[Any],
    cv_all: np.ndarray,
    rid: np.ndarray,
    ladder: dict[int, dict[str, Any]],
    scale: np.ndarray,
    *,
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """``u_kn`` of every sample in every rung state, with each rung's checkpointed (final) bank.

    ``u_kn[k] = log W_k + a_k (beta V_kernel,k + beta V_mt,k)``: rung ``k``'s
    path weight, its own kernel bank and its multithermal OPES-Expanded bias
    on the sample's surrogate ``u = -log W`` at the rung's ``(gamma, c)``, all
    as they stand in ``state_pt``. Also returns each sample's own-rung
    ``log W`` and ``beta V`` and the bias CV names. ``rows``, ``cv_all`` and
    ``rid`` describe the same samples; the ladder covers rungs
    ``0..rid.max()``.
    """
    n = len(rows)
    n_rungs = int(rid.max()) + 1
    comps = _load_composites(state_pt, device)
    if sorted(comps) != list(range(n_rungs)):
        raise ValueError(f"checkpoint has composite biases for rungs {sorted(comps)[:5]}.., expected 0..{n_rungs - 1}")
    ndim = int(comps[0].main_ndim)
    bias_names = list(comps[0].cv_names)
    sums = {
        k: torch.as_tensor(np.array([getattr(r, f) or 0.0 for r in rows], dtype=np.float64))
        for k, f in (("e", "path_eps_quadratic"), ("l", "path_score_linear"), ("q", "path_score_quadratic"), ("d", "path_noise_dof"))
    }
    cvk = torch.as_tensor(cv_all[:, :ndim])
    u_kn = np.empty((n_rungs, n), dtype=np.float64)
    own_logw = np.empty(n, dtype=np.float64)
    own_v = np.empty(n, dtype=np.float64)
    for k in range(n_rungs):
        comp = comps[k]
        g = torch.tensor(float(ladder[k].get("gamma", 1.0)), dtype=torch.float64)
        c = torch.tensor(float(ladder[k].get("c", 1.0)), dtype=torch.float64)
        logw = joint_tempering_log_weight_from_sum_tensors(sums["e"], sums["l"], sums["q"], sums["d"], score_scale=g, noise_scale=c)
        parts = [comp.kernel.evaluate_batch(cvk[s:s + 16384]).detach().to("cpu", torch.float64) for s in range(0, n, 16384)]
        v_kern = torch.cat(parts) / float(comp.kbt)
        gs = torch.tensor(float(comp.score_scale), dtype=torch.float64)
        cs = torch.tensor(float(comp.noise_scale), dtype=torch.float64)
        u_surr = -joint_tempering_log_weight_from_sum_tensors(sums["e"], sums["l"], sums["q"], sums["d"], score_scale=gs, noise_scale=cs)
        v = (v_kern + _mt_kbt(comp, u_surr)).numpy()
        u_kn[k] = logw.numpy() + scale[k] * v
        mine = rid == k
        own_logw[mine] = logw.numpy()[mine]
        own_v[mine] = v[mine]
    del comps
    return u_kn, own_logw, own_v, bias_names


def replay(cell_ckpt: Path, *, wanted: list[str], burnin: float, device: str, log: Callable[[str], None]) -> dict[str, Any]:
    """Everything that depends on the checkpoint only: weights per sample, per stop."""
    from scripts.progress_report.fes2d import _axes

    t0 = time.time()
    dump = json.loads((cell_ckpt / "all_replicas_cv_dump.json").read_text(encoding="utf-8"))
    rows = filter_replica_samples(dump.get("samples") or [])
    stored = [str(s) for s in (dump.get("stored_cv_names") or dump.get("dump_cvs") or [])]
    ix, iy, _cx, _cy = _axes(stored, wanted) if len(stored) >= 2 else (0, 1, "cv0", "cv1")
    ladder = {int(r["replica_idx"]): r for r in (dump.get("replica_ladder") or [])}
    n = len(rows)
    rid = np.fromiter((r.replica_idx for r in rows), dtype=np.int64, count=n)
    n_rungs = int(rid.max()) + 1
    if sorted(ladder) != list(range(n_rungs)):
        raise ValueError(f"ladder rungs {sorted(ladder)[:5]}.. do not cover samples 0..{n_rungs - 1}")
    cv_all = np.asarray([r.cv for r in rows], dtype=np.float64)
    keep = np.zeros(n, dtype=bool)
    keep[_post_burnin_indices(rows, burnin_fraction=burnin)] = True
    scale = np.array([float(ladder[k].get("bias_scale", 1.0) or 1.0) for k in range(n_rungs)])

    # SNIS REWEIGHT: the sampler's recorded bias (identical to the page's default at K = 0).
    lw_snis = reweight_log_weights_pooled(
        rows, kbt0=2.4943398, policy="opes_global", tempering_mode=dump.get("tempering_mode"),
        bias_scale_by_replica={k: float(scale[k]) for k in range(n_rungs)}, burnin_fraction=burnin,
    )
    log(f"    dump {n} samples, {n_rungs} rungs ({time.time() - t0:.0f}s)")

    # Replay every rung's own bias at every sample.
    t1 = time.time()
    u_kn, own_logw, own_v, bias_names = rung_reduced_potentials(
        cell_ckpt / "rank_000" / "state.pt", rows, cv_all, rid, ladder, scale, device=device,
    )
    log(f"    bias replay of {n_rungs} rungs on {device} ({time.time() - t1:.0f}s)")

    # SNIS STATE heights (composite_reference_log_weights): checkpointed bias, recorded log W if present.
    rec_lpw = np.array([np.nan if r.log_path_weight is None else float(r.log_path_weight) for r in rows])
    lpw = np.where(np.isfinite(rec_lpw), rec_lpw, own_logw)
    lh_snis = np.where(keep, scale[rid] * own_v + lpw, -np.inf)

    # MBAR per stop.
    t2 = time.time()
    stops = rung_stops(n_rungs)
    lw_mbar = np.full((len(stops), n), -np.inf, dtype=np.float64)
    mbar_info = []
    for si, kmax in enumerate(stops):
        sel = keep & (rid <= kmax)
        idx = np.nonzero(sel)[0]
        n_k = np.bincount(rid[idx], minlength=kmax + 1).astype(np.float64)
        u = u_kn[: kmax + 1][:, idx]
        if kmax == 0:
            lw = -u[0] - np.log(n_k[0])  # one state: SNIS against the base state
            lw = lw - np.logaddexp.reduce(lw)
            conv, gnorm = True, 0.0
        else:
            sol = solve_mbar_free_energies(u, n_k, backend="auto", device="auto")
            lw = mbar_log_weights(u, n_k, sol.free_energies, backend="auto", device="auto")
            conv, gnorm = bool(sol.converged), float(sol.gradient_norm)
        lw_mbar[si, idx] = lw
        mbar_info.append({"k": kmax, "ess": float(f"{_ess_over_n(lw):.3g}"), "converged": conv, "grad": float(f"{gnorm:.3g}")})
    log(f"    MBAR at {len(stops)} rung cuts ({time.time() - t2:.0f}s)")

    # Deposit kernel widths, aligned on samples by (step, rung, walker).
    sig = np.full((n, 2), np.nan)
    dep_path = cell_ckpt / "rank_000" / "deposit_journal.jsonl"
    if dep_path.is_file():
        key = {(int(r.mc_step), int(r.replica_idx), int(getattr(r, "walker_idx", 0) or 0)): i for i, r in enumerate(rows)}
        with dep_path.open(encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                i = key.get((int(d["mc_step"]), int(d["replica_idx"]), int(d.get("walker_idx") or 0)))
                if i is not None and d.get("sigma"):
                    sig[i] = d["sigma"][:2]
    plot_names = [stored[ix], stored[iy]] if len(stored) > max(ix, iy) else []
    sigma_in_plot_cvs = plot_names == bias_names[:2]
    return {
        "version": CACHE_VERSION, "ckpt": str(cell_ckpt), "round": int(max(r.mc_step for r in rows)),
        "n_rungs": n_rungs, "stops": np.array(stops), "rid": rid, "keep": keep,
        "cv": cv_all[:, [ix, iy]], "sigma": sig, "sigma_ok": bool(sigma_in_plot_cvs),
        "lw_snis": lw_snis, "lh_snis": lh_snis, "lw_mbar": lw_mbar,
        "mbar_info": json.dumps(mbar_info), "gammas": np.array([float(ladder[k].get("gamma", 1.0)) for k in range(n_rungs)]),
    }


def cached_replay(cell_dir: Path, cache_dir: Path, tag: str, *, wanted: list[str], burnin: float, device: str,
                  log: Callable[[str], None], refresh: bool, may_replay: bool = True) -> dict[str, Any] | None:
    latest = cell_dir / "checkpoints" / "LATEST"
    if not latest.is_file():
        return None
    ckpt = cell_dir / "checkpoints" / latest.read_text().strip()
    if not (ckpt / "rank_000" / "state.pt").is_file() or not (ckpt / "all_replicas_cv_dump.json").is_file():
        return None
    path = cache_dir / f"{tag}.npz"
    if path.is_file() and not refresh:
        z = dict(np.load(path, allow_pickle=False))
        if int(z.get("version", -1)) == CACHE_VERSION and str(z["ckpt"]) == str(ckpt) and float(z["burnin"]) == burnin \
                and str(z["wanted"]) == json.dumps(list(wanted)):
            return {k: (v.item() if v.ndim == 0 else v) for k, v in z.items()}
    if not may_replay:
        if path.is_file():  # an older checkpoint's replay is better than nothing until the new one lands
            z = dict(np.load(path, allow_pickle=False))
            return {k: (v.item() if v.ndim == 0 else v) for k, v in z.items()}
        return None
    log(f"  replay {tag} from {ckpt.name}")
    r = replay(ckpt, wanted=list(wanted), burnin=burnin, device=device, log=log)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, burnin=burnin, wanted=json.dumps(list(wanted)), **r)
    return r


# ---------------------------------------------------------------------------- surfaces
def _encode(f_xy: np.ndarray) -> str:
    """``f[x, y]`` -> zlib + base64 of uint8 rows (row = y, column = x)."""
    q = np.full(f_xy.shape, 255, dtype=np.uint8)
    ok = np.isfinite(f_xy) & (f_xy <= FCAP)
    q[ok] = np.rint(f_xy[ok] / QSTEP).astype(np.uint8)
    return base64.b64encode(zlib.compress(np.ascontiguousarray(q.T).tobytes(), 9)).decode("ascii")


def encode16(f_xy: np.ndarray) -> str:
    """``f[x, y]`` -> zlib + base64 of little-endian uint16 rows (row = y), uncapped; for the full-extent view."""
    q = np.full(f_xy.shape, 65535, dtype="<u2")
    ok = np.isfinite(f_xy)
    q[ok] = np.minimum(np.rint(f_xy[ok] / QSTEP16), 65534).astype("<u2")
    return base64.b64encode(zlib.compress(np.ascontiguousarray(q.T).tobytes(), 9)).decode("ascii")


def _to_f(h: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        f = -np.log(h / h.max()) if h.max() > 0 else np.full(h.shape, np.nan)
    f[~np.isfinite(f)] = np.nan
    return f


def _bin_mass(x: np.ndarray, s: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """``(N, nb)`` mass of each Gaussian kernel in each bin."""
    cdf = ndtr((edges[None, :] - x[:, None]) / s[:, None])
    return np.diff(cdf, axis=1)


def surfaces(r: dict[str, Any], view: dict[str, Any], nb: int, encode: Callable[[np.ndarray], str] = _encode) -> dict[str, Any]:
    ex = np.linspace(view["x"][0], view["x"][1], nb + 1)
    ey = np.linspace(view["y"][0], view["y"][1], nb + 1)
    cv, rid, stops = r["cv"], r["rid"], [int(k) for k in r["stops"]]
    sig = np.array(r["sigma"], dtype=np.float64)
    fill = np.array([(ex[1] - ex[0]) / 2, (ey[1] - ey[0]) / 2])
    bad = ~np.isfinite(sig) | (sig <= 0)
    if not r["sigma_ok"]:
        bad[:] = True
    sig = np.where(bad, fill[None, :], sig)
    mx = _bin_mass(cv[:, 0], sig[:, 0], ex)
    my = _bin_mass(cv[:, 1], sig[:, 1], ey)
    out = {e: [] for e in ESTIMATORS}
    ess = {e: [] for e in ESTIMATORS}
    inside = {e: [] for e in ESTIMATORS}
    for si, k in enumerate(stops):
        upto = rid <= k
        for est, lw in (("snis_rw", r["lw_snis"]), ("mbar_rw", r["lw_mbar"][si]), ("snis_st", r["lh_snis"]), ("mbar_st", r["lw_mbar"][si])):
            m = upto & np.isfinite(lw)
            if m.sum() < 50:
                out[est].append(None); ess[est].append(None); inside[est].append(None)
                continue
            w = np.exp(lw[m] - lw[m].max())
            if est.endswith("_rw"):
                h, _, _ = np.histogram2d(cv[m, 0], cv[m, 1], bins=[ex, ey], weights=w)
            else:
                h = (mx[m] * w[:, None]).T @ my[m]
            out[est].append(encode(_to_f(h)))
            ess[est].append(float(f"{float(w.sum() ** 2 / (w @ w) / w.size):.3g}"))
            inside[est].append(round(float(h.sum() / w.sum()), 4))
    return {"surf": out, "ess_at": ess, "inside": inside}


def cell_payload(r: dict[str, Any], view: dict[str, Any], nb: int, view_full: dict[str, Any] | None = None) -> dict[str, Any]:
    s = surfaces(r, view, nb)
    if view_full:
        sf = surfaces(r, view_full, nb, encode16)
        s["surf_full"], s["inside_full"] = sf["surf"], sf["inside"]
    n_rungs = int(r["n_rungs"])
    return {
        "round": int(r["round"]), "n_rungs": n_rungs, "stops": [int(k) for k in r["stops"]],
        "gammas": [round(float(g), 4) for g in r["gammas"]],
        "ess_snis_rw": _prefix_ess(r["lw_snis"], r["rid"], n_rungs),
        "ess_snis_st": _prefix_ess(r["lh_snis"], r["rid"], n_rungs),
        "n_by_k": [int(v) for v in np.bincount(r["rid"][r["keep"]], minlength=n_rungs).cumsum()],
        "mbar": json.loads(str(r["mbar_info"])),
        "sigma_ok": bool(r["sigma_ok"]),
        **s,
    }


def compute(repo_root: Path, run_set: Any, fes: dict[str, Any], cache_dir: Path, *,
            device: str = "cuda:0", refresh: bool = False, log: Callable[[str], None] = print) -> dict[str, Any]:
    """``{target: {method: payload}}`` for the composite cells of ``run_set`` that have a 2-D view.

    Burn-in is each campaign's own ``study.fes`` value, as on the default panels. Replays (new
    checkpoints) run under a lock in ``cache_dir``; a build that finds the lock taken uses the
    cached cells only and leaves the rest to the build holding it.
    """
    import fcntl

    from scripts.progress_report.fes2d import _campaign_cv_names, campaign_yaml_for, fes_spec_from_campaign

    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    cache_dir.mkdir(parents=True, exist_ok=True)
    lock = (cache_dir / ".replay.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        may_replay = True
    except OSError:
        may_replay = False
        log("  another build is replaying composite checkpoints; using cached cells only")
    result: dict[str, Any] = {}
    for target, entry in fes.items():
        view = (entry.get("views") or {}).get(run_set.key)
        if not view:
            continue
        for method in COMPOSITE:
            best = None
            for root in run_set.ablation_roots:
                cell = repo_root / root / target / method
                latest = cell / "checkpoints" / "LATEST"
                if latest.is_file() and (best is None or latest.stat().st_mtime > best[1]):
                    best = (cell, latest.stat().st_mtime)
            if best is None:
                continue
            cell = best[0]
            try:
                yaml_path = campaign_yaml_for(target, method)
                wanted = _campaign_cv_names(yaml_path)
                burnin = float(fes_spec_from_campaign(yaml_path).burnin)
                r = cached_replay(cell, cache_dir, f"{run_set.key}_{target}_{method}", wanted=wanted, burnin=burnin,
                                  device=device, log=log, refresh=refresh, may_replay=may_replay)
                if r is None:
                    continue
                result.setdefault(target, {})[method] = cell_payload(r, view, int(entry.get("nb", 88)),
                                                                     (entry.get("views_full") or {}).get(run_set.key))
                p = result[target][method]
                log(f"  {target:10s} {method:18s} R={p['round']} rungs={p['n_rungs']} ESS/N snis r0={p['ess_snis_rw'][0]} all={p['ess_snis_rw'][-1]} "
                    f"mbar all={p['mbar'][-1]['ess']}")
            except Exception as exc:  # noqa: BLE001 - one bad cell must not stop the page
                log(f"  skip composite variants {target}/{method}: {type(exc).__name__}: {exc}")
    lock.close()
    return result


# ---------------------------------------------------------------------------- check / CLI
def check_against_library(cell_dir: Path, n_sub: int = 600) -> None:
    """Compare the batched ``u_kn`` with ``build_reduced_potential_matrix`` on a subsample."""
    from tps_cofolding.evaluation.tps.mbar_states import build_reduced_potential_matrix
    from tps_cofolding.evaluation.tps.oneopes_fes import per_replica_composite_bias_kbt_fn

    ckpt = cell_dir / "checkpoints" / (cell_dir / "checkpoints" / "LATEST").read_text().strip()
    dump = json.loads((ckpt / "all_replicas_cv_dump.json").read_text(encoding="utf-8"))
    rows = filter_replica_samples(dump["samples"])
    rng = np.random.default_rng(0)
    sub = [rows[i] for i in sorted(rng.choice(len(rows), size=min(n_sub, len(rows)), replace=False))]
    comps = _load_composites(ckpt / "rank_000" / "state.pt", "cpu")
    ladder = dump["replica_ladder"]
    lib = build_reduced_potential_matrix(sub, ladder=ladder, per_replica_bias_kbt_fn=per_replica_composite_bias_kbt_fn(comps, sub))
    # batched, same rows
    lad = {int(r["replica_idx"]): r for r in ladder}
    sums = {k: torch.as_tensor(np.array([getattr(r, f) or 0.0 for r in sub], dtype=np.float64))
            for k, f in (("e", "path_eps_quadratic"), ("l", "path_score_linear"), ("q", "path_score_quadratic"), ("d", "path_noise_dof"))}
    cvk = torch.as_tensor(np.asarray([r.cv for r in sub], dtype=np.float64)[:, : comps[0].main_ndim])
    mine = np.empty_like(lib.u_kn)
    for k, rung in enumerate(lib.replica_of_state):
        comp = comps[rung]
        g = torch.tensor(float(lad[rung].get("gamma", 1.0)), dtype=torch.float64)
        c = torch.tensor(float(lad[rung].get("c", 1.0)), dtype=torch.float64)
        logw = joint_tempering_log_weight_from_sum_tensors(sums["e"], sums["l"], sums["q"], sums["d"], score_scale=g, noise_scale=c)
        u_surr = -joint_tempering_log_weight_from_sum_tensors(
            sums["e"], sums["l"], sums["q"], sums["d"],
            score_scale=torch.tensor(float(comp.score_scale), dtype=torch.float64),
            noise_scale=torch.tensor(float(comp.noise_scale), dtype=torch.float64))
        v = comp.kernel.evaluate_batch(cvk).detach().to("cpu", torch.float64) / float(comp.kbt) + _mt_kbt(comp, u_surr)
        mine[k] = logw.numpy() + float(lad[rung].get("bias_scale", 1.0) or 1.0) * v.numpy()
    d = np.abs(mine - lib.u_kn)
    print(f"u_kn check on {len(sub)} samples x {lib.u_kn.shape[0]} states: max |diff| = {d.max():.3e}, "
          f"max |u| = {np.abs(lib.u_kn).max():.3e}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cell", type=Path, help="composite cell directory (has checkpoints/LATEST)")
    ap.add_argument("--check", action="store_true", help="compare batched u_kn with the library on a subsample")
    ap.add_argument("--burnin", type=float, default=0.4)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/composite_fes_cache"))
    a = ap.parse_args()
    if a.check:
        check_against_library(a.cell)
        return
    r = cached_replay(a.cell, a.cache_dir, a.cell.parent.name + "_" + a.cell.name, wanted=[], burnin=a.burnin,
                      device=a.device, log=print, refresh=True)
    if r is None:
        print("no checkpoint")
        return
    lo, hi = np.nanpercentile(r["cv"], 0.5, axis=0), np.nanpercentile(r["cv"], 99.5, axis=0)
    p = cell_payload(r, {"x": [lo[0], hi[0]], "y": [lo[1], hi[1]]}, 88)
    print(json.dumps({k: v for k, v in p.items() if k not in ("surf",)}, default=str)[:3000])


if __name__ == "__main__":
    main()
