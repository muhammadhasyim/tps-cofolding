"""FKC-steered pCN: RN weights, geometric steer CV, and MH ratio."""

from __future__ import annotations

import random
from types import SimpleNamespace

import torch

import pytest

from tps_cofolding.evaluation.tps.pcn import PCNConfig
from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.loop import _splice_path, tps_step
from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
from tps_cofolding.evaluation.tps.replica_exchange import (
    ReplicaState,
    _pcn_steer_guide_fn,
    _pcn_steer_log_rn_delta_all,
    advance_oneopes_round,
    batched_suffix_for_replica,
    init_oneopes_state,
)
from tps_cofolding.evaluation.tps.opes_steer import make_opes_steer_guide_fn
from tps_cofolding.evaluation.tps.opes_steer_rn import (
    dedicated_steer_cv_names,
    default_steer_cv_names,
    make_steer_cv_fn,
    opes_steer_log_rn,
    validate_steer_cv_names,
)
from tps_cofolding.physics.bias.composite_kernel_expanded import CompositeOpesBias
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.tilt import OPESSteerTilt, log_rn_increment




def _terminal_x_cv(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 2:
        return x[0, 0].reshape(())
    return x[0, 0, 0].reshape(())


def _constant_grad_bias(grad_coords: torch.Tensor, *, kbt: float = 1.0) -> SimpleNamespace:
    def evaluate_with_grad(coords: torch.Tensor, cv_fn) -> tuple[torch.Tensor, torch.Tensor]:
        del cv_fn
        g = grad_coords.to(device=coords.device, dtype=coords.dtype)
        if g.ndim == coords.ndim - 1:
            g = g.expand_as(coords)
        elif g.shape != coords.shape:
            g = g.expand(coords.shape[0], *g.shape[1:]) if coords.ndim == 3 else g
        return coords.new_zeros(()), g

    return SimpleNamespace(evaluate_with_grad=evaluate_with_grad, kbt=kbt, n_kernels=1)


def _path(*, n_steps: int = 3, batch: int = 1, n_atoms: int = 2, seed: int = 0) -> TPSPath:
    torch.manual_seed(seed)
    sigmas = torch.linspace(1.0, 0.25, n_steps + 1)
    traj = torch.randn(n_steps + 1, batch, n_atoms, 3)
    step_eps = torch.randn(n_steps, batch, n_atoms, 3) * 0.1
    step_noise_var = sigmas[:-1] ** 2 - sigmas[1:] ** 2
    return TPSPath(
        trajectory=traj,
        sigmas=sigmas,
        step_eps=step_eps,
        step_noise_var=step_noise_var,
    )


def test_shoot_path_steer_rn_delta_is_seeded() -> None:
    """Pin ``_pcn_steer_log_rn_delta_all`` on the plain shoot path."""
    torch.manual_seed(17)
    old = _path(n_steps=3, seed=17)
    new = _path(n_steps=3, seed=18)
    bias = _constant_grad_bias(torch.ones(2, 3), kbt=1.0)
    replica = ReplicaState(
        config=ReplicaConfig(kbt=1.0, score_scale=1.0, noise_scale=1.0),
        path=old,
        explore_bias=bias,  # type: ignore[arg-type]
    )
    delta = _pcn_steer_log_rn_delta_all(
        replicas=[replica],
        candidates=[new],
        shooting_biases=[bias],  # type: ignore[list-item]
        cv_fn=_terminal_x_cv,
        steer_cv_fn=None,
        lambda_t=1.0,
        shoot_index=1,
        device=torch.device("cpu"),
    )
    assert delta.shape == (1,)
    assert torch.isfinite(delta).all()
    # Re-run with the same tensors: the functional is deterministic.
    again = _pcn_steer_log_rn_delta_all(
        replicas=[replica],
        candidates=[new],
        shooting_biases=[bias],  # type: ignore[list-item]
        cv_fn=_terminal_x_cv,
        steer_cv_fn=None,
        lambda_t=1.0,
        shoot_index=1,
        device=torch.device("cpu"),
    )
    assert torch.allclose(delta, again)


def test_lambda_zero_gives_zero_steer_rn() -> None:
    path = _path()
    bias = _constant_grad_bias(torch.ones(2, 3))
    got = opes_steer_log_rn(
        path,
        bias,
        steer_cv_fn=lambda x: x.mean(dim=-2),
        lambda_t=0.0,
        shoot_index=0,
        noise_scale=1.0,
    )
    assert float(got) == 0.0


def test_zero_grad_gives_zero_steer_rn() -> None:
    path = _path()
    bias = _constant_grad_bias(torch.zeros(2, 3))
    got = opes_steer_log_rn(
        path,
        bias,
        steer_cv_fn=lambda x: x.mean(dim=-2),
        lambda_t=1.0,
        shoot_index=0,
        noise_scale=1.0,
    )
    assert float(got) == 0.0


def test_opes_steer_log_rn_matches_log_rn_increment() -> None:
    path = _path(n_steps=3, seed=3)
    grad_coords = torch.ones(2, 3) * 0.2
    kbt = 2.0
    lam = 0.5
    bias = _constant_grad_bias(grad_coords, kbt=kbt)
    cv_fn = lambda x: x.reshape(-1)[:2]
    got = opes_steer_log_rn(
        path,
        bias,
        steer_cv_fn=cv_fn,
        lambda_t=lam,
        shoot_index=0,
        noise_scale=1.0,
    )
    brute = path.trajectory.new_zeros((1,))
    grad_b = -grad_coords / kbt
    for j in range(path.n_steps):
        h_j = float(path.sigmas[j] ** 2 - path.sigmas[j + 1] ** 2)
        a = OPESSteerTilt(grad_b=grad_b.unsqueeze(0), lambda_t=lam).drift_shift(
            x=path.trajectory[j],
            mu_base=path.trajectory[j],
            score=torch.zeros_like(path.trajectory[j]),
            h=h_j,
            sigma=float(path.sigmas[j]),
            step_index=j,
            n_steps=path.n_steps,
        )
        brute = brute + log_rn_increment(a, path.step_eps[j], h_j)
    assert float(got) == pytest.approx(float(brute), rel=1e-5, abs=1e-5)


def test_opes_steer_log_rn_suffix_starts_at_shoot_index() -> None:
    path = _path(n_steps=4, seed=4)
    bias = _constant_grad_bias(torch.ones(2, 3) * 0.3)
    full = opes_steer_log_rn(
        path, bias, lambda x: x.mean(dim=-2), lambda_t=1.0, shoot_index=0, noise_scale=1.0,
    )
    suffix = opes_steer_log_rn(
        path, bias, lambda x: x.mean(dim=-2), lambda_t=1.0, shoot_index=2, noise_scale=1.0,
    )
    assert abs(float(full)) > abs(float(suffix))


def test_steer_rn_difference_antisymmetric_under_path_swap() -> None:
    old = _path(seed=1)
    new = _path(seed=2)
    bias = _constant_grad_bias(torch.ones(2, 3) * 0.15)
    cv = lambda x: x.mean(dim=-2)
    d_fwd = opes_steer_log_rn(
        new, bias, cv, lambda_t=0.8, shoot_index=0, noise_scale=1.0,
    ) - opes_steer_log_rn(
        old, bias, cv, lambda_t=0.8, shoot_index=0, noise_scale=1.0,
    )
    d_rev = opes_steer_log_rn(
        old, bias, cv, lambda_t=0.8, shoot_index=0, noise_scale=1.0,
    ) - opes_steer_log_rn(
        new, bias, cv, lambda_t=0.8, shoot_index=0, noise_scale=1.0,
    )
    assert float(d_fwd + d_rev) == pytest.approx(0.0, abs=1e-6)


def test_guide_fn_scales_shift_by_step_variance_not_one() -> None:
    sigmas = torch.tensor([1.0, 0.5, 0.25])
    grad_coords = torch.ones(1, 2, 3) * 0.4
    bias = _constant_grad_bias(grad_coords, kbt=1.0)
    guide = make_opes_steer_guide_fn(
        bias,
        cv_fn=lambda x: x.mean(dim=-2),
        lambda_t=2.0,
        sigmas=sigmas,
        noise_scale=1.0,
    )
    assert guide is not None
    x = torch.zeros(1, 2, 3)
    shift0 = guide(x, 0)
    h0 = float(sigmas[0] ** 2 - sigmas[1] ** 2)
    grad_b = -grad_coords
    expected = OPESSteerTilt(grad_b=grad_b, lambda_t=2.0).drift_shift(
        x=x,
        mu_base=x,
        score=torch.zeros_like(x),
        h=h0,
        sigma=float(sigmas[0]),
        step_index=0,
        n_steps=2,
    )
    assert torch.allclose(shift0, expected, atol=1e-5, rtol=1e-5)
    assert not torch.allclose(shift0, expected * (1.0 / h0), atol=1e-4)


def test_guide_fn_lambda_nonpositive_returns_none() -> None:
    bias = _constant_grad_bias(torch.ones(2, 3))
    assert make_opes_steer_guide_fn(bias, lambda x: x, lambda_t=0.0) is None


def _opes_with_kernels(*, ndim: int = 3) -> TorchOPESBias:
    bias = TorchOPESBias(
        ndim=ndim,
        kbt=1.0,
        barrier=5.0,
        biasfactor=10.0,
        fixed_sigma=0.4,
        device="cpu",
        pace=1,
    )
    for i in range(5):
        center = torch.zeros(ndim, dtype=torch.float64)
        center[0] = 0.15 * i
        bias._add_kernel(center, torch.full((ndim,), 0.4, dtype=torch.float64), 1.0)
    bias._sync_has_kernels()
    assert bias.n_kernels > 0
    return bias


def _xyz_mean_cv(coords: torch.Tensor) -> torch.Tensor:
    """3-D CV: per-frame mean xyz. Accepts ``(M, 3)`` or ``(B, M, 3)``."""
    if coords.ndim == 2:
        return coords.mean(dim=0)
    return coords.mean(dim=1)


def test_evaluate_with_grad_accepts_batched_coords() -> None:
    bias = _opes_with_kernels()
    torch.manual_seed(0)
    batch = torch.randn(8, 4, 3, dtype=torch.float64)
    v_batch, g_batch = bias.evaluate_with_grad(batch, _xyz_mean_cv)
    assert tuple(v_batch.shape) == (8,)
    assert tuple(g_batch.shape) == (8, 4, 3)
    v_rows = []
    g_rows = []
    for i in range(8):
        v_i, g_i = bias.evaluate_with_grad(batch[i], _xyz_mean_cv)
        v_rows.append(v_i)
        g_rows.append(g_i)
    assert torch.allclose(v_batch, torch.stack(v_rows), atol=1e-8, rtol=1e-6)
    assert torch.allclose(g_batch, torch.stack(g_rows), atol=1e-8, rtol=1e-6)


def test_steer_guide_fn_batched_after_kernels() -> None:
    bias = _opes_with_kernels()
    sigmas = torch.linspace(1.0, 0.25, 3)
    guide = make_opes_steer_guide_fn(
        bias,
        cv_fn=_xyz_mean_cv,
        lambda_t=1.0,
        sigmas=sigmas,
        noise_scale=1.0,
    )
    assert guide is not None
    torch.manual_seed(1)
    x = torch.randn(6, 3, 3, dtype=torch.float64)
    shift = guide(x, 0)
    assert tuple(shift.shape) == (6, 3, 3)
    rows = torch.stack([guide(x[i], 0) for i in range(6)], dim=0)
    assert torch.allclose(shift, rows, atol=1e-7, rtol=1e-6)


def test_opes_steer_log_rn_batched_matches_rows() -> None:
    bias = _opes_with_kernels()
    path = _path(n_steps=3, batch=5, n_atoms=3, seed=4)
    got = opes_steer_log_rn(
        path,
        bias,
        steer_cv_fn=_xyz_mean_cv,
        lambda_t=1.0,
        shoot_index=0,
        noise_scale=1.0,
    )
    assert tuple(got.shape) == (5,)
    rows = []
    for i in range(5):
        row = TPSPath(
            trajectory=path.trajectory[:, i : i + 1],
            sigmas=path.sigmas,
            step_eps=path.step_eps[:, i : i + 1] if path.step_eps is not None else None,
            step_noise_var=path.step_noise_var,
        )
        rows.append(
            opes_steer_log_rn(
                row,
                bias,
                steer_cv_fn=_xyz_mean_cv,
                lambda_t=1.0,
                shoot_index=0,
                noise_scale=1.0,
            )
        )
    assert torch.allclose(got, torch.stack([r.reshape(()) for r in rows]), atol=1e-7, rtol=1e-6)


def _geom_cv(coords: torch.Tensor) -> torch.Tensor:
    """Two geometric CVs: mean x and mean y."""
    if coords.ndim == 2:
        return torch.stack([coords[:, 0].mean(), coords[:, 1].mean()])
    return torch.stack([coords[:, :, 0].mean(dim=-1), coords[:, :, 1].mean(dim=-1)], dim=-1)


def test_steer_cv_fn_is_3d_with_frozen_plddt_tail() -> None:
    frozen = torch.tensor(42.0)
    cv = make_steer_cv_fn(_geom_cv, frozen)
    coords = torch.zeros(4, 3)
    coords[:, 0] = 1.0
    coords[:, 1] = 2.0
    out = cv(coords)
    assert tuple(out.shape) == (3,)
    assert float(out[0]) == pytest.approx(1.0)
    assert float(out[1]) == pytest.approx(2.0)
    assert float(out[2]) == pytest.approx(42.0)


def test_steer_cv_fn_frozen_tail_has_no_grad() -> None:
    confidence_calls = {"n": 0}

    def geom_with_spy(coords: torch.Tensor) -> torch.Tensor:
        return _geom_cv(coords)

    def confidence_module(_coords: torch.Tensor) -> torch.Tensor:
        confidence_calls["n"] += 1
        return torch.tensor(99.0)

    del confidence_module
    cv = make_steer_cv_fn(geom_with_spy, torch.tensor(7.5))
    coords = torch.zeros(3, 3, requires_grad=True)
    with torch.no_grad():
        coords[:, 0] = 1.5
    s = cv(coords)
    dummy_v = s[0] ** 2
    (grad,) = torch.autograd.grad(dummy_v, coords)
    tail_grad = torch.autograd.grad(s[2], coords, allow_unused=True)[0]
    assert confidence_calls["n"] == 0
    assert float(s[2].detach()) == pytest.approx(7.5)
    assert tail_grad is None or torch.allclose(tail_grad, torch.zeros_like(coords))
    assert torch.isfinite(grad).all()
    assert grad.abs().sum() > 0


def test_validate_steer_cv_names_rejects_pocket_plddt() -> None:
    validate_steer_cv_names(["ligand_pocket_dist", "ligand_contacts"])
    with pytest.raises(ValueError, match="pocket_plddt"):
        validate_steer_cv_names(["ligand_pocket_dist", "pocket_plddt"])


def test_default_steer_cv_names_drops_pocket_plddt() -> None:
    assert default_steer_cv_names(
        ["ligand_pocket_dist", "ligand_contacts", "pocket_plddt"],
    ) == ("ligand_pocket_dist", "ligand_contacts")


def test_dedicated_steer_cv_names_even_when_matching_bias() -> None:
    """Dump-extended ``cv_fn`` is never a valid steer CV, even if names match."""
    names = dedicated_steer_cv_names(
        opes_steer_lambda=1.0,
        steer_cv_names=("ligand_pocket_dist", "ligand_contacts"),
        bias_cv_names=("ligand_pocket_dist", "ligand_contacts"),
    )
    assert names == ("ligand_pocket_dist", "ligand_contacts")


def test_dedicated_steer_cv_names_none_when_lambda_zero() -> None:
    assert (
        dedicated_steer_cv_names(
            opes_steer_lambda=0.0,
            steer_cv_names=("ligand_pocket_dist",),
            bias_cv_names=("ligand_pocket_dist",),
        )
        is None
    )


def test_make_steer_cv_fn_skips_pad_when_target_ndim_matches() -> None:
    frozen = torch.tensor(42.0)
    cv = make_steer_cv_fn(_geom_cv, frozen, target_ndim=2)
    coords = torch.zeros(4, 3)
    coords[:, 0] = 1.0
    coords[:, 1] = 2.0
    out = cv(coords)
    assert tuple(out.shape) == (2,)
    assert float(out[0]) == pytest.approx(1.0)
    assert float(out[1]) == pytest.approx(2.0)


def _dump_extended_cv(coords: torch.Tensor) -> torch.Tensor:
    """6-D dump CV: 2 geom + 4 extras (matches the MEK1 dump list)."""
    geom = _geom_cv(coords)
    extra_shape = (4,) if geom.ndim == 1 else (*geom.shape[:-1], 4)
    extra = geom.new_zeros(extra_shape)
    extra[..., 0] = 3.0
    return torch.cat([geom, extra], dim=-1)


def test_pcn_guide_2d_steer_does_not_feed_dump_cv_to_2d_opes() -> None:
    """Production crash: 2-D OPES + 6-D dump ``cv_fn`` after first kernels."""
    bias = _opes_with_kernels(ndim=2)
    sigmas = torch.linspace(1.0, 0.25, 3)
    path = _path(n_steps=2, batch=1, n_atoms=3, seed=5)
    replicas = [
        ReplicaState(
            config=ReplicaConfig(kbt=1.0, score_scale=1.0, noise_scale=1.0),
            path=path,
            cv_committed=torch.tensor([1.0, 2.0]),
            explore_bias=bias,
        )
        for _ in range(4)
    ]
    guide = _pcn_steer_guide_fn(
        replicas,
        [bias] * 4,
        cv_fn=_dump_extended_cv,
        steer_cv_fn=_geom_cv,
        lambda_t=1.0,
        sigmas=sigmas,
    )
    assert guide is not None
    torch.manual_seed(2)
    x = torch.randn(4, 3, 3, dtype=torch.float64)
    shift = guide(x, 0)
    assert tuple(shift.shape) == (4, 3, 3)
    assert torch.isfinite(shift).all()


class _LinearSteerBias:
    kbt = 1.0
    n_kernels = 1
    update_calls = 0

    def evaluate(self, cv: torch.Tensor) -> torch.Tensor:
        return 2.0 * cv.reshape(-1)[0]

    def compute_acceptance_factor(self, cv_old, cv_new, **_kwargs) -> torch.Tensor:
        dV = self.evaluate(cv_new) - self.evaluate(cv_old)
        return torch.exp(-dV / self.kbt)

    def evaluate_with_grad(self, coords: torch.Tensor, cv_fn):
        x = coords.detach().requires_grad_(True)
        cv = cv_fn(x)
        V = self.evaluate(cv)
        if not V.requires_grad:
            return V.detach(), torch.zeros_like(coords)
        grad = torch.autograd.grad(V, x, allow_unused=True)[0]
        if grad is None:
            grad = torch.zeros_like(x)
        return V.detach(), grad.detach()

    def update(self, *_args, **_kwargs) -> None:
        self.update_calls += 1


class _LoopFakeKernel:
    n_steps: int = 4

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    def generate_path(self, *, batch_size: int = 1, **_kwargs) -> TPSPath:
        L = self.n_steps
        base = torch.linspace(10.0, 0.1, L + 1).view(L + 1, 1, 1, 1)
        traj = base.expand(L + 1, batch_size, 2, 3).clone()
        traj[-1, :, 0, 0] = 1.0
        sigmas = torch.linspace(10.0, 0.1, L + 1)
        return TPSPath(
            trajectory=traj,
            sigmas=sigmas,
            step_eps=torch.randn(L, batch_size, 2, 3),
            step_noise_var=torch.linspace(0.2, 0.01, L),
        )

    def generate_suffix(
        self,
        x_k: torch.Tensor,
        start_step: int,
        *,
        step_eps_override: list[torch.Tensor] | None = None,
        guide_fn: object | None = None,
        **_kwargs,
    ) -> TPSPath:
        del guide_fn
        L = self.n_steps
        n_suffix = L - start_step
        frames = [x_k.unsqueeze(0)]
        eps_rows: list[torch.Tensor] = []
        for j in range(n_suffix):
            frame = x_k.clone()
            if step_eps_override is not None:
                eps = step_eps_override[j]
                eps_rows.append(eps)
                frame = frame + eps.sum(dim=(-2, -1), keepdim=True) * 0.01
            frame[..., 0, 0] = float(start_step + j + 1)
            frames.append(frame.unsqueeze(0))
        traj = torch.cat(frames, dim=0)
        sigmas = torch.linspace(5.0, 0.1, n_suffix + 1)
        step_eps = (
            torch.stack(eps_rows, dim=0)
            if eps_rows
            else torch.zeros(n_suffix, x_k.shape[0], x_k.shape[1], 3)
        )
        step_noise_var = torch.linspace(0.15, 0.01, n_suffix)
        return TPSPath(
            trajectory=traj,
            sigmas=sigmas,
            step_eps=step_eps,
            step_noise_var=step_noise_var,
        )


class _RecordingKernel(_LoopFakeKernel):
    def __init__(self) -> None:
        self.last_guide_fn = None
        self.last_suffix: TPSPath | None = None

    def generate_suffix(self, x_k, start_step, **kwargs):
        self.last_guide_fn = kwargs.get("guide_fn")
        suffix = super().generate_suffix(x_k, start_step, **kwargs)
        self.last_suffix = suffix
        return suffix


def test_tps_step_log_ratio_includes_steer_rn() -> None:
    kernel = _RecordingKernel()
    init = kernel.generate_path(batch_size=1)
    bias = _LinearSteerBias()
    k = 1
    _, _accepted, log_ratio, _cv = tps_step(
        kernel,
        init,
        bias,
        _terminal_x_cv,
        shoot_index=k,
        pcn=True,
        mc_step=1,
        rng=random.Random(0),
        opes_steer_lambda=1.0,
    )
    assert kernel.last_guide_fn is not None
    assert kernel.last_suffix is not None
    candidate = _splice_path(init, kernel.last_suffix, k)
    lam_new = opes_steer_log_rn(
        candidate, bias, _terminal_x_cv, lambda_t=1.0, shoot_index=k, noise_scale=1.0,
    )
    lam_old = opes_steer_log_rn(
        init, bias, _terminal_x_cv, lambda_t=1.0, shoot_index=k, noise_scale=1.0,
    )
    cv_old = _terminal_x_cv(init.terminal)
    cv_new = _terminal_x_cv(candidate.terminal)
    bias_only = float(torch.log(bias.compute_acceptance_factor(cv_old, cv_new)))
    expected = bias_only + float(lam_new - lam_old)
    assert log_ratio == pytest.approx(expected, rel=1e-4, abs=1e-4)
    assert log_ratio != pytest.approx(bias_only, abs=1e-5)
    assert bias.update_calls == 1


def _steered_pcn_state(n_replicas: int = 4):
    kernel = _RecordingKernel()
    kernel.n_steps = 4
    biases = tuple(_LinearSteerBias() for _ in range(n_replicas))
    state = init_oneopes_state(
        kernel,
        _terminal_x_cv,
        tuple(ReplicaConfig(kbt=1.0, score_scale=1.0) for _ in range(n_replicas)),
        explore_biases=biases,
    )
    return kernel, state


def test_batched_pcn_lambda_zero_has_no_guide_fn() -> None:
    kernel, state = _steered_pcn_state(4)
    suffix_kwargs: list[dict] = []
    real = kernel.generate_suffix

    def _spy(x_k, start_step, **kwargs):
        suffix_kwargs.append(dict(kwargs))
        return real(x_k, start_step, **kwargs)

    kernel.generate_suffix = _spy  # type: ignore[method-assign]
    advance_oneopes_round(
        state,
        mc_step=1,
        kernel=kernel,
        cv_fn=_terminal_x_cv,
        exchange_interval=0,
        move_schedule="composed",
        pcn_prob=1.0,
        pcn_config=PCNConfig(rho=0.8),
        rng=random.Random(3),
        collect_replica0_interval=1,
        opes_steer_lambda=0.0,
    )
    assert len(suffix_kwargs) == 1
    assert suffix_kwargs[0].get("guide_fn") is None
    assert state.progress.n_shoot == 4


def test_batched_pcn_passes_guide_fn_without_disabling_batch() -> None:
    kernel, state = _steered_pcn_state(4)
    suffix_kwargs: list[dict] = []
    real = kernel.generate_suffix

    def _spy(x_k, start_step, **kwargs):
        suffix_kwargs.append({"batch": int(x_k.shape[0]), **kwargs})
        return real(x_k, start_step, **kwargs)

    kernel.generate_suffix = _spy  # type: ignore[method-assign]
    advance_oneopes_round(
        state,
        mc_step=1,
        kernel=kernel,
        cv_fn=_terminal_x_cv,
        exchange_interval=0,
        move_schedule="composed",
        pcn_prob=1.0,
        pcn_config=PCNConfig(rho=0.8),
        rng=random.Random(3),
        collect_replica0_interval=1,
        opes_steer_lambda=1.0,
    )
    assert len(suffix_kwargs) == 1
    assert suffix_kwargs[0]["batch"] == 4
    assert suffix_kwargs[0].get("guide_fn") is not None
    assert state.progress.n_local_rounds == 1
    assert state.progress.n_shoot == 4


def test_batched_pcn_accept_includes_steer_rn() -> None:
    kernel, state = _steered_pcn_state(4)
    init_paths = [rep.path for rep in state.replicas]
    biases = [rep.explore_bias for rep in state.replicas]
    captured: dict[str, object] = {}
    real = kernel.generate_suffix

    def _spy(x_k, start_step, **kwargs):
        out = real(x_k, start_step, **kwargs)
        captured["start_step"] = int(start_step)
        captured["suffix"] = out
        return out

    kernel.generate_suffix = _spy  # type: ignore[method-assign]
    advance_oneopes_round(
        state,
        mc_step=1,
        kernel=kernel,
        cv_fn=_terminal_x_cv,
        exchange_interval=0,
        move_schedule="composed",
        pcn_prob=1.0,
        pcn_config=PCNConfig(rho=0.8),
        rng=random.Random(3),
        collect_replica0_interval=1,
        opes_steer_lambda=1.0,
    )
    k = int(captured["start_step"])
    suffix = captured["suffix"]
    assert isinstance(suffix, TPSPath)
    expected: list[float] = []
    bias_only_list: list[float] = []
    for r_idx, (old_path, bias) in enumerate(zip(init_paths, biases, strict=True)):
        cand = _splice_path(old_path, batched_suffix_for_replica(suffix, r_idx), k)
        lam_new = opes_steer_log_rn(
            cand, bias, _terminal_x_cv, lambda_t=1.0, shoot_index=k, noise_scale=1.0,
        )
        lam_old = opes_steer_log_rn(
            old_path, bias, _terminal_x_cv, lambda_t=1.0, shoot_index=k, noise_scale=1.0,
        )
        cv_old = _terminal_x_cv(old_path.terminal)
        cv_new = _terminal_x_cv(cand.terminal)
        bias_only = float(torch.log(bias.compute_acceptance_factor(cv_old, cv_new)))
        bias_only_list.append(bias_only)
        expected.append(bias_only + float(lam_new - lam_old))
    events = [e for e in (state.event_stats or []) if e.get("move") == "pcn"]
    got = [float(e["log_ratio"]) for e in events]
    assert got == pytest.approx(expected, rel=1e-4, abs=1e-4)
    assert got != pytest.approx(bias_only_list, abs=1e-5)


def test_batched_shoot_passes_guide_fn() -> None:
    kernel, state = _steered_pcn_state(4)
    suffix_kwargs: list[dict] = []
    real = kernel.generate_suffix

    def _spy(x_k, start_step, **kwargs):
        suffix_kwargs.append({"batch": int(x_k.shape[0]), **kwargs})
        return real(x_k, start_step, **kwargs)

    kernel.generate_suffix = _spy  # type: ignore[method-assign]
    advance_oneopes_round(
        state,
        mc_step=1,
        kernel=kernel,
        cv_fn=_terminal_x_cv,
        exchange_interval=0,
        move_schedule="composed",
        pcn_prob=0.0,
        rng=random.Random(3),
        collect_replica0_interval=1,
        opes_steer_lambda=1.0,
    )
    assert len(suffix_kwargs) == 1
    assert suffix_kwargs[0]["batch"] == 4
    assert suffix_kwargs[0].get("guide_fn") is not None
    assert state.progress.n_shoot == 4


def test_batched_shoot_lambda_zero_has_no_guide_fn() -> None:
    kernel, state = _steered_pcn_state(4)
    suffix_kwargs: list[dict] = []
    real = kernel.generate_suffix

    def _spy(x_k, start_step, **kwargs):
        suffix_kwargs.append(dict(kwargs))
        return real(x_k, start_step, **kwargs)

    kernel.generate_suffix = _spy  # type: ignore[method-assign]
    advance_oneopes_round(
        state,
        mc_step=1,
        kernel=kernel,
        cv_fn=_terminal_x_cv,
        exchange_interval=0,
        move_schedule="composed",
        pcn_prob=0.0,
        rng=random.Random(3),
        collect_replica0_interval=1,
        opes_steer_lambda=0.0,
    )
    assert len(suffix_kwargs) == 1
    assert suffix_kwargs[0].get("guide_fn") is None


def test_pcn_steer_guide_resolves_composite_kernel() -> None:
    kernel_bias = _opes_with_kernels(ndim=2)
    composite = CompositeOpesBias(
        kernel=kernel_bias,
        multithermal=None,
        cv_names=("x", "y"),
        score_scale=1.0,
        noise_scale=1.0,
    )
    path = _path(n_steps=2, batch=1, n_atoms=3, seed=6)
    replicas = [
        ReplicaState(
            config=ReplicaConfig(kbt=1.0, score_scale=1.0, noise_scale=1.0),
            path=path,
            cv_committed=torch.tensor([0.1, 0.2]),
            explore_bias=composite,
        )
        for _ in range(2)
    ]
    guide = _pcn_steer_guide_fn(
        replicas,
        [composite, composite],
        cv_fn=_geom_cv,
        steer_cv_fn=_geom_cv,
        lambda_t=1.0,
        sigmas=path.sigmas,
    )
    assert guide is not None
    torch.manual_seed(0)
    x = torch.randn(2, 3, 3, dtype=torch.float64)
    shift = guide(x, 0)
    assert tuple(shift.shape) == (2, 3, 3)
    assert torch.isfinite(shift).all()
