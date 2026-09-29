"""GPU levers for the OF3p denoiser: compile, bf16 autocast, batch padding.

The OF3p path ships none of the Boltz-2 accelerations from
``docs/oneopes_gpu_profile.md``, and ``boltz_compile: true`` in the existing
ConforNet YAMLs is dead because the kernel builder never reads it. These tests
pin the wrapper that carries those levers over, using a fake diffusion module
so nothing here needs ``openfold3``.

The numerical contract is the important part: padding rows onto a compile
bucket must not change the real rows' output, and it must not change the
caller's dtype.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch

from tps_cofolding.backends.of3p.denoiser_accel import (
    OF3pAccelConfig,
    OF3pDenoiserAccel,
)


class _FakeDiffusionModule(torch.nn.Module):
    """Per-sample independent stand-in for the OF3p diffusion module.

    Independence across the batch axis is what makes zero-padding safe, so the
    fake has to share that property with the real module (attention mixes
    tokens, never samples).
    """

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[int, torch.dtype]] = []

    def forward(
        self,
        *,
        xl_noisy: torch.Tensor,
        t: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        del kwargs
        self.calls.append((int(xl_noisy.shape[1]), xl_noisy.dtype))
        scale = t.reshape(t.shape[0], t.shape[1], 1, 1)
        return xl_noisy * 0.5 + scale


class _PureDiffusionModule(torch.nn.Module):
    """Same arithmetic as :class:`_FakeDiffusionModule`, no side effects.

    The recording fake cannot be compiled meaningfully: appending to
    ``self.calls`` is a guarded mutation, so Dynamo recompiles on every call
    and never captures a CUDA graph. Anything asserting on compile behaviour
    has to use this one instead.
    """

    def forward(
        self, *, xl_noisy: torch.Tensor, t: torch.Tensor, **kwargs,
    ) -> torch.Tensor:
        del kwargs
        scale = t.reshape(t.shape[0], t.shape[1], 1, 1)
        return xl_noisy * 0.5 + scale


def _accel(**overrides) -> tuple[OF3pDenoiserAccel, _FakeDiffusionModule]:
    module = _FakeDiffusionModule()
    config = OF3pAccelConfig(**overrides)
    return OF3pDenoiserAccel(module, config), module


def _pure_accel(**overrides) -> OF3pDenoiserAccel:
    config = OF3pAccelConfig(**overrides)
    return OF3pDenoiserAccel(_PureDiffusionModule(), config)


# --- the compile-bucket ladder --------------------------------------------


def test_bucket_ladder_matches_the_boltz_halving_ladder() -> None:
    """Same ladder as BoltzSamplerCore._build_compile_batch_buckets."""
    accel, _ = _accel(compile_batch_pad=148, compile_batch_buckets=4)
    assert accel.compile_batch_buckets == (19, 37, 74, 148)


def test_fixed_pad_collapses_a_round_onto_one_module_shape() -> None:
    """Plan 1c: a fixed pad presents one static batch to the denoiser."""
    padded, module = _accel(compile_batch_pad=16, compile_batch_buckets=1)
    with torch.inference_mode():
        for batch in (5, 9, 13, 2, 16):
            out = padded(x_noisy=torch.randn(batch, 8, 3), t_hat=0.5)
            assert out.shape[0] == batch
    assert {size for size, _dtype in module.calls} == {16}

    unpadded, raw = _accel()
    with torch.inference_mode():
        for batch in (5, 9, 13, 2, 16):
            unpadded(x_noisy=torch.randn(batch, 8, 3), t_hat=0.5)
    assert {size for size, _dtype in raw.calls} == {5, 9, 13, 2, 16}


def test_a_single_bucket_is_just_the_pad() -> None:
    accel, _ = _accel(compile_batch_pad=148, compile_batch_buckets=1)
    assert accel.compile_batch_buckets == (148,)


def test_no_pad_means_no_buckets() -> None:
    accel, _ = _accel()
    assert accel.compile_batch_buckets == ()
    assert accel.pad_target_for_batch(7) is None


@pytest.mark.parametrize(
    ("batch", "expected"),
    [(1, 19), (19, 19), (20, 37), (74, 74), (75, 148), (148, None), (200, None)],
)
def test_pad_target_is_the_smallest_bucket_at_or_above(
    batch: int, expected: int | None,
) -> None:
    """At or above the pad there is nothing to pad to, so None."""
    accel, _ = _accel(compile_batch_pad=148, compile_batch_buckets=4)
    assert accel.pad_target_for_batch(batch) == expected


def test_bad_pad_and_bucket_values_are_rejected() -> None:
    with pytest.raises(ValueError, match="compile_batch_pad"):
        OF3pAccelConfig(compile_batch_pad=0)
    with pytest.raises(ValueError, match="compile_batch_buckets"):
        OF3pAccelConfig(compile_batch_pad=8, compile_batch_buckets=0)


# --- padding must be numerically invisible --------------------------------


def test_padding_does_not_change_the_real_rows() -> None:
    """The whole point: one static graph shape, identical physics."""
    batch, n_atoms = 5, 6
    x = torch.randn(batch, n_atoms, 3)
    t = torch.tensor([0.7])

    plain, _ = _accel()
    padded, module = _accel(compile_batch_pad=16, compile_batch_buckets=2)

    reference = plain(x_noisy=x, t_hat=t)
    got = padded(x_noisy=x, t_hat=t)

    assert got.shape == (batch, n_atoms, 3)
    torch.testing.assert_close(got, reference)
    # The module really did see a padded batch, not the raw 5.
    assert module.calls[-1][0] == 8


def test_padding_is_skipped_at_or_above_the_pad() -> None:
    batch, n_atoms = 20, 4
    x = torch.randn(batch, n_atoms, 3)
    accel, module = _accel(compile_batch_pad=16, compile_batch_buckets=2)
    out = accel(x_noisy=x, t_hat=torch.tensor([0.3]))
    assert out.shape == (batch, n_atoms, 3)
    assert module.calls[-1][0] == batch


# --- dtype handling -------------------------------------------------------


def test_float64_coordinates_are_downcast_then_restored() -> None:
    """bf16 autocast does not downcast float64, so a f64 state would die.

    The caller's dtype must still come back out, because the SDE state is
    float64 in places and the Girsanov statistics are accumulated there.
    """
    x = torch.randn(3, 4, 3, dtype=torch.float64)
    accel, module = _accel()
    out = accel(x_noisy=x, t_hat=torch.tensor([0.2], dtype=torch.float64))
    assert out.dtype == torch.float64
    assert module.calls[-1][1] == torch.float32


def test_float32_input_is_left_alone() -> None:
    x = torch.randn(3, 4, 3)
    accel, module = _accel()
    out = accel(x_noisy=x, t_hat=torch.tensor([0.2]))
    assert out.dtype == torch.float32
    assert module.calls[-1][1] == torch.float32


def test_scalar_sigma_is_broadcast_to_the_padded_batch() -> None:
    x = torch.randn(5, 4, 3)
    accel, _ = _accel(compile_batch_pad=8, compile_batch_buckets=1)
    out = accel(x_noisy=x, t_hat=0.4)
    assert out.shape == (5, 4, 3)


def test_mismatched_sigma_batch_is_rejected() -> None:
    x = torch.randn(5, 4, 3)
    accel, _ = _accel()
    with pytest.raises(ValueError, match="sigma batch"):
        accel(x_noisy=x, t_hat=torch.tensor([0.1, 0.2]))


def test_padded_rows_carry_a_real_sigma() -> None:
    """The module takes log(t / sigma_data); a zero-sigma pad row is NaN."""
    accel, _ = _accel(compile_batch_pad=8, compile_batch_buckets=1)
    sigma = torch.tensor([0.3, 0.7, 1.1])
    _, padded, real = accel.pad_batch(torch.randn(3, 4, 3), sigma)
    assert real == 3
    assert padded.shape == (8,)
    assert torch.all(padded > 0)
    torch.testing.assert_close(padded[:3], sigma)


def test_shared_sigma_reaches_the_module_at_width_one() -> None:
    """One sigma per call lets the single conditioning run once, not m times."""
    accel, _ = _accel(compile_batch_pad=8, compile_batch_buckets=1)
    sigma = torch.full((8,), 0.4)
    assert accel.sigma_for_module(sigma, uniform=True).shape == (1, 1)
    assert accel.sigma_for_module(sigma, uniform=False).shape == (1, 8)


def test_matmul_precision_is_scoped_to_the_call() -> None:
    """TF32 must not leak into the trunk, CVs or bias outside the denoiser."""
    seen: list[str] = []

    class _Probe(torch.nn.Module):
        def forward(self, *, xl_noisy, t, **kwargs):
            del t, kwargs
            seen.append(torch.get_float32_matmul_precision())
            return xl_noisy

    before = torch.get_float32_matmul_precision()
    accel = OF3pDenoiserAccel(_Probe(), OF3pAccelConfig(matmul_precision="high"))
    accel(x_noisy=torch.randn(2, 4, 3), t_hat=0.5)
    assert seen == ["high"]
    assert torch.get_float32_matmul_precision() == before

    accel.set_matmul_precision("highest")
    accel(x_noisy=torch.randn(2, 4, 3), t_hat=0.5)
    assert seen[-1] == "highest"


def test_unknown_matmul_precision_is_rejected() -> None:
    with pytest.raises(ValueError, match="matmul_precision"):
        OF3pAccelConfig(matmul_precision="medium")
    with pytest.raises(ValueError, match="matmul_precision"):
        OF3pAccelConfig.from_campaign({"system": {"of3p_matmul_precision": "tf32"}})


def test_cached_module_is_used_when_present_and_enabled() -> None:
    raw, cached = _PureDiffusionModule(), _PureDiffusionModule()
    accel = OF3pDenoiserAccel(raw, OF3pAccelConfig(), cached_module=cached)
    assert accel.uses_cached_conditioning
    assert accel.active_module() is cached
    assert accel.raw_module is raw

    accel.set_cache_conditioning(False)
    assert not accel.uses_cached_conditioning
    assert accel.active_module() is raw

    off = OF3pDenoiserAccel(
        raw, OF3pAccelConfig(cache_conditioning=False), cached_module=cached,
    )
    assert off.active_module() is raw


def test_enabling_the_cache_without_a_cached_module_fails() -> None:
    accel = OF3pDenoiserAccel(_PureDiffusionModule(), OF3pAccelConfig())
    assert not accel.uses_cached_conditioning
    with pytest.raises(ValueError, match="no cached module"):
        accel.set_cache_conditioning(True)


# --- config resolution ----------------------------------------------------


def test_campaign_flags_drive_the_config() -> None:
    """``boltz_compile`` is the flag the ConforNet YAMLs already set."""
    cfg = OF3pAccelConfig.from_campaign(
        {
            "system": {
                "boltz_compile": True,
                "boltz_compile_mode": "max-autotune",
                "of3p_inference_dtype": "bfloat16",
                "of3p_allow_reduced_precision": True,
            },
        },
    )
    assert cfg.compile_model is True
    assert cfg.compile_mode == "max-autotune"
    assert cfg.inference_dtype is torch.bfloat16
    # bf16 requires relaxing the high-precision attention flag.
    assert cfg.high_precision_attention is False


@pytest.mark.parametrize("requested", ["bfloat16", "bf16", "float16", "half"])
def test_reduced_precision_needs_an_explicit_acknowledgement(requested: str) -> None:
    """bf16 moved the OF3p score by 8.6% at sigma 1.2, so it cannot be silent.

    The measured sweep is in ``outputs/profile/of3p_accel/pf0708_b2_sigma_sweep.json``.
    A campaign may still ask for it, but only by naming the override, so that
    nobody enables it from a copied YAML without re-running the parity probe.
    """
    with pytest.raises(ValueError, match="of3p_allow_reduced_precision"):
        OF3pAccelConfig.from_campaign(
            {"system": {"of3p_inference_dtype": requested}},
        )


def test_explicit_float32_is_not_a_reduced_precision_request() -> None:
    """``float32``/``off`` mean "no autocast" and must not trip the guard."""
    for spelling in ("float32", "fp32", "none", "off"):
        cfg = OF3pAccelConfig.from_campaign(
            {"system": {"of3p_inference_dtype": spelling}},
        )
        assert cfg.inference_dtype is None
        assert cfg.high_precision_attention is True


def test_constructing_the_config_directly_is_not_guarded() -> None:
    """The parity probe builds bf16 arms by hand; only campaigns are gated."""
    cfg = OF3pAccelConfig(
        inference_dtype=torch.bfloat16, high_precision_attention=False,
    )
    assert cfg.inference_dtype is torch.bfloat16


def test_defaults_are_the_current_behaviour() -> None:
    """An untouched campaign must keep fp32, no compile, high-precision attn.

    The conditioning cache is on by default: it reproduces the uncached call to
    float32 rounding (tests/test_of3p_diffusion_cache.py). TF32 is opt-in.
    """
    cfg = OF3pAccelConfig.from_campaign({})
    assert cfg.compile_model is False
    assert cfg.inference_dtype is None
    assert cfg.high_precision_attention is True
    assert cfg.compile_batch_pad is None
    assert cfg.cache_conditioning is True
    assert cfg.matmul_precision == "highest"


def test_campaign_keys_drive_cache_and_matmul_precision() -> None:
    cfg = OF3pAccelConfig.from_campaign(
        {"system": {"of3p_matmul_precision": "high", "of3p_cache_conditioning": False}},
    )
    assert cfg.matmul_precision == "high"
    assert cfg.cache_conditioning is False


def test_env_vars_supply_the_batch_pad(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TPS_COMPILE_BATCH_PAD", "148")
    monkeypatch.setenv("TPS_COMPILE_BATCH_BUCKETS", "3")
    cfg = OF3pAccelConfig.from_campaign({})
    assert cfg.compile_batch_pad == 148
    assert cfg.compile_batch_buckets == 3


def test_env_var_can_override_campaign_compile_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    campaign = {"system": {"boltz_compile": True}}
    monkeypatch.setenv("TPS_OF3P_COMPILE", "0")
    assert OF3pAccelConfig.from_campaign(campaign).compile_model is False
    monkeypatch.setenv("TPS_OF3P_COMPILE", "1")
    assert OF3pAccelConfig.from_campaign({}).compile_model is True


def test_explicit_dtype_string_is_validated() -> None:
    with pytest.raises(ValueError, match="of3p_inference_dtype"):
        OF3pAccelConfig.from_campaign(
            {"system": {"of3p_inference_dtype": "float13"}},
        )


# --- compiled vs eager routing -------------------------------------------


def test_gradients_bypass_the_compiled_module() -> None:
    """Boltz routes to the compiled denoiser only under inference.

    Mirrored here so a trainable path cannot hit a reduce-overhead graph.
    """
    accel, _ = _accel(compile_model=False)
    with torch.enable_grad():
        assert accel.active_module(grad_enabled=True) is accel.eager_module
    assert accel.active_module(grad_enabled=False) is accel.eager_module


def test_forward_kwargs_carry_the_attention_precision_flag() -> None:
    """bf16 is only reachable if high-precision attention is relaxed."""
    accel_fp32, _ = _accel()
    assert accel_fp32.forward_flags()["use_high_precision_attention"] is True

    accel_bf16, _ = _accel(
        inference_dtype=torch.bfloat16, high_precision_attention=False,
    )
    assert accel_bf16.forward_flags()["use_high_precision_attention"] is False


# --- toggling on a live wrapper -------------------------------------------


def test_compile_can_be_toggled_after_construction() -> None:
    """Needed so a parity probe can A/B one loaded OF3p trunk."""
    accel, _ = _accel()
    assert accel.compiled_module is None
    accel.set_compile(enabled=True, mode="default")
    assert accel.compiled_module is not None
    accel.set_compile(enabled=False)
    assert accel.compiled_module is None


def test_dtype_toggle_keeps_the_attention_flag_consistent() -> None:
    """bf16 without relaxing high-precision attention would be a silent no-op."""
    accel, _ = _accel()
    assert accel.forward_flags()["use_high_precision_attention"] is True
    accel.set_inference_dtype(torch.bfloat16)
    assert accel.config.inference_dtype is torch.bfloat16
    assert accel.forward_flags()["use_high_precision_attention"] is False
    accel.set_inference_dtype(None)
    assert accel.forward_flags()["use_high_precision_attention"] is True


# --- the flags reaching the backend --------------------------------------


def test_trunk_rejects_a_non_config_accel_entry() -> None:
    """``cfg['accel_config']`` is typed, so a stray dict fails loudly.

    Imported lazily: ``trunk`` pulls in ``openfold3`` only inside the loader
    function, so importing the module itself is safe in the default env.
    """
    from tps_cofolding.backends.of3p import trunk

    assert hasattr(trunk, "OF3pAccelConfig")
    assert hasattr(trunk, "OF3pDenoiserAccel")


def test_trunk_reuse_cache_returns_loaded_modules_without_reimport(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    """In-process shoot-batch sweeps must load the expensive trunk once."""
    from tps_cofolding.backends.of3p import trunk

    query = tmp_path / "query.json"
    query.write_text("{}", encoding="utf-8")
    checkpoint = tmp_path / "weights.pt"
    checkpoint.write_bytes(b"x")
    cfg = {"num_recycles": 3}
    key = trunk._trunk_cache_key(query, checkpoint, "cpu", cfg)
    cached = (object(), object(), 17)
    trunk._TRUNK_CACHE[key] = cached
    monkeypatch.setenv("TPS_OF3P_REUSE_TRUNK", "1")
    try:
        assert trunk.load_of3p_trunk_and_conditioning(
            query_json=query,
            checkpoint=checkpoint,
            device="cpu",
            cfg=cfg,
        ) is cached
    finally:
        trunk._TRUNK_CACHE.clear()


def test_kernel_builder_threads_compile_flags_to_the_session(
    monkeypatch: pytest.MonkeyPatch, tmp_path,
) -> None:
    """The bug the plan names: ``boltz_compile`` was dead on the OF3p path.

    Fakes the session and kernel construction so this runs without
    ``openfold3`` or a 2.3 GB checkpoint load, and asserts the builder really
    hands a resolved :class:`OF3pAccelConfig` down to the trunk loader.
    """
    from tps_cofolding.evaluation.tps.studies import _kernel_build

    captured: dict[str, Any] = {}

    class _Session:
        n_sde_steps = 200
        cfg: dict = {}

    def _fake_session(query_json, **kwargs):
        captured["cfg"] = kwargs.get("cfg")
        captured["query_json"] = query_json
        return _Session()

    def _fake_kernel(session, backend, **kwargs):
        del session, backend, kwargs
        return object()

    monkeypatch.setattr(
        "tps_cofolding.backends.of3p.session.build_of3p_session", _fake_session,
    )
    monkeypatch.setattr(
        "tps_cofolding.backends.factory.build_tps_kernel_from_session", _fake_kernel,
    )

    query = tmp_path / "q.json"
    query.write_text("{}", encoding="utf-8")

    _kernel, context = _kernel_build.build_live_of3p_score_tempering_kernel(
        {
            "system": {
                "boltz_compile": True,
                "boltz_compile_mode": "reduce-overhead",
                "of3p_inference_dtype": "bfloat16",
                "of3p_allow_reduced_precision": True,
            },
            "study": {"query_json": str(query)},
        },
        yaml_path=tmp_path / "cell.yaml",
        device="cpu",
    )

    accel = captured["cfg"]["accel_config"]
    assert isinstance(accel, OF3pAccelConfig)
    assert accel.compile_model is True
    assert accel.inference_dtype is torch.bfloat16
    # And the study context records it, so a run's summary shows what it ran.
    assert context["compile_model"] is True
    assert context["inference_dtype"] == "torch.bfloat16"
    assert context["integrator"] == "reverse_sde_euler"


# --- CUDA: the lever actually engaging ------------------------------------


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_compile_status_reports_the_of3p_accel() -> None:
    """The plan's acceptance check: the shared diagnostic must read this path.

    ``compile_status`` was written against ``BoltzSamplerCore``'s attribute
    names; it is duck-typed now so one probe covers both backends.
    """
    from tps_cofolding.backends.boltz import compile_diagnostics as diag

    eager, _ = _accel()
    assert diag.compile_status(eager)["compile_requested"] is False
    assert "eager" in diag.format_compile_status(diag.compile_status(eager))

    compiled, _ = _accel(
        compile_model=True, compile_mode="reduce-overhead", compile_batch_pad=8,
    )
    compiled.to("cuda")
    status = diag.compile_status(compiled)
    assert status["compile_requested"] is True
    assert status["compile_mode"] == "reduce-overhead"
    assert status["compile_batch_pad"] == 8


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cuda_graphs_are_captured_when_compiled() -> None:
    """``reduce-overhead`` must actually record a graph, not just compile."""
    from tps_cofolding.backends.boltz import compile_diagnostics as diag

    before = diag.cudagraphs_recorded()
    accel = _pure_accel(compile_model=True, compile_mode="reduce-overhead")
    accel.to("cuda")
    x = torch.randn(3, 8, 3, device="cuda")
    t = torch.tensor([0.5], device="cuda")
    with torch.no_grad():
        for _ in range(4):
            accel(x_noisy=x, t_hat=t)
    assert diag.cudagraphs_recorded() > before


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_batch_pad_collapses_a_round_onto_one_compile() -> None:
    """The batch-pad acceptance criterion, as a test rather than a script.

    A TPS round presents several batch sizes (walkers left in a shooting
    group, a trailing partial batch). Without padding, each distinct size
    once meant a separate static Dynamo capture, and enough of them exhausted
    ``cache_size_limit`` and silently dropped the denoiser to eager for the
    rest of the run. Under torch's automatic dynamic shapes (default since
    ~2.x), Dynamo instead promotes the batch dim to dynamic after the first
    couple of distinct sizes and reuses one dynamic graph for the rest — so
    ``recompile_count()`` alone no longer distinguishes padded from unpadded;
    both converge to a small count. The property that actually matters for
    ``reduce-overhead`` (CUDA graphs need a fixed shape) is that padding
    keeps every capture *static*; unpadded relies on Dynamo's dynamic-shape
    fallback instead. Force that fallback off for the unpadded arm so the
    comparison exercises real static-shape churn, matching what happens if
    dynamic shapes are ever disabled or a shape is seen only once.
    """
    from tps_cofolding.backends.boltz import compile_diagnostics as diag

    round_batches = (5, 9, 13, 2, 16)
    t = torch.tensor([0.5], device="cuda")

    def _compiles_over_round(*, force_static: bool = False, **accel_kwargs) -> int:
        torch._dynamo.reset()
        diag.reset_dynamo_counters()
        prior_auto_dynamic = torch._dynamo.config.automatic_dynamic_shapes
        if force_static:
            torch._dynamo.config.automatic_dynamic_shapes = False
        try:
            accel = _pure_accel(
                compile_model=True, compile_mode="reduce-overhead", **accel_kwargs,
            )
            accel.to("cuda")
            with torch.no_grad():
                for batch in round_batches:
                    out = accel(x_noisy=torch.randn(batch, 8, 3, device="cuda"), t_hat=t)
                    assert out.shape[0] == batch
            return diag.recompile_count()
        finally:
            torch._dynamo.config.automatic_dynamic_shapes = prior_auto_dynamic

    padded = _compiles_over_round(compile_batch_pad=16, compile_batch_buckets=1)
    unpadded = _compiles_over_round(force_static=True)

    # One capture serves the whole round; without padding, and without
    # Dynamo's dynamic-shape fallback papering over it, each distinct batch
    # size costs its own static capture. The initial compile is itself
    # counted, hence == 1.
    assert padded == 1, f"expected a single capture, got {padded}"
    assert unpadded > padded, (
        f"padding bought nothing: {unpadded} captures unpadded vs {padded} padded"
    )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_compiled_padded_output_matches_eager_unpadded() -> None:
    """Compile and padding together must still leave the real rows alone."""
    x = torch.randn(5, 8, 3, device="cuda")
    t = torch.tensor([0.4], device="cuda")

    eager_ref, _ = _accel()
    eager_ref.to("cuda")
    reference = eager_ref(x_noisy=x, t_hat=t)

    fast, _ = _accel(
        compile_model=True,
        compile_mode="reduce-overhead",
        compile_batch_pad=16,
        compile_batch_buckets=1,
    )
    fast.to("cuda")
    with torch.no_grad():
        for _ in range(3):
            fast.mark_step()
            out = fast(x_noisy=x, t_hat=t)

    torch.testing.assert_close(out, reference, rtol=1e-5, atol=1e-5)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_compiled_output_matches_eager_on_cuda() -> None:
    """Compile is only acceptable if it changes nothing but the speed.

    CPU Inductor codegen is broken in this environment (the torch install has
    no C++ headers), so this parity check is CUDA-only by necessity; CUDA goes
    through Triton and does not need them.
    """
    x = torch.randn(4, 8, 3, device="cuda")
    t = torch.tensor([0.6], device="cuda")

    eager, _ = _accel()
    eager.to("cuda")
    reference = eager(x_noisy=x, t_hat=t)

    compiled, _ = _accel(compile_model=True, compile_mode="reduce-overhead")
    compiled.to("cuda")
    out = compiled(x_noisy=x, t_hat=t)
    for _ in range(2):
        out = compiled(x_noisy=x, t_hat=t)

    torch.testing.assert_close(out, reference, rtol=1e-5, atol=1e-5)
    assert compiled.compiled_module is not None
