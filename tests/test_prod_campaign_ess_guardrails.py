"""Guardrails for the prod-track OneOPES campaigns.

The Aug-2026 prod retune dropped pooled reweighting ESS/n from ~0.15 to
~0.001 across every showcase cell. Post-mortem on ~200 checkpoint dumps in
``outputs/`` isolated two independent causes, and the assertions here lock
both of them down.

**Score-tempering Girsanov cost.** A path sampled at ``score_scale = s``
carries the Radon-Nikodym log-weight

.. math::

    \\log W = \\sum_k \\left[-\\delta L_k + \\tfrac{1}{2}\\delta^2 Q_k\\right],
    \\qquad \\delta = s - 1,

with :math:`Q_k = c(\\sigma_k)^2 h_k \\lVert \\text{score}_k \\rVert^2`. Since
:math:`\\mathbb{E}[L_k] = 0` under the proposal, the mean cost is
:math:`\\langle \\log W \\rangle \\approx -K(1-s)^2` for a run-specific
constant :math:`K = \\tfrac{1}{2}\\sum_k Q_k`.

``BoltzHeunKernel`` accumulates :math:`Q` against the small Karras churn
variance and gates tempering off over most of the trajectory, giving
:math:`K \\approx 0.1`-:math:`11`. ``BoltzReverseSDEKernel`` uses the full
schedule variance decrement :math:`h_k = \\sigma_k^2 - \\sigma_{k+1}^2` and
ramps ``tempering_schedule_c`` to 1 over the low-noise tail where the score
:math:`(\\hat{x} - x)/\\sigma^2` is largest, giving :math:`K \\approx 19`-:math:`560`.
Measured on matched target/model pairs: cryptic 10.6 -> 457, 1a9u 7.8 -> 439,
1qy1 4.3 -> 207. At ``K = 450`` the far rung of the ``1.0 -> 0.6`` ladder costs
~72 kBT instead of ~1.5 kBT, so replicas 1-7 carry no usable weight and pooled
ESS pins near ``n_replicas`` absolute samples no matter how long the run goes.

**Bias freezing.** Dropping ``update_until`` left ``frozen_bias_kbt`` unset on
100% of prod samples (36% under Stage-B), so reweighting ran against a live,
still-growing bias rather than a static one.

References: Invernizzi & Parrinello, *J. Phys. Chem. Lett.* **11**, 2731 (2020)
(OPES); Karras et al., *NeurIPS* **35**, 26565 (2022) (EDM Heun sampler).
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import yaml

from tps_cofolding.evaluation.tps.tempering_ladder import (
    adjacent_rung_kl,
    plan_tempering_ladder,
)
from tps_cofolding.paths import repo_root

from tps_cofolding.config.target_registry import require_target

FDT_PROD_TARGETS: dict[str, str] = {
    "oneopes_chignolin_fdt_tempering_prod.yaml": "chignolin",
    "oneopes_cryptic_fdt_tempering_prod.yaml": "cryptic",
    "oneopes_mdd_1a9u_fdt_tempering_prod.yaml": "1a9u",
    "oneopes_kinase_dfg_fdt_tempering_prod.yaml": "kinase",
    "oneopes_mek1_fzc_fdt_tempering_prod.yaml": "mek1",
}
_NOISE_PRESETS = frozenset(
    {"noise", "noise_tempering_edm", "joint", "joint_tempering"},
)


def _resolve_n_real(target_id: str, *, root: Path) -> int:
    spec = require_target(target_id, root=root)
    marker = spec.native_marker
    if not marker.is_file():
        raise FileNotFoundError(
            f"native marker missing for {target_id}: {marker}; run prep first",
        )
    from tps_cofolding.data.native_targets.bm_target_pdb import load_x1_cache

    _, mask, _, _ = load_x1_cache(marker)
    return int(mask.reshape(-1).sum().item())

STUDIES = Path("data/campaigns/studies")

#: Prod-track campaigns, keyed by target stem.
PROD_YAMLS: dict[str, str] = {
    "chignolin": "oneopes_chignolin_score_tempering_prod.yaml",
    "cryptic": "oneopes_cryptic_score_tempering_prod.yaml",
    "kinase_dfg": "oneopes_kinase_dfg_score_tempering_prod.yaml",
    "mdd_1a9u": "oneopes_mdd_1a9u_score_tempering_prod.yaml",
    "mek1_fzc": "oneopes_mek1_fzc_score_tempering_prod.yaml",
}

#: Round budget the prod track is tuned for (Phase A exploration).
ROUND_BUDGET = 50_000

#: Phase A never-freeze prod: deposition continues until Phase B resume hook
#: applies ``update_until`` from the phase_b YAML.
UPDATE_UNTIL = None

#: Per-system barriers restored from the winning prod_cuda1 recipe (not the
#: saturated low-barrier retune).
MIN_BARRIER = 40.0
MIN_BIASFACTOR = 8.0

#: Deposition stride. Also the value ``scripts/showcase_watchdog_status.py`` gates on.
EXPECTED_PACE = 10

#: Ladder validated at K ~ 8-11 (Heun). Widening it past 0.6 re-inflates the
#: quadratic Girsanov cost.
EXPECTED_SCORE_SCALES = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6)


def _load(stem: str) -> dict:
    path = STUDIES / PROD_YAMLS[stem]
    assert path.is_file(), f"missing prod campaign: {path}"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@pytest.fixture(params=sorted(PROD_YAMLS), ids=sorted(PROD_YAMLS))
def prod_campaign(request: pytest.FixtureRequest) -> tuple[str, dict]:
    return request.param, _load(request.param)


def test_prod_uses_heun_kernel(prod_campaign: tuple[str, dict]) -> None:
    """reverse_sde_euler inflates the tempering Girsanov cost by 40-90x."""
    stem, cfg = prod_campaign
    integrator = str((cfg.get("rollout") or {}).get("integrator", "")).lower()
    assert integrator in {"heun", "heun_churn"}, (
        f"{stem}: rollout.integrator={integrator!r}; score tempering under "
        "reverse_sde_euler pins pooled ESS near n_replicas absolute samples"
    )


def test_prod_freezes_bias_before_production(prod_campaign: tuple[str, dict]) -> None:
    """Phase A prod never-freezes; Phase B YAML applies update_until on resume."""
    stem, cfg = prod_campaign
    params = cfg["bias"]["params"]
    update_until = params.get("update_until")
    assert update_until is None, (
        f"{stem}: Phase A prod expects update_until=null; freeze is Phase B only"
    )


def test_burnin_discards_exactly_the_deposition_phase(
    prod_campaign: tuple[str, dict],
) -> None:
    """Phase A burn-in fraction for kernel-state diagnostics."""
    stem, cfg = prod_campaign
    expected = 0.4
    fes = cfg["study"]["fes"]
    assert fes["burnin_fraction"] == pytest.approx(expected), stem
    assert fes["model_fes"]["burnin_fraction"] == pytest.approx(expected), stem


def test_bias_stays_off_its_ceiling(prod_campaign: tuple[str, dict]) -> None:
    """Barriers match the winning prod_cuda1 recipe (not saturated low values)."""
    stem, cfg = prod_campaign
    params = cfg["bias"]["params"]
    assert params["barrier"] >= MIN_BARRIER, f"{stem}: barrier={params['barrier']}"
    assert params["biasfactor"] >= MIN_BIASFACTOR, (
        f"{stem}: biasfactor={params['biasfactor']}"
    )
    assert params["max_bias_height_kbt"] == pytest.approx(1.0), (
        f"{stem}: per-kernel height cap keeps single deposits from spiking the weights"
    )


def test_deposition_stays_aggressive(prod_campaign: tuple[str, dict]) -> None:
    """``pace`` is the free speed knob: it never enters the reweighting weight."""
    stem, cfg = prod_campaign
    assert int(cfg["bias"]["pace"]) == EXPECTED_PACE, stem
    assert float(cfg["study"]["reshuffle_prob"]) == pytest.approx(0.35), stem


def test_score_scale_ladder_unchanged(prod_campaign: tuple[str, dict]) -> None:
    """Cost scales as (1-s)^2, so widening the ladder is quadratically expensive."""
    stem, cfg = prod_campaign
    replicas = cfg["replicas"]
    assert replicas["mode"] == "score_tempering", stem
    scales = tuple(float(c["score_scale"]) for c in replicas["configs"])
    assert scales == EXPECTED_SCORE_SCALES, f"{stem}: {scales}"


def test_checkpoint_cadence_resolves_the_budget(
    prod_campaign: tuple[str, dict],
) -> None:
    """At least 8 checkpoints across the budget so FES QC can track convergence."""
    stem, cfg = prod_campaign
    interval = int(cfg["study"]["checkpoint"]["interval_rounds"])
    assert ROUND_BUDGET // interval >= 8, f"{stem}: interval_rounds={interval}"


def test_dump_sigma_matches_production_sample_count() -> None:
    """Dump smoothing widths for Phase A kernel-state QC."""
    expected = {
        "cryptic": [0.15, 0.15],
        "kinase_dfg": [0.12, 0.12],
        "mdd_1a9u": [0.15, 10.0],
        "mek1_fzc": [0.15, 40.0],
    }
    for stem, sigma in expected.items():
        cfg = _load(stem)
        assert cfg["study"]["fes"]["dump_sigma"] == pytest.approx(sigma), stem


def test_per_replica_bias_scale_ladder_restored() -> None:
    """bias_scale aids barrier crossing and never enters the path weight."""
    for stem in ("chignolin", "cryptic", "mdd_1a9u"):
        cfg = _load(stem)
        scales = [c.get("bias_scale") for c in cfg["replicas"]["configs"]]
        assert all(s is not None for s in scales), f"{stem}: {scales}"
        assert scales == sorted(scales), f"{stem}: ladder must be non-decreasing"
        assert max(scales) > min(scales), f"{stem}: degenerate ladder {scales}"


def test_girsanov_cost_is_quadratic_in_ladder_offset() -> None:
    """``log W = -delta L + 0.5 delta^2 Q`` underpins the ladder-cost budget.

    With ``L = 0`` the cost is exactly ``0.5 delta^2 Q``, which is why moving
    the far rung from 0.6 to 0.8 cuts the cost 4x.
    """
    import torch

    from tps_cofolding.physics.tilt import score_tempering_log_weight_from_stats

    linear = torch.zeros(4, dtype=torch.float64)
    quadratic = torch.full((4,), 0.5, dtype=torch.float64)
    total_q = float(quadratic.sum())

    assert score_tempering_log_weight_from_stats(linear, quadratic, 1.0) == 0.0
    for scale in (0.95, 0.9, 0.8, 0.6):
        got = score_tempering_log_weight_from_stats(linear, quadratic, scale)
        assert got == pytest.approx(0.5 * (scale - 1.0) ** 2 * total_q)

    far = score_tempering_log_weight_from_stats(linear, quadratic, 0.6)
    near = score_tempering_log_weight_from_stats(linear, quadratic, 0.8)
    assert far == pytest.approx(4.0 * near)


# --- variance-tempered ladders ------------------------------------------
#
# Mean-shift tempering pays ``0.5 delta^2 Q``, which the gate keeps small.
# Variance tempering pays ``~ n_churn * D * (c-1)^2``, which is extensive in the
# system size, so a ladder that looks gentle as a percentage is not.

#: Per-rung divergence budget, in nats, between neighbouring rungs.
MAX_ADJACENT_KL = 1.0

#: Atom count the budget is enforced against. Every all-atom target committed
#: here is at least this big, and the cost grows with the system, so a ladder
#: that passes at this size is not automatically safe for a larger one --
#: re-plan with the real atom count via ``plan_tempering_ladder``.
REFERENCE_N_ATOMS = 1_000


def _variance_tempered_ladders() -> list[tuple[str, dict]]:
    """Committed campaigns whose replicas differ in ``c``.

    ``*_heun_explore.yaml`` is an ESS-spending coverage track and is checked
    by ``tests/test_heun_explore_campaign_guardrails.py`` instead.
    """
    found: list[tuple[str, dict]] = []
    for path in sorted(STUDIES.glob("*.yaml")):
        if path.name.endswith("_heun_explore.yaml"):
            continue
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        replicas = cfg.get("replicas") or {}
        preset = str(replicas.get("preset") or replicas.get("mode") or "").lower()
        if preset in _NOISE_PRESETS or path.name.endswith("_fdt_tempering_prod.yaml"):
            found.append((path.name, cfg))
    return found


def _taus(replicas: dict) -> list[float]:
    """Every rung's ``tau = c^2``, however the ladder spells it."""
    taus: list[float] = []
    for rung in replicas["configs"]:
        if "temperature_scale" in rung:
            taus.append(float(rung["temperature_scale"]))
        else:
            taus.append(float(rung.get("noise_scale", 1.0)) ** 2)
    return sorted(taus)


def _fdt_prod_dof(name: str) -> float | None:
    """Return churn DOF for showcase FDT prod YAMLs, else None."""
    root = repo_root()
    target_id = FDT_PROD_TARGETS.get(name)
    if target_id is None:
        return None
    try:
        return 3.0 * float(_resolve_n_real(target_id, root=root))
    except FileNotFoundError as exc:
        pytest.skip(str(exc))


def test_committed_variance_ladders_stay_within_the_kl_budget() -> None:
    """Neighbouring rungs must stay swappable at the ladder's planned system size.

    Showcase FDT prod YAMLs are KL-planned at each target's native atom count.
    Other committed variance campaigns, if any, are checked at ``REFERENCE_N_ATOMS``.
    """
    ladders = _variance_tempered_ladders()
    assert ladders, (
        "expected at least one noise/joint prod YAML under data/campaigns/studies/"
    )
    for name, cfg in ladders:
        n_churn = int((cfg.get("rollout") or {}).get("n_sde_steps", 32))
        taus = _taus(cfg["replicas"])
        dof = _fdt_prod_dof(name)
        if dof is None:
            dof = 3.0 * REFERENCE_N_ATOMS
        for lo, hi in zip(taus, taus[1:], strict=False):
            kl = adjacent_rung_kl(lo, hi, n_churn=n_churn, dof=dof)
            assert kl <= MAX_ADJACENT_KL, (
                f"{name}: rungs tau={lo} -> {hi} cost {kl:.1f} nats at "
                f"dof={dof} and {n_churn} churn steps; "
                f"plan_tempering_ladder(n_churn={n_churn}, dof={dof}) gives "
                f"{plan_tempering_ladder(n_churn=n_churn, dof=dof)}"
            )


def test_fdt_prod_campaigns_use_heun_and_noise_preset() -> None:
    """Converted FDT track is ``preset: noise`` with explicit EDM Heun."""
    fdt_names = sorted(
        path.name
        for path in STUDIES.glob("*_fdt_tempering_prod.yaml")
    )
    assert len(fdt_names) == 5, fdt_names
    for name in fdt_names:
        cfg = yaml.safe_load((STUDIES / name).read_text(encoding="utf-8"))
        assert str((cfg.get("rollout") or {}).get("integrator", "")).lower() == "heun", name
        replicas = cfg.get("replicas") or {}
        assert replicas.get("preset") == "noise", name
        assert cfg["study"]["fes"]["model_fes"]["tempering_mode"] == "noise", name


def test_a_percent_wide_temperature_ladder_would_be_rejected() -> None:
    """The guardrail has to bite on the spacing people reach for by hand.

    ``tau = 1.01`` reads as a harmless one percent, but on 1000 atoms over 32
    churn steps it costs several nats per rung, and ``tau = 1.05`` costs sixty.
    The usable spacing is a few parts in a thousand, which is why the budget is
    enforced rather than documented.
    """
    dof = 3.0 * REFERENCE_N_ATOMS
    assert adjacent_rung_kl(1.0, 1.01, n_churn=32, dof=dof) > 2.0 * MAX_ADJACENT_KL
    assert adjacent_rung_kl(1.0, 1.05, n_churn=32, dof=dof) > 50.0 * MAX_ADJACENT_KL

    planned = plan_tempering_ladder(n_churn=32, dof=dof, target_kl=MAX_ADJACENT_KL)
    assert adjacent_rung_kl(
        planned[0], planned[1], n_churn=32, dof=dof,
    ) == pytest.approx(MAX_ADJACENT_KL, rel=1e-9)
    assert math.sqrt(planned[1]) - 1.0 < 0.005
