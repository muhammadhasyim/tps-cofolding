"""CV-tempering must scale OPES only; funnel walls stay at base kBT."""

from __future__ import annotations

import torch

from tps_cofolding.evaluation.tps.replica_exchange import ScaledExploreBias
from tps_cofolding.physics.bias.walls import (
    CompositeBias,
    OneSidedWallBias,
    WallSpec,
    build_wall_biases,
)
from tests.test_replica_exchange import MockBias


def test_scaled_explore_does_not_temper_walls() -> None:
    main = MockBias(scale=0.0)  # ΔV_main = 0 → factor 1
    walls = build_wall_biases(
        [WallSpec(cv="x", at=0.0, kappa=2.0, kind="upper")],
        ["x"],
        kbt=1.0,
    )
    composite = CompositeBias(main=main, walls=walls, cv_names=("x",), main_ndim=1)
    scaled = ScaledExploreBias(composite, bias_scale=3.0)

    # Cross wall: old x=-1 (V=0), new x=2 → Δ = 0.5*2*(2)^2 = 4 → factor e^{-4}
    factor = scaled.compute_acceptance_factor(
        torch.tensor([-1.0]),
        torch.tensor([2.0]),
    )
    expected = torch.exp(torch.tensor(-4.0, dtype=torch.float64))
    # If walls were also **3, factor would be e^{-12}.
    assert float(factor.item()) == float(expected.item())


def test_resolve_funnel_frame_uses_pocket_to_ligand_axis() -> None:
    import numpy as np

    from tps_cofolding.backends.boltz.cv_pose import _resolve_funnel_frame

    ref = np.zeros((4, 3), dtype=np.float64)
    ref[0] = [0.0, 0.0, 0.0]  # pocket
    ref[1] = [2.0, 0.0, 0.0]  # pocket
    ref[2] = [10.0, 0.0, 0.0]  # ligand atom (COM)
    ref[3] = [10.0, 0.0, 0.0]
    anchor, axis = _resolve_funnel_frame(
        ref,
        pocket_heavy_idx=np.array([0, 1], dtype=np.int64),
        ligand_com=np.array([10.0, 0.0, 0.0]),
        funnel_anchor=None,
        funnel_axis=None,
    )
    assert anchor[0] == 1.0  # mean of pocket atoms
    assert abs(axis[0] - 1.0) < 1e-9
    assert abs(axis[1]) < 1e-9
