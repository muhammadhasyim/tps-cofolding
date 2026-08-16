# ConforNet transfer ladder (TM_0287v2 outward-facing)

The shipped ConforNet `TM_0287v2_6QV1_B.pt` is trained on one ABC transporter
toward the outward-facing reference `6QV1_B`. It is a one-state steer, not a
universal sampler. This ladder asks how far that steer still populates both
reference states of other proteins.

## Distance

US-align TM-score (Zhang / Nat Methods 2022) against the source references
`4Q4A_B` and `6QV1_B`. For each target, take the best length-symmetric mean
`(TM_1 + TM_2) / 2` over the four source×target pairs. Distance is `1 - TM`.
US-align sequence identity of the aligned residues is recorded but not used
for ranking.

There is no ConforNets target in the 0.4–0.7 TM band. The ABC fold sits above
0.8; everything else, including EF-Tu, sits on the unrelated-fold floor
(~0.20–0.30).

## Rungs

| Rung | Target | Fold / task | Best TM | `d_TM` | τ (Å) |
|------|--------|-------------|---------|--------|-------|
| 1 | `TM_0287v2` | ABC, source | 1.000 | 0.000 | 2.0 |
| 2 | `TT_C0976` | ABC | 0.945 | 0.055 | 2.0 |
| 3 | `CYME_CMD148C_out` | ABC | 0.896 | 0.104 | 2.0 |
| 4 | `wlaB_out` | ABC, farthest same fold | 0.824 | 0.176 | 2.0 |
| 5 | `P60338` (EF-Tu, 1EXM/1HA3) | soluble apo/holo | 0.277 | 0.723 | 1.0 |

Rung 5 is our cryptic EF-Tu pair, not a membrane protein. AAC3 is slightly
farther by TM (0.241) but stays a transporter; EF-Tu is the intended far end.

The paper demo pair `TM_0287v2 → mdfA` has TM ≈ 0.27, the same floor as
rung 5. It is not on the ladder because it does not interpolate the ABC
cluster.

## Hypothesis

Apply the same pretrained ConforNet to each rung and measure two-state
occupancy (fraction of samples within τ of each reference) and
`diversity_index = 2 min(f0, f1) / (f0 + f1)`. The claim is that diversity
and joint coverage fall as `d_TM` grows (Spearman ρ < 0).

## Commands

```bash
# Refresh the pairwise US-align table
pixi run python scripts/compute_confornet_transfer_ladder.py

# After sampling: each rung dir needs rmsd_by_state.npy shaped (n, 2)
pixi run python scripts/score_confornet_transfer_ladder.py \
    --samples-root outputs/confornet_transfer_ladder
```

Sampling itself is `scripts/run_transfer.py` in `third_party/confornets`
with `--confornet-path` pointing at `TM_0287v2_6QV1_B.pt` and OF3p weights.
The toy checkpoint path is listed in the manifest; it is not vendored here.
