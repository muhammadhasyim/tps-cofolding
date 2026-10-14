# Exact Runs N' Poses SuCOS in the sampler, and steering removal

Decided 14 Oct 2026. Two changes:

1. The SuCOS-pocket CV must be the paper's score (`third_party/runs-n-poses/similarity_scoring.py`)
   computed exactly, not a smooth approximation of it. The sampler only uses CV values in Metropolis
   acceptance and OPES deposits (`opes_steer_lambda: 0.0` everywhere, pCN shoots), so no gradient is
   needed and nothing has to be smooth.
2. The FKC/OPES coordinate-steering feature is removed from the code base.

## The paper's score, per (query ligand, training ligand) pair

```
mol_1 = query ligand (ours: the walker's)      mol_2 = training-set ligand (fixed, from the bundle)
GetCrippenO3A(mol_2, mol_1, maxIters=100).Align()                  # moves mol_2
rdShapeAlign.AlignMol(mol_1, mol_2, max_preiters=100, max_postiters=100)   # moves mol_2; (shape, color) Tanimoto
sucos = 0.5 * clip(FeatMap(mol_1 -> mol_2)) + 0.5 * (1 - clip(ShapeProtrudeDist(mol_1, mol_2, allowReordering=False)))
headline: sucos_shape_pocket_qcov = sucos_shape * pocket_qcov      # plotting.py SIMILARITY_METRIC
```
`sucos_protein` is the same score with mol_2 placed by the protein superposition instead (the paper:
Foldseek's best-lDDT chain pair; ours: the structure-refined alignment's Kabsch frame — a residual,
documented difference).

## Ports (`src/tps_cofolding/physics/cv/rdkit_exact/`)

Sources: RDKit `Release_2026_03_5` (the installed 2026.03.5), `pubchem-align3d` commit `daefab3`
(RDKit's pin), Eigen 3.4.0. Copies under the session scratchpad `rdkit_src/`.

| module | ports | validated against |
|---|---|---|
| `canonical_frame` | `MolTransforms::computeCanonicalTransform` incl. Eigen `SelfAdjointEigenSolver<Matrix3d>` | `rdMolTransforms.ComputeCanonicalTransform` |
| `shape_protrude` | `ShapeUtils::protrudeDistance`, `EncodeShape`, `UniformGrid3D::setSphereOccupancy`, `RDGeom::protrudeDistance` | `rdShapeHelpers.ShapeProtrudeDist` |
| `pubchem_shape` | `PrepareConformer`, `AlignShape`/`Neighbor_Conformers`, `ScoreShape`, `TransformConformer` | `rdShapeAlign.AlignMol` |
| `o3a_crippen` | `O3A` (Crippen), `LAP`, `SDM`, `MolHistogram`, `AlignPoints` (+`PowerEigenSolver`) | `rdMolAlign.GetCrippenO3A(...).Align()` |
| `featmap` | `FeatMaps.FeatMap.ScoreFeats` (score mode All) | `oracle.feature_map_score` |
| `sucos_paper` | the composition above, per pair and batched over walkers x references | `oracle.score_pair_shape` |

Rules for every port: same control flow, same arithmetic types (float32 where the C++ uses
`float`), same iteration counts and tie-breaking; RDKit is imported only by `mol_prep` (build
time) and by tests. Agreement target: RDKit's value to <= 1e-6 (relative) and the same discrete
outcomes (O3A matches, PubChem best start); the grid term is integer arithmetic and must match
exactly. A discrepancy is a bug to find, not a tolerance to widen.

Static per-molecule inputs (`mol_prep.MolStatic`) are stored in the SuCOS bundle for the query
ligand and each reference; at run time only coordinates vary.

## Runtime

* The per-pair ports are forward-only torch; the walker x reference batch is evaluated with the
  same code, vectorised where control flow is uniform and masked where it is not.
* `oracle` (RDKit on CPU, ~40 ms per pair) stays available as a runtime cross-check mode.
* The three Runs N' Poses cells are restarted on the exact CV (their checkpoints carry the old
  definition); the page keeps the old runs under a separate label until then.

## Steering removal

Delete `evaluation/tps/{fkc_steer,opes_steer,opes_steer_rn}.py`, `physics.tilt.OPESSteerTilt`,
`evaluate_with_grad`/`require_evaluate_with_grad` and the steer paths in `loop.py`,
`particle_gibbs.py`, `replica_exchange.py`, `studies/oneopes.py`, the journal fields, the 17
nonzero-`opes_steer_lambda` study YAMLs and their tests. `opes_steer_lambda: 0.0` in the 235
campaign YAMLs stays accepted (and `> 0` is an error) so queued jobs keep starting. `cv_be`
(terminal MALA) is a separate feature and stays. Done in an isolated worktree, full test suite
green, then applied to the shared tree in one commit.
