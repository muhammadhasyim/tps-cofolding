"""Exact torch ports of the RDKit / PubChem code behind the Runs N' Poses SuCOS score.

The Runs N' Poses paper (``similarity_scoring.py`` of its repository) scores a query ligand against a
training-set ligand with three RDKit calls, in this order:

1. ``rdMolAlign.GetCrippenO3A(probe, ref, maxIters=100).Align()`` -- Open3DAlign on Crippen
   atom contributions moves the *probe* (training ligand) onto the *ref* (query ligand).
2. ``rdShapeAlign.AlignMol(ref, probe, max_preiters=100, max_postiters=100)`` -- PubChem's
   Gaussian shape overlay (``pubchem-align3d``) refines the probe placement and returns the
   shape / colour Tanimoto pair.
3. ``get_sucos_score(ref, probe)`` = ``0.5 * FeatMap(ref -> probe) + 0.5 * (1 - ShapeProtrudeDist(ref, probe))``
   on the placed pair.

Each module here is a line-by-line port of the C++ of the installed RDKit (2026.03.5, tag
``Release_2026_03_5``; ``pubchem-align3d`` at commit ``daefab3``) with the same arithmetic types
(float32 where the C++ uses ``float``) and the same iteration structure, so that the ported value
is the RDKit value and not an approximation of it. Nothing here is differentiable on purpose: the
sampler only ever uses these values inside Metropolis acceptance and OPES kernel deposits.

Per-molecule, coordinate-independent inputs (atomic numbers, radii, pharmacophore atom sets,
Crippen contributions, FeatMap feature definitions) are prepared once with RDKit by
:mod:`.mol_prep`; the ports themselves need no RDKit.

Modules
-------
``mol_prep``          static per-molecule data (RDKit at build time only)
``oracle``            the paper's pipeline run through RDKit itself: the ground truth for tests
``canonical_frame``   ``MolTransforms::computeCanonicalTransform`` incl. Eigen's 3x3 solver
``shape_protrude``    ``rdShapeHelpers.ShapeProtrudeDist`` (grid encoding, integer arithmetic)
``pubchem_shape``     ``rdShapeAlign.AlignMol`` / ``PrepareConformer`` / ``Neighbor_Conformers``
``o3a_crippen``       ``rdMolAlign.GetCrippenO3A`` + ``Align``
``featmap``           RDKit ``FeatMaps.FeatMap.ScoreFeats`` as the paper calls it
``sucos_paper``       the composed per-pair score and the batched walker x reference evaluator
"""
