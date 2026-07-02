# tps_cofolding.evaluation — TPS-oriented checks and metrics (four modules only).
#
# - tps_runner: OPES/TPS checkpointing and non-TPS ``generate_structures``.
# - posebusters: GPU-native geometry checks + upstream PoseBusters trajectory eval.
# - skrinjar_similarity: training-set similarity (Škrinjar-style).
# - terminal_ensemble_prody: ProDy PCA / normal modes on terminal PDB ensembles.
#
# Related code outside this package:
# - NPZ→PDB / topology: :mod:`tps_cofolding.io.boltz_npz_export`
# - CV definitions for sampling: :mod:`tps_cofolding.backends.boltz.collective_variables`
#
# Import explicitly, e.g.
# ``from tps_cofolding.evaluation.skrinjar_similarity import IncrementalSkrinjarScorer``.
