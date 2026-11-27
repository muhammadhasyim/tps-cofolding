#!/usr/bin/env bash
# The landscape of the chignolin example on the plane of its two hydrogen-bond distances, from the repository root:
#
#   examples/chignolin/analyze.sh             reads runs/example_chignolin, writes runs/example_chignolin/analysis
#
# The samples are weighted back to the unbiased model by MBAR over the epochs of the OPES bias (the estimator the
# paper uses for an OPES run), after dropping the first 40% of the rounds. analysis/landscape.npz holds the
# landscape F = -ln(p / p_max) with its bin edges and the weighted samples; analysis/summary.json the sample count
# and effective sample size.
set -euo pipefail

OUT="${OUT:-runs/example_chignolin}"
tps-cofolding analyze "${OUT}" examples/chignolin/campaign.yaml "$@"

python - "${OUT}/analysis/landscape.npz" <<'PY'
import sys

import numpy as np

d = np.load(sys.argv[1])
F, x, y = d["landscape"], d["x_edges"], d["y_edges"]
ok = np.isfinite(F)
i, j = np.unravel_index(np.nanargmin(np.where(ok, F, np.nan)), F.shape)
print(f"plane {d['plane'][0]} x {d['plane'][1]} (Angstrom): {int(ok.sum())} of {F.size} bins visited")
print(f"lowest bin at ({0.5 * (x[i] + x[i + 1]):.2f}, {0.5 * (y[j] + y[j + 1]):.2f}); F spans 0 to {np.nanmax(np.where(ok, F, np.nan)):.1f}")
PY
