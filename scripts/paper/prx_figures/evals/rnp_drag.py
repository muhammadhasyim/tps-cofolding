"""Dragged energies along the Runs N' Poses strings, shared by Figure 13 (eval_rnp.py) and its supplement version
(rnp_full.py): each complex forced along its string with the exact score held in a band and the ligand RMSD by a
multiplier, ff14SB/GAFF in OBC2 (scripts/paper/string_drag/run_exact.py)."""
import json
from pathlib import Path

import numpy as np

#: dragged energies (15 Nov 2026): each complex forced along its string with the exact score held in a band and the
#: ligand RMSD by a multiplier, ff14SB/GAFF in OBC2 (scripts/paper/string_drag/run_exact.py); per start from its own
#: first point, median and interquartile range over the starts of the refined drags, in kcal/mol
DRAG = Path('/scratch/mh7373/tps-cofolding/outputs/analysis/string_drag_20261113')
DRAG_WALKS = {'rnp_8a3a_kyr': ['rnp_8a3a_kyr'], 'rnp_8c3u_t9c': ['rnp_8c3u_t9c_b1', 'rnp_8c3u_t9c_b2'], 'rnp_8cjg_uv3': ['rnp_8cjg_uv3']}
DRAG_BLUE = '#1f4e79'


def drag_curves(t, d):
    """[(s, median, q1, q3)] per walk of target t: each drag point placed at the position s of the figure's string image
    nearest to it (in grid bins of the landscape document), the refined energies of each start from its own first point."""
    doc = json.loads((Path('/scratch/mh7373/tps-cofolding/outputs/analysis/landscape_states') / f'{t}.json').read_text())
    nb = doc['nb'] if isinstance(doc['nb'], (list, tuple)) else (doc['nb'], doc['nb'])  # bins per axis
    bx, by = (doc['x'][1] - doc['x'][0]) / nb[0], (doc['y'][1] - doc['y'][0]) / nb[1]
    P, S = np.array(d['path']['xy'], dtype=float), np.array(d['path']['s'], dtype=float)
    # the figure string is its branches joined by a NaN gap, and each branch starts at state 1, so a drag point is placed
    # on its own branch only (the k-th walk of a complex on the k-th branch); otherwise a branch's start lands on another's
    finite = np.isfinite(np.array(d['path']['F'], dtype=float))
    edges = np.flatnonzero(np.diff(np.r_[0, finite.astype(int), 0]))
    branches = list(zip(edges[::2], edges[1::2]))
    assert len(branches) == len(DRAG_WALKS[t]), (t, branches)
    out = []
    for w, (b0, b1) in zip(DRAG_WALKS[t], branches):
        reps = sorted((DRAG / w / 'amber').glob('rep*.npz'))
        reps = [z for z in (dict(np.load(f)) for f in reps) if 'ref_u' in z]
        if not reps:
            return []  # all walks of a complex, or none
        dp = reps[0]['path']
        rel = np.array([z['ref_u'] - z['ref_u'][0] for z in reps])
        dist = np.hypot((P[:, None, 0] - dp[None, :, 0]) / bx, (P[:, None, 1] - dp[None, :, 1]) / by)
        dist = np.where(np.isfinite(dist), dist, np.inf)
        dist[:b0] = dist[b1:] = np.inf
        j = dist.argmin(0)
        if dist[j, np.arange(len(dp))].max() > 1.0:
            raise SystemExit(f'{w}: drag points more than one bin from the figure string')
        # held: the exact score within 1e-2 of the string at a point for at least half of the starts (the drag's band is 1e-3)
        held = np.mean([np.abs(z['ref_s'][:, 0] - dp[:, 0]) <= 1e-2 + 1e-9 for z in reps], axis=0) >= .5
        out.append((S[j], np.median(rel, 0), np.percentile(rel, 25, 0), np.percentile(rel, 75, 0), held))
    return out
