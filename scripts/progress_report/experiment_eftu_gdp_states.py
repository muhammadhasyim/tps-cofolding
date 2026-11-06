"""EF-Tu with GDP: independent-draw counts of the closed-switch state and of the open form, for the state ledger of
Figure 7C (6 Nov 2026). The closed switch is switch I within 4 Å of 1EXM (the basin at (1.7, 1.5) Å on the domain-I x
switch-I plane of the atlas; the count is insensitive to the cut between 3 and 5 Å), the two hairpin states are switch
I in [5, 8.5) and [8.5, 12.5) Å, the open form is domain I within 10 Å of 1TUI. Rows up to round 2616 of the i.i.d.
cell, the snapshot of the EF-Tu section (340,080 draws).

    PYTHONPATH=src:. python -m scripts.progress_report.experiment_eftu_gdp_states
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DUMP = REPO / "outputs/eftu_switch_af3/eftu_gdp/iid/checkpoints/step_000000003664-c3153ea8706c/all_replicas_cv_dump.json"
OUT = REPO / "outputs/analysis/experiment_check/eftu_gdp_states.json"
LAST_ROUND = 2616


def main() -> None:
    d = json.loads(DUMP.read_text())
    names = d["stored_cv_names"]
    rows = [s for s in d["samples"] if int(s["mc_step"]) <= LAST_ROUND]
    cv = np.array([s["cv"] for s in rows], dtype=float) * 10.0  # nm -> Å
    sw1 = cv[:, names.index("rmsd_to_gtp_switch1")]
    dom_open = cv[:, names.index("rmsd_to_gdp_form")]
    n = len(rows)
    closed = {c: int((sw1 < c).sum()) for c in (3.0, 3.5, 4.0, 4.5, 5.0)}
    s1 = int(((sw1 >= 5.0) & (sw1 < 8.5)).sum())
    s2 = int(((sw1 >= 8.5) & (sw1 < 12.5)).sum())
    n_open = int((dom_open < 10.0).sum())
    out = {"dump": str(DUMP.relative_to(REPO)), "last_round": LAST_ROUND, "n_draws": n,
           "closed_switch": {"definition": "switch I C-alpha RMSD to 1EXM < 4 Å", "n": closed[4.0],
                             "n_by_cut_A": closed, "minus_ln_p": float(-np.log(closed[4.0] / n)),
                             "minus_ln_p_vs_hairpin_state_1": float(-np.log(closed[4.0] / s1)),
                             "minus_ln_p_vs_both_hairpin_states": float(-np.log(closed[4.0] / (s1 + s2)))},
           "hairpin_states": {"definition": "switch I RMSD to 1EXM in [5, 8.5) and [8.5, 12.5) Å", "n": [s1, s2],
                              "fraction": [s1 / n, s2 / n]},
           "open_form": {"definition": "domain I C-alpha RMSD to 1TUI < 10 Å", "n": n_open,
                         "minus_ln_p": float(-np.log(max(n_open, 1) / n)), "bound_if_zero": n_open == 0}}
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
