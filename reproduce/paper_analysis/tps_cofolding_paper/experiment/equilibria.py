"""Measured equilibria against the model: the states of EF-Tu with GDP, and the table that sets each measured
penalty beside the model's chance of the region that contains the state and beside the model's own rare state."""
from __future__ import annotations

import json
from typing import Any

import numpy as np

from tps_cofolding.analysis import (
    cycle_engaged_fraction,
    newest_cv_dump,
    penalty_of_population,
    read_cv_dump,
    region_bound,
    rows_as_arrays,
    two_state_unfolding,
)
from tps_cofolding_paper.experiment.tables import CLAMP, EQUILIBRIA
from tps_cofolding_paper.landscapes import REGIONS, chance_text, state_chances
from tps_cofolding_paper.settings import MissingPaperData, PaperPaths

__all__ = ["eftu_gdp_states", "equilibria", "measured_penalty"]

#: Cuts in angstrom at which the count of the closed switch is repeated, to show that it does not depend on the cut.
CLOSED_CUTS = (3.0, 3.5, 4.0, 4.5, 5.0)


def _region(target: str, name: str):
    (r,) = [r for r in REGIONS if r.target == target and r.name == name]
    return r


def eftu_gdp_states(paths: PaperPaths, target: str = "eftu_gdp") -> dict[str, Any]:
    """EF-Tu with GDP, independent generation: how many draws hold the closed switch (switch I near its place in
    1EXM), the two hairpin states and the open form (domain I near its place in 1TUI), by the cuts of
    :data:`tps_cofolding_paper.landscapes.REGIONS`, over the draws up to the round those cuts name."""
    dump = newest_cv_dump(paths.tree_run("eftu_cells", target, "iid"))
    if dump is None:
        raise MissingPaperData(f"the run of {target} holds no dump of its collective variables")
    d = read_cv_dump(dump)
    s = rows_as_arrays(d.rows, d.cv_names)
    closed, h1, h2, opened = (_region(target, n) for n in ("closed switch", "hairpin state 1", "hairpin state 2", "open form"))
    kept = s.round <= closed.last_round
    n = int(kept.sum())
    switch = s.cv[:, s.cv_names.index(closed.cv)]
    domain = s.cv[:, s.cv_names.index(opened.cv)]
    by_cut = {c: int(((switch * closed.unit_scale < c) & kept).sum()) for c in CLOSED_CUTS}
    n_closed, n1, n2 = (int(r.mask(switch, s.round).sum()) for r in (closed, h1, h2))
    n_open = int(opened.mask(domain, s.round).sum())
    return {"dump": dump.name, "last_round": closed.last_round, "n_draws": n,
            "closed_switch": {"definition": f"switch I C-alpha RMSD to 1EXM < {closed.high:g} A", "n": n_closed, "n_by_cut_A": by_cut,
                              "minus_ln_p": float(-np.log(n_closed / n)),
                              "minus_ln_p_vs_hairpin_state_1": float(-np.log(n_closed / n1)),
                              "minus_ln_p_vs_both_hairpin_states": float(-np.log(n_closed / (n1 + n2)))},
            "hairpin_states": {"definition": f"switch I RMSD to 1EXM in [{h1.low:g}, {h1.high:g}) and [{h2.low:g}, {h2.high:g}) A",
                               "n": [n1, n2], "fraction": [n1 / n, n2 / n]},
            "open_form": {"definition": f"domain I C-alpha RMSD to 1TUI < {opened.high:g} A", "n": n_open,
                          "minus_ln_p": float(-np.log(max(n_open, 1) / n)), "bound_if_zero": n_open == 0}}


def measured_penalty(m: dict[str, Any]) -> dict[str, Any]:
    """The penalty in ``k_B T`` that one measurement of :data:`EQUILIBRIA` gives, with what it was computed from."""
    kind = m["kind"]
    if kind == "two_state":
        r = two_state_unfolding(m["enthalpy_kcal_per_mol"], m["entropy_cal_per_mol_K"], m["temperature_K"])
        return {"penalty_kT": r["dG_kT"], "unfolded_share": r["unfolded_share"]}
    if kind == "population":
        return {"penalty_kT": penalty_of_population(m["p_ground"])}
    if kind == "cycle":
        r = cycle_engaged_fraction(m["k_d_uM"], m["k_act_uM"])
        return {"penalty_kT": r["penalty_kT"], "engaged_fraction": r["engaged_fraction"]}
    if kind == "ground":
        return {"penalty_kT": 0.0}
    raise ValueError(f"unknown kind of measurement {kind!r}")


def equilibria(paths: PaperPaths) -> list[dict[str, Any]]:
    """The rows of the table of measured equilibria.

    Per row: every measurement with the penalty computed from what it reports and the value the paper prints;
    the model's count and chance of the region that contains the state with minus the logarithm of the chance (a
    lower bound on the penalty); and the model's own rare state with its landscape value relative to the dominant
    state. Reads the landscape document of the independent draws of chignolin and the stored products
    ``src_clamp.json`` and ``eftu_gdp_states.json``.
    """
    out = []
    for row in EQUILIBRIA:
        rec: dict[str, Any] = {"system": row["system"], "state": row["state"], "measurements": []}
        for m in row["measurements"]:
            rec["measurements"].append({"source": m["source"], "printed": m["printed"], "bound": m.get("bound"), **measured_penalty(m)})
        reg, own = row["region"], row["own"]
        if reg["kind"] == "outside_basin":
            doc = json.loads(paths.document(reg["landscape"]).read_text())
            c = state_chances(doc)[reg["state"]]
            n_in, n, what = c["n"] - c["n_in"], c["n"], "outside the watershed basin of the state"
        elif reg["kind"] == "clamp":
            s = json.loads((paths.experiment_dir / "src_clamp.json").read_text())
            d = s["displaced"][f">{CLAMP['quoted']:g}A"]
            n_in, n, what = d["n"], s["n_structures"], f"SH2 or SH3 beyond {CLAMP['quoted']:g} A"
        else:
            g = json.loads((paths.experiment_dir / "eftu_gdp_states.json").read_text())
            n_in, n, what = g["open_form"]["n"], g["n_draws"], g["open_form"]["definition"]
        rec["region"] = {**region_bound(n_in, n), "what": what, "chance_text": chance_text(n_in, n),
                         "printed_chance": reg["printed_chance"], "printed": reg["printed"]}
        if own["kind"] == "state_F":
            doc = json.loads(paths.document(own["landscape"]).read_text())
            F = {s["id"]: s["F"] for s in doc["states"]}
            rec["own"] = {"name": own["name"], "value": F[own["state"]] - min(F.values()), "printed": own["printed"]}
        elif own["kind"] == "region_ratio":
            g = json.loads((paths.experiment_dir / "eftu_gdp_states.json").read_text())
            rec["own"] = {"name": own["label"], "value": g["closed_switch"]["minus_ln_p_vs_hairpin_state_1"],
                          "chance": g["closed_switch"]["n"] / g["n_draws"], "printed": own["printed"]}
        else:
            rec["own"] = {"name": own["name"], "value": None}
        gaps = [rec["region"]["minus_ln_p"] - m["penalty_kT"] for m in rec["measurements"]]
        rec["gap_kT"] = [min(gaps), max(gaps)]
        rec["counting_uncertainty"] = rec["region"]["counting_uncertainty"]
        out.append(rec)
    return out
