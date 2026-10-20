"""Part B3 for the p38alpha systems: which of the model's basins have a counterpart in the training set.

Reads the survey of human p38alpha crystal structures (RCSB entries with UniProt Q16539) made by
``outputs/analysis/bio_insights/p38_pdb_survey.py`` (per entry: deposition date, the molecule at the ATP site and at
the C-lobe lipid site, the lipid-cavity volume) and the Tyr35 hydroxyl displacement from its 1A9U position
(``p38_pdb_tyr35_oh.csv``). Only entries deposited before Boltz-2's training cutoff (1 Jun 2023) count; a deposition
date is an upper bound on what the release date allows, and the one entry deposited in the year before the cutoff is
listed so its release can be checked.

Per basin of the model the readout is the training entries holding the same arrangement:
* p38 + 4-FPP: 4-FPP at the ATP site; 4-FPP at the lipid site, with the ATP site empty or occupied;
* p38 + SB203580 + 4-FPP: SB203580 (or a pyridinylimidazole of its series) at the ATP site with 4-FPP at the lipid
  site; SB203580 at the lipid site (the swap);
* p38 + SB203580 (1a9u) and the ligand-free p38: the Tyr35 gate (closed: OH within ``TYR35_OPEN_A`` of its 1A9U
  position), by ATP-site occupant, against the model's open fraction.

    python -m scripts.progress_report.experiment_training_p38
Writes outputs/analysis/experiment_check/training/p38.json.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
BIO = Path("/scratch/mh7373/tps-cofolding/outputs/analysis/bio_insights")
SURVEY = BIO / "p38_pdb_survey.csv"
TYR35 = BIO / "p38_pdb_tyr35_oh.csv"
OUT = _REPO / "outputs/analysis/experiment_check/training/p38.json"
CUTOFF = "2023-06-01"
TYR35_OPEN_A = 5.0
#: SB203580's series at the ATP site (4-fluorophenyl/4-pyridyl imidazoles): SB203580 (SB2), SB216995 (SB6), SB239063
#: (SB0), SB220025 (SB4)
SB_SERIES = {"SB2", "SB6", "SB0", "SB4"}
#: the model's Tyr35 open fractions (``08_p38_two_pockets.md`` section 2.2: i.i.d. draws, 95% CI)
MODEL_TYR35_OPEN = {"apo": [0.472, 0.452, 0.492], "SB203580": [0.140, 0.126, 0.154]}


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [math.nan, math.nan]
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [c - h, c + h]


def main() -> None:
    d = pd.read_csv(SURVEY, dtype=str).drop_duplicates("pdb")
    d["date"] = d["date"].fillna("")
    pre = d[(d.date != "") & (d.date < CUTOFF)].copy()
    atp, lip = pre.atp_site_ligand.fillna(""), pre.lipid_site_ligand.fillna("")

    def rows(mask) -> list[dict]:
        return pre[mask][["pdb", "date", "atp_site_ligand", "lipid_site_ligand"]].fillna("").to_dict("records")

    res = {"cutoff": CUTOFF, "survey": str(SURVEY), "n_entries": int(len(d)), "n_pre_cutoff": int(len(pre)),
           "deposited_in_year_before_cutoff": pre[pre.date >= "2022-06-01"].pdb.tolist(),
           "p38_gg5": {"atp_site_4fpp": rows(atp == "GG5"),
                       "lipid_site_4fpp_atp_empty": rows((lip == "GG5") & (atp == "")),
                       "lipid_site_4fpp_atp_occupied": rows((lip == "GG5") & (atp != ""))},
           "p38_sb2_gg5": {"sb_series_atp_and_4fpp_lipid": rows(atp.isin(SB_SERIES) & (lip == "GG5")),
                           "sb_series_atp_any_lipid_ligand": rows(atp.isin(SB_SERIES) & (lip != "")),
                           "sb203580_at_lipid_site": rows(lip.isin(SB_SERIES)),
                           "lipid_site_ligands": lip[lip != ""].value_counts().to_dict()}}
    t = pd.read_csv(TYR35, dtype=str)
    t["oh_disp"] = pd.to_numeric(t.oh_disp, errors="coerce")
    t = t.merge(pre[["pdb", "date"]], on="pdb", how="inner").dropna(subset=["oh_disp"])
    t["atp"] = t.atp.fillna("")
    gate = {}
    for name, m in (("all", t.oh_disp.notna()), ("apo", t.atp == ""), ("SB203580", t.atp == "SB2"),
                    ("SB_series", t.atp.isin(SB_SERIES))):
        v = t[m]
        k = int((v.oh_disp > TYR35_OPEN_A).sum())
        gate[name] = {"n": int(len(v)), "n_open": k, "open_fraction": k / len(v) if len(v) else None,
                      "open_wilson95": wilson(k, len(v)), "entries": v[["pdb", "atp", "oh_disp"]].to_dict("records")
                      if len(v) <= 20 else None}
    res["tyr35_gate"] = {"open_threshold_A": TYR35_OPEN_A, "crystals": gate, "model_open": MODEL_TYR35_OPEN}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    for k, v in res["p38_gg5"].items():
        print("p38_gg5", k, [r["pdb"] for r in v])
    for k, v in res["p38_sb2_gg5"].items():
        print("p38_sb2_gg5", k, [r["pdb"] for r in v] if isinstance(v, list) else v)
    for k, v in gate.items():
        print("tyr35", k, v["n_open"], "/", v["n"], [round(x, 3) for x in v["open_wilson95"]])
    print("deposited in the year before the cutoff:", res["deposited_in_year_before_cutoff"])


if __name__ == "__main__":
    main()
