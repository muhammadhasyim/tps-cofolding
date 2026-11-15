"""AMARO configurational temperature of each dragged system's independent ensemble, the unit of the dragged energies.

    PYTHONPATH=src:. .pixi/envs/default/bin/python -m scripts.paper.string_drag.tconf
k_B T_conf = <|grad U|^2> / <laplacian U> over the i.i.d. structures already scored in the energetics freeze
(outputs/analysis/energetics_freeze_20261020/<target>/iid/amaro.npz; the Laplacian is a Hutchinson estimate, scored on
3,000 of the structures). For a complex AMARO scores the protein only. Writes
outputs/analysis/string_drag_20261113/tconf.json with the value, a bootstrap 95% interval and k_B T_conf in kcal/mol.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
ENER = REPO / "outputs/analysis/energetics_freeze_20261020"
OUT = REPO / "outputs/analysis/string_drag_20261113/tconf.json"
KB_KJ, KB_KCAL = 0.0083144626, 0.0019872041  # per mol per K
#: dragged system -> target of the energetics freeze
TARGET = {"chignolin": "chignolin", "mek1": "mek1", "p38_apo": "p38_apo", "eftu_apo": "cryptic"}


def tconf(target: str, cell: str = "iid") -> dict:
    z = np.load(ENER / target / cell / "amaro.npz")
    f2, lap = np.asarray(z["amaro_force_sq"], dtype=float), np.asarray(z["amaro_laplacian"], dtype=float)
    ok = np.isfinite(f2) & np.isfinite(lap)
    f2, lap = f2[ok], lap[ok]
    rng = np.random.default_rng(0)
    boot = [f2[i].mean() / lap[i].mean() / KB_KJ for i in (rng.integers(0, len(f2), len(f2)) for _ in range(1000))]
    t = float(f2.mean() / lap.mean() / KB_KJ)
    return {"T_K": round(t, 1), "lo": round(float(np.percentile(boot, 2.5)), 1), "hi": round(float(np.percentile(boot, 97.5)), 1),
            "n": int(len(f2)), "kT_kcal": round(KB_KCAL * t, 4), "source": str((ENER / target / cell / "amaro.npz").relative_to(REPO))}


def main() -> None:
    res = {name: tconf(t) for name, t in TARGET.items()}
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
