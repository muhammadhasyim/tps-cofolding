"""AMARO configurational temperature of each dragged system's independent ensemble, the unit of the dragged energies.

    python -m tps_cofolding_paper.adiabatic_mapping.tconf

k_B T_conf = <|grad U|^2> / <laplacian U> over the independently generated structures already scored for the
energetics analysis (``<energetics>/<target>/iid/amaro.npz``; the Laplacian is a Hutchinson estimate, scored on
3,000 of the structures). For a complex AMARO scores the protein only. Writes ``<output>/tconf.json`` with the value,
a bootstrap 95% interval and k_B T_conf in kcal/mol.
"""
from __future__ import annotations

import json

import numpy as np

from tps_cofolding.adiabatic_mapping.report import configurational_temperature
from tps_cofolding_paper.settings import PaperPaths

#: dragged system -> target of the energetics analysis
TARGET = {"chignolin": "chignolin", "mek1": "mek1", "p38_apo": "p38_apo", "eftu_apo": "cryptic"}


def tconf(target: str, paths: PaperPaths, cell: str = "iid") -> dict:
    z = np.load(paths.energetics_dir / target / cell / "amaro.npz")
    return {**configurational_temperature(z["amaro_force_sq"], z["amaro_laplacian"]), "source": f"{target}/{cell}/amaro.npz"}


def main() -> None:
    paths = PaperPaths.from_env()
    res = {name: tconf(t, paths) for name, t in TARGET.items()}
    (paths.output_dir / "tconf.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
