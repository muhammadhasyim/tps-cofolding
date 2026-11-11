"""Render the chignolin insets for the tagged data set ``chignolin_mis`` (the four path structures plus the misfolded
hairpin M over state 2, the structure before it on the continued string), with the configuration of ``chignolin`` in
scripts/paper/render_path_insets.py.

    PYTHONPATH=src:. nice pixi run python scripts/paper/chignolin_states/render_misfold_insets.py
"""
import json
import pymol
from pymol import cmd
from scripts.paper import render_path_insets as R

T = "chignolin_mis"
R.CFG[T] = dict(R.CFG["chignolin"])
R.XTAL[T] = R.XTAL["chignolin"]
pymol.finish_launching(["pymol", "-qc"])
R.rpi.cmd = cmd
res = R.render_target(T)
(R.LS / f"{T}_insets.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res))
