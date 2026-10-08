from __future__ import annotations

import importlib.util
import re
from pathlib import Path

_spec = importlib.util.spec_from_file_location("wrap_gpu_watch", Path(__file__).resolve().parents[2] / "scripts" / "wrap_gpu_watch.py")
w = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(w)


def test_duty_fills_the_shortfall():
    assert w.duty_for(0, 98, 20) == 98
    assert w.duty_for(44, 98, 20) == 54  # the case that fired on GPU 0
    assert w.duty_for(98, 98, 20) == 0.0  # already there
    assert w.duty_for(97, 98, 20) == 20  # tiny shortfall: floor
    assert w.duty_for(50, 98, 20) < w.duty_for(10, 98, 20)  # the busier the real runs, the less burn


def test_probe_decision():
    assert w.probe_decision(95, 90, 20, 54, 15) == "stop"  # real runs alone fill the GPU
    assert w.probe_decision(60, 90, 38, 54, 15) == "retune"  # shortfall moved by 16 points
    assert w.probe_decision(46, 90, 52, 54, 15) == "keep"


def test_pmon_parsing_counts_missing_samples_as_zero():
    text = "# gpu pid type sm mem\n# Idx # C/G % %\n    0    3333236     C     99     60 - - - - python\n    1    3334114     C      0      0 - - - - python\n    1    3334122     C      -      - - - - - python\n"
    assert w.parse_pmon(text) == [(0, 3333236, 99.0), (1, 3334114, 0.0), (1, 3334122, 0.0)]


def test_run_process_ignores_the_pixi_wrapper_and_shell_text():
    m = re.compile(r"oneopes_twosite_p38_apo_opes_metad\.yaml")
    py = "/x/.pixi/envs/default/bin/python -m tps_cofolding.evaluation.tps.studies.oneopes --yaml data/oneopes_twosite_p38_apo_opes_metad.yaml --device cuda:0"
    assert w.is_run_process(py, m)
    assert not w.is_run_process("pixi run --frozen -e default python -m tps_cofolding.evaluation.tps.studies.oneopes --yaml oneopes_twosite_p38_apo_opes_metad.yaml", m)
    assert not w.is_run_process("/bin/bash -c grep studies.oneopes oneopes_twosite_p38_apo_opes_metad.yaml", m)


def test_timeleft_parses_slurm_formats():
    assert w.parse_timeleft("2-20:30:00") == 2 * 1440 + 20 * 60 + 30
    assert w.parse_timeleft("59:30") == 59.5
    assert w.parse_timeleft("") is None


def test_burner_ownership_follows_the_process_group():
    pgid_of = {10: 100, 11: 200, 12: 300}
    mine, foreign = w.split_burners([10, 11, 12], pgid_of, {100, 300})
    assert mine == [10, 12] and foreign == [11]
    assert w.split_burners([], pgid_of, {100}) == ([], [])


def test_target_util_is_read_from_the_command_line():
    assert w.target_of("python scripts/gpu_burn.py --device 0 --max-vram-mb 512 --target-util 98", 50) == 98
    assert w.target_of("python scripts/gpu_burn.py --device 0", 50) == 50
