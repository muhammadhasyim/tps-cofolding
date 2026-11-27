"""The Boltz-2 preprocessing driver (``reproduce/prepare/boltz_prep.py``).

The job list follows from the campaigns alone. The rebuild of a prepared input runs Boltz's preprocessing on the CPU
and needs Boltz-2's ``ccd.pkl`` and ``mols/`` (``BOLTZ_CACHE`` or ``~/.boltz``); it is compared with the fetched
folder under ``TPS_REPRODUCE_DATA`` (default ``reproduce/data``) when that is present.
"""
from __future__ import annotations

import importlib
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGNS = ROOT / "reproduce" / "campaigns"
DATA = Path(os.environ.get("TPS_REPRODUCE_DATA", ROOT / "reproduce" / "data"))
CACHE = Path(os.environ.get("BOLTZ_CACHE") or Path.home() / ".boltz")


def _mod():
    return importlib.import_module("reproduce.prepare.boltz_prep")


def test_every_campaign_input_has_one_job():
    jobs = _mod().jobs(CAMPAIGNS)
    runs = sorted(j.run_dir for j in jobs)
    assert len(runs) == 16 and len(set(runs)) == 16
    assert {Path(j.boltz_yaml).name for j in jobs} == {p.name for p in (ROOT / "reproduce/inputs/boltz").glob("*.yaml")}
    links = {j.run_dir: j.links for j in jobs if j.links}
    assert links == {"mdd/boltz_prep_1a9u": ("1a9u",)}
    for j in jobs:
        assert (ROOT / j.boltz_yaml).is_file()


def test_compare_reports_array_and_file_differences(tmp_path):
    import numpy as np

    a, b = tmp_path / "a", tmp_path / "b"
    for d, v in ((a, 1.0), (b, 2.0)):
        (d / "processed").mkdir(parents=True)
        np.savez(d / "processed" / "s.npz", x=np.array([v]), y=np.array([0]))
        (d / "processed" / "m.json").write_text('{"k": 1}')
    (b / "extra.txt").write_text("x")
    assert _mod().compare(a, b) == ["only in second: extra.txt", "processed/s.npz[x] differs"]


@pytest.mark.slow
@pytest.mark.skipif(not ((CACHE / "ccd.pkl").is_file() and (CACHE / "mols").is_dir()),
                    reason="Boltz-2's ccd.pkl and mols/ are not in the cache")
def test_chignolin_is_prepared_as_released(tmp_path, monkeypatch):
    pytest.importorskip("boltz")
    mod = _mod()
    monkeypatch.chdir(ROOT)  # the alignment path of the input is relative to the repository root
    job = next(j for j in mod.jobs(CAMPAIGNS) if j.stem == "chignolin")
    run = mod.prepare(job, inputs=ROOT / "reproduce/inputs/boltz", out=tmp_path, cache=CACHE)
    assert (run / "processed" / "structures" / "chignolin.npz").is_file()
    fetched = DATA / "boltz_prep" / job.run_dir
    if fetched.is_dir():
        problems = [p for p in mod.compare(run, fetched) if not p.startswith("only in second: msa/")]
        assert problems == []
