#!/usr/bin/env python
"""Export the live OPES bank of each frozen OPES cell whose checkpoint has no ``frozen_opes_bias.json`` from its
``state.pt`` (about 28 GB) into ``live_opes_bank.json`` (the kernel-state JSON ``epoch_mbar.load_live_bank``
reads), so the reproducibility package can check epoch-MBAR replays without shipping ``state.pt``.

    PYTHONPATH=src:. python -m scripts.repro.export_opes_banks <banks_needed.json> <out_root>

``banks_needed.json`` lists checkpoint directories; each bank is written to
``<out_root>/<path of the checkpoint relative to outputs/>/live_opes_bank.json``.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from tps_cofolding.evaluation.tps.epoch_mbar import live_bank_from_state_pt


def main() -> None:
    needed, out_root = Path(sys.argv[1]), Path(sys.argv[2])
    for ck in json.loads(needed.read_text()):
        ck = Path(ck)
        rel = ck.relative_to(ck.parents[3].parent)  # outputs/<root>/<target>/<method>/checkpoints/<step>
        dst = out_root / rel / "live_opes_bank.json"
        if dst.is_file():
            print(f"have {rel}", flush=True)
            continue
        t0 = time.time()
        bank = live_bank_from_state_pt(ck / "rank_000" / "state.pt")
        dst.parent.mkdir(parents=True, exist_ok=True)
        bank.save_state(dst)
        print(f"wrote {rel} ({time.time() - t0:.0f} s, {dst.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
