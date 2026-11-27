"""Mock runs for the analysis tests: the golden runs, and variants of them whose bias stops moving.

The golden harness (``tests/golden/harness.py``) drives the real study driver on an analytic mock model for the
five methods of the paper; a run takes well under a minute on one core and is deterministic, and its output folder
has the layout of a real run. None of those 40-round runs stops depositing, so the analysis branches that handle a
frozen bias would never be reached. The variants below are the same campaigns with one setting changed so that
the bias stops (a composite run does not stop its biases through either setting, so it has no such variant):

``opes_explore_frozen``        OPES Explore with ``bias.params.update_until: 20`` (the last round whose deposit
                               changes the bias): the samples kept after burn-in (rounds 17 to 40) straddle the
                               freeze, which is the case epoch MBAR is used for.
``opes_explore_frozen_early``  OPES Explore with ``update_until: 10``: every kept sample was drawn under the frozen
                               bias, where SNIS with the recorded bias is already exact.
``opes_metad_frozen``          OPES MetaD with ``update_until: 20``.

Two more folders are not runs of their own but copies of one, changed by hand:

``composite_metad_shared_label``  the composite MetaD run with ``bias_sharing`` of its dump set to ``global``. The
                               run did not share a bias between its replicas, so its weights mean nothing; the
                               copy only takes the analysis through the branch that pools the replicas of a
                               shared-bias ladder.
``opes_explore_no_journal``    the OPES Explore run without its deposit journal: the bias before each draw and
                               the epochs of the bias cannot be had, and the analysis has to fall back.

Each run must be started in a fresh interpreter (the study sets process-wide state)::

    python -m tests.analysis.mock_runs run NAME OUT_DIR

``build(root)`` starts every run that way, a few at a time, makes the copies, and returns
``{name: (run_dir, campaign_yaml)}``.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: name -> (golden method, settings changed in its campaign as ``{"section.key...": value}``)
RUNS: dict[str, tuple[str, dict[str, object]]] = {
    "iid": ("iid", {}),
    "opes_metad": ("opes_metad", {}),
    "opes_explore": ("opes_explore", {}),
    "composite_metad": ("composite_metad", {}),
    "composite_explore": ("composite_explore", {}),
    "opes_explore_frozen": ("opes_explore", {"bias.params.update_until": 20}),
    "opes_explore_frozen_early": ("opes_explore", {"bias.params.update_until": 10}),
    "opes_metad_frozen": ("opes_metad", {"bias.params.update_until": 20}),
}
#: name -> (run it is a copy of, top-level entries changed in every all-replica CV dump of the copy, names of the
#: files removed from the copy)
COPIES: dict[str, tuple[str, dict[str, object], tuple[str, ...]]] = {
    "composite_metad_shared_label": ("composite_metad", {"bias_sharing": "global"}, ()),
    "opes_explore_no_journal": ("opes_explore", {}, ("deposit_journal.jsonl",)),
}
#: the five golden runs, which together stand for one target of the paper's method comparison
GOLDEN = ("iid", "opes_metad", "opes_explore", "composite_metad", "composite_explore")


def method_of(name: str) -> str:
    """The method (one of the golden five) a mock run or a copy of one belongs to."""
    return RUNS[COPIES[name][0] if name in COPIES else name][0]


def campaign(name: str) -> dict:
    """The campaign of a mock run: the golden one, with the variant's settings changed."""
    from tests.golden import harness

    method, changes = RUNS[name]
    c = harness.campaign(method)
    for dotted, value in changes.items():
        *sections, key = dotted.split(".")
        node = c
        for section in sections:
            node = node[section]
        node[key] = value
    if changes:
        c["name"] = f"golden_{name}"
    return c


def run(name: str, out: Path) -> None:
    """One mock run in this process (as ``harness.run``, for the campaign of ``name``)."""
    import torch
    import yaml

    from tests.golden import harness

    torch.set_num_threads(1)
    from tps_cofolding.campaign.driver import run_oneopes_study

    c = campaign(name)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    yaml_path = campaign_path(out)
    yaml_path.write_text(yaml.safe_dump(c, sort_keys=True))
    run_oneopes_study(copy.deepcopy(c), kernel=harness.build_kernel(c), cv_fn=harness.cv_fn,
                      n_rounds=harness.N_ROUNDS, output_dir=out, device="cpu", seed=harness.SEED, integrator="af3",
                      n_sde_steps=harness.N_STEPS, yaml_path=yaml_path)


def campaign_path(run_dir: Path) -> Path:
    """Where a mock run's campaign file is written: next to its folder, as the harness does."""
    run_dir = Path(run_dir)
    return run_dir.parent / f"{run_dir.name}.campaign.yaml"


def _spawn(name: str, out: Path) -> None:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TPS_CROSS_REPLICA_SHOOT_BATCH="64", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1")
    env.pop("TPS_ASYNC_CHECKPOINT", None)
    env.pop("TPS_MASTER_SEED", None)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT)])
    res = subprocess.run([sys.executable, "-m", "tests.analysis.mock_runs", "run", name, str(out)], env=env,
                         cwd=ROOT, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"mock run {name} failed:\n{res.stderr[-3000:]}")


def _copy(root: Path, name: str) -> None:
    source, changes, removed = COPIES[name]
    shutil.copytree(root / source, root / name)
    shutil.copyfile(campaign_path(root / source), campaign_path(root / name))
    for file_name in removed:
        for path in (root / name).rglob(file_name):
            path.unlink()
    if changes:
        for dump in (root / name).rglob("all_replicas_cv_dump.json"):
            data = json.loads(dump.read_text(encoding="utf-8"))
            data.update(changes)
            dump.write_text(json.dumps(data), encoding="utf-8")


def build(
    root: Path,
    names: tuple[str, ...] = tuple(RUNS) + tuple(COPIES),
    *,
    jobs: int = 2,
) -> dict[str, tuple[Path, Path]]:
    """Every mock run under ``root``, each in its own interpreter; runs already present are kept."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    done = lambda n: (root / n / "checkpoints" / "LATEST").is_file()  # noqa: E731
    runs = [n for n in names if n in RUNS] + [COPIES[n][0] for n in names if n in COPIES]
    todo = [n for n in dict.fromkeys(runs) if not done(n)]
    with ThreadPoolExecutor(max_workers=max(1, int(jobs))) as pool:
        list(pool.map(lambda n: _spawn(n, root / n), todo))
    for n in names:
        if n in COPIES and not done(n):
            _copy(root, n)
    return {n: (root / n, campaign_path(root / n)) for n in names}


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[0] == "run":
        run(argv[1], Path(argv[2]))
        return 0
    if len(argv) == 2 and argv[0] == "build":
        for name, (run_dir, _) in build(Path(argv[1])).items():
            print(f"{name}: {run_dir}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
