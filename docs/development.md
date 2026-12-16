# Tests and continuous integration

```bash
pixi install
pixi run pytest -m "not slow and not cuda and not integration"
pixi run python -m tests.golden.harness check   # the six golden runs against their stored digests
```

The golden runs (`tests/golden/`) run every method on a mock Boltz-2 core with fixed seeds and compare digests of
the checkpoint payloads, deposit journals, collective-variable dumps and summaries with stored ones. The digests are
bit for bit and are defined in the pixi environment `default` (`pixi.lock`: conda-forge PyTorch 2.12.1 with MKL,
NumPy 2.2.6, SciPy 1.13.1), which reproduces the digests of the paper's environment, on an Intel CPU with AVX-512
where MKL takes its AVX-512 code path (`MKL_CBWR=AVX512` pins it). MKL's other code paths, taken on AMD CPUs and on
CPUs without AVX-512, round differently in the last digits. With other builds of PyTorch or NumPy, a pip
installation for one, the runs take the same moves to the same coordinates and the stored estimates differ in their
last digits, which the check reports as a change. The test suite itself also runs in a pip installation
(`pip install -e ".[boltz2,structures,dev]"`).

The continuous integration (`.github/workflows/ci.yml`) runs on a CPU:

- the golden runs and the test suite in the locked pixi environment;
- the test suite, dry runs of shipped campaigns and a toy run with a resume in a pip installation from PyPI;
- ruff on the package and tests, and `tools/check_public_tree.py`, which checks that no private path, account or
  host name is in the tree.

Tests marked `slow` run the longer toy-model checks; tests marked `cuda` need a GPU.
