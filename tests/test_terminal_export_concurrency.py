"""Two exporters of one cell must not share a temporary archive.

On 29 Oct 2026 the final checkpoint's export (uncompressed, async checkpoint
thread) and the end-of-run export (compressed, main thread) both wrote
``<npz>.tmp.npz``; the archive that was renamed into place carried the other
writer's deflate stream in the middle of its coordinates.
"""
import threading
import zipfile

import numpy as np

from tps_cofolding.evaluation.tps.fes_runner import _save_terminal_ensemble_npz


def _arguments(coords, compress):
    n = len(coords)
    return dict(coords=coords, weights=np.full(n, 1.0 / n), sample_cvs=np.zeros((n, 2)),
                cv_names=('a', 'b'), reweight_method='opes_on_the_fly', sample_times=np.arange(n),
                partial=not compress, compress=compress)


def test_concurrent_writers_leave_one_whole_archive(tmp_path):
    rng = np.random.default_rng(0)
    plain = rng.normal(size=(400, 300, 3)).astype(np.float32)
    packed = rng.normal(size=(400, 300, 3)).astype(np.float32)
    out = tmp_path / 'tps_terminal_ensemble.npz'
    start = threading.Barrier(2)
    errors = []

    def write(coords, compress):
        try:
            start.wait()
            _save_terminal_ensemble_npz(out, **_arguments(coords, compress))
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=write, args=(plain, False)),
               threading.Thread(target=write, args=(packed, True))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    with zipfile.ZipFile(out) as zf:
        assert zf.testzip() is None  # every member's CRC matches its bytes
    got = np.load(out)['coords']
    assert np.array_equal(got, plain) or np.array_equal(got, packed)
    assert sorted(p.name for p in tmp_path.iterdir()) == [out.name]


def test_failed_write_removes_its_temporary_file(tmp_path, monkeypatch):
    def broken(path, **payload):
        open(path, 'wb').write(b'partial')
        raise OSError('disk full')

    monkeypatch.setattr(np, 'savez', broken)
    out = tmp_path / 'tps_terminal_ensemble.npz'
    try:
        _save_terminal_ensemble_npz(out, **_arguments(np.zeros((2, 3, 3), np.float32), False))
    except OSError:
        pass
    assert list(tmp_path.iterdir()) == []
