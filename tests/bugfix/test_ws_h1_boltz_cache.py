"""WS-H1: behavioral tests for untested Boltz cache/checkpoint modules."""

from __future__ import annotations

import json
import logging
import os
import pickle
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import torch.utils.checkpoint as checkpoint_mod

from tps_cofolding.backends.boltz.all_atom_batch import ATOMS_PER_WINDOW
from tps_cofolding.backends.boltz.all_atom_checkpoint import (
    expand_boltz_state_dict_for_all_atom,
    load_boltz2_all_atom_checkpoint,
)
from tps_cofolding.backends.boltz.boltz_prep_validation import all_atom_inventory_path
from tps_cofolding.backends.boltz.cache_paths import default_boltz_cache_dir
from tps_cofolding.backends.boltz.cache_topology import (
    CacheTopologyBundle,
    boltz_prep_processed_dir,
    load_cache_topology_bundle,
    warn_if_mask_real_count_mismatch,
)
from tps_cofolding.backends.boltz.checkpointing import non_reentrant_activation_checkpoint
from tps_cofolding.backends.boltz.prep_disk_cache import (
    apply_prep_disk_lru,
    get_prep_disk_max_entries,
    maybe_evict_oldest_prep,
    touch_prep_entry,
)
from tps_cofolding.backends.boltz.tps_checkpoint import (
    checkpoint_to_init_traj,
    initial_traj_tensor,
    load_tps_checkpoint_npz,
    trajectory_checkpoint_callback,
    write_tps_checkpoint_npz,
)
from tps_cofolding.io.all_atom_topology import AllAtomTopology


# --- helpers --------------------------------------------------------------------


def _minimal_topo(n_heavy: int = 2, n_h: int = 1) -> AllAtomTopology:
    keys = [("A", 1, "CA"), ("A", 1, "CB")]
    keys += [("A", 1, f"H{i}") for i in range(n_h)]
    heavy_mask = np.array([True, True] + [False] * n_h, dtype=bool)
    parent = np.array([-1, -1] + [0] * n_h, dtype=np.int64)
    heavy_to_all = np.arange(n_heavy, dtype=np.int64)
    z = np.array([6, 6] + [1] * n_h, dtype=np.int64)
    return AllAtomTopology(
        atom_keys=tuple(keys),
        atomic_numbers=z,
        heavy_atom_mask=heavy_mask,
        parent_heavy_index=parent,
        heavy_to_all_index=heavy_to_all,
    )


def _write_inventory(processed_dir: Path, topo: AllAtomTopology) -> None:
    processed_dir.mkdir(parents=True, exist_ok=True)
    with all_atom_inventory_path(processed_dir).open("wb") as fh:
        pickle.dump(topo, fh)


def _setup_topology_cache(
    tmp_path: Path,
    *,
    yaml_stem: str = "target",
    topo: AllAtomTopology | None = None,
) -> tuple[Path, Path]:
    boltz_prep_dir = tmp_path / "prep"
    processed = boltz_prep_dir / f"boltz_prep_{yaml_stem}" / "processed"
    structures = processed / "structures"
    structures.mkdir(parents=True)
    (structures / "rec.npz").write_bytes(b"")
    if topo is not None:
        _write_inventory(processed, topo)
    yaml_path = tmp_path / f"{yaml_stem}.yaml"
    yaml_path.write_text("version: 1\n")
    return boltz_prep_dir, yaml_path


def _make_prep_entry(boltz_prep_dir: Path, stem: str, *, mtime: float | None = None) -> Path:
    processed = boltz_prep_dir / f"boltz_prep_{stem}" / "processed"
    processed.mkdir(parents=True)
    manifest = processed / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    if mtime is not None:
        os.utime(manifest, (mtime, mtime))
    return manifest


# --- all_atom_checkpoint.py -----------------------------------------------------


def test_expand_boltz_state_dict_returns_copy_not_alias() -> None:
    state = {"w": torch.tensor([1.0, 2.0])}
    expanded = expand_boltz_state_dict_for_all_atom(state)
    assert expanded == state
    assert expanded is not state
    assert torch.equal(expanded["w"], state["w"])


def test_expand_boltz_state_dict_strict_flag_is_noop() -> None:
    state = {"a": torch.tensor(1.0)}
    out_loose = expand_boltz_state_dict_for_all_atom(state, strict=False)
    out_strict = expand_boltz_state_dict_for_all_atom(state, strict=True)
    assert out_loose.keys() == out_strict.keys()


def test_load_boltz2_all_atom_checkpoint_delegates_to_loader() -> None:
    sentinel = MagicMock(name="boltz_model")
    with patch(
        "tps_cofolding.backends.boltz.utils.load_boltz2_module",
        return_value=sentinel,
    ) as loader:
        got = load_boltz2_all_atom_checkpoint("/fake/ckpt.pt", "cpu")
    loader.assert_called_once_with("/fake/ckpt.pt", "cpu")
    assert got is sentinel


# --- cache_paths.py -------------------------------------------------------------


def test_default_boltz_cache_dir_prefers_boltz_cache_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    custom = tmp_path / "custom_boltz"
    custom.mkdir()
    monkeypatch.setenv("BOLTZ_CACHE", str(custom))
    assert default_boltz_cache_dir() == custom.resolve()


def test_default_boltz_cache_dir_falls_back_to_repo_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("BOLTZ_CACHE", raising=False)
    monkeypatch.delenv("SCRATCH", raising=False)
    from tps_cofolding.config.cache_paths import repo_boltz_cache_dir

    got = default_boltz_cache_dir()
    expected = repo_boltz_cache_dir()
    assert got == expected.resolve()
    assert got.is_absolute()


def test_default_boltz_cache_dir_uses_scratch_when_repo_parent_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing_root = tmp_path / "missing_repo_root"
    missing_cache = missing_root / ".cache"
    monkeypatch.delenv("BOLTZ_CACHE", raising=False)
    monkeypatch.setenv("TPS_COFOLDING_CACHE_ROOT", str(missing_cache))
    monkeypatch.setenv("SCRATCH", str(tmp_path / "scratch"))
    from tps_cofolding.config.cache_paths import repo_cache_root

    repo_cache_root.cache_clear()
    try:
        got = default_boltz_cache_dir()
        assert got == (tmp_path / "scratch" / ".boltz").resolve()
    finally:
        repo_cache_root.cache_clear()


# --- cache_topology.py ----------------------------------------------------------


def test_boltz_prep_processed_dir_layout() -> None:
    got = boltz_prep_processed_dir(
        target_name="ignored",
        yaml_path=Path("/data/foo/bar.yaml"),
        boltz_prep_dir=Path("/cache/prep"),
    )
    assert got == Path("/cache/prep/boltz_prep_bar/processed")


def test_load_cache_topology_bundle_happy_path(tmp_path: Path) -> None:
    topo = _minimal_topo(n_h=1)
    boltz_prep_dir, yaml_path = _setup_topology_cache(tmp_path, topo=topo)
    bundle = load_cache_topology_bundle(
        target_name="target",
        yaml_path=yaml_path,
        boltz_prep_dir=boltz_prep_dir,
    )
    assert isinstance(bundle, CacheTopologyBundle)
    assert bundle.target_name == "target"
    assert bundle.all_atom_topology.n_all == topo.n_all
    assert bundle.all_atom_topology.atom_keys == topo.atom_keys
    assert bundle.n_real == topo.n_all
    assert bundle.n_padded == ((topo.n_all - 1) // ATOMS_PER_WINDOW + 1) * ATOMS_PER_WINDOW
    assert bundle.topo_npz.name == "rec.npz"
    assert bundle.processed_dir.name == "processed"


def test_load_cache_topology_bundle_missing_inventory_strict_raises(
    tmp_path: Path,
) -> None:
    boltz_prep_dir, yaml_path = _setup_topology_cache(tmp_path, topo=None)
    processed = boltz_prep_dir / "boltz_prep_target" / "processed"
    with pytest.raises(FileNotFoundError, match="Missing all-atom inventory"):
        load_cache_topology_bundle(
            target_name="target",
            yaml_path=yaml_path,
            boltz_prep_dir=boltz_prep_dir,
            strict_topology=True,
        )
    assert not all_atom_inventory_path(processed).is_file()


def test_load_cache_topology_bundle_missing_inventory_non_strict_returns_none(
    tmp_path: Path,
) -> None:
    boltz_prep_dir, yaml_path = _setup_topology_cache(tmp_path, topo=None)
    got = load_cache_topology_bundle(
        target_name="target",
        yaml_path=yaml_path,
        boltz_prep_dir=boltz_prep_dir,
        strict_topology=False,
    )
    assert got is None


def test_load_cache_topology_bundle_missing_structures_raises(
    tmp_path: Path,
) -> None:
    topo = _minimal_topo()
    boltz_prep_dir, yaml_path = _setup_topology_cache(tmp_path, topo=topo)
    processed = boltz_prep_dir / "boltz_prep_target" / "processed"
    shutil_rmtree = __import__("shutil").rmtree
    shutil_rmtree(processed / "structures")
    with pytest.raises(FileNotFoundError, match="Missing Boltz structures"):
        load_cache_topology_bundle(
            target_name="target",
            yaml_path=yaml_path,
            boltz_prep_dir=boltz_prep_dir,
        )


def test_warn_if_mask_real_count_mismatch_logs(caplog: pytest.LogCaptureFixture) -> None:
    topo = _minimal_topo(n_h=0)
    bundle = CacheTopologyBundle(
        target_name="t",
        all_atom_topology=topo,
        topo_npz=Path("/fake.npz"),
        processed_dir=Path("/fake/processed"),
        n_real=topo.n_all,
        n_padded=32,
    )
    with caplog.at_level(logging.WARNING):
        warn_if_mask_real_count_mismatch(
            target_name="t", mask_real_count=bundle.n_real, bundle=bundle,
        )
    assert not caplog.records

    with caplog.at_level(logging.WARNING):
        warn_if_mask_real_count_mismatch(
            target_name="t", mask_real_count=bundle.n_real + 1, bundle=bundle,
        )
    assert any("mask real count" in rec.message for rec in caplog.records)


# --- checkpointing.py -------------------------------------------------------------


def test_non_reentrant_activation_checkpoint_defaults_use_reentrant_false() -> None:
    seen: list[bool | None] = []
    original = checkpoint_mod.checkpoint

    def _spy(*args, use_reentrant=None, **kwargs):
        seen.append(use_reentrant)
        return args[0]() if args and callable(args[0]) else None

    checkpoint_mod.checkpoint = _spy
    try:
        with non_reentrant_activation_checkpoint():
            checkpoint_mod.checkpoint(lambda: 1)
        assert seen == [False]
        checkpoint_mod.checkpoint(lambda: 2, use_reentrant=True)
        assert seen == [False, True]
    finally:
        checkpoint_mod.checkpoint = original


def test_non_reentrant_activation_checkpoint_restores_original() -> None:
    original = checkpoint_mod.checkpoint
    with non_reentrant_activation_checkpoint():
        assert checkpoint_mod.checkpoint is not original
    assert checkpoint_mod.checkpoint is original


# --- prep_disk_cache.py ---------------------------------------------------------


def test_get_prep_disk_max_entries_defaults_and_parses() -> None:
    assert get_prep_disk_max_entries({}) == 0
    assert get_prep_disk_max_entries({"boltz_prep_disk_max_entries": 5}) == 5
    assert get_prep_disk_max_entries({"boltz_prep_disk_max_entries": -3}) == 0
    assert get_prep_disk_max_entries({"boltz_prep_disk_max_entries": "bad"}, default=7) == 7


def test_maybe_evict_oldest_prep_noop_when_disabled(tmp_path: Path) -> None:
    boltz_prep_dir = tmp_path / "prep"
    _make_prep_entry(boltz_prep_dir, "a")
    maybe_evict_oldest_prep(boltz_prep_dir, max_entries=0)
    assert (boltz_prep_dir / "boltz_prep_a").is_dir()


def test_maybe_evict_oldest_prep_removes_lru_entry(tmp_path: Path) -> None:
    boltz_prep_dir = tmp_path / "prep"
    now = time.time()
    _make_prep_entry(boltz_prep_dir, "oldest", mtime=now - 300)
    _make_prep_entry(boltz_prep_dir, "middle", mtime=now - 200)
    _make_prep_entry(boltz_prep_dir, "newest", mtime=now - 100)

    maybe_evict_oldest_prep(
        boltz_prep_dir, max_entries=2, stem_to_keep="incoming",
    )

    assert not (boltz_prep_dir / "boltz_prep_oldest").exists()
    assert not (boltz_prep_dir / "boltz_prep_middle").exists()
    assert (boltz_prep_dir / "boltz_prep_newest").is_dir()


def test_touch_prep_entry_writes_sidecar(tmp_path: Path) -> None:
    boltz_prep_dir = tmp_path / "prep"
    boltz_prep_dir.mkdir()
    touch_prep_entry(boltz_prep_dir, "foo")
    sidecar = boltz_prep_dir / ".prep_lru_index.json"
    assert sidecar.is_file()
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    assert "foo" in data
    assert isinstance(data["foo"], float)


def test_apply_prep_disk_lru_disk_hit_only_touches(tmp_path: Path) -> None:
    boltz_prep_dir = tmp_path / "prep"
    _make_prep_entry(boltz_prep_dir, "existing", mtime=time.time() - 1000)
    _make_prep_entry(boltz_prep_dir, "other", mtime=time.time() - 2000)

    apply_prep_disk_lru(boltz_prep_dir, "existing", max_entries=1)

    assert (boltz_prep_dir / "boltz_prep_existing").is_dir()
    assert (boltz_prep_dir / "boltz_prep_other").is_dir()
    sidecar = json.loads((boltz_prep_dir / ".prep_lru_index.json").read_text())
    assert "existing" in sidecar


def test_apply_prep_disk_lru_miss_evicts_then_registers(tmp_path: Path) -> None:
    boltz_prep_dir = tmp_path / "prep"
    now = time.time()
    _make_prep_entry(boltz_prep_dir, "old", mtime=now - 300)
    _make_prep_entry(boltz_prep_dir, "keep", mtime=now - 100)

    apply_prep_disk_lru(boltz_prep_dir, "new_one", max_entries=2)

    assert not (boltz_prep_dir / "boltz_prep_old").exists()
    assert (boltz_prep_dir / "boltz_prep_keep").is_dir()
    sidecar = json.loads((boltz_prep_dir / ".prep_lru_index.json").read_text())
    assert "new_one" in sidecar


# --- tps_checkpoint.py ------------------------------------------------------------


def test_write_and_load_tps_checkpoint_roundtrip(tmp_path: Path, device: torch.device) -> None:
    traj = torch.randn(4, 1, 5, 3, device=device)
    out_npz = tmp_path / "ckpt.npz"
    assert write_tps_checkpoint_npz(traj, out_npz, mc_step=42)
    coords, mc_step = load_tps_checkpoint_npz(out_npz)
    assert mc_step == 42
    assert coords.shape == (4, 5, 3)
    assert coords.dtype == np.float32
    assert np.allclose(coords, traj[:, 0].detach().cpu().numpy(), atol=1e-5)


def test_write_tps_checkpoint_refuses_all_nonfinite(
    tmp_path: Path, device: torch.device, capsys: pytest.CaptureFixture[str],
) -> None:
    traj = torch.full((3, 1, 2, 3), float("nan"), device=device)
    out_npz = tmp_path / "bad.npz"
    assert write_tps_checkpoint_npz(traj, out_npz, mc_step=1) is False
    assert not out_npz.exists()
    assert "no finite coordinates" in capsys.readouterr().err


def test_checkpoint_to_init_traj_builds_gpu_tensor(
    mock_boltz_core, device: torch.device,
) -> None:
    coords = np.random.randn(4, 4, 3).astype(np.float32)
    init_traj, init_sigmas, mc_step = checkpoint_to_init_traj(
        coords, core=mock_boltz_core, device=device, mc_step=7,
    )
    assert init_traj.shape == (4, 1, 4, 3)
    assert init_traj.device == device
    assert len(init_sigmas) == 3
    assert mc_step == 7


def test_checkpoint_to_init_traj_rejects_too_few_frames(
    mock_boltz_core, device: torch.device,
) -> None:
    coords = np.zeros((1, 4, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="at least 2 frames"):
        checkpoint_to_init_traj(coords, core=mock_boltz_core, device=device)


def test_trajectory_checkpoint_callback_writes_latest(
    tmp_path: Path, device: torch.device,
) -> None:
    cb = trajectory_checkpoint_callback(tmp_path, verbose_log=True)
    traj = torch.randn(3, 1, 2, 3, device=device)
    cb(12, traj)
    ck_dir = tmp_path / "trajectory_checkpoints"
    tagged = ck_dir / "tps_mc_step_00000012.npz"
    latest = ck_dir / "latest.npz"
    last_only = ck_dir / "last_frame_only.npz"
    assert tagged.is_file()
    assert latest.is_file()
    assert last_only.is_file()
    coords, mc_step = load_tps_checkpoint_npz(latest)
    assert mc_step == 12
    assert coords.shape[0] == 3


def test_initial_traj_tensor_shape_and_sigmas(mock_boltz_core) -> None:
    traj, sigmas = initial_traj_tensor(mock_boltz_core, n_steps=2)
    assert traj.shape[0] == 3
    assert traj.shape[1] == 1
    assert traj.shape[-1] == 3
    assert len(sigmas) == 2
    assert all(isinstance(s, float) for s in sigmas)
