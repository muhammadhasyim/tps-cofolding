"""Lightweight OpenMM CUDA + optional bridge smoke tests for adjoint MoE startup."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_ALANINE_PDB = (
    Path(__file__).resolve().parents[5]
    / "third_party"
    / "openmm"
    / "wrappers"
    / "python"
    / "tests"
    / "systems"
    / "alanine-dipeptide-implicit.pdb"
)


def smoke_openmm_cuda_context(
    *,
    device_index: int = 0,
    use_cuda_bridge: bool = False,
    plugin_dir: str | None = None,
    init_torch_first: bool = True,
) -> None:
    """Verify OpenMM CUDA AMOEBA on the FF GPU.

    When *init_torch_first* is True (adjoint MoE default), PyTorch initializes CUDA
    before OpenMM, matching production sharing on clusters that support primary context.
    When False (adjoint SDE default), OpenMM is probed before Boltz/PyTorch load so
    single-GPU runs can use CPU offload during scoring without primary context.

    Raises on failure.
    """
    if init_torch_first:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("smoke_openmm_cuda_context requires CUDA")

        from tps_cofolding.physics.openmm.cuda_bridge_runtime import (
            prepare_openmm_cuda_bridge_context,
        )

        dev = torch.device(f"cuda:{device_index}")
        with torch.cuda.device(dev):
            torch.cuda.init()
            _ = torch.randn(1, device=dev)
            torch.cuda.synchronize()
        os.environ["OPENMM_CUDA_USE_PRIMARY_CONTEXT"] = "1"
        prepare_openmm_cuda_bridge_context(enabled=use_cuda_bridge, platform="CUDA")

    from tps_cofolding.physics.openmm.cuda_bridge_runtime import (
        load_openmm_plugins_from_env,
        prepare_openmm_cuda_bridge_context,
    )

    if not init_torch_first:
        prepare_openmm_cuda_bridge_context(
            enabled=False, platform="CUDA",
        )

    import openmm as mm
    from openmm.app import ForceField, NoCutoff, PDBFile
    from openmm import Platform, VerletIntegrator
    import openmm.unit as unit

    if plugin_dir:
        mm.Platform.loadPluginsFromDirectory(plugin_dir)
    else:
        load_openmm_plugins_from_env(mm)

    if not _ALANINE_PDB.is_file():
        raise FileNotFoundError(f"OpenMM smoke PDB missing: {_ALANINE_PDB}")

    pdb = PDBFile(str(_ALANINE_PDB))
    system = ForceField("amoeba2013.xml").createSystem(
        pdb.topology, nonbondedMethod=NoCutoff
    )
    props = {"DeviceIndex": str(device_index)}
    platform = Platform.getPlatformByName("CUDA")
    context = mm.Context(
        system,
        VerletIntegrator(1.0 * unit.femtoseconds),
        platform,
        props,
    )
    context.setPositions(pdb.positions)
    energy = context.getState(getEnergy=True).getPotentialEnergy()
    logger.info(
        "OpenMM CUDA smoke OK (device %d, bridge=%s): E=%s",
        device_index,
        use_cuda_bridge,
        energy,
    )

    if use_cuda_bridge:
        import torch

        from tps_cofolding.physics.openmm.cuda_bridge_runtime import build_cuda_bridge

        dev = torch.device(f"cuda:{device_index}")
        pos = torch.zeros((system.getNumParticles(), 3), dtype=torch.float64, device=dev)
        for i, p in enumerate(pdb.positions):
            v = p.value_in_unit(unit.nanometer)
            pos[i, 0] = float(v.x) * 10.0
            pos[i, 1] = float(v.y) * 10.0
            pos[i, 2] = float(v.z) * 10.0
        _ = build_cuda_bridge(context, groups=0xFFFFFFFF).evaluate(pos)
        logger.info("openmm_cuda_bridge smoke evaluate OK on device %d", device_index)


def maybe_run_openmm_cuda_smoke(
    *,
    enabled: bool,
    ff_device: Any,
    use_cuda_bridge: bool,
    plugin_dir: str | None = None,
    init_torch_first: bool = True,
) -> None:
    if not enabled:
        return
    import torch

    dev = torch.device(ff_device)
    if dev.type != "cuda":
        return
    idx = 0 if dev.index is None else int(dev.index)
    smoke_openmm_cuda_context(
        device_index=idx,
        use_cuda_bridge=use_cuda_bridge,
        plugin_dir=plugin_dir,
        init_torch_first=init_torch_first,
    )
