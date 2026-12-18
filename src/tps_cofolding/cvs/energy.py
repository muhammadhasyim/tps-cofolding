"""The AMARO energy of a structure as a CV (heavy atoms, on the GPU).

AMARO (compsciencelab; TensorNet, 1 layer, 5 Å cutoff) is a coarse-grained
protein potential: it sees heavy atoms only, typed by element and number of
bonded hydrogens, and was force-matched on mdCATH at 320--450 K. Its absolute
energy is therefore an arbitrary offset -- only differences carry meaning --
and the CVs here report energies relative to the native structure.

Three dump CVs share one model pass per coordinate batch:

``amaro_energy``
    ``U(x) - U(native)`` in kJ/mol.
``amaro_force_sq``
    ``|grad U|^2`` in (kJ/mol/Å)^2.
``amaro_laplacian``
    Hutchinson estimate of ``laplacian U`` in kJ/mol/Å^2 (Hessian-vector
    products by central differences of the force).

The last two give the configurational temperature
``k_B T_conf = <|grad U|^2> / <laplacian U>``, which equals the sampling
temperature only when the ensemble is Boltzmann under ``U`` -- a test that needs
no model likelihood.

Everything on the call path stays on the device: bead types, indices and the
neighbour search are tensors, so no host synchronisation happens per batch.
The neighbour list replaces torchmd-net's Triton kernel with a per-walker
top-k search in plain torch: it never pairs atoms across walkers (the Triton
kernel scans every pair of the flattened batch) and stays exact under
autograd.
"""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from tps_cofolding.cvs.batch import collecting
from tps_cofolding.cvs.live_atoms import LiveAtomTable

logger = logging.getLogger(__name__)

__all__ = [
    "AMARO_BEAD_TYPE_MAP",
    "AMARO_CV_NAMES",
    "AMARO_POSTHOC_NAMES",
    "AmaroEvaluator",
    "amaro_bead_types",
    "default_amaro_checkpoint",
    "load_amaro_model",
    "make_amaro_cv_functions",
]

AMARO_CV_NAMES = ("amaro_energy", "amaro_force_sq", "amaro_laplacian")
#: Names :meth:`AmaroEvaluator.evaluate` can return. ``amaro_virial`` is
#: ``sum (x - xbar) . grad U`` (kJ/mol); its ensemble mean over
#: ``(3 n - 3) k_B`` is a temperature that weights every mode equally. It is
#: an ensemble diagnostic, not a collective variable, so it is kept out of
#: ``AMARO_CV_NAMES``.
AMARO_POSTHOC_NAMES = (*AMARO_CV_NAMES, "amaro_virial")
KCAL_TO_KJ = 4.184

# AMARO v1 embedding map (data/mdcath_noh/utils.py::nohcgmap of the AMARO repository).
AMARO_BEAD_TYPE_MAP: dict[str, int] = {
    "CH0": 1, "CH1": 2, "CH2": 3, "CH3": 4,
    "NH0": 5, "NH1": 6, "NH2": 7, "NH3": 8,
    "OH0": 9, "OH1": 10, "SH0": 11, "SH1": 12,
}

_BACKBONE = {"N": 1, "CA": 1, "C": 0, "O": 0}
# Heavy-atom hydrogen counts in CHARMM protonation, the convention of the
# mdCATH trajectories AMARO was trained on (checked against the typed PSFs in
# data/ff_proteins/noh of the AMARO repository).
_SIDECHAIN_H: dict[str, dict[str, int]] = {
    "ALA": {"CB": 3},
    "ARG": {"CB": 2, "CG": 2, "CD": 2, "NE": 1, "CZ": 0, "NH1": 2, "NH2": 2},
    "ASN": {"CB": 2, "CG": 0, "OD1": 0, "ND2": 2},
    "ASP": {"CB": 2, "CG": 0, "OD1": 0, "OD2": 0},
    "ASH": {"CB": 2, "CG": 0, "OD1": 0, "OD2": 1},
    "CYS": {"CB": 2, "SG": 1},
    "CYX": {"CB": 2, "SG": 0},
    "GLN": {"CB": 2, "CG": 2, "CD": 0, "OE1": 0, "NE2": 2},
    "GLU": {"CB": 2, "CG": 2, "CD": 0, "OE1": 0, "OE2": 0},
    "GLH": {"CB": 2, "CG": 2, "CD": 0, "OE1": 0, "OE2": 1},
    "GLY": {"CA": 2},
    "HSD": {"CB": 2, "CG": 0, "ND1": 1, "CD2": 1, "CE1": 1, "NE2": 0},
    "HSE": {"CB": 2, "CG": 0, "ND1": 0, "CD2": 1, "CE1": 1, "NE2": 1},
    "HSP": {"CB": 2, "CG": 0, "ND1": 1, "CD2": 1, "CE1": 1, "NE2": 1},
    "ILE": {"CB": 1, "CG1": 2, "CG2": 3, "CD1": 3, "CD": 3},
    "LEU": {"CB": 2, "CG": 1, "CD1": 3, "CD2": 3},
    "LYS": {"CB": 2, "CG": 2, "CD": 2, "CE": 2, "NZ": 3},
    "MET": {"CB": 2, "CG": 2, "SD": 0, "CE": 3},
    "PHE": {"CB": 2, "CG": 0, "CD1": 1, "CD2": 1, "CE1": 1, "CE2": 1, "CZ": 1},
    "PRO": {"N": 0, "CB": 2, "CG": 2, "CD": 2},
    "SER": {"CB": 2, "OG": 1},
    "THR": {"CB": 1, "OG1": 1, "CG2": 3},
    "TRP": {
        "CB": 2, "CG": 0, "CD1": 1, "CD2": 0, "NE1": 1, "CE2": 0,
        "CE3": 1, "CZ2": 1, "CZ3": 1, "CH2": 1,
    },
    "TYR": {
        "CB": 2, "CG": 0, "CD1": 1, "CD2": 1, "CE1": 1, "CE2": 1, "CZ": 0, "OH": 1,
    },
    "VAL": {"CB": 1, "CG1": 3, "CG2": 3},
}
# CHARMM's neutral HIS default is HSD; AMBER names map onto the CHARMM forms.
_RESIDUE_ALIAS = {"HIS": "HSD", "HID": "HSD", "HIE": "HSE", "HIP": "HSP"}
_DISULFIDE_MAX_ANGSTROM = 2.5


def _template_h(res_name: str, atom_name: str) -> int | None:
    res = _RESIDUE_ALIAS.get(res_name, res_name)
    side = _SIDECHAIN_H.get(res)
    if side is None:
        return None
    if atom_name in side:
        return side[atom_name]
    if atom_name == "OXT":
        return 0
    return _BACKBONE.get(atom_name)


def amaro_bead_types(
    table: LiveAtomTable,
    *,
    reference_coords: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """AMARO bead type per live slot, and the mask of slots AMARO scores.

    Only heavy atoms of standard protein residues are scored: AMARO was
    trained on proteins, so ligands, ions and padding are excluded.

    Hydrogen counts come from the topology's bonds when it has explicit
    hydrogens, otherwise from CHARMM residue templates with charged termini
    (``NH3+`` / ``COO-``) per chain, and with a CYS ``SG`` bonded to another
    ``SG`` (within 2.5 Å in ``reference_coords``) typed as a disulfide.

    Returns
    -------
    tuple
        ``(z, mask)``: ``(N,)`` int64 bead types (0 where masked) and ``(N,)``
        bool mask over the live slots.

    Raises
    ------
    ValueError
        A protein heavy atom the templates do not cover, which would otherwise
        be typed silently wrong.
    """
    mask = table.is_protein.copy()
    n = table.n_live
    h = np.zeros(n, dtype=np.int64)
    idx = np.flatnonzero(mask)
    if table.bonded_h is not None:
        h[idx] = table.bonded_h[idx]
    else:
        unknown: list[str] = []
        for i in idx:
            val = _template_h(str(table.res_name[i]), str(table.atom_name[i]))
            if val is None:
                unknown.append(f"{table.res_name[i]}:{table.atom_name[i]}")
                continue
            h[i] = val
        if unknown:
            raise ValueError(
                "AMARO templates do not cover protein atoms "
                f"{sorted(set(unknown))[:12]}; add them to _SIDECHAIN_H",
            )
        _apply_termini(table, mask, h)
        if reference_coords is not None:
            _apply_disulfides(table, mask, h, np.asarray(reference_coords, dtype=np.float64))
    z = np.zeros(n, dtype=np.int64)
    for i in idx:
        key = f"{table.element[i]}H{int(h[i])}"
        if key not in AMARO_BEAD_TYPE_MAP:
            raise ValueError(
                f"no AMARO bead type for {table.res_name[i]}:{table.atom_name[i]} "
                f"({key})",
            )
        z[i] = AMARO_BEAD_TYPE_MAP[key]
    return z, mask


def _apply_termini(table: LiveAtomTable, mask: np.ndarray, h: np.ndarray) -> None:
    """Charged N-termini: the first N of each chain carries two more hydrogens
    than a backbone amide (NH -> NH3+; proline's N -> NH2+)."""
    first_seen: dict[str, int] = {}
    for i in np.flatnonzero(mask):
        chain = str(table.chain[i])
        resseq = int(table.resseq[i])
        if chain not in first_seen or resseq < first_seen[chain]:
            first_seen[chain] = resseq
    for i in np.flatnonzero(mask):
        if table.atom_name[i] != "N":
            continue
        if int(table.resseq[i]) == first_seen[str(table.chain[i])]:
            h[i] += 2


def _apply_disulfides(
    table: LiveAtomTable,
    mask: np.ndarray,
    h: np.ndarray,
    ref: np.ndarray,
) -> None:
    sg = [
        int(i)
        for i in np.flatnonzero(mask)
        if table.atom_name[i] == "SG" and table.element[i] == "S"
    ]
    if len(sg) < 2:
        return
    pos = ref[sg]
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    for a, row in zip(sg, d, strict=True):
        if float(row.min()) < _DISULFIDE_MAX_ANGSTROM:
            h[a] = 0


# ---- model -----------------------------------------------------------------


AMARO_CHECKPOINT_ENV = "TPS_AMARO_CKPT"


def default_amaro_checkpoint() -> Path:
    """The AMARO weights named by the environment variable ``TPS_AMARO_CKPT``.

    There is no built-in location: without an explicit ``checkpoint`` (``study.amaro.checkpoint`` of a campaign)
    and without the variable this raises.
    """
    env = os.environ.get(AMARO_CHECKPOINT_ENV)
    if env:
        return Path(env)
    raise FileNotFoundError(
        "the AMARO weights are not named: give checkpoint= (study.amaro.checkpoint in a campaign) or set "
        f"{AMARO_CHECKPOINT_ENV} to amaro_v1.0.ckpt (huggingface compsciencelab/AMARO)"
    )


def _import_torchmdnet() -> None:
    try:
        import torchmdnet  # noqa: F401, PLC0415
    except ImportError:
        raise ImportError(
            "the AMARO energy needs torchmd-net (https://github.com/torchmd/torchmd-net; the paper's runs "
            "used v2.6.2), which is not importable: install it, or put a clone of it on PYTHONPATH (it is "
            "pure python; loading the model needs torch, triton and lightning_utilities only)",
        ) from None


class _WalkerTopKDistance(nn.Module):
    """Static-shape neighbour list for ``B`` equal-size structures, in plain torch.

    Drop-in for torchmd-net's ``OptimizedDistance`` with ``loop=True`` and
    static shapes: every atom lists its ``k`` nearest atoms of the *same*
    walker (itself included, at distance 0), and pairs at or beyond the cutoff
    are returned as ``(-1, -1)``. Distances and vectors are recomputed from
    ``pos`` with differentiable ops, so second derivatives are exact.
    """

    def __init__(self, cutoff: float, k: int) -> None:
        super().__init__()
        self.cutoff = float(cutoff)
        self.k = int(k)
        self.n_per_walker = 0
        self.overflow = torch.zeros((), dtype=torch.bool)

    def forward(
        self,
        pos: torch.Tensor,
        batch: torch.Tensor | None = None,
        box: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del batch, box
        n = int(self.n_per_walker)
        n_walkers = int(pos.shape[0]) // n
        k = min(self.k, n)
        x = pos.reshape(n_walkers, n, 3)
        with torch.no_grad():
            d2 = torch.cdist(x.detach(), x.detach()).square_()
            d2k, nbr = torch.topk(d2, k, dim=-1, largest=False)
            if k == self.k:
                # A k-th neighbour still inside the cutoff means some pair was
                # dropped; recorded on device and checked by tests/benchmarks.
                self.overflow = self.overflow.to(pos.device) | (
                    d2k[..., -1] < self.cutoff**2
                ).any()
            offset = (torch.arange(n_walkers, device=pos.device) * n).view(-1, 1, 1)
            src = (torch.arange(n, device=pos.device).view(1, n, 1) + offset).expand_as(nbr)
            dst = nbr + offset
            keep = d2k < self.cutoff**2
            src = torch.where(keep, src, -1).reshape(-1)
            dst = torch.where(keep, dst, -1).reshape(-1)
        safe_src = src.clamp_min(0)
        safe_dst = dst.clamp_min(0)
        vec = pos[safe_src] - pos[safe_dst]
        is_self = (safe_src == safe_dst) | (src < 0)
        sq = (vec * vec).sum(-1)
        # Double-where keeps sqrt's gradient finite on self pairs and padding.
        weight = torch.where(is_self, torch.zeros_like(sq), torch.sqrt(torch.where(is_self, torch.ones_like(sq), sq)))
        vec = torch.where(is_self.unsqueeze(-1), torch.zeros_like(vec), vec)
        edge_index = torch.stack([src, dst]).to(torch.long)
        return edge_index, weight, vec


def load_amaro_model(
    checkpoint: str | Path | None = None,
    *,
    device: torch.device | str = "cuda",
) -> nn.Module:
    """AMARO TensorNet in eval mode with the per-walker neighbour list.

    The returned module is called as ``model(z, pos, batch)`` and returns the
    ``(n_walkers, 1)`` energy in kcal/mol; set
    ``model.representation_model.distance.n_per_walker`` first.
    """
    _import_torchmdnet()
    from torchmdnet.models.model import load_model  # noqa: PLC0415

    ckpt = Path(checkpoint) if checkpoint is not None else default_amaro_checkpoint()
    if not ckpt.is_file():
        raise FileNotFoundError(
            f"AMARO checkpoint not found: {ckpt} (huggingface compsciencelab/AMARO, "
            "amaro_v1.0.ckpt)",
        )
    model = load_model(str(ckpt), derivative=False, static_shapes=True, check_errors=False)
    if model.prior_model is not None:
        raise ValueError(f"{ckpt}: AMARO checkpoints carry no prior model; this one does")
    rep = model.representation_model
    rep.distance = _WalkerTopKDistance(
        cutoff=float(rep.distance.cutoff_upper), k=int(abs(rep.distance.max_num_pairs)),
    )
    model.to(device)
    model.eval()
    model.requires_grad_(False)
    return model


def _native_problem(scored: torch.Tensor, min_sep: float = 0.5) -> str | None:
    """Why a native cannot anchor energies (non-finite or overlapping atoms), else None."""
    if not bool(torch.isfinite(scored).all()):
        return "non-finite scored atoms"
    d = torch.cdist(scored.unsqueeze(0), scored.unsqueeze(0))[0]
    d.fill_diagonal_(float("inf"))
    n_close = int((d < min_sep).sum()) // 2
    if n_close:
        return f"{n_close} scored atom pairs closer than {min_sep} Å"
    return None


@dataclass
class _Cached:
    key: tuple[Any, ...]
    values: dict[str, torch.Tensor]
    #: The coordinates the values belong to: the key (address, version, shape)
    #: is necessary, not sufficient -- a fresh tensor the allocator places at a
    #: freed tensor's address has the same key at version 0.
    coords: torch.Tensor


class AmaroEvaluator:
    """Batched AMARO energy, force norm and Laplacian over walker coordinates.

    Parameters
    ----------
    z, mask
        From :func:`amaro_bead_types`, over the live slots.
    device
        Where the model and index tensors live (the kernel's device).
    reference_coords
        Native live coordinates ``(N, 3)`` Å; ``U(native)`` is subtracted from
        every energy. Without it energies are the raw (offset-arbitrary) model
        output.
    max_atoms_per_call
        Walkers are evaluated in chunks of at most this many scored atoms.
        TensorNet carries a 3x3 tensor per channel on each of up to 64 edges
        per atom (~0.3 MB per atom per intermediate), so 4k atoms keeps a pass
        near 1--2 GiB; derivative passes use a quarter of it, since the
        double-backward graph is several times larger.
    hutchinson_probes
        Rademacher probes per structure for the Laplacian estimate.
    fd_step
        Displacement (Å) of the central difference giving each Hessian-vector
        product. At 0.01 Å the truncation bias of the Laplacian is ~0.3%
        against double-backward autograd on the same probes; much smaller
        steps lose to float32 rounding of the displaced coordinates.
    seed
        Seeds the probe generator, so the Laplacian column is reproducible.
    compile_model
        ``torch.compile`` the energy (and, through AOTAutograd, its gradient).
        Chunks are padded to one fixed walker count so each pass compiles once.
    """

    def __init__(
        self,
        z: np.ndarray,
        mask: np.ndarray,
        *,
        device: torch.device | str,
        checkpoint: str | Path | None = None,
        reference_coords: np.ndarray | torch.Tensor | None = None,
        max_atoms_per_call: int = 1 << 12,
        hutchinson_probes: int = 4,
        fd_step: float = 1e-2,
        seed: int = 0,
        model: nn.Module | None = None,
        compile_model: bool = False,
        allow_parallel_scatter: bool = False,
    ) -> None:
        self.device = torch.device(device)
        idx = np.flatnonzero(np.asarray(mask, dtype=bool))
        if idx.size == 0:
            raise ValueError("no protein heavy atoms to score with AMARO")
        self.idx = torch.as_tensor(idx, dtype=torch.long, device=self.device)
        self.z = torch.as_tensor(np.asarray(z)[idx], dtype=torch.long, device=self.device)
        self.n_atoms = int(idx.size)
        self.model = model if model is not None else load_amaro_model(checkpoint, device=self.device)
        self.distance: _WalkerTopKDistance = self.model.representation_model.distance
        self.max_atoms_per_call = int(max_atoms_per_call)
        self.hutchinson_probes = int(hutchinson_probes)
        self.fd_step = float(fd_step)
        self._gen = torch.Generator(device=self.device)
        self._gen.manual_seed(int(seed))
        self._batch_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._cache: _Cached | None = None
        self.compile_model = bool(compile_model)
        self.allow_parallel_scatter = bool(allow_parallel_scatter)
        self._core = (
            torch.compile(self._model_energy_core, dynamic=False)
            if self.compile_model
            else self._model_energy_core
        )
        self.u_offset = torch.zeros((), dtype=torch.float64, device=self.device)
        self.offset_is_native = False
        if reference_coords is not None:
            ref = torch.as_tensor(reference_coords, dtype=torch.float32, device=self.device)
            problem = _native_problem(ref.index_select(0, self.idx))
            if problem is None:
                u_ref = self._energy_only(ref.unsqueeze(0))[0].detach()
                if bool(torch.isfinite(u_ref)):  # one host read, at build time
                    self.u_offset = u_ref
                    self.offset_is_native = True
                else:
                    problem = "its energy is not finite"
            if problem is not None:
                # Cached natives can park unresolved atoms on one placeholder
                # point; U(native) is then meaningless, not merely offset.
                logger.warning(
                    "AMARO: native reference unusable (%s); reporting raw energies "
                    "(offset arbitrary but identical across walkers)", problem,
                )

    # -- helpers ---------------------------------------------------------------

    def _flat_inputs(self, n_walkers: int) -> tuple[torch.Tensor, torch.Tensor]:
        hit = self._batch_cache.get(n_walkers)
        if hit is None:
            z = self.z.repeat(n_walkers)
            batch = torch.arange(n_walkers, device=self.device).repeat_interleave(self.n_atoms)
            hit = (z, batch)
            self._batch_cache[n_walkers] = hit
        return hit

    def _model_energy(self, pos_flat: torch.Tensor, n_walkers: int) -> torch.Tensor:
        """``TorchMD_Net.forward`` with the per-molecule sum done by reshape.

        The stock output reduction sizes its scatter with
        ``batch.max().item()``, a host sync on every call; every walker here has
        the same atoms, so the sum is a reshape.
        """
        z, batch = self._flat_inputs(n_walkers)
        self.distance.n_per_walker = self.n_atoms
        return self._core(pos_flat, z, batch, n_walkers)

    def _model_energy_core(
        self,
        pos_flat: torch.Tensor,
        z: torch.Tensor,
        batch: torch.Tensor,
        n_walkers: int,
    ) -> torch.Tensor:
        m = self.model
        x, v, z, pos, batch = m.representation_model(z, pos_flat, batch)
        x = m.output_model.pre_reduce(x, v, z, pos, batch)
        if m.std is not None:
            x = x * m.std
        energy = x.reshape(n_walkers, self.n_atoms).sum(-1)
        if m.mean is not None:
            energy = energy + m.mean
        energy = m.output_model.post_reduce(energy)
        return energy.to(torch.float64) * KCAL_TO_KJ

    def _grad(self, pos_flat: torch.Tensor, n_walkers: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Energy and its gradient (kJ/mol, kJ/mol/Å), first-order graph only."""
        with torch.inference_mode(False), torch.enable_grad():
            pos = pos_flat.detach().clone().requires_grad_(True)
            u = self._model_energy(pos, n_walkers)
            (g,) = torch.autograd.grad(u.sum(), pos)
        return u.detach(), g.detach()

    @contextlib.contextmanager
    def _scatter_context(self):
        """Allow multi-SM atomic scatter for passive dump-only AMARO CVs."""
        if (
            not self.allow_parallel_scatter
            or os.environ.get("TPS_AMARO_STRICT_DETERMINISTIC", "0").strip().lower() in {"1", "true", "yes", "on"}
            or not hasattr(torch, "are_deterministic_algorithms_enabled")
        ):
            yield
            return
        prev = bool(torch.are_deterministic_algorithms_enabled())
        if not prev:
            yield
            return
        prev_warn = bool(getattr(torch, "is_deterministic_algorithms_warn_only_enabled", lambda: False)())
        torch.use_deterministic_algorithms(False)
        try:
            yield
        finally:
            torch.use_deterministic_algorithms(prev, warn_only=prev_warn)

    def _chunks(self, n_walkers: int, *, derivatives: bool = False, fused_hvp: bool = False) -> list[tuple[int, int]]:
        div = 12 if fused_hvp else (4 if derivatives else 1)
        budget = self.max_atoms_per_call // div
        per = max(1, budget // self.n_atoms)
        return [(s, min(s + per, n_walkers)) for s in range(0, n_walkers, per)]

    def _blocks(self, sel: torch.Tensor, *, derivatives: bool = False, fused_hvp: bool = False):
        """``(block, n_real)`` walker blocks; padded to a fixed size when compiled."""
        spans = self._chunks(int(sel.shape[0]), derivatives=derivatives, fused_hvp=fused_hvp)
        per = spans[0][1] - spans[0][0] if spans else 1
        for s, e in spans:
            blk = sel[s:e]
            if self.compile_model and e - s < per:
                # Dummy walkers (atoms 10 Å apart: no neighbours) fill the tail.
                pad = torch.zeros((per - (e - s), *blk.shape[1:]), device=blk.device, dtype=blk.dtype)
                pad[..., 0] = torch.arange(self.n_atoms, device=blk.device, dtype=blk.dtype) * 10.0
                blk = torch.cat([blk, pad])
            yield blk, e - s

    def _select(self, coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Scored atoms as float32, with non-finite walkers swapped for a dummy.

        The dummy spaces atoms 10 Å apart along x, so it has no neighbours and
        no zero-length pairs; its rows are overwritten with NaN afterwards.
        """
        sel = coords.detach().index_select(1, self.idx).to(torch.float32)
        finite = torch.isfinite(sel).all(dim=-1).all(dim=-1)
        dummy = torch.zeros_like(sel[:1])
        dummy[..., 0] = torch.arange(self.n_atoms, device=sel.device, dtype=sel.dtype) * 10.0
        return torch.where(finite.view(-1, 1, 1), sel, dummy), finite

    def _energy_only(self, coords: torch.Tensor) -> torch.Tensor:
        with self._scatter_context():
            sel, finite = self._select(coords)
            out = []
            with torch.no_grad():
                for blk, n in self._blocks(sel):
                    out.append(self._model_energy(blk.reshape(-1, 3), int(blk.shape[0]))[:n])
            energy = torch.cat(out)
            return torch.where(finite, energy, torch.full_like(energy, float("nan")))

    # -- public ----------------------------------------------------------------

    def evaluate(
        self,
        coords: torch.Tensor,
        *,
        need: Sequence[str] = AMARO_CV_NAMES,
    ) -> dict[str, torch.Tensor]:
        """Per-walker values for the requested names, each ``(B,)`` float64.

        Non-finite coordinates give NaN rows rather than raising, so one broken
        walker cannot stall a round.
        """
        x = coords if coords.dim() == 3 else coords.unsqueeze(0)
        x = x.to(self.device)
        want_grad = any(
            n in need for n in ("amaro_force_sq", "amaro_laplacian", "amaro_virial")
        )
        want_lap = "amaro_laplacian" in need
        want_virial = "amaro_virial" in need
        if not want_grad:
            energy = self._energy_only(x)
            return {"amaro_energy": energy - self.u_offset}
        with self._scatter_context():
            sel, finite = self._select(x)
            energies, fsq, lap, virial = [], [], [], []
            h = self.fd_step
            fuse_single_probe = want_lap and self.hutchinson_probes == 1
            for blk, n in self._blocks(sel, derivatives=True, fused_hvp=fuse_single_probe):
                nb = int(blk.shape[0])
                pos = blk.reshape(-1, 3)
                if fuse_single_probe:
                    v = torch.randint(
                        0, 2, pos.shape, generator=self._gen, device=self.device,
                    ).to(pos.dtype).mul_(2).sub_(1)
                    pos_3 = torch.cat([pos, pos + h * v, pos - h * v], dim=0)
                    u_3, g_3 = self._grad(pos_3, 3 * nb)
                    u = u_3[:nb]
                    n_coords = int(pos.shape[0])
                    g = g_3[:n_coords]
                    g_plus = g_3[n_coords : 2 * n_coords]
                    g_minus = g_3[2 * n_coords :]
                    hv = (g_plus - g_minus).to(torch.float64) / (2.0 * h)
                    lap.append((hv * v.to(torch.float64)).reshape(nb, -1).sum(-1)[:n])
                else:
                    u, g = self._grad(pos, nb)
                fsq.append((g.to(torch.float64) ** 2).reshape(nb, -1).sum(-1)[:n])
                if want_virial:
                    # padded blocks: only the first n rows are real walkers
                    x64 = blk[:n].to(torch.float64)
                    centred = x64 - x64.mean(dim=1, keepdim=True)
                    virial.append(
                        (centred * g.to(torch.float64).reshape(nb, -1, 3)[:n]).sum((-2, -1)),
                    )
                if want_lap and not fuse_single_probe:
                    # Hutchinson: laplacian = E_v[v . H v]; H v by a central
                    # difference of forces (error O(h^2)), so memory stays that of
                    # one backward pass instead of a double-backward graph.
                    acc = torch.zeros(nb, dtype=torch.float64, device=self.device)
                    for _ in range(self.hutchinson_probes):
                        v = torch.randint(
                            0, 2, pos.shape, generator=self._gen, device=self.device,
                        ).to(pos.dtype).mul_(2).sub_(1)
                        _, g_plus = self._grad(pos + h * v, nb)
                        _, g_minus = self._grad(pos - h * v, nb)
                        hv = (g_plus - g_minus).to(torch.float64) / (2.0 * h)
                        acc += (hv * v.to(torch.float64)).reshape(nb, -1).sum(-1)
                    lap.append((acc / self.hutchinson_probes)[:n])
                energies.append(u[:n])
            energy = torch.cat(energies)
            nan = torch.full_like(energy, float("nan"))
            out = {"amaro_energy": torch.where(finite, energy - self.u_offset, nan)}
            # u is already kJ/mol, so its gradient is kJ/mol/Å.
            out["amaro_force_sq"] = torch.where(finite, torch.cat(fsq), nan)
            if want_lap:
                out["amaro_laplacian"] = torch.where(finite, torch.cat(lap), nan)
            if want_virial:
                out["amaro_virial"] = torch.where(finite, torch.cat(virial), nan)
            return out

    def cached(self, coords: torch.Tensor, names: Sequence[str]) -> dict[str, torch.Tensor]:
        """:meth:`evaluate`, memoised on the coordinate tensor.

        The dump vector calls each AMARO name on the same tensor in turn; the
        key (storage, version counter, shape) makes the second and third calls
        free while any in-place edit or new batch recomputes.
        """
        ver = None if coords.is_inference() else coords._version
        key = (
            coords.data_ptr(), ver, tuple(coords.shape),
            coords.dtype, str(coords.device), tuple(names),
        )
        hit = (
            self._cache is not None and self._cache.key == key
            and torch.equal(self._cache.coords, coords)
        )
        if not hit:
            self._cache = _Cached(
                key=key, values=self.evaluate(coords, need=names), coords=coords.detach().clone(),
            )
        return self._cache.values


def make_amaro_cv_functions(
    table: LiveAtomTable,
    names: Sequence[str],
    *,
    device: torch.device | str,
    reference_coords: np.ndarray | None = None,
    evaluator: AmaroEvaluator | None = None,
    collect_only: bool = False,
    **evaluator_kwargs: Any,
) -> dict[str, Callable[[torch.Tensor], torch.Tensor]]:
    """One callable per requested AMARO name, sharing a single evaluator.

    Each callable maps ``(B, N, 3)`` (or ``(N, 3)``) Å to ``(B,)`` (or a
    scalar) float64 on the coordinate device.

    With ``collect_only`` the model runs only inside
    :func:`~tps_cofolding.cvs.batch.collecting_samples` -- the
    sampler's once-per-round collection, whose values fill the dumps -- and
    every other call (shooting candidates, exchanges, refreshes) gets NaN.
    Use it only for dump CVs; a bias CV must see real values.
    """
    wanted = tuple(n for n in AMARO_CV_NAMES if n in set(names))
    unknown = sorted(set(names) - set(AMARO_CV_NAMES))
    if unknown:
        raise ValueError(f"unknown AMARO CV names {unknown}; expected {AMARO_CV_NAMES}")
    if evaluator is None:
        z, mask = amaro_bead_types(table, reference_coords=reference_coords)
        evaluator = AmaroEvaluator(
            z, mask, device=device, reference_coords=reference_coords, **evaluator_kwargs,
        )

    def _make(name: str) -> Callable[[torch.Tensor], torch.Tensor]:
        def _cv(coords: torch.Tensor) -> torch.Tensor:
            if collect_only and not collecting():
                shape = (int(coords.shape[0]),) if coords.dim() == 3 else ()
                return torch.full(shape, float("nan"), device=coords.device, dtype=torch.float64)
            vals = evaluator.cached(coords, wanted)[name].to(coords.device)
            return vals[0] if coords.dim() == 2 else vals

        _cv.__name__ = name
        _cv.amaro_evaluator = evaluator  # type: ignore[attr-defined]
        return _cv

    return {name: _make(name) for name in wanted}
