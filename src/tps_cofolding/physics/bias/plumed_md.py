"""Faithful PLUMED "MD-code" adapter for the cofolding+TPS generator.

PLUMED is designed to be driven by an MD engine that, every integration
step, hands it the current configuration and asks for the bias.  This
module treats the TPS proposal-move loop as exactly that MD engine: one
proposal move is one PLUMED step (kMC time, see
:mod:`tps_cofolding.evaluation.tps.loop`), and the "positions" PLUMED sees
are the scalar CV values our GPU CV registry already computes -- passed
through PLUMED's own ``EXTRACV`` mechanism (the documented interface for
"collective variables computed in the MD engine", see e.g.
``third_party/plumed2/src/colvar/ExtraCV.cpp`` and the GROMACS lambda-CV
use case in ``third_party/plumed2/regtest/basic/rt-make-extracv``).

Why ``EXTRACV`` instead of dummy atoms
---------------------------------------
An earlier design (see the accompanying plan) sketched packing each CV into
a dummy atom's x-coordinate via ``POSITION``. Once the actual PLUMED command
surface was checked against ``third_party/plumed2/src/core/PlumedMain.cpp``,
``EXTRACV`` turned out to be the *real*, documented mechanism for precisely
this "MD engine computed my own CV" scenario -- no atoms, topology, or unit
plumbing needed at all, and it round-trips through ``getBias``/forces
exactly like a real CV.

Why one PLUMED instance instead of a Live/Evaluator pair
----------------------------------------------------------
The other open question in the plan was how to evaluate ``V(cv_old)`` and
``V(cv_new)`` for the Metropolis test without permanently mutating OPES's
adaptive-sigma / kernel state, then commit only the accepted value.
Empirically (see ``third_party/plumed2/src/core/PlumedMain.cpp:1242-1248``),
PLUMED's ``calc()`` command is sugar for
``prepareCalc(); waitData(); justCalculate(); backwardPropagate(); update();
resetInputs();`` -- and it is specifically ``update()`` that deposits OPES
kernels / advances adaptive statistics (``OPESmetad::update()``). Calling
``performCalcNoUpdate()`` instead of ``calc()`` runs everything **except**
``update()``, i.e. it is a side-effect-free "evaluate the bias at this CV
under the current kernel set" -- exactly the Live/Evaluator split's intent,
with a single kernel instance and no periodic resync logic:

    evaluate(cv):  setStep -> setExtraCV(cv) -> prepareCalc -> performCalcNoUpdate -> getBias
    commit(cv):    evaluate(cv), then cmd("update")  # deposits (subject to PACE)

``setExtraCVForce`` must also be registered for every EXTRACV value (even
though we discard it in the terminal-CV path) -- PLUMED writes the
bias-derivative feedback into whatever buffer was registered via
``setExtraCVForce``, and omitting it segfaults inside ``calc()`` the moment
a bias actually applies a nonzero force to that CV (verified against the
conda-forge PLUMED 2.10 kernel).
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np

__all__ = ["PlumedMDSession", "default_opes_module_path"]


def default_opes_module_path() -> Path:
    """Default location of the compiled ``opes`` PLUMED plugin.

    See ``scripts/build_plumed_opes.sh``. The conda-forge ``plumed`` package
    does not compile the (upstream default-off) ``opes`` module, so
    ``OPES_METAD`` / ``OPES_EXPLORE`` require this plugin to be built once
    and loaded via ``LOAD FILE=...``.
    """
    cache_root = Path(
        os.environ.get(
            "TPS_COFOLDING_CACHE_ROOT",
            Path(__file__).resolve().parents[4] / ".cache",
        ),
    )
    return Path(
        os.environ.get(
            "TPS_COFOLDING_PLUMED_OPES_LIB",
            cache_root / "plumed_modules" / "Opes.so",
        ),
    )


def _import_plumed():
    try:
        import plumed  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - exercised via skip in tests
        raise ImportError(
            "The 'plumed' python package is not installed. Install the "
            "optional 'plumed' extra (pip install -e '.[plumed]') and make "
            "sure PLUMED_KERNEL points at a PLUMED kernel (the conda-forge "
            "'plumed' package sets this automatically in the pixi 'gpu' "
            "environment; see pixi.toml [activation.env])."
        ) from exc
    return plumed


class PlumedMDSession:
    """Drive an in-process PLUMED kernel the way a real MD engine would.

    One instance owns one ``plumed.Plumed()`` kernel plus one set of scalar
    "extra CV" inputs. :meth:`evaluate` computes the bias at a candidate CV
    without any side effects; :meth:`commit` does the same and then triggers
    PLUMED's own deposition/update logic (gated by whatever ``PACE`` the
    configured method uses) -- callers decide when a "step" (one TPS
    proposal move) is truly committed, matching kMC semantics where PLUMED
    time advances on every move, accepted or not.

    Real-atom passthrough (``n_atoms > 0``) is also supported so the exact
    same adapter can later drive PLUMED off genuine positions/box/forces
    (e.g. if force-biased shooting is added) without an API change -- only
    the payload changes. The terminal-CV path used by the TPS loop today
    uses ``n_atoms=0`` (no atoms at all, pure ``EXTRACV``).
    """

    def __init__(
        self,
        cv_names: Sequence[str],
        *,
        kbt: float,
        timestep: float = 1.0,
        n_atoms: int = 0,
        kernel: str | Path | None = None,
        log_file: str | Path | None = None,
        engine_name: str = "tps-cofolding",
        restart: bool = False,
    ) -> None:
        if len(cv_names) == 0:
            raise ValueError("PlumedMDSession requires at least one CV name")
        if len(set(cv_names)) != len(cv_names):
            raise ValueError(f"cv_names must be unique, got {list(cv_names)}")

        plumed = _import_plumed()
        self.cv_names: tuple[str, ...] = tuple(cv_names)
        self.kbt = float(kbt)
        self.timestep = float(timestep)
        self.n_atoms = int(n_atoms)
        self._last_step: int | None = None
        self._updated_this_step = False

        kwargs = {} if kernel is None else {"kernel": str(kernel)}
        self._p = plumed.Plumed(**kwargs)

        self._p.cmd("setMDEngine", engine_name)
        self._p.cmd("setTimestep", self.timestep)
        self._p.cmd("setKbT", self.kbt)
        self._p.cmd("setNatoms", self.n_atoms)
        self._p.cmd("setLogFile", str(log_file) if log_file is not None else os.devnull)
        if restart:
            self._p.cmd("setRestart", 1)
        self._p.cmd("init")

        # Preallocated float64 buffers, reused every tick in place (no
        # per-move allocation; see perf-sync notes in loop.py). One value
        # buffer + one force-discard buffer per named CV.
        self._cv_val = {name: np.zeros(1, dtype=np.float64) for name in self.cv_names}
        self._cv_force = {name: np.zeros(1, dtype=np.float64) for name in self.cv_names}
        self._bias_buf = np.zeros(1, dtype=np.float64)

        for name in self.cv_names:
            self._p.cmd("readInputLine", f"{name}: EXTRACV NAME={name}")

        if self.n_atoms > 0:
            self._box = np.zeros((3, 3), dtype=np.float64)
            self._positions = np.zeros((self.n_atoms, 3), dtype=np.float64)
            self._forces = np.zeros((self.n_atoms, 3), dtype=np.float64)
            self._masses = np.ones(self.n_atoms, dtype=np.float64)
            self._charges = np.zeros(self.n_atoms, dtype=np.float64)
            self._virial = np.zeros((3, 3), dtype=np.float64)
        else:
            self._box = self._positions = self._forces = None
            self._masses = self._charges = self._virial = None

    # ------------------------------------------------------------------
    # Setup-time helpers (call before the first evaluate/commit)
    # ------------------------------------------------------------------

    def load_module(self, path: str | Path) -> None:
        """``LOAD FILE=<path>`` a compiled PLUMED plugin (e.g. the opes module)."""
        self._p.cmd("readInputLine", f"LOAD FILE={path}")

    def add_action(self, line: str) -> None:
        """Append one PLUMED input line (bias action, PRINT, etc.)."""
        self._p.cmd("readInputLine", line)

    def add_getter(self, name: str) -> np.ndarray:
        """Register a persistent scalar getter for a PLUMED value/component.

        ``name`` is a full value name, e.g. ``"opes.nker"`` for OPES_METAD's
        kernel-count component. Uses PLUMED's own ``GET`` mechanism
        (``getDataRank`` / ``setMemoryForData``, see
        ``third_party/plumed2/python/test/test_run.py``'s
        ``create_plumed_var`` and the ``rt-make-extracv`` regtest): a
        length-1 buffer is allocated once and PLUMED refreshes it in place
        on every subsequent ``evaluate``/``commit`` call, with no further
        Python<->C calls needed to read it (scalar PLUMED components have
        rank 0, so a length-1 buffer is always sufficient regardless of the
        rank value ``getDataRank`` reports).
        """
        buf = np.zeros(1, dtype=np.float64)
        rank = np.zeros(1, dtype=np.int_)
        self._p.cmd(f"getDataRank {name}", rank)
        self._p.cmd(f"setMemoryForData {name}", buf)
        return buf

    # ------------------------------------------------------------------
    # Real-atom passthrough (optional; unused by the terminal-CV TPS path)
    # ------------------------------------------------------------------

    def set_box(self, box: np.ndarray) -> None:
        if self._box is None:
            raise RuntimeError("set_box requires n_atoms > 0")
        self._box[...] = box

    def set_positions(self, positions: np.ndarray) -> None:
        if self._positions is None:
            raise RuntimeError("set_positions requires n_atoms > 0")
        self._positions[...] = positions

    def set_masses(self, masses: np.ndarray) -> None:
        if self._masses is None:
            raise RuntimeError("set_masses requires n_atoms > 0")
        self._masses[...] = masses

    def set_charges(self, charges: np.ndarray) -> None:
        if self._charges is None:
            raise RuntimeError("set_charges requires n_atoms > 0")
        self._charges[...] = charges

    # ------------------------------------------------------------------
    # Per-move evaluation / commit
    # ------------------------------------------------------------------

    def _stage(self, cv_values: Sequence[float], step: int) -> None:
        if len(cv_values) != len(self.cv_names):
            raise ValueError(
                f"expected {len(self.cv_names)} CV values, got {len(cv_values)}",
            )
        self._p.cmd("setStep", int(step))
        self._last_step = int(step)
        if self.n_atoms > 0:
            self._p.cmd("setBox", self._box)
            self._p.cmd("setMasses", self._masses)
            self._p.cmd("setCharges", self._charges)
            self._p.cmd("setPositions", self._positions)
            self._p.cmd("setForces", self._forces)
            self._p.cmd("setVirial", self._virial)
        for name, value in zip(self.cv_names, cv_values):
            buf = self._cv_val[name]
            buf[0] = value
            self._p.cmd(f"setExtraCV {name}", buf)
            self._p.cmd(f"setExtraCVForce {name}", self._cv_force[name])

    def evaluate(self, cv_values: Sequence[float], step: int) -> float:
        """Return ``V(cv_values)`` at kMC tick ``step`` without depositing anything.

        Safe to call multiple times per tick (e.g. once for ``cv_old`` and
        once for ``cv_new``) -- no adaptive-sigma / kernel state is mutated
        because ``update()`` (the only thing that deposits) is skipped.
        """
        self._stage(cv_values, step)
        self._p.cmd("prepareCalc")
        self._p.cmd("performCalcNoUpdate")
        self._p.cmd("getBias", self._bias_buf)
        return float(self._bias_buf[0])

    def commit(self, cv_values: Sequence[float], step: int) -> float:
        """Evaluate at the committed CV for tick ``step``, then deposit.

        Call this exactly once per TPS proposal move, on the committed
        (accepted-or-held) CV -- ``update()`` (and therefore any
        PACE-gated deposition) advances in the same kMC time series as
        :meth:`evaluate`'s ``step`` argument.
        """
        v = self.evaluate(cv_values, step)
        self._p.cmd("update")
        self._updated_this_step = True
        return v

    @property
    def step(self) -> int | None:
        return self._last_step

    def trigger_checkpoint(self) -> None:
        """Signal a CPT event and flush OPES output files without re-depositing.

        Uses the CV values and step from the most recent :meth:`evaluate` /
        :meth:`commit`. When ``commit`` already ran ``update()`` for this step,
        only the CPT ``update()`` tail is invoked (no ``prepareCalc``), which
        flushes buffered ``FILE=KERNELS`` / ``STATE_WFILE`` output without
        evaluating the bias again. When no ``commit`` has occurred yet, runs
        the full ``prepareCalc`` + ``update`` path.
        """
        if self._last_step is None:
            raise RuntimeError(
                "trigger_checkpoint requires a staged step; call evaluate/commit first",
            )
        cpt = np.ones(1, dtype=np.int32)
        self._p.cmd("doCheckPoint", cpt)
        if self._updated_this_step:
            # Flush buffered OPES OFiles via update()'s CPT tail without
            # prepareCalc (avoids re-evaluating CVs and depositing again).
            self._p.cmd("update")
        else:
            self._p.cmd("prepareCalc")
            self._p.cmd("update")
            self._updated_this_step = True

    def finalize(self) -> None:
        """Explicitly finalize the underlying PLUMED kernel (flush outputs)."""
        self._p.finalize()

    def __enter__(self) -> "PlumedMDSession":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.finalize()
