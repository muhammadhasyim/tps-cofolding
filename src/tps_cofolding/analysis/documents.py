"""Typed form of the documents the landscape analysis produces.

A *reading* is the analysis of one surface (the pooled one, or one method's own): its states, the minima it
rejected, and the strings between neighbouring states with their transition states, intermediates and plateaus.
A *consensus* is what several readings agree on. Both are stored as JSON documents; the classes here are their
typed form. ``record.to_dict()`` gives the plain document and ``Class.from_dict(document)`` reads one back, key for
key: an entry that a document does not carry is :data:`OMIT` on the record (whatever the type of the field) and
is left out again on writing, and keys that the classes do not name are kept in ``extras``. Stored documents
therefore stay readable and comparable.

Positions come twice: ``u`` in bin coordinates of the analysis grid (bin ``i`` has its centre at ``u = i``) and
``xy`` on the plane of the two collective variables. ``F`` is the landscape, zero in the lowest supported bin of
the surface the record was read on.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np

__all__ = [
    "OMIT",
    "CellSummary",
    "Consensus",
    "Intermediate",
    "Plateau",
    "Reading",
    "Record",
    "ShallowHollow",
    "State",
    "StringPath",
    "TransitionState",
    "plain",
]


class _Omit:
    """The value of an entry that a document does not carry."""

    _instance: ClassVar[_Omit | None] = None

    def __new__(cls) -> _Omit:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "OMIT"

    def __bool__(self) -> bool:
        return False


#: Marks an entry that is absent from the document (as opposed to one that is present and ``None``).
OMIT: Any = _Omit()


def plain(value: Any) -> Any:
    """``value`` as plain Python data (dicts with string keys, lists, numbers), ready for ``json.dumps``."""
    if isinstance(value, Record):
        return value.to_dict()
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


@dataclass
class Record:
    """Base of the document classes: conversion to and from the plain document."""

    #: field name -> document key, where the two differ
    _keys: ClassVar[dict[str, str]] = {}
    #: field name -> class of the records in that list
    _lists: ClassVar[dict[str, type]] = {}

    def to_dict(self) -> dict[str, Any]:
        """The plain document: every entry that is not :data:`OMIT`, then the ``extras``."""
        out: dict[str, Any] = {}
        for f in dataclasses.fields(self):
            if f.name == "extras":
                continue
            v = getattr(self, f.name)
            if v is OMIT:
                continue
            out[self._keys.get(f.name, f.name)] = plain(v)
        out.update(plain(getattr(self, "extras", {})))
        return out

    @classmethod
    def from_dict(cls, document: dict[str, Any]) -> Any:
        """The record of a plain document (the inverse of :meth:`to_dict`)."""
        by_key = {cls._keys.get(f.name, f.name): f.name for f in dataclasses.fields(cls) if f.name != "extras"}
        known: dict[str, Any] = {}
        extras: dict[str, Any] = {}
        for key, value in document.items():
            name = by_key.get(key)
            if name is None:
                extras[key] = value
            elif name in cls._lists and value is not None:
                known[name] = [cls._lists[name].from_dict(v) for v in value]
            else:
                known[name] = value
        return cls(**known, extras=extras)


@dataclass
class CellSummary(Record):
    """One cell that went into a surface: its method, number of samples, Kish effective sample size, the
    estimator of its weights and the last round it holds."""

    method: str = OMIT
    n: int = OMIT
    ess: float = OMIT
    estimator: Any = OMIT
    last_round: int = OMIT
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class State(Record):
    """A minimum of a surface: an accepted state, or a rejected minimum (then ``why`` says which test failed).

    As read on one surface: ``bin`` (the grid minimum), ``u`` and ``xy`` (the stationary point of the spline),
    ``F`` (the spline there), ``err`` and ``spread`` (statistical error and method spread in the bin), ``eig`` and
    ``eig_fd`` (eigenvalues of the spline and of the finite-difference Hessian), ``ess_bin`` (effective samples
    in the bin), ``edge`` (on the edge of the support), ``depth`` (how far below the level at which it joins a
    deeper minimum), ``persistence`` (fraction of bootstrap surfaces with the hollow), ``id``, ``layer``,
    ``component`` (connected part of the support), ``F_by_method`` (each method's own value in the bin),
    ``population_pooled`` (share of ``exp(-F)`` of the layer in the state's basin) and ``iid_count`` (independent
    draws in the basin).

    As agreed across methods (:mod:`tps_cofolding.analysis.consensus`): ``methods`` that hold it, ``F_range`` and
    ``depth_range`` over them, ``shallow``, ``population_basin`` (share of ``exp(-F)`` of the pooled surface in
    the state's basin; ``population_pooled`` is then the share of independent draws where there are any) and,
    after two scales were merged, ``scale`` and ``bin_xy`` (the bin size of that scale).
    """

    id: int = OMIT
    bin: list[int] = OMIT
    u: list[float] = OMIT
    xy: list[float] = OMIT
    F: float = OMIT
    err: float = OMIT
    spread: float = OMIT
    eig: list[float] = OMIT
    eig_fd: list[float] = OMIT
    ess_bin: float = OMIT
    edge: bool = OMIT
    depth: float = OMIT
    persistence: float = OMIT
    why: str = OMIT
    F_by_method: dict[str, float | None] = OMIT
    population_pooled: float = OMIT
    iid_count: int | None = OMIT
    layer: str = OMIT
    component: int = OMIT
    F_range: list[float] = OMIT
    methods: list[str] = OMIT
    depth_range: list[float] = OMIT
    shallow: bool = OMIT
    population_basin: float = OMIT
    scale: str = OMIT
    bin_xy: list[float] = OMIT
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class TransitionState(Record):
    """A maximum of ``F`` along a string: an accepted transition state, or a rejected maximum (``why``).

    ``k`` is the image and ``s`` the normalised arc length; ``u`` / ``xy`` the stationary point of the spline and
    ``u_string`` the image it was refined from (``moved_bins`` apart); ``F`` the spline at the stationary point
    and ``F_string`` on the image; ``prominence`` the topographic prominence along the string; ``eig`` /
    ``eig_fd`` the Hessian eigenvalues; ``cos_neg_to_tangent`` the alignment of the direction of negative
    curvature with the string; ``height_above`` the height over the two end states; ``persistence`` the fraction
    of bootstrap surfaces that keep the maximum; ``note`` a remark (a flat ridge). Across methods: ``methods``,
    ``F_by_method``, ``F_range`` and ``height_range``.
    """

    k: int = OMIT
    s: float = OMIT
    u: list[float] = OMIT
    u_string: list[float] = OMIT
    xy: list[float] = OMIT
    F: float = OMIT
    F_string: float = OMIT
    prominence: float = OMIT
    eig: list[float] | None = OMIT
    eig_fd: list[float] | None = OMIT
    cos_neg_to_tangent: float | None = OMIT
    err: float = OMIT
    moved_bins: float = OMIT
    note: str | None = OMIT
    persistence: float | None = OMIT
    why: str = OMIT
    height_above: dict[str, float] = OMIT
    F_by_method: dict[str, float] = OMIT
    F_range: list[float] = OMIT
    methods: list[str] = OMIT
    height_range: dict[str, list[float] | None] = OMIT
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class Intermediate(Record):
    """A minimum of ``F`` along a string that is not a state: where it is, its ``F``, whether the spline has a
    two-dimensional minimum there and in what fraction of the bootstrap surfaces the hollow stands."""

    k: int = OMIT
    s: float = OMIT
    u: list[float] = OMIT
    xy: list[float] = OMIT
    F: float = OMIT
    is_2d_minimum: bool = OMIT
    persistence: float | None = OMIT
    height_above: dict[str, float] = OMIT
    F_by_method: dict[str, float] = OMIT
    methods: list[str] = OMIT
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class Plateau(Record):
    """A flat stretch of a string: images ``k0`` to ``k1``, normalised arc lengths ``s0`` to ``s1``, the mean
    ``F`` and the length in bins."""

    k0: int = OMIT
    k1: int = OMIT
    s0: float = OMIT
    s1: float = OMIT
    F_mean: float = OMIT
    length_bins: float = OMIT
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class StringPath(Record):
    """The string between two neighbouring states (``start`` and ``end``; ``from`` and ``to`` in the document).

    ``boundary_level`` is the lowest ``F`` on the boundary of their two basins and ``boundary_xy`` where;
    ``string_xy`` the images, ``F`` the landscape on them and ``s`` their normalised arc length; ``valid`` is
    false (with ``why``) for a string that leaves the support or crosses a third basin. Across methods:
    ``reading`` (whose string is shown), ``readings`` (which methods have this path) and ``F_ends_by_method``.
    """

    start: int = OMIT
    end: int = OMIT
    boundary_level: float = OMIT
    boundary_xy: list[float] = OMIT
    string_iterations: int = OMIT
    string_converged: bool = OMIT
    string_xy: list[list[float]] = OMIT
    F: list[float] = OMIT
    s: list[float] = OMIT
    length_bins: float = OMIT
    transition_states: list[TransitionState] = OMIT
    rejected_maxima: list[TransitionState] = OMIT
    intermediates: list[Intermediate] = OMIT
    plateaus: list[Plateau] = OMIT
    valid: bool = OMIT
    why: str = OMIT
    layer: str = OMIT
    reading: str = OMIT
    readings: list[str] = OMIT
    F_ends_by_method: dict[str, dict[str, float]] = OMIT
    scale: str = OMIT
    extras: dict[str, Any] = field(default_factory=dict)

    _keys: ClassVar[dict[str, str]] = {"start": "from", "end": "to"}
    _lists: ClassVar[dict[str, type]] = {"transition_states": TransitionState, "rejected_maxima": TransitionState,
                                         "intermediates": Intermediate, "plateaus": Plateau}


@dataclass
class ShallowHollow(Record):
    """A hollow that several methods reproduce but that merged into a deeper state: where, which methods, their
    values, the barrier at which it merged and into which state."""

    u: list[float] = OMIT
    xy: list[float] = OMIT
    methods: list[str] = OMIT
    F_by_method: dict[str, float] = OMIT
    barrier_to_merge: float = OMIT
    merged_into_u: list[float] = OMIT
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class Reading(Record):
    """The analysis of one surface.

    ``x`` and ``y`` are the ends of the grid and ``nb`` its number of bins per axis; ``settings`` the thresholds
    used; ``cells`` the cells pooled; ``supported_fraction`` the share of supported bins;
    ``excluded_bins_by_method`` the bins in which the precedence of independent draws switched a method off;
    ``dropped_uncertain_fraction`` the share of covered bins removed as too uncertain; ``F_max_supported`` the
    highest supported ``F``; ``n_components`` the number of connected parts of the support and ``disconnected``
    the pairs of states in different parts.
    """

    target: str = OMIT
    cv_x: str = OMIT
    cv_y: str = OMIT
    x: list[float] = OMIT
    y: list[float] = OMIT
    nb: int = OMIT
    settings: dict[str, Any] = OMIT
    cells: list[CellSummary] = OMIT
    supported_fraction: float = OMIT
    excluded_bins_by_method: dict[str, float] = OMIT
    dropped_uncertain_fraction: float = OMIT
    F_max_supported: float = OMIT
    states: list[State] = OMIT
    rejected_minima: list[State] = OMIT
    edges: list[StringPath] = OMIT
    n_components: int = OMIT
    disconnected: list[list[int]] = OMIT
    extras: dict[str, Any] = field(default_factory=dict)

    _lists: ClassVar[dict[str, type]] = {"cells": CellSummary, "states": State, "rejected_minima": State,
                                         "edges": StringPath}


@dataclass
class Consensus(Record):
    """States, strings and transition states that the methods' readings agree on.

    ``readings`` names the methods read and ``rule`` the acceptance rule; ``shallow_hollows`` are reproduced
    hollows that are not states. After two scales were merged, ``core_view`` gives the grid of the finer one
    (``None`` when the full scale stands alone) and ``merged_from`` the ids taken from each.
    """

    target: str = OMIT
    cv_x: str = OMIT
    cv_y: str = OMIT
    x: list[float] = OMIT
    y: list[float] = OMIT
    nb: int = OMIT
    cells: list[CellSummary] = OMIT
    readings: list[str] = OMIT
    rule: dict[str, Any] = OMIT
    states: list[State] = OMIT
    rejected_minima: list[State] = OMIT
    edges: list[StringPath] = OMIT
    shallow_hollows: list[ShallowHollow] = OMIT
    core_view: dict[str, Any] | None = OMIT
    merged_from: dict[str, list[int]] = OMIT
    extras: dict[str, Any] = field(default_factory=dict)

    _lists: ClassVar[dict[str, type]] = {"cells": CellSummary, "states": State, "rejected_minima": State,
                                         "edges": StringPath, "shallow_hollows": ShallowHollow}
