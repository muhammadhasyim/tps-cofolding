"""The misfolded hairpin of chignolin: what the model holds there, and why the landscape shows it as a mark.

On the two backbone distances of chignolin's landscape, the misfolded hairpin known from simulations lies on the
flank of state 2. The stages below establish what the paper says about it; each reads the products of the
landscape analysis (:mod:`tps_cofolding_paper.landscapes`) and the run folders of the five chignolin cells.

``features``        structural features of every structure the cells dumped (``features.csv``), with the named
                    region of each on the two distances.
``mark``            the mark M: the medoid of the dumped structures of the misfolded region, the landscape at it
                    on the readings that reach it, and the string of state 1 to state 2 continued to it. Writes
                    ``<landscapes>/chignolin_mis.json`` (the document of chignolin with the continued string as
                    an edge from state 2 to ``"M"``), its surface, ``structures/chignolin_M.cif`` and
                    ``chignolin_mis_structures.json``.
``ring-samples``    for every stored sample, the distance between the centroids of the Tyr2 and Trp9 rings and
                    further coordinates, from the coordinates of the terminal ensembles, joined with the weights
                    of the landscape's cell files (``samples_<method>.npz``).
``ring-landscape``  the landscape analysis on the plane (Asp3 N - Gly7 O, ring distance), into ``landscape/``.
``ring-sections``   per method, the section of the strip that holds state 2 and the misfolded hairpin: the two
                    wells and the pass between them (``ring_section.json``).
``amaro``           the AMARO energy of the scored structures with their ring distance (``amaro_with_ring.npz``).
``chances``         the chance of the misfolded region and of open chains under independent generation.
``drawn``           the landscape drawn in the figure (every method's own surface mixed) at state 2 and at the mark.

    python -m tps_cofolding_paper.chignolin_misfold features mark --runs RUNS --analysis ANALYSIS

Everything is written below ``<analysis>/chignolin_misfold`` unless stated.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from tps_cofolding.analysis import (
    ExtensionSettings,
    LandscapeSettings,
    PooledSurface,
    SectionSettings,
    central_structure,
    count_chance,
    drawn_surface,
    dumped_structures,
    extend_string,
    extension_edge,
    mark_levels,
    npz_member,
    reading_field,
    section_surface,
    two_wells,
)
from tps_cofolding.analysis.ensembles import ENSEMBLE_FILE
from tps_cofolding.analysis.structure_features import kabsch_rmsd
from tps_cofolding_paper.chignolin_misfold import tables as T
from tps_cofolding_paper.chignolin_misfold.features import calpha, ensemble_features, hairpin_features, sample_table
from tps_cofolding_paper.landscapes import (
    analyze_cells,
    cell_order,
    paper_targets,
    read_cell_file,
    reading_order,
    write_products,
)
from tps_cofolding_paper.landscapes.targets import PaperCell
from tps_cofolding_paper.settings import PaperPaths, add_root_options

__all__ = ["STAGES", "amaro_by_ring", "drawn_levels", "dumped_features", "main", "misfold_mark", "region_chances",
           "ring_cells", "ring_landscape", "ring_samples", "ring_sections"]

#: the structure the C-alpha RMSD of the feature table is measured to, in the folder of inset structures
NATIVE_REFERENCE = "chignolin_path_b1_frayed_s000.cif"


def _log(msg: str) -> None:
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def cells(paths: PaperPaths) -> tuple[PaperCell, ...]:
    """The chignolin cells, in the order of the index."""
    return paper_targets(paths.reproduce)[T.TARGET].cells


def _relative(path: Path, root: Path | None) -> str:
    return str(path.relative_to(root)) if root is not None and path.is_relative_to(root) else str(path)


# ------------------------------------------------------------------------------------------- dumped structures
def dumped_features(paths: PaperPaths, *, write: bool = True, log: Callable[[str], None] = _log):
    """The feature table of every dumped structure of the chignolin cells (a ``pandas.DataFrame``).

    One row per structure: the features of :func:`~tps_cofolding_paper.chignolin_misfold.features.hairpin_features`,
    the C-alpha RMSD to the reference structure of the insets when that file is there, the cell, the round of the
    checkpoint, the file (relative to the root of the runs) and the named region.
    """
    import pandas as pd

    ref_file = paths.inset_dir / NATIVE_REFERENCE if paths.analysis is not None else None
    ref = calpha(ref_file) if ref_file is not None and ref_file.is_file() else None
    rows = []
    for c in cells(paths):
        for f in dumped_structures(paths.run_dir(c.archived_run)):
            x = hairpin_features(f)
            if x is None:
                continue
            ca = x.pop("ca")
            x["rmsd_native"] = kabsch_rmsd(ca, ref) if ref is not None else np.nan
            x["cell"] = c.stored_method
            x["step"] = int(re.search(r"step_0*(\d+)", str(f)).group(1))
            x["file"] = _relative(f, paths.runs)
            rows.append(x)
    D = pd.DataFrame(rows)
    D["region"] = [T.region(a, b) for a, b in zip(D.N3_O7, D.N3_O8)]
    if write:
        paths.chignolin_misfold_dir.mkdir(parents=True, exist_ok=True)
        D.to_csv(paths.chignolin_misfold_dir / "features.csv", index=False)
    log(f"{len(D)} dumped structures; in the misfolded region {int((D.region == T.MARK_REGION).sum())}")
    return D


def read_features(paths: PaperPaths):
    import pandas as pd

    return pd.read_csv(paths.chignolin_misfold_dir / "features.csv")


# ---------------------------------------------------------------------------------------------------- the mark
def region_chances(paths: PaperPaths) -> dict[str, dict[str, Any]]:
    """Chances of the misfolded region and of open chains under independent generation.

    Counted over the independent draws whose structures are stored (the terminal ensemble of the cell); when the
    ensemble is not there, over the draws of the landscape's cell file.
    """
    iid = next(c for c in cells(paths) if c.independent)
    ensemble = paths.run_dir(iid.archived_run) / ENSEMBLE_FILE if paths.runs is not None else None
    if ensemble is not None and ensemble.is_file():
        names = [str(n) for n in npz_member(ensemble, "cv_names.npy")]
        cv = np.asarray(npz_member(ensemble, "sample_cvs.npy"))
        source = "draws with stored structures"
    else:
        with np.load(paths.cell_file(iid.stored_target, iid.stored_method), allow_pickle=False) as z:
            names, cv = [str(n) for n in z["names"]], z["cv"]
        source = "draws of the cell file"
    x, y = cv[:, names.index(T.PLANE[0])], cv[:, names.index(T.PLANE[1])]
    out = {}
    for name, inside in (("misfolded", T.misfolded(x, y)), ("open", T.open_chain(x, y))):
        c = count_chance(int(inside.sum()), len(inside))
        out[name] = {"chance": c.p, "n_in": c.n_in, "n": c.n, "sigma": c.sigma, "source": source}
    return out


def misfold_mark(
    paths: PaperPaths,
    features=None,
    *,
    population: float | None = None,
    settings: LandscapeSettings = LandscapeSettings(),
    extension: ExtensionSettings = ExtensionSettings(),
    write: bool = True,
    log: Callable[[str], None] = _log,
) -> dict[str, Any]:
    """The mark M at the misfolded hairpin and the string continued to it.

    ``features`` is the table of :func:`dumped_features` (default: the stored one). The mark stands at the median
    of the two backbone distances over the dumped structures of the misfolded region, and its structure is their
    medoid by C-alpha RMSD. ``population`` is the chance of the region under independent generation (default:
    :func:`region_chances`). Returns the products by name: ``document``, ``structures``, ``mark`` and the medoid
    ``file``.
    """
    D = read_features(paths) if features is None else features
    g = D[D.region == T.MARK_REGION].reset_index(drop=True)
    files = [paths.find_structure(f) if paths.runs is None else paths.run_dir(f) for f in g.file]
    k, R = central_structure([calpha(f) for f in files])
    rep = g.iloc[k]
    xy = [float(g.N3_O7.median()), float(g.N3_O8.median())]

    name = T.TARGET
    doc = json.loads(paths.document(name).read_text(encoding="utf-8"))
    state = next(s for s in doc["states"] if s["id"] == T.MARK_STATE)
    with np.load(paths.surface(name)) as z:
        S = PooledSurface.from_arrays({key: z[key] for key in z.files})
    fields = {}
    for m in T.MARK_READINGS:
        with np.load(paths.surface(f"{name}_m_{m}")) as z:
            fields[m] = reading_field({"F": z["F"], "sup": z["sup"]})
    own, anchored = mark_levels(fields, S, xy, state["xy"], state["F"])
    level = own[T.MARK_READINGS[0]]
    if population is None:
        population = region_chances(paths)["misfolded"]["chance"]
    log(f"misfold medoid: {rep.file} | median RMSD to the others {float(np.median(R[k])):.2f} | xy "
        f"{[round(v, 2) for v in xy]} | {len(g)} structures")

    # the string to state 2 continued to the mark, on the reading of that string
    e12 = next(e for e in doc["edges"] if (e["from"], e["to"]) == (1, T.MARK_STATE))
    reading = e12["reading"]
    ext = extend_string(fields[reading], S.bin_coordinates(e12["string_xy"][-1]), S.bin_coordinates(xy),
                        settings.strings, extension)
    log(f"string {T.MARK_STATE} -> {T.MARK} on {reading}: {ext.iterations} iterations, converged {ext.converged}, "
        f"{ext.arc[-1]:.1f} bins, F {ext.F[0]:.2f} -> {ext.F[-1]:.2f}, rises throughout {ext.rises}; descent from the "
        f"mark ends {ext.descent_end:.3f} bins from the state, string within {ext.off_descent:.2f} bins of it")
    if not ext.is_descent_line:
        raise RuntimeError("the continued string is not the line of steepest descent from the mark into the state")
    edge = extension_edge(ext, S, start=T.MARK_STATE, mark=T.MARK, reading=reading, levels=own,
                          start_levels=e12["F_ends_by_method"]["to"], note=T.EDGE_NOTE)
    doc["edges"].append(edge)

    structure = paths.structure(name, T.MARK)
    listed = paths.structures_document(name)
    st = json.loads(listed.read_text(encoding="utf-8")) if listed.is_file() else {"target": name, "reading": "pooled", "marks": []}
    mark = {"key": T.MARK, "kind": "reference", "xy": xy, "F": level, "cif": paths.relative_to_analysis(structure),
            "method": rep.cell, "n": int(len(g)), "F_by_method": own, "F_anchored_at_state_2": anchored,
            "population_iid": population, "note": T.MARK_NOTE}
    st["marks"] = [m for m in st["marks"] if m["key"] != T.MARK] + [mark]
    record = {"rep": rep.file, "xy": xy, "F_by_method": own, "F_anchored_at_state_2": anchored, "F": level, "n": int(len(g)),
              "extension": {"reading": reading, "length_bins": float(ext.arc[-1]), "F": ext.F.tolist(),
                            "xy": [S.centre(q) for q in ext.images]}}
    if write:
        tag = f"{name}{T.MARK_TAG}"
        structure.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(files[k], structure)
        shutil.copyfile(paths.surface(name), paths.surface(tag))
        paths.document(tag).write_text(json.dumps(doc, indent=1, default=float), encoding="utf-8")
        paths.structures_document(tag).write_text(json.dumps(st, indent=1), encoding="utf-8")
        paths.chignolin_misfold_dir.mkdir(parents=True, exist_ok=True)
        (paths.chignolin_misfold_dir / "misfold_mark.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    return {"document": doc, "structures": st, "mark": record, "file": files[k], "rmsd": R, "medoid": k}


def drawn_levels(paths: PaperPaths, mark_xy: Sequence[float] | None = None, *, write: bool = True,
                 log: Callable[[str], None] = _log) -> dict[str, Any]:
    """The landscape drawn in the figure of chignolin at state 2 and at the mark.

    The drawn landscape mixes every method's own surface (:func:`tps_cofolding.analysis.drawn_surface`); the
    values are those of the bins that hold the two points. ``mark_xy`` defaults to the stored mark.
    """
    name = T.TARGET
    doc = json.loads(paths.document(name).read_text(encoding="utf-8"))
    if mark_xy is None:
        mark_xy = json.loads((paths.chignolin_misfold_dir / "misfold_mark.json").read_text(encoding="utf-8"))["xy"]
    readings = {}
    for m in reading_order([c["method"] for c in doc["cells"]]):
        with np.load(paths.surface(f"{name}_m_{m}")) as z:
            readings[m] = {key: z[key] for key in ("F", "sup", "ess")}
            xe, ye = z["xe"], z["ye"]
    F = drawn_surface(readings)

    def at(xy: Sequence[float]) -> float:
        return float(F[int(np.digitize(xy[0], xe) - 1), int(np.digitize(xy[1], ye) - 1)])

    state = next(s for s in doc["states"] if s["id"] == T.MARK_STATE)
    out = {"state": T.MARK_STATE, "at_state": at(state["xy"]), "at_mark": at(mark_xy), "mark_xy": list(mark_xy)}
    log(f"drawn landscape: {out['at_state']:.1f} at state {T.MARK_STATE}, {out['at_mark']:.1f} at the mark")
    if write:
        paths.chignolin_misfold_dir.mkdir(parents=True, exist_ok=True)
        (paths.chignolin_misfold_dir / "drawn_levels.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


# ------------------------------------------------------------------------------------------ the ring distance
def ring_samples(paths: PaperPaths, *, write: bool = True, log: Callable[[str], None] = _log) -> dict[str, dict[str, Any]]:
    """The table of every stored sample of each cell whose terminal ensemble is there (see the module docstring).

    The ensembles of the cells of independent generation and of the two OPES cells end before the last analysed
    round, so the last rounds of their cell files have no coordinates.
    """
    out = {}
    for c in cells(paths):
        run = paths.run_dir(c.archived_run)
        if not (run / ENSEMBLE_FILE).is_file():
            log(f"{c.stored_method}: no terminal ensemble in {c.archived_run}")
            continue
        import gemmi

        template = dumped_structures(run)[0]
        atoms = [(r.seqid.num, a.name, a.element.name) for r in gemmi.read_structure(str(template))[0][0] for a in r]
        cv = np.asarray(npz_member(run / ENSEMBLE_FILE, "sample_cvs.npy"))
        names = [str(n) for n in npz_member(run / ENSEMBLE_FILE, "cv_names.npy")]
        feats = ensemble_features(npz_member(run / ENSEMBLE_FILE, "coords.npy"), atoms)
        with np.load(paths.cell_file(c.stored_target, c.stored_method), allow_pickle=False) as z:
            table = sample_table(feats, cv, names, np.asarray(npz_member(run / ENSEMBLE_FILE, "sample_times.npy")), z)
        out[c.stored_method] = table
        if write:
            paths.chignolin_misfold_dir.mkdir(parents=True, exist_ok=True)
            np.savez(paths.chignolin_misfold_dir / f"samples_{c.stored_method}.npz", **table)
        log(f"{c.stored_method}: {len(cv)} samples, rounds {table['step'].min()}-{table['step'].max()}, weights on "
            f"{int(np.isfinite(table['lw']).sum())} rows, ring distance "
            f"{np.percentile(table['ring_dist'], [1, 50, 99]).round(2)}")
    return out


def _ring_paths(paths: PaperPaths) -> PaperPaths:
    """The folder of the ring landscape as a root of analysis products of its own."""
    return paths.with_(analysis=paths.chignolin_misfold_dir, landscapes="landscape", cells="landscape/cells")


def ring_cells(paths: PaperPaths, *, log: Callable[[str], None] = _log) -> list[Path]:
    """Store the cells of the plane (Asp3 N - Gly7 O, ring distance): the samples that carry a weight."""
    ring = _ring_paths(paths)
    ring.cell_dir.mkdir(parents=True, exist_ok=True)
    done = []
    for c in cells(paths):
        f = paths.chignolin_misfold_dir / f"samples_{c.stored_method}.npz"
        if not f.is_file():
            log(f"{c.stored_method}: no table of samples")
            continue
        with np.load(f) as z:
            ok = np.isfinite(z["lw"])  # the rows of the landscape's cell file that have coordinates
            np.savez(ring.cell_file(T.RING_TARGET, c.stored_method),
                     cv=np.column_stack([z[key] for key in T.RING_COLUMNS])[ok].astype(np.float32), lw=z["lw"][ok],
                     step=z["step"][ok], walker=z["walker"][ok], names=np.array(T.RING_NAMES), cv_x=T.RING_PLANE[0],
                     cv_y=T.RING_PLANE[1], estimator=str(z["estimator"]), cell=c.stored_method)
        done.append(ring.cell_file(T.RING_TARGET, c.stored_method))
        log(f"{c.stored_method}: {int(ok.sum())} rows")
    return done


def ring_landscape(paths: PaperPaths, settings: LandscapeSettings = LandscapeSettings(), *, write: bool = True,
                   log: Callable[[str], None] = _log):
    """The landscape analysis of the paper's planes on the plane with the ring distance (both scales, every
    method on its own surface, the consensus and the merge), written to ``landscape/``."""
    ring = _ring_paths(paths)
    present = [c for c in cell_order(list(cells(paths))) if ring.cell_file(T.RING_TARGET, c.stored_method).is_file()]
    products = analyze_cells(T.RING_TARGET, [read_cell_file(ring.cell_file(T.RING_TARGET, c.stored_method), c.stored_method)
                                             for c in present], settings, log=log)
    if write:
        write_products(products, ring)
    return products


def ring_sections(paths: PaperPaths, settings: SectionSettings = SectionSettings(), *, write: bool = True,
                  log: Callable[[str], None] = _log) -> dict[str, dict[str, Any]]:
    """Per cell, state 2 and the misfolded hairpin on the section of the strip, and the pass between them.

    The section is the plane (Asp3 N - Gly7 O, ring distance) of the samples with Asp3 N - Thr8 O inside the
    strip. Heights are those of the hairpin above state 2 and of the pass above each well (infinite where the
    two wells do not connect within the strip).
    """
    out = {}
    for c in cells(paths):
        f = paths.chignolin_misfold_dir / f"samples_{c.stored_method}.npz"
        if not f.is_file():
            continue
        with np.load(f) as z:
            strip = (z["N3_O8"] > T.SECTION_STRIP[0]) & (z["N3_O8"] < T.SECTION_STRIP[1])
            section = section_surface(z["N3_O7"], z["ring_dist"], z["lw"], strip, T.SECTION_X_EDGES, T.SECTION_RING_EDGES,
                                      settings, independent=c.independent)
        w = two_wells(section, T.SECTION_BOXES["2"], T.SECTION_BOXES["m"])
        out[c.stored_method] = {"samples_in_strip": w["samples_in_strip"], "state2": w["a"], "m": w["b"], "pass": w["pass"],
                                "m_above_state2": w["b_above_a"], "depth_of_m": w["depth_of_b"],
                                "depth_of_state2": w["depth_of_a"]}
        log(f"{c.stored_method}: m at {w['b']['xy']}, {w['b_above_a']:.2f} above state 2, pass {w['depth_of_b']:.2f} above m")
    if write:
        (paths.chignolin_misfold_dir / "ring_section.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return out


def amaro_by_ring(paths: PaperPaths, *, write: bool = True) -> dict[str, np.ndarray]:
    """The AMARO energy of the scored structures of the biased cells with their ring distance.

    Energies are in kcal/mol relative to the median of the scored structures of state 1. ``cell`` numbers the
    biased cells in the order of :data:`~tps_cofolding_paper.chignolin_misfold.tables.BIASED`.
    """
    rows = []
    for k, m in enumerate(T.BIASED):
        e = paths.energetics_dir / T.TARGET / m
        with np.load(e / "selection.npz", allow_pickle=False) as s, np.load(e / "amaro.npz", allow_pickle=False) as a, \
                np.load(paths.chignolin_misfold_dir / f"samples_{m}.npz") as z:
            t = s["term_row"]
            if not np.abs(z["N3_O7"][t] - s["cv"][:, 0]).max() < 1e-3:
                raise ValueError(f"{m}: the scored structures are not the rows of the terminal ensemble they name")
            rows.append(np.column_stack([z["N3_O7"][t], z["N3_O8"][t], z["ring_dist"][t], a["amaro_energy"] / T.KJ_PER_KCAL,
                                         z["n_clash"][t], z["O1_N9"][t], np.full(len(t), k)]))
    R = np.vstack(rows)
    x, y, U = R[:, 0], R[:, 1], R[:, 3]
    s1 = T.AMARO_STATE1
    U = U - np.median(U[np.isfinite(U) & (y < s1["thr8_below"]) & (np.abs(x - s1["gly7_at"]) < s1["gly7_within"])])
    out = {"x": x, "y": y, "ring": R[:, 2], "U_kcal": U, "n_clash": R[:, 4], "O1_N9": R[:, 5], "cell": R[:, 6]}
    if write:
        np.savez(paths.chignolin_misfold_dir / "amaro_with_ring.npz", **out)
    return out


def _chances(paths: PaperPaths) -> None:
    out = region_chances(paths)
    for name, c in out.items():
        _log(f"{name}: {c['n_in']} of {c['n']} {c['source']}, {100 * c['chance']:.5f}%")
    paths.chignolin_misfold_dir.mkdir(parents=True, exist_ok=True)
    (paths.chignolin_misfold_dir / "region_chances.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


STAGES: dict[str, Callable[[PaperPaths], Any]] = {
    "features": dumped_features, "mark": misfold_mark, "ring-samples": ring_samples,
    "ring-landscape": lambda paths: (ring_cells(paths), ring_landscape(paths)), "ring-sections": ring_sections,
    "amaro": amaro_by_ring, "chances": _chances, "drawn": drawn_levels,
}


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stages", nargs="+", choices=list(STAGES))
    add_root_options(ap)
    a = ap.parse_args(argv)
    paths = PaperPaths.from_options(a)
    for stage in a.stages:
        STAGES[stage](paths)


if __name__ == "__main__":
    main()
