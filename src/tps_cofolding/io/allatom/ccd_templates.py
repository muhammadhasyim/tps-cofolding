# SPDX-License-Identifier: Apache-2.0
# Derived from protenix/data/core/ccd.py of Protenix, Copyright 2024 ByteDance and/or its affiliates, licensed under
# the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0 or in LICENSES/Apache-2.0.txt
# at the root of the repository. Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either
# express or implied. See the License for the specific language governing permissions and limitations under the
# License.
# Changes: hydrogens are kept (keep_hydrogens=True); a component is read into a typed template with hydrogen
# parents and ideal coordinates, by a small mmCIF loop reader or through biotite, and templates are stored in a
# pickled cache.
"""CCD component templates with explicit hydrogens for deterministic all-atom topology.

Adapted from Protenix ``protenix/data/core/ccd.py`` with ``keep_hydrogens=True``.
Templates define which atoms (including H) exist per residue/ligand and provide
ideal reference coordinates for local-frame hydrogen placement.
"""

from __future__ import annotations

import hashlib
import logging
import pickle
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

_ELEMENT_TO_Z: dict[str, int] = {
    "H": 1,
    "D": 1,
    "C": 6,
    "N": 7,
    "O": 8,
    "P": 15,
    "S": 16,
    "F": 9,
    "CL": 17,
    "BR": 35,
    "I": 53,
    "FE": 26,
    "ZN": 30,
    "MG": 12,
    "CA": 20,
    "NA": 11,
    "K": 19,
}


@dataclass(frozen=True)
class CCDTemplate:
    """Canonical all-atom template for one CCD component (heavy + H)."""

    ccd_code: str
    atom_names: tuple[str, ...]
    elements: tuple[str, ...]
    atomic_numbers: np.ndarray
    formal_charges: np.ndarray
    ideal_coords: np.ndarray
    coord_mask: np.ndarray
    leaving_atom_flags: np.ndarray
    bonds: np.ndarray
    hydrogen_parent_indices: tuple[int, ...]

    @property
    def n_atoms(self) -> int:
        return len(self.atom_names)

    @property
    def heavy_mask(self) -> np.ndarray:
        return self.atomic_numbers > 1

    @property
    def n_heavy(self) -> int:
        return int(self.heavy_mask.sum())

    @property
    def n_hydrogens(self) -> int:
        return int((~self.heavy_mask).sum())

    def heavy_atom_names(self) -> tuple[str, ...]:
        return tuple(
            self.atom_names[i] for i in range(self.n_atoms) if self.heavy_mask[i]
        )

    def hydrogen_atom_names(self) -> tuple[str, ...]:
        return tuple(
            self.atom_names[i] for i in range(self.n_atoms) if not self.heavy_mask[i]
        )

    def fingerprint(self) -> str:
        """Deterministic hash of atom set and bond topology."""
        bond_str = "|".join(f"{a}-{b}" for a, b in sorted(map(tuple, self.bonds.tolist())))
        atom_str = "|".join(
            f"{n}:{e}:{int(self.leaving_atom_flags[i])}"
            for i, (n, e) in enumerate(zip(self.atom_names, self.elements, strict=True))
        )
        payload = f"{self.ccd_code}|{atom_str}|{bond_str}"
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


@dataclass
class CCDTemplateCache:
    """In-memory cache of parsed CCD templates."""

    ccd_cif_path: Path
    templates: dict[str, CCDTemplate] = field(default_factory=dict)

    def get(self, ccd_code: str, *, keep_leaving_atoms: bool = False) -> CCDTemplate | None:
        code = str(ccd_code).strip().upper()
        if code in self.templates:
            tmpl = self.templates[code]
            if keep_leaving_atoms or not tmpl.leaving_atom_flags.any():
                return tmpl
            return _filter_leaving_atoms(tmpl)
        tmpl = parse_component_template(
            self.ccd_cif_path,
            code,
            keep_leaving_atoms=keep_leaving_atoms,
            keep_hydrogens=True,
        )
        if tmpl is not None:
            self.templates[code] = tmpl
        return tmpl

    def cache_fingerprint(self) -> str:
        """Hash of CIF path + mtime for reproducibility stamps."""
        stat = self.ccd_cif_path.stat()
        payload = f"{self.ccd_cif_path.resolve()}|{stat.st_mtime_ns}|{stat.st_size}"
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _filter_leaving_atoms(tmpl: CCDTemplate) -> CCDTemplate:
    keep = ~tmpl.leaving_atom_flags
    if keep.all():
        return tmpl
    old_to_new = {old: new for new, old in enumerate(np.flatnonzero(keep))}
    atom_names = tuple(tmpl.atom_names[i] for i in range(tmpl.n_atoms) if keep[i])
    elements = tuple(tmpl.elements[i] for i in range(tmpl.n_atoms) if keep[i])
    bonds = []
    for a, b in tmpl.bonds:
        if a in old_to_new and b in old_to_new:
            bonds.append((old_to_new[a], old_to_new[b]))
    h_parents = []
    for h_idx, parent in enumerate(tmpl.hydrogen_parent_indices):
        if not keep[h_idx]:
            continue
        new_h = old_to_new[h_idx]
        new_parent = old_to_new.get(parent, -1)
        while len(h_parents) <= new_h:
            h_parents.append(-1)
        h_parents[new_h] = new_parent
    return CCDTemplate(
        ccd_code=tmpl.ccd_code,
        atom_names=atom_names,
        elements=elements,
        atomic_numbers=tmpl.atomic_numbers[keep],
        formal_charges=tmpl.formal_charges[keep],
        ideal_coords=tmpl.ideal_coords[keep],
        coord_mask=tmpl.coord_mask[keep],
        leaving_atom_flags=tmpl.leaving_atom_flags[keep],
        bonds=np.asarray(bonds, dtype=np.int64) if bonds else np.empty((0, 2), dtype=np.int64),
        hydrogen_parent_indices=tuple(h_parents),
    )


def _parse_cif_loops(cif_text: str) -> dict[str, list[dict[str, str]]]:
    """Parse mmCIF loop tables into {prefix: [row_dict, ...]}."""
    loops: dict[str, list[dict[str, str]]] = {}
    lines = cif_text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line != "loop_":
            i += 1
            continue
        i += 1
        columns: list[str] = []
        while i < len(lines):
            row = lines[i].strip()
            if row.startswith("_"):
                columns.append(row.split()[0])
                i += 1
                continue
            break
        if not columns:
            continue
        prefix = columns[0].rsplit(".", 1)[0]
        rows: list[dict[str, str]] = []
        while i < len(lines):
            row = lines[i].strip()
            if not row or row.startswith("#") or row.startswith("data_"):
                break
            if row == "loop_" or row.startswith("_"):
                break
            parts = row.split()
            if len(parts) < len(columns):
                i += 1
                continue
            rows.append(dict(zip(columns, parts, strict=False)))
            i += 1
        loops.setdefault(prefix, []).extend(rows)
    return loops


def _load_cif_text(cif_path: Path) -> str:
    path = Path(cif_path)
    if not path.is_file():
        raise FileNotFoundError(f"CCD CIF not found: {path}")
    return path.read_text(encoding="utf-8", errors="replace")


@lru_cache(maxsize=8)
def _cached_cif_loops(cif_path_str: str) -> dict[str, list[dict[str, str]]]:
    return _parse_cif_loops(_load_cif_text(Path(cif_path_str)))


def _parse_float_field(value: str) -> float | None:
    value = str(value).strip()
    if not value or value == "?":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _build_hydrogen_parents(
    n_atoms: int,
    elements: list[str],
    bonds: list[tuple[int, int]],
) -> tuple[int, ...]:
    """Map each H atom index to its bonded heavy-atom parent index."""
    parents = [-1] * n_atoms
    for a, b in bonds:
        za = _ELEMENT_TO_Z.get(elements[a].upper(), 0)
        zb = _ELEMENT_TO_Z.get(elements[b].upper(), 0)
        if za == 1 and zb > 1:
            parents[a] = b
        elif zb == 1 and za > 1:
            parents[b] = a
    return tuple(parents)


def parse_component_template(
    cif_path: Path | str,
    ccd_code: str,
    *,
    keep_leaving_atoms: bool = False,
    keep_hydrogens: bool = True,
) -> CCDTemplate | None:
    """Parse one CCD component into an all-atom template."""
    code = str(ccd_code).strip().upper()
    loops = _cached_cif_loops(str(Path(cif_path).resolve()))

    atom_rows = [
        row
        for row in loops.get("_chem_comp_atom", [])
        if row.get("_chem_comp_atom.comp_id", "").upper() == code
    ]
    if not atom_rows:
        logger.debug("CCD template %s not found in %s", code, cif_path)
        return None

    atom_names: list[str] = []
    elements: list[str] = []
    formal_charges: list[int] = []
    leaving_flags: list[bool] = []
    ideal_coords: list[list[float]] = []
    coord_mask: list[bool] = []

    for row in atom_rows:
        aname = row.get("_chem_comp_atom.atom_id", "").strip().upper()
        elem = row.get("_chem_comp_atom.type_symbol", "").strip().upper()
        if not aname or not elem:
            continue
        if not keep_hydrogens and elem in ("H", "D"):
            continue
        charge_raw = row.get("_chem_comp_atom.charge", "0")
        try:
            charge = int(charge_raw)
        except ValueError:
            charge = 0
        leaving = row.get("_chem_comp_atom.pdbx_leaving_atom_flag", "N").upper() == "Y"
        if not keep_leaving_atoms and leaving:
            continue
        x = _parse_float_field(row.get("_chem_comp_atom.pdbx_model_Cartn_x_ideal", "?"))
        y = _parse_float_field(row.get("_chem_comp_atom.pdbx_model_Cartn_y_ideal", "?"))
        z = _parse_float_field(row.get("_chem_comp_atom.pdbx_model_Cartn_z_ideal", "?"))
        has_coord = x is not None and y is not None and z is not None
        atom_names.append(aname)
        elements.append(elem)
        formal_charges.append(charge)
        leaving_flags.append(leaving)
        ideal_coords.append([x or 0.0, y or 0.0, z or 0.0])
        coord_mask.append(has_coord)

    if not atom_names:
        return None

    name_to_idx = {n: i for i, n in enumerate(atom_names)}
    bond_rows = [
        row
        for row in loops.get("_chem_comp_bond", [])
        if row.get("_chem_comp_bond.comp_id", "").upper() == code
    ]
    bonds: list[tuple[int, int]] = []
    for row in bond_rows:
        a1 = row.get("_chem_comp_bond.atom_id_1", "").strip().upper()
        a2 = row.get("_chem_comp_bond.atom_id_2", "").strip().upper()
        if a1 not in name_to_idx or a2 not in name_to_idx:
            continue
        i, j = name_to_idx[a1], name_to_idx[a2]
        bonds.append((min(i, j), max(i, j)))

    atomic_numbers = np.asarray(
        [_ELEMENT_TO_Z.get(e, 0) for e in elements],
        dtype=np.int64,
    )
    h_parents = _build_hydrogen_parents(len(atom_names), elements, bonds)

    return CCDTemplate(
        ccd_code=code,
        atom_names=tuple(atom_names),
        elements=tuple(elements),
        atomic_numbers=atomic_numbers,
        formal_charges=np.asarray(formal_charges, dtype=np.int64),
        ideal_coords=np.asarray(ideal_coords, dtype=np.float64),
        coord_mask=np.asarray(coord_mask, dtype=bool),
        leaving_atom_flags=np.asarray(leaving_flags, dtype=bool),
        bonds=np.asarray(bonds, dtype=np.int64) if bonds else np.empty((0, 2), dtype=np.int64),
        hydrogen_parent_indices=h_parents,
    )


def parse_component_template_biotite(
    cif_path: Path | str,
    ccd_code: str,
    *,
    keep_leaving_atoms: bool = False,
    keep_hydrogens: bool = True,
) -> CCDTemplate | None:
    """Parse a CCD component using Biotite when available (full bond topology)."""
    try:
        import biotite.structure.io.pdbx as pdbx  # noqa: PLC0415
    except ImportError:
        return parse_component_template(
            cif_path,
            ccd_code,
            keep_leaving_atoms=keep_leaving_atoms,
            keep_hydrogens=keep_hydrogens,
        )

    code = str(ccd_code).strip().upper()
    cif_file = pdbx.CIFFile.read(str(cif_path))
    if code not in cif_file:
        return None
    try:
        comp = pdbx.get_component(
            cif_file,
            data_block=code,
            use_ideal_coord=True,
            allow_missing_coord=True,
        )
    except Exception as exc:
        logger.warning("Biotite failed to parse CCD %s: %s", code, exc)
        return parse_component_template(
            cif_path,
            ccd_code,
            keep_leaving_atoms=keep_leaving_atoms,
            keep_hydrogens=keep_hydrogens,
        )

    atom_category = cif_file[code]["chem_comp_atom"]
    leaving = atom_category["pdbx_leaving_atom_flag"].as_array() == "Y"
    comp.set_annotation("leaving_atom_flag", leaving)

    keep = np.ones(len(comp), dtype=bool)
    if not keep_leaving_atoms:
        keep &= ~comp.leaving_atom_flag
    if not keep_hydrogens:
        keep &= ~np.isin(comp.element, ["H", "D"])
    comp = comp[keep]

    atom_names = tuple(str(n).strip().upper() for n in comp.atom_name)
    elements = tuple(str(e).strip().upper() for e in comp.element)
    atomic_numbers = np.asarray(
        [_ELEMENT_TO_Z.get(e, 0) for e in elements],
        dtype=np.int64,
    )
    charges = np.zeros(len(comp), dtype=np.int64)
    if "charge" in comp.get_annotation_categories():
        for i, c in enumerate(comp.charge):
            try:
                charges[i] = int(c)
            except (TypeError, ValueError):
                charges[i] = 0

    ideal_coords = np.asarray(comp.coord, dtype=np.float64)
    coord_mask = np.isfinite(ideal_coords).all(axis=1)
    bonds: list[tuple[int, int]] = []
    if comp.bonds is not None:
        for i in range(len(comp)):
            bonded, _ = comp.bonds.get_bonds(i)
            for j in bonded:
                if j > i:
                    bonds.append((i, j))

    h_parents = _build_hydrogen_parents(len(atom_names), list(elements), bonds)
    return CCDTemplate(
        ccd_code=code,
        atom_names=atom_names,
        elements=elements,
        atomic_numbers=atomic_numbers,
        formal_charges=charges,
        ideal_coords=ideal_coords,
        coord_mask=coord_mask,
        leaving_atom_flags=np.asarray(comp.leaving_atom_flag, dtype=bool),
        bonds=np.asarray(bonds, dtype=np.int64) if bonds else np.empty((0, 2), dtype=np.int64),
        hydrogen_parent_indices=h_parents,
    )


def build_template_cache(
    cif_path: Path | str,
    output_pkl: Path | str,
    *,
    codes: list[str] | None = None,
    use_biotite: bool = False,
) -> CCDTemplateCache:
    """Precompute and pickle CCD templates for a set of component codes."""
    cif_path = Path(cif_path)
    output_pkl = Path(output_pkl)
    output_pkl.parent.mkdir(parents=True, exist_ok=True)

    if codes is None:
        loops = _cached_cif_loops(str(cif_path.resolve()))
        codes = sorted(
            {
                row.get("_chem_comp_atom.comp_id", "").upper()
                for row in loops.get("_chem_comp_atom", [])
                if row.get("_chem_comp_atom.comp_id")
            }
        )

    parser = parse_component_template_biotite if use_biotite else parse_component_template
    cache = CCDTemplateCache(ccd_cif_path=cif_path)
    for code in codes:
        tmpl = parser(cif_path, code, keep_hydrogens=True)
        if tmpl is not None:
            cache.templates[code] = tmpl

    with output_pkl.open("wb") as fh:
        pickle.dump(cache, fh, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info(
        "Wrote CCD template cache: %d templates -> %s",
        len(cache.templates),
        output_pkl,
    )
    return cache


def load_template_cache(pkl_path: Path | str) -> CCDTemplateCache:
    """Load a precomputed :class:`CCDTemplateCache` from pickle."""
    with Path(pkl_path).open("rb") as fh:
        return pickle.load(fh)  # noqa: S301 — trusted local cache


def download_ccd_cif(dest_dir: Path | str) -> Path:
    """Download RCSB ``components.cif`` into *dest_dir* (idempotent)."""
    import subprocess

    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    output_cif = dest_dir / "components.cif"
    if output_cif.is_file() and output_cif.stat().st_size > 0:
        return output_cif

    gz_path = dest_dir / "components.cif.gz"
    url = "https://files.wwpdb.org/pub/pdb/data/monomers/components.cif.gz"
    subprocess.run(["wget", "-q", url, "-O", str(gz_path)], check=True)
    subprocess.run(["gunzip", "-f", str(gz_path)], check=True)
    return output_cif


__all__ = [
    "CCDTemplate",
    "CCDTemplateCache",
    "build_template_cache",
    "download_ccd_cif",
    "load_template_cache",
    "parse_component_template",
    "parse_component_template_biotite",
]
