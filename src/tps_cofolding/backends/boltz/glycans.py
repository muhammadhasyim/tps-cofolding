"""Glycan chains in Boltz-2 inputs: drop the anomeric leaving atoms of linked sugars.

An N-glycan is written as one ligand chain of CCD sugars (``ccd: [NAG, NAG, BMA, MAN, MAN, NAG, NAG, FUC]``)
with ``bond`` constraints for the glycosidic links and the Asn ND2-C1 link. Boltz parses such a chain residue
by residue through ``parse_ccd_residue`` without dropping CCD leaving atoms, so every sugar would keep the
anomeric O1 that its glycosidic (or N-glycosidic) bond replaces. Polymer residues already go through the
``drop_leaving_atoms`` path, which removes the flagged atoms and filters every bond and geometry constraint
through the same index map; this module switches that path on for sugar residues.

The switch is scoped: it is on only while Boltz parses an input that contains a glycan chain, a ligand chain of
two or more residues that are all sugars. A free single sugar (a one-residue ligand) keeps its O1, and inputs
without a glycan chain parse exactly as before. Every sugar of a glycan chain is linked through its C1 (to the
previous sugar or to Asn), so all of them lose O1.

Call :func:`install_glycan_parsing` before ``boltz.main.process_inputs``; it is idempotent.
"""

from __future__ import annotations

import contextvars
from typing import Any

#: CCD codes of the pyranose sugars an N-glycan uses (leaving atom: O1).
SUGAR_CODES = frozenset({"NAG", "NDG", "BMA", "MAN", "FUC", "FUL", "GAL", "GLA", "GLC", "BGC", "SIA", "SLB", "XYP"})

_IN_GLYCAN_INPUT: contextvars.ContextVar[bool] = contextvars.ContextVar("in_glycan_input", default=False)


def is_glycan_chain(ccd: Any) -> bool:
    """A ligand ``ccd`` entry made of two or more sugar residues."""
    return isinstance(ccd, (list, tuple)) and len(ccd) > 1 and all(str(c) in SUGAR_CODES for c in ccd)


def schema_has_glycan_chain(schema: dict) -> bool:
    for item in schema.get("sequences") or []:
        ligand = item.get("ligand") if isinstance(item, dict) else None
        if isinstance(ligand, dict) and is_glycan_chain(ligand.get("ccd")):
            return True
    return False


def install_glycan_parsing() -> None:
    """Wrap Boltz's schema parser so sugar residues drop their leaving atoms inside inputs with a glycan chain."""
    import boltz.data.parse.fasta as fasta_mod
    import boltz.data.parse.schema as schema_mod
    import boltz.data.parse.yaml as yaml_mod

    if getattr(schema_mod, "_tps_glycan_parsing", False):
        return
    orig_residue = schema_mod.parse_ccd_residue
    orig_schema = schema_mod.parse_boltz_schema

    def parse_ccd_residue(name, ref_mol, res_idx, drop_leaving_atoms=False):
        if _IN_GLYCAN_INPUT.get() and str(name) in SUGAR_CODES:
            drop_leaving_atoms = True
        return orig_residue(name=name, ref_mol=ref_mol, res_idx=res_idx, drop_leaving_atoms=drop_leaving_atoms)

    def parse_boltz_schema(name, schema, ccd, mol_dir=None, boltz_2=False):
        token = _IN_GLYCAN_INPUT.set(schema_has_glycan_chain(schema))
        try:
            return orig_schema(name, schema, ccd, mol_dir, boltz_2)
        finally:
            _IN_GLYCAN_INPUT.reset(token)

    schema_mod.parse_ccd_residue = parse_ccd_residue
    schema_mod.parse_boltz_schema = parse_boltz_schema
    yaml_mod.parse_boltz_schema = parse_boltz_schema
    fasta_mod.parse_boltz_schema = parse_boltz_schema
    schema_mod._tps_glycan_parsing = True


__all__ = ["SUGAR_CODES", "install_glycan_parsing", "is_glycan_chain", "schema_has_glycan_chain"]
