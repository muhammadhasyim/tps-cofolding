#!/usr/bin/env python3
"""PF0708 transfer-ladder homologs (between PF0708 and official Rank 1).

Official membrane ``references.csv`` stays the 15-case ConforNet set.
These three DinF/MATE orthologs are extra transfer targets with
PF0708-templated inward/outward references (6FHZ / 3VVS).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.rank_membrane_vs_pf0708 import GAP, MATCH, MISMATCH, global_identity

IF_REF = "PF0708IF_A"
OF_REF = "PF0708OF_A"
IF_TEMPLATE = "6FHZ_A"
OF_TEMPLATE = "3VVS_A"
BACKBONE = frozenset({" N  ", " CA ", " C  ", " O  ", " CB "})
AA3 = {
    "A": "ALA",
    "C": "CYS",
    "D": "ASP",
    "E": "GLU",
    "F": "PHE",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "K": "LYS",
    "L": "LEU",
    "M": "MET",
    "N": "ASN",
    "P": "PRO",
    "Q": "GLN",
    "R": "ARG",
    "S": "SER",
    "T": "THR",
    "V": "VAL",
    "W": "TRP",
    "Y": "TYR",
}

PF0708_SEQ = (
    "MSEKTTKGVQLLRGDPKKAIVRLSIPMMIGMSVQTLYNLADGIWVSGLGPESLAAVGLFFPVFMGIIALAAGL"
    "GVGTSSAIARRIGARDKEGADNVAVHSLILSLILGVTITITMLPAIDSLFRSMGAKGEAVELAIEYARVLLAG"
    "AFIIVFNNVGNGILRGEGDANRAMLAMVLGSGLNIVLDPIFIYTLGFGVVGAAYATLLSMVVTSLFIAYWLFV"
    "KRDTYVDITLRDFSPSREILKDILRVGLPSSLSQLSMSIAMFFLNSVAITAGGENGVAVFTSAWRITMLGIVP"
    "ILGMAAATTSVTGAAYGERNVEKLETAYLYAIKIAFMIELAVVAFIMLFAPQVAYLFTYSESAQVIKGDLISA"
    "LRTLPVFLVLTPFGMMTSAMFQGIGEGEKSLILTIFRTLVMQVGFAYIFVHYTTLGLRGVWIGIVIGNMVAAI"
    "VGFLWGRMRISALKKTSATGGKR"
)


@dataclass(frozen=True)
class TransferHomolog:
    test_case: str
    uniprot: str
    organism: str
    gene: str
    sequence: str
    identity_vs_pf0708: float


def _homolog(
    test_case: str, uniprot: str, organism: str, gene: str, sequence: str
) -> TransferHomolog:
    return TransferHomolog(
        test_case=test_case,
        uniprot=uniprot,
        organism=organism,
        gene=gene,
        sequence=sequence,
        identity_vs_pf0708=global_identity(PF0708_SEQ, sequence),
    )


LADDER: tuple[TransferHomolog, ...] = (
    _homolog(
        "OCC_13226",
        "H3ZRN0",
        "Thermococcus litoralis",
        "OCC_13226",
        "MSEKTTKGVQLLRGDPKKAIVRLSIPMMIGMSVQTLYNLADGIWVSGLGPESLAAVGLFFPVFMGIIALAAGL"
        "GVGTSSAIARRIGARDKEGADNVAVHSLILSLILGVTITITMLPAMDSLFRSMGAKGEAVELAIEYARVLLVG"
        "AFVIVFNNVGNGILRGEGDANRAMLAMVLGSGLNIVLDPVFIYTLGFGVVGAAYATLLSMVVTFLFIAYWLFI"
        "KRDTYVDINLRDFSPSREILKDILRVGLPSSLSQLSMSIAMFFLNSVAITAGGENGVAVFTSAWRITMLGIVP"
        "ILGMAAATTSVTGAAYGERSFEKLETAYLYAIKIAFMIELAVVAFIMLFAPQVAYLFTYSESAQVIKGELISA"
        "LRTLPVFLVLTPFGMMTSAMFQGIGEGEKSLILTIFRTLVMQVGFAYIFVHYTTLGLRGVWIGIVIGNMVAAI"
        "VGFLWGRIRIGALKKAVSARG",
    ),
    _homolog(
        "TSIB_1728",
        "C6A584",
        "Thermococcus sibiricus",
        "TSIB_1728",
        "MSEKMTKGVQILRGDPKKAIVKLSIPMMIGMSVQTIYNLVDGIWVSGLGPNALAAVGLFFPVFMGIIALAAGL"
        "GVGASSAIARRIGARDKEGADNVAVHAIILSVILGVAIPLTMLPTIDSLFMSMGARGEAVDLAIAYARVLLIG"
        "AFVAVFSNVGNGILRGEGDANRAMLAMVLGSGLNMILDPIFIYTLGFGVVGAAYATLLSMMVTALFIAYWLFV"
        "KRDTYVDITLRDFSPSRKILRDILRVGLPASLSQLSMSIAMFFLNRVAIMAGGENGVAVFTSAWRVTMLGIVP"
        "ILGMATATTAVTGAAYGERNIEKLETAYLYAIKLAFMIELGVIAFIMVFAPQVAYLFTYSEAAQVIKPELISA"
        "LRTLPIFLVLTPFGMMTSAMFQGIGEGEKSLVLTIFRTLIMQVGFAYLFVHYTSFGLRGVWIGIVMGNMVAAL"
        "TGFTWGRLKVKALKRVFHGSA",
    ),
    _homolog(
        "TM_1701",
        "Q9X227",
        "Thermotoga maritima",
        "TM_1701",
        "MVLERETIGIKLLRGDPRKAIVKLSIPMMLAMLVQTIYNLADGIWVAGLGPYALAAIGLFFPVFMVIISLAAG"
        "IGVGASSVVSQKIGERDKEGADTAASVSILLSIVIGFLSIAVILPFISDILIFAGAQGETLRLALEYSVILVY"
        "FIPLIMFNNVANGVFRGEGDAKRAMVAITIGSLLNIGLDPVFIYVFGMGIRGAAYATVVSIAVSSLLIAYWMF"
        "FKKDTYVSFRLKWDGEILKRILKIGIPASLAQISMSVAIYVLNVFAVRSGGDYGVAVFTSAWRVINFGTVPLI"
        "GMAMAVTSVTGAAFGERNGEKLETAHLYAVKLGFFVGLAVMFTILIFAPYIARLFTYSQEGEKLYSDLVKALR"
        "ILSLFLPGVPFGMFTSSMFQGVGQGLKSLIVTIMRTVIMQVVFSWLFVFVLRIGLVGVWWGIVLGNTTSAFIT"
        "FNWGRFTVKHLKRDFQKNIT",
    ),
)


def ladder_names() -> list[str]:
    return [row.test_case for row in LADDER]


def official_membrane_dir(root: Path | None = None) -> Path:
    base = root or _REPO
    return base / "third_party" / "confornets" / "assets" / "membrane"


def global_alignment_pairs(seq_a: str, seq_b: str) -> list[tuple[int | None, int | None]]:
    """Needleman–Wunsch pairs (0-based). ``None`` marks a gap on that side."""
    a = seq_a.upper()
    b = seq_b.upper()
    n, m = len(a), len(b)
    if n == 0 and m == 0:
        return []
    prev = [j * GAP for j in range(m + 1)]
    ptr = bytearray((n + 1) * (m + 1))
    for j in range(1, m + 1):
        ptr[j] = 2
    for i in range(1, n + 1):
        cur = [0] * (m + 1)
        cur[0] = i * GAP
        ptr[i * (m + 1)] = 1
        ai = a[i - 1]
        row = i * (m + 1)
        for j in range(1, m + 1):
            diag = prev[j - 1] + (MATCH if ai == b[j - 1] else MISMATCH)
            up = prev[j] + GAP
            left = cur[j - 1] + GAP
            if diag >= up and diag >= left:
                cur[j] = diag
                ptr[row + j] = 0
            elif up >= left:
                cur[j] = up
                ptr[row + j] = 1
            else:
                cur[j] = left
                ptr[row + j] = 2
        prev = cur
    i, j = n, m
    pairs: list[tuple[int | None, int | None]] = []
    while i > 0 or j > 0:
        code = ptr[i * (m + 1) + j]
        if i > 0 and j > 0 and code == 0:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or code == 1):
            pairs.append((i - 1, None))
            i -= 1
        else:
            pairs.append((None, j - 1))
            j -= 1
    pairs.reverse()
    return pairs


def parse_pdb_residues(path: Path) -> dict[int, list[dict[str, Any]]]:
    residues: dict[int, list[dict[str, Any]]] = {}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("ATOM"):
            continue
        alt = line[16:17] if len(line) > 16 else " "
        if alt not in {" ", "A"}:
            continue
        resid = int(line[22:26])
        element = line[76:78].strip() if len(line) >= 78 else line[13:14].strip()
        residues.setdefault(resid, []).append(
            {
                "name": line[12:16],
                "x": float(line[30:38]),
                "y": float(line[38:46]),
                "z": float(line[46:54]),
                "occ": float(line[54:60]) if len(line) >= 60 and line[54:60].strip() else 1.0,
                "bfac": float(line[60:66]) if len(line) >= 66 and line[60:66].strip() else 20.0,
                "element": element or "C",
            }
        )
    return residues


def _atom_line(
    serial: int,
    name: str,
    resname: str,
    resid: int,
    atom: dict[str, Any],
) -> str:
    # PDB: 13-16 atom, 17 altLoc, 18-20 resName, 22 chain, 23-26 resSeq.
    # ``name`` is the 4-char atom field copied from the template.
    bfac = min(float(atom["bfac"]), 99.99)
    return (
        f"ATOM  {serial:5d} {name} {resname:>3s} A{resid:4d}    "
        f"{atom['x']:8.3f}{atom['y']:8.3f}{atom['z']:8.3f}"
        f"{float(atom['occ']):6.2f}{bfac:6.2f}          "
        f"{str(atom['element']):>2s}\n"
    )


def write_homology_pdb(
    *,
    template_pdb: Path,
    template_seq: str,
    target_seq: str,
    output: Path,
    remark: str,
) -> int:
    """Thread ``target_seq`` onto ``template_pdb`` (UniProt resid = index + 1)."""
    residues = parse_pdb_residues(template_pdb)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"REMARK   1 {remark}\n",
        f"REMARK   2 template={Path(template_pdb).name}\n",
    ]
    serial = 1
    n_res = 0
    for i_tmpl, i_tgt in global_alignment_pairs(template_seq, target_seq):
        if i_tmpl is None or i_tgt is None:
            continue
        atoms = residues.get(i_tmpl + 1)
        if not atoms:
            continue
        aa = target_seq[i_tgt].upper()
        resname = AA3.get(aa)
        if resname is None:
            continue
        tmpl_aa = template_seq[i_tmpl].upper()
        keep_backbone_only = tmpl_aa != aa
        resid = i_tgt + 1
        wrote = False
        for atom in atoms:
            name = str(atom["name"])
            if keep_backbone_only and name not in BACKBONE:
                continue
            lines.append(_atom_line(serial, name, resname, resid, atom))
            serial += 1
            wrote = True
        if wrote:
            n_res += 1
    lines.append("END\n")
    output.write_text("".join(lines), encoding="utf-8")
    return n_res


def query_payload(sequence: str) -> dict[str, Any]:
    return {
        "chains": [
            {
                "molecule_type": "PROTEIN",
                "chain_ids": ["A"],
                "sequence": sequence,
            }
        ]
    }


def write_ladder_assets(src_membrane: Path, dest_membrane: Path) -> list[str]:
    """Write query JSONs, templated IF/OF PDBs, and ``transfer_ladder.csv``."""
    src_membrane = Path(src_membrane)
    dest_membrane = Path(dest_membrane)
    pf_dir = src_membrane / "test_cases" / "PF0708" / "reference"
    if_pdb = pf_dir / f"{IF_TEMPLATE}.pdb"
    of_pdb = pf_dir / f"{OF_TEMPLATE}.pdb"
    if not if_pdb.is_file() or not of_pdb.is_file():
        raise FileNotFoundError(f"missing PF0708 templates under {pf_dir}")
    dest_membrane.mkdir(parents=True, exist_ok=True)
    csv_path = dest_membrane / "transfer_ladder.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["test_case", "pdbidchain_i", "pdbidchain_j"]
        )
        writer.writeheader()
        for row in LADDER:
            tc = dest_membrane / "test_cases" / row.test_case
            qdir = tc / "query"
            rdir = tc / "reference"
            qdir.mkdir(parents=True, exist_ok=True)
            rdir.mkdir(parents=True, exist_ok=True)
            (qdir / f"{row.test_case}.json").write_text(
                json.dumps(query_payload(row.sequence), indent=2) + "\n",
                encoding="utf-8",
            )
            write_homology_pdb(
                template_pdb=if_pdb,
                template_seq=PF0708_SEQ,
                target_seq=row.sequence,
                output=rdir / f"{IF_REF}.pdb",
                remark=f"PF0708 6FHZ inward template for {row.uniprot} {row.test_case}",
            )
            write_homology_pdb(
                template_pdb=of_pdb,
                template_seq=PF0708_SEQ,
                target_seq=row.sequence,
                output=rdir / f"{OF_REF}.pdb",
                remark=f"PF0708 3VVS outward template for {row.uniprot} {row.test_case}",
            )
            writer.writerow(
                {
                    "test_case": row.test_case,
                    "pdbidchain_i": IF_REF,
                    "pdbidchain_j": OF_REF,
                }
            )
    return ladder_names()


def merge_ladder_references(official_csv: Path, ladder_csv: Path) -> Path:
    """Append ladder rows to ``official_csv`` without dropping existing cases."""
    official_csv = Path(official_csv)
    ladder_csv = Path(ladder_csv)
    with official_csv.open(encoding="utf-8") as fh:
        official_rows = list(csv.DictReader(fh))
        fieldnames = list(official_rows[0].keys()) if official_rows else [
            "test_case",
            "pdbidchain_i",
            "pdbidchain_j",
        ]
    seen = {str(row.get("test_case") or "") for row in official_rows}
    with ladder_csv.open(encoding="utf-8") as fh:
        extra = list(csv.DictReader(fh))
    merged = list(official_rows)
    for row in extra:
        name = str(row.get("test_case") or "")
        if name and name not in seen:
            merged.append(row)
            seen.add(name)
    with official_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(merged)
    return official_csv


def stage_ladder_into_assets(root: Path, assets_dir: Path) -> Path:
    """Copy ladder test cases into a ConforNet assets dir and merge references."""
    src = official_membrane_dir(root)
    dest = Path(assets_dir) / "membrane"
    write_ladder_assets(src, src)
    write_ladder_assets(src, dest)
    dest_refs = dest / "references.csv"
    if not dest_refs.is_file():
        dest_refs.write_text(
            (src / "references.csv").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    return merge_ladder_references(dest_refs, dest / "transfer_ladder.csv")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=_REPO)
    p.add_argument(
        "--dest",
        type=Path,
        default=None,
        help="Membrane assets dir to write (default: official git membrane dir)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = Path(args.root).resolve()
    src = official_membrane_dir(root)
    dest = Path(args.dest).resolve() if args.dest is not None else src
    names = write_ladder_assets(src, dest)
    print(json.dumps({"wrote": names, "dest": str(dest)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
