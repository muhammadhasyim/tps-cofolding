"""GB99dms system catalog: starting structures + Zenodo trajectory index.

Enumerates unique Boltz predict targets from ``third_party/GB99dms/structures``
and links them to implicit-/explicit-solvent trajectories under
``data/external/gb99dms_zenodo/extracted/``.
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path
from typing import Any

_REPO_ROOT = __import__("tps_cofolding.paths", fromlist=["repo_root"]).repo_root()
_DEFAULT_STRUCTURES = _REPO_ROOT / "third_party" / "GB99dms" / "structures"
_DEFAULT_ZENODO = _REPO_ROOT / "data" / "external" / "gb99dms_zenodo" / "extracted"

_AA3_TO1 = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}

_REFERENCE_PDB: dict[str, str] = {
    "trp_cage": "2JOF",
    "bba": "1FME",
    "gtt": "2F21",
    "ntl9": "2HBA",
}

_TRAINING_CONF1 = (
    "trp-cage",
    "bba",
    "gtt",
    "ntl9",
    "htt19",
    "histatin-5",
    "actr_n",
    "actr_c",
)
_TRAINING_CONF2 = ("htt19", "histatin-5", "actr_n", "actr_c")
_DISORDERED = (
    "ab40",
    "alpha-syn",
    "ash1",
    "drkn",
    "ntail",
    "p15paf",
    "paaa2",
    "sic1",
)
_FOLDED = (
    "barn_bar",
    "bpti",
    "cd2_cd58",
    "cole7_im7",
    "gb3",
    "hewl",
    "sgpb_omtky3",
    "ubiquitin",
)
_AB_16_22_MUTANTS = ("wt", "F19L", "F19V-F20V")


def _sanitize_stem(stem: str) -> str:
    """Convert PDB basename to manifest/YAML stem (lowercase, safe chars)."""
    name = stem.lower().replace("-", "_")
    name = re.sub(r"[^a-z0-9_]+", "_", name)
    return re.sub(r"_+", "_", name).strip("_")


def extract_chain_sequences(pdb_path: Path) -> dict[str, str]:
    """Extract one-letter sequences per chain from a PDB file."""
    chains: dict[str, list[tuple[int, str]]] = {}
    for line in pdb_path.read_text(errors="replace").splitlines():
        if not line.startswith("ATOM"):
            continue
        chain_id = line[21].strip() or "A"
        try:
            resseq = int(line[22:26])
        except ValueError:
            continue
        resname = line[17:20].strip()
        aa = _AA3_TO1.get(resname, "X")
        chains.setdefault(chain_id, []).append((resseq, aa))

    out: dict[str, str] = {}
    for chain_id, residues in chains.items():
        residues.sort(key=lambda x: x[0])
        seen: set[int] = set()
        seq_chars: list[str] = []
        for resseq, aa in residues:
            if resseq in seen:
                continue
            seen.add(resseq)
            seq_chars.append(aa)
        out[chain_id] = "".join(seq_chars)
    return out


@dataclasses.dataclass(frozen=True)
class TrajectoryRef:
    """One MD trajectory file reference."""

    kind: str
    path: str
    topology: str | None = None


@dataclasses.dataclass
class Gb99dmsTarget:
    """One unique Boltz predict target in the GB99dms corpus."""

    name: str
    category: str
    pdb_path: str
    n_chains: int
    n_res: int
    chain_sequences: dict[str, str]
    trajectories: list[TrajectoryRef] = dataclasses.field(default_factory=list)
    reference_pdb: str = ""
    split: str = ""
    cluster_id: str = ""
    yaml: str = ""
    hard_merge_key: str = ""

    def __post_init__(self) -> None:
        if not self.yaml:
            self.yaml = f"{self.name}.yaml"
        if not self.hard_merge_key:
            self.hard_merge_key = self.name

    def to_manifest_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "split": self.split,
            "cluster_id": self.cluster_id,
            "category": self.category,
            "pdb_path": self.pdb_path,
            "yaml": self.yaml,
            "n_chains": self.n_chains,
            "n_res": self.n_res,
            "chain_sequences": self.chain_sequences,
            "trajectories": [dataclasses.asdict(t) for t in self.trajectories],
            "reference_pdb": self.reference_pdb,
            "hard_merge_key": self.hard_merge_key,
        }


def _rel(path: Path, repo_root: Path) -> str:
    try:
        return str(path.resolve().relative_to(repo_root.resolve()))
    except ValueError:
        return str(path.resolve())


def _glob_dcds(directory: Path, pattern: str) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(directory.glob(pattern))


def build_catalog(
    *,
    structures_root: Path | str | None = None,
    zenodo_root: Path | str | None = None,
    repo_root: Path | str | None = None,
) -> list[Gb99dmsTarget]:
    """Enumerate all GB99dms Boltz targets with trajectory links."""
    root = Path(repo_root) if repo_root is not None else _REPO_ROOT
    structures = Path(structures_root) if structures_root is not None else _DEFAULT_STRUCTURES
    zenodo = Path(zenodo_root) if zenodo_root is not None else _DEFAULT_ZENODO

    explicit_dir = zenodo / "explicit_solv_train" / "explicit_solv_train"
    disordered_dcd_dir = zenodo / "disordered" / "disordered" / "GB99dms"
    folded_dcd_dir = zenodo / "folded" / "folded" / "GB99dms"
    alpha_dcd_dir = zenodo / "alpha-synuclein" / "alpha-synuclein" / "GB99dms"
    ab_dcd_dir = zenodo / "ab_16-22" / "ab_16-22" / "GB99dms"

    targets: list[Gb99dmsTarget] = []

    def _add_target(
        *,
        name: str,
        category: str,
        pdb_path: Path,
        trajectories: list[TrajectoryRef],
        hard_merge_key: str,
        reference_pdb: str = "",
    ) -> None:
        seqs = extract_chain_sequences(pdb_path)
        n_res = sum(len(s) for s in seqs.values())
        targets.append(
            Gb99dmsTarget(
                name=name,
                category=category,
                pdb_path=_rel(pdb_path, root),
                n_chains=len(seqs),
                n_res=n_res,
                chain_sequences=seqs,
                trajectories=trajectories,
                reference_pdb=reference_pdb,
                hard_merge_key=hard_merge_key,
            )
        )

    for stem in _TRAINING_CONF1:
        pdb = structures / "training" / "conf_1" / f"{stem}.pdb"
        safe = _sanitize_stem(stem)
        trajs: list[TrajectoryRef] = []
        xtc = explicit_dir / f"{stem}.xtc"
        gro = explicit_dir / f"{stem}.gro"
        if xtc.is_file():
            trajs.append(
                TrajectoryRef(
                    kind="explicit_solv",
                    path=_rel(xtc, root),
                    topology=_rel(gro, root) if gro.is_file() else None,
                )
            )
        _add_target(
            name=f"{safe}_conf1",
            category="training",
            pdb_path=pdb,
            trajectories=trajs,
            hard_merge_key=safe,
            reference_pdb=_REFERENCE_PDB.get(safe, ""),
        )

    for stem in _TRAINING_CONF2:
        pdb = structures / "training" / "conf_2" / f"{stem}.pdb"
        safe = _sanitize_stem(stem)
        _add_target(
            name=f"{safe}_conf2",
            category="training",
            pdb_path=pdb,
            trajectories=[],
            hard_merge_key=safe,
            reference_pdb=_REFERENCE_PDB.get(safe, ""),
        )

    for stem in _DISORDERED:
        pdb = structures / "disordered" / f"{stem}.pdb"
        safe = _sanitize_stem(stem)
        dcds = _glob_dcds(disordered_dcd_dir, f"{stem}_*.dcd")
        trajs = [
            TrajectoryRef(
                kind="implicit_solv_gb99dms",
                path=_rel(d, root),
                topology=_rel(pdb, root),
            )
            for d in dcds
        ]
        merge_key = "alpha_syn" if safe == "alpha_syn" else safe
        _add_target(
            name=safe,
            category="disordered",
            pdb_path=pdb,
            trajectories=trajs,
            hard_merge_key=merge_key,
        )

    for stem in _FOLDED:
        pdb = structures / "folded" / f"{stem}.pdb"
        safe = _sanitize_stem(stem)
        dcds = _glob_dcds(folded_dcd_dir, f"{stem}_*.dcd")
        trajs = [
            TrajectoryRef(
                kind="implicit_solv_gb99dms",
                path=_rel(d, root),
                topology=_rel(pdb, root),
            )
            for d in dcds
        ]
        _add_target(
            name=safe,
            category="folded",
            pdb_path=pdb,
            trajectories=trajs,
            hard_merge_key=safe,
        )

    for replica in range(1, 6):
        pdb = structures / "alpha-synuclein" / "GB99dms" / f"GB99dms_{replica}.pdb"
        dcd = alpha_dcd_dir / f"GB99dms_{replica}.dcd"
        trajs = []
        if dcd.is_file():
            trajs.append(
                TrajectoryRef(
                    kind="implicit_solv_gb99dms",
                    path=_rel(dcd, root),
                    topology=_rel(pdb, root),
                )
            )
        _add_target(
            name=f"alpha_syn_agg_{replica}",
            category="alpha_synuclein",
            pdb_path=pdb,
            trajectories=trajs,
            hard_merge_key="alpha_syn",
        )

    for mutant in _AB_16_22_MUTANTS:
        safe_mut = _sanitize_stem(mutant.lower())
        pdb = structures / "ab_16-22" / "GB99dms" / f"GB99dms_{mutant}_1.pdb"
        dcds = _glob_dcds(ab_dcd_dir, f"GB99dms_{mutant}_*.dcd")
        trajs = [
            TrajectoryRef(
                kind="implicit_solv_gb99dms",
                path=_rel(d, root),
                topology=_rel(pdb, root),
            )
            for d in dcds
        ]
        _add_target(
            name=f"ab_16_22_{safe_mut}",
            category="ab_16_22",
            pdb_path=pdb,
            trajectories=trajs,
            hard_merge_key=f"ab_16_22_{safe_mut}",
        )

    return targets


def hard_merge_groups(targets: list[Gb99dmsTarget]) -> dict[str, list[str]]:
    """Return hard_merge_key -> sorted target names."""
    groups: dict[str, list[str]] = {}
    for t in targets:
        groups.setdefault(t.hard_merge_key, []).append(t.name)
    return {k: sorted(v) for k, v in sorted(groups.items())}
