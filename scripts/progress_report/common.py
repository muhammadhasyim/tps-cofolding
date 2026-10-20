"""Shared pieces of the progress-report pipeline: paths, run-set config, sampler labels.

Two roots are kept apart. ``CODE_ROOT`` is the checkout this package lives in (analysis code,
campaign YAMLs); ``repo_root`` is the checkout whose ``outputs/`` and ``logs/`` are read. Every
read of the second one is read-only.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CODE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPO_ROOT = Path("/scratch/mh7373/tps-cofolding")
DEFAULT_RUN_SETS = Path(__file__).resolve().with_name("run_sets.json")
DEFAULT_OUT_DIR = Path(
    "/tmp/claude-4253265/-scratch-mh7373-tps-cofolding/beff7942-b705-4c3c-869a-a8aa02773fb3/scratchpad/progress_report_build"
)
TEMPLATE = Path(__file__).resolve().with_name("template.html")

METHODS = ("iid", "opes_metad", "opes_explore", "composite_metad", "composite_explore")
BOLTZ_TARGETS = ("chignolin", "mek1", "1a9u", "kinase", "cryptic")
OF3P_TARGETS = ("PF0708", "OCC_13226", "TSIB_1728", "TM_1701", "mdfA", "ptsG")
#: Boltz-2 targets added after the 5 x 11 matrix was laid out. They follow the matrix targets in TARGETS so the
#: array indices of the matrix cells do not move; their campaigns live outside ``ablation_5x11``.
EXTRA_BOLTZ_TARGETS = ("p38_gg5", "p38_sb2_gg5", "p38_apo")
#: The EF-Tu switch study (scripts/generate_eftu_switch_campaigns.py): EF-Tu alone and with GppNHp, GDP,
#: Phe-tRNA or aurodox, all on the domain-swing plane; read through the ``eftu_switch`` run set.
EFTU_SWITCH_TARGETS = ("eftu_apo", "eftu_gnp", "eftu_gdp", "eftu_ternary", "eftu_aurodox")
#: The antibody studies (scripts/generate_antibody_campaigns.py): the rituximab Fv on its CDR-H3 states, the
#: intact glycosylated IgG1 on the Fab-Fab-Fc hinge, and the NISTmAb Fv as a rigid-H3 control; read through the
#: ``antibody`` run set. Only i.i.d., OPES Explore and composite Explore are run, and the IgG has no composite
#: cell (its tilt ladder does not fit its walker count).
ANTIBODY_TARGETS = ("rituximab_fv", "nistmab_fv", "rituximab_igg1")
EXTRA_CAMPAIGNS = {
    **{t: f"data/campaigns/studies/twosite/oneopes_twosite_{t}_{{suffix}}.yaml" for t in ("p38_gg5", "p38_sb2_gg5", "p38_apo")},
    **{t: f"data/campaigns/studies/cryptic_swing/oneopes_{t}_{{suffix}}.yaml" for t in ("cryptic_swing", "cryptic_swing_s2")},
    **{t: f"data/campaigns/studies/eftu_switch/oneopes_{t}_{{suffix}}.yaml" for t in EFTU_SWITCH_TARGETS},
    **{t: f"data/campaigns/studies/antibody/oneopes_{t}_{{suffix}}.yaml" for t in ANTIBODY_TARGETS},
}
TARGETS = BOLTZ_TARGETS + OF3P_TARGETS + EXTRA_BOLTZ_TARGETS
RNP_CELLS = ("rnp_8a3a_kyr", "rnp_8c3u_t9c", "rnp_8cjg_uv3")
RNP_METHOD = "composite_metad"
RNP_YAML_DIR = "data/campaigns/studies/rnp_duality"
RUNNING_MAX_AGE_MIN = 30


def ensure_paths() -> None:
    """Make ``scripts.*`` and ``tps_cofolding.*`` importable from this checkout."""
    for p in (CODE_ROOT / "src", CODE_ROOT):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


@dataclass(frozen=True)
class RunSet:
    key: str
    label: str
    ablation_roots: tuple[str, ...]
    rnp_root: str | None = None
    log_root: str | None = None
    #: Extra Slurm log directories (absolute or repo-relative) holding the
    #: ``ablation_*.out/.err`` of this set's cells, e.g. a worktree's ``logs/slurm``.
    log_dirs: tuple[str, ...] = ()
    #: Slurm job name of this set's launcher array; pending tasks show as queued.
    job_name: str | None = None
    #: Job-name patterns of cells submitted one job each (``{target}``, ``{method}``;
    #: ``{name}`` for a Runs N' Poses system); a pending job of that name shows the cell queued.
    cell_job_pattern: str | None = None
    rnp_job_pattern: str | None = None
    sampler: str = ""
    note: str = ""
    note_of3p: str = ""
    frozen: bool = False
    scope_labels: dict[str, str] = field(default_factory=dict)
    #: Targets this set covers; empty means all of them.
    targets: tuple[str, ...] = ()
    #: Name of the OpenFold3 model in this set's status matrix (default "OpenFold3 ConforNet").
    of3p_label: str = ""
    #: ``"target/method"`` -> a log with ``round N done`` lines, for cells that write no ``occupancy.json``
    #: (OPES cells run without the occupancy gate); the last round and the log's age stand in for the heartbeat.
    log_heartbeats: dict[str, str] = field(default_factory=dict)
    #: False for a set with no composite arms: the composite estimators are computed for the last started set that has them.
    composite: bool = True
    #: ``"target/method"`` -> ``{"dir": <cell directory, repo-relative or absolute>, "job_name": <launcher array name or None>}``:
    #: a cell read in place of the set's own (the page's counterpart of the paper's ``CELL_OVERRIDE``), e.g. the 1a9u
    #: OPES cells rerun without the occupancy freeze. ``override_note`` is shown with the surfaces of those targets.
    cell_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)
    override_note: str = ""

    def cell_dirs(self, repo_root: Path, target: str, method: str) -> list[tuple[Path, str]]:
        """``(directory, root label)`` candidates of one cell: the override alone when there is one, else every root."""
        ov = self.cell_overrides.get(f"{target}/{method}")
        if ov:
            return [(repo_root / ov["dir"], str(ov["dir"]))]
        return [(repo_root / root / target / method, root) for root in self.ablation_roots]

    def public(self) -> dict[str, Any]:
        """The fields the page needs (roots are kept out of the page)."""
        return {
            "key": self.key,
            "label": self.label,
            "sampler": self.sampler,
            "note": self.note,
            "note_of3p": self.note_of3p,
            "frozen": self.frozen,
            "scope_labels": self.scope_labels,
            "has_rnp": self.rnp_root is not None,
            "targets": list(self.targets),
            "of3p_label": self.of3p_label,
            "overrides": sorted(self.cell_overrides),
            "override_note": self.override_note,
        }


def load_run_sets(path: Path | str = DEFAULT_RUN_SETS, only: list[str] | None = None) -> list[RunSet]:
    """Read ``run_sets.json``; ``only`` keeps the listed keys, in the file's order."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    sets: list[RunSet] = []
    seen: set[str] = set()
    for item in raw["sets"]:
        key = str(item["key"])
        if key in seen:
            raise ValueError(f"duplicate run-set key {key!r} in {path}")
        seen.add(key)
        sets.append(
            RunSet(
                key=key,
                label=str(item.get("label", key)),
                ablation_roots=distinct_roots([str(r) for r in item.get("ablation_roots") or ()]),
                rnp_root=item.get("rnp_root") or None,
                log_root=item.get("log_root") or None,
                log_dirs=tuple(str(d) for d in item.get("log_dirs") or ()),
                job_name=item.get("job_name") or None,
                cell_job_pattern=item.get("cell_job_pattern") or None,
                rnp_job_pattern=item.get("rnp_job_pattern") or None,
                sampler=str(item.get("sampler", "")),
                note=str(item.get("note", "")),
                note_of3p=str(item.get("note_of3p", "")),
                frozen=bool(item.get("frozen", False)),
                scope_labels=dict(item.get("scope_labels") or {}),
                targets=tuple(str(t) for t in item.get("targets") or ()),
                of3p_label=str(item.get("of3p_label", "")),
                log_heartbeats=dict(item.get("log_heartbeats") or {}),
                composite=bool(item.get("composite", True)),
                cell_overrides=_cell_overrides(item.get("cell_overrides") or {}),
                override_note=str(item.get("override_note", "")),
            )
        )
    if only:
        unknown = sorted(set(only) - seen)
        if unknown:
            raise ValueError(f"unknown run-set key(s) {unknown}; configured: {sorted(seen)}")
        sets = [s for s in sets if s.key in only]
    return sets


def _cell_overrides(raw: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Normalise ``cell_overrides``: a bare directory string or ``{"dir", "job_name"}`` per ``target/method``."""
    out: dict[str, dict[str, Any]] = {}
    for key, val in raw.items():
        if isinstance(val, str):
            val = {"dir": val}
        if not isinstance(val, dict) or not val.get("dir"):
            raise ValueError(f"cell_overrides[{key!r}] needs a directory")
        out[str(key)] = {"dir": str(val["dir"]), "job_name": val.get("job_name") or None}
    return out


def distinct_roots(roots: tuple[str, ...] | list[str], repo_root: Path | None = None) -> tuple[str, ...]:
    """``roots`` without the ones that reach a directory an earlier root already reaches.

    A tree moved into the main checkout keeps an alias at its old (worktree) path, so a set
    that lists both spellings would read every cell twice. The first spelling is kept; a root
    that does not exist (yet) is kept as it is.
    """
    base = DEFAULT_REPO_ROOT if repo_root is None else repo_root
    out: list[str] = []
    seen: set[Path] = set()
    for root in roots:
        path = base / root
        if path.is_dir():
            real = path.resolve()
            if real in seen:
                continue
            seen.add(real)
        out.append(root)
    return tuple(out)


def existing_roots(repo_root: Path, roots: tuple[str, ...] | list[str]) -> list[Path]:
    return [repo_root / r for r in distinct_roots(roots, repo_root) if (repo_root / r).is_dir()]


def set_started(repo_root: Path, rs: RunSet) -> bool:
    """A set has started when any of its output roots exists."""
    roots = list(rs.ablation_roots) + ([rs.rnp_root] if rs.rnp_root else [])
    return bool(existing_roots(repo_root, roots))


# --------------------------------------------------------------------------- samplers
# manifest ``compatibility.kernel_integrator`` -> (short badge text, one-line explanation).
# Old manifests wrote "heun" for what was in fact the churn Euler step with eta = 1.5.
SAMPLER_LABELS: dict[str, tuple[str, str]] = {
    "heun": ("churn Euler", "churn Euler, eta 1.5 (old manifests call this 'heun')"),
    "heun_churn": ("churn Heun", "churn Heun"),
    "stochastic_heun": ("stoch. Heun", "stochastic Heun"),
    "reverse_sde_euler": ("rev-SDE Euler", "reverse-SDE Euler"),
    "af3": ("AF3", "AF3 Algorithm 18"),
}


def _num(v: Any) -> str:
    f = float(v)
    return str(int(f)) if f == int(f) else f"{f:g}"


def sampler_info(integrator: str | None, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Badge fields for one manifest: short label, tooltip, and align/eta when the manifest has them."""
    params = params if isinstance(params, dict) else None
    if integrator is None:
        return {"integrator": None, "label": "unknown", "detail": "manifest has no kernel_integrator"}
    short, detail = SAMPLER_LABELS.get(integrator, (str(integrator), f"unrecognised integrator {integrator!r}"))
    out: dict[str, Any] = {"integrator": integrator, "label": short, "detail": detail}
    if params:
        align = params.get("align_to_denoised", params.get("align"))
        eta = params.get("eta")
        extra = []
        if align is not None:
            out["align"] = bool(align)
            extra.append("align on" if align else "align off")
        if eta is not None:
            out["eta"] = float(eta)
            extra.append(f"η {_num(eta)}")
        if extra:
            out["label"] = short + " · " + " · ".join(extra)
            out["detail"] = detail + " (" + ", ".join(extra) + ")"
    elif integrator == "heun":
        out["eta"] = 1.5
        out["label"] = short + " · η 1.5"
    return out
