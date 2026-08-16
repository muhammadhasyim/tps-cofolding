"""Registry of matrix targets for the perturbation-as-model TPS ladder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from tps_cofolding.paths import repo_root

__all__ = [
    "TargetSpec",
    "MATRIX_TARGET_IDS",
    "FOCUSED_PAPER_TARGET_IDS",
    "all_target_ids",
    "get_target",
    "require_target",
]


@dataclass(frozen=True)
class TargetSpec:
    """One biophysical target / system for the matrix."""

    target_id: str
    group: str  # pilot | hero | mdd | confornets
    manifest: Path
    campaign_yaml: Path
    prep_marker: Path
    native_marker: Path
    description: str = ""

    def resolve(self, root: Path | None = None) -> "TargetSpec":
        base = root if root is not None else repo_root()

        def _abs(p: Path) -> Path:
            return p if p.is_absolute() else (base / p)

        return TargetSpec(
            target_id=self.target_id,
            group=self.group,
            manifest=_abs(self.manifest),
            campaign_yaml=_abs(self.campaign_yaml),
            prep_marker=_abs(self.prep_marker),
            native_marker=_abs(self.native_marker),
            description=self.description,
        )


def _pilot_targets() -> dict[str, TargetSpec]:
    return {
        "kinase": TargetSpec(
            target_id="kinase",
            group="pilot",
            manifest=Path("data/benchmarks/pilot/kinase_dfg_in_out.yaml"),
            campaign_yaml=Path(
                "data/campaigns/studies/oneopes_kinase_dfg_score_tempering_aggressive.yaml"
            ),
            prep_marker=Path("cache/boltz_prep/pilot/boltz_prep_src_dfg"),
            native_marker=Path("cache/bm_targets/pilot/kinase_dfg_in_native_x1.npz"),
            description="Src DFG-in/out",
        ),
        "cryptic": TargetSpec(
            target_id="cryptic",
            group="pilot",
            manifest=Path("data/benchmarks/pilot/cryptic_apo_holo.yaml"),
            campaign_yaml=Path(
                "data/campaigns/studies/oneopes_cryptic_score_tempering_aggressive.yaml"
            ),
            prep_marker=Path("cache/boltz_prep/pilot/boltz_prep_eftu_cryptic"),
            native_marker=Path("cache/bm_targets/pilot/cryptic_apo_native_x1.npz"),
            description="EF-Tu cryptic apo/holo",
        ),
        "chignolin": TargetSpec(
            target_id="chignolin",
            group="pilot",
            manifest=Path("data/benchmarks/pilot/chignolin_multistate.yaml"),
            campaign_yaml=Path(
                "data/campaigns/studies/oneopes_chignolin_score_tempering_aggressive.yaml"
            ),
            prep_marker=Path("cache/boltz_prep/torchmd/boltz_prep_chignolin"),
            native_marker=Path(
                "cache/bm_targets/torchmd_all_atom/chignolin_native_x1.npz"
            ),
            description="Chignolin hill CVs",
        ),
    }


def _hero_targets() -> dict[str, TargetSpec]:
    return {
        "mek1": TargetSpec(
            target_id="mek1",
            group="hero",
            manifest=Path("data/benchmarks/hero/mek1_fzc_7xlp.yaml"),
            campaign_yaml=Path(
                "data/campaigns/studies/oneopes_mek1_fzc_score_tempering_aggressive.yaml"
            ),
            prep_marker=Path("cache/boltz_prep/hero/boltz_prep_mek1_fzc_7xlp"),
            native_marker=Path(
                "cache/bm_targets/hero/mek1_fzc_7xlp_bound_heavy_native_x1.npz"
            ),
            description="MEK1/FZC 7XLP",
        ),
    }


_MDD_IDS = (
    "1a9u",
    "1br5",
    "1dzm",
    "1qy1",
    "1std",
    "1sv3",
    "2nq6",
    "3nwb",
    "4dgm",
    "4huo",
)


def _mdd_targets() -> dict[str, TargetSpec]:
    out: dict[str, TargetSpec] = {}
    for tid in _MDD_IDS:
        out[tid] = TargetSpec(
            target_id=tid,
            group="mdd",
            manifest=Path(f"data/benchmarks/mdd/tps_panel/{tid}.yaml"),
            campaign_yaml=Path(
                f"data/campaigns/studies/oneopes_mdd_{tid}_score_tempering.yaml"
            ),
            prep_marker=Path(f"cache/boltz_prep/mdd/boltz_prep_{tid}"),
            native_marker=Path(f"cache/bm_targets/mdd/{tid}_native_x1.npz"),
            description=f"MDD panel {tid}",
        )
    return out


_CONFORNETS_CRYPTIC = ("O74933", "P0AEX9", "P79345")
_CONFORNETS_MEMBRANE = ("slc39", "TM_0287v2")

FOCUSED_PAPER_TARGET_IDS: tuple[str, ...] = (
    "chignolin",
    "cryptic",
    "1qy1",
    "1a9u",
    "slc39",
)


def _confornets_membrane_targets() -> dict[str, TargetSpec]:
    out: dict[str, TargetSpec] = {}
    for tid in _CONFORNETS_MEMBRANE:
        out[tid] = TargetSpec(
            target_id=tid,
            group="confornets",
            manifest=Path(f"data/benchmarks/confornets/membrane/{tid}.yaml"),
            campaign_yaml=Path(
                f"data/campaigns/studies/oneopes_{tid}_score_tempering.yaml"
            ),
            prep_marker=Path(f"cache/boltz_prep/confornets/boltz_prep_{tid}"),
            native_marker=Path(
                f"cache/bm_targets/confornets/{tid}_state1_native_x1.npz"
            ),
            description=f"ConforNets membrane {tid}",
        )
    return out


def _confornets_targets() -> dict[str, TargetSpec]:
    out: dict[str, TargetSpec] = {}
    for tid in _CONFORNETS_CRYPTIC:
        out[tid] = TargetSpec(
            target_id=tid,
            group="confornets",
            manifest=Path(f"data/benchmarks/confornets/crypticpocket/{tid}.yaml"),
            campaign_yaml=Path(
                f"data/campaigns/studies/oneopes_confornets_{tid}_score_tempering.yaml"
            ),
            prep_marker=Path(f"cache/boltz_prep/confornets/boltz_prep_{tid}"),
            native_marker=Path(
                f"cache/bm_targets/confornets/{tid}_state1_native_x1.npz"
            ),
            description=f"ConforNets crypticpocket {tid}",
        )
    return out


def _build_registry() -> dict[str, TargetSpec]:
    reg: dict[str, TargetSpec] = {}
    reg.update(_pilot_targets())
    reg.update(_hero_targets())
    reg.update(_mdd_targets())
    reg.update(_confornets_targets())
    reg.update(_confornets_membrane_targets())
    return reg


TARGET_REGISTRY: dict[str, TargetSpec] = _build_registry()
MATRIX_TARGET_IDS: tuple[str, ...] = tuple(TARGET_REGISTRY.keys())


def all_target_ids() -> tuple[str, ...]:
    return MATRIX_TARGET_IDS


def get_target(target_id: str, *, root: Path | None = None) -> TargetSpec:
    key = str(target_id).strip()
    if key not in TARGET_REGISTRY:
        # allow case-insensitive
        lower_map = {k.lower(): k for k in TARGET_REGISTRY}
        if key.lower() in lower_map:
            key = lower_map[key.lower()]
        else:
            raise KeyError(
                f"unknown target_id={target_id!r}; known={list(TARGET_REGISTRY)}"
            )
    return TARGET_REGISTRY[key].resolve(root)


def require_target(target_id: str, *, root: Path | None = None) -> TargetSpec:
    return get_target(target_id, root=root)
