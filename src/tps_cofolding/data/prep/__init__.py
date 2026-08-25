"""Data preparation runners (download, caches, YAML export)."""

from tps_cofolding._deprecation import warn_deprecated
from tps_cofolding.data.prep.build_caches import main as main_build_caches
from tps_cofolding.data.prep.build_msa import main as main_build_msa
from tps_cofolding.data.prep.download import main as main_download
from tps_cofolding.data.prep.export_yaml import main as main_export_yaml

warn_deprecated(
    "tps_cofolding.data.prep",
    replacement="prebuilt Boltz caches and campaign YAML already on disk",
)

__all__ = [
    "main_build_caches",
    "main_download",
    "main_export_yaml",
    "main_build_msa",
]
