"""Facade re-export for GB99dms YAML export (avoids heavy prep __init__ imports)."""

from tps_cofolding.data.export_yaml_gb99dms import export_target_yaml, export_targets, main

__all__ = ["export_target_yaml", "export_targets", "main"]
