"""scrollmesh-kit: TifxyzGuard & Isometric Unwrap Repair Kit for Vesuvius Challenge VC3D surfaces.

Copyright (c) 2026 WebinStudio. Licensed under the MIT License.
"""

from scrollmesh_kit.diagnostics import AuditConfig, AuditReport, audit_surface
from scrollmesh_kit.repair import (
    RepairConfig,
    RepairResult,
    repair_surface,
    split_sheet_components,
)
from scrollmesh_kit.tifxyz_io import (
    DEFAULT_VOXELSIZE_UM,
    SENTINEL_VALUE,
    TifxyzSurface,
    export_obj,
    read_tifxyz,
    write_tifxyz,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DEFAULT_VOXELSIZE_UM",
    "SENTINEL_VALUE",
    "TifxyzSurface",
    "read_tifxyz",
    "write_tifxyz",
    "export_obj",
    "AuditConfig",
    "AuditReport",
    "audit_surface",
    "RepairConfig",
    "RepairResult",
    "repair_surface",
    "split_sheet_components",
]
