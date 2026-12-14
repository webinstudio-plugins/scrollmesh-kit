"""VC3D / ScrollPrize `tifxyz` surface reader, writer, and Wavefront OBJ exporter.

Implements full compatibility with the official `ScrollPrize/villa` (Volume Cartographer 3D)
`tifxyz` directory convention:
  - `x.tif`, `y.tif`, `z.tif`: 2D float32 TIFFs storing CT volume coordinates per grid cell (v, u)
  - `mask.tif` (optional): 2D uint8 TIFF where 255 = valid and 0 = invalid
  - `meta.json`: format="tifxyz", type="seg", uuid, scale=[scale_y, scale_x],
                 bbox=[[min_x, min_y, min_z], [max_x, max_y, max_z]], area_vx2, area_cm2
  - Invalid cells use the VC3D standard (-1.0, -1.0, -1.0) sentinel on write, while the
    reader gracefully recognizes (-1, -1, -1), NaN/Inf, optional (0, 0, 0), and mask.tif.
"""

from __future__ import annotations

import json
import uuid as uuid_lib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import tifffile

SENTINEL_VALUE: float = -1.0
DEFAULT_VOXELSIZE_UM: float = 7.91  # PHerc. Paris 4 (Scroll 1) & PHerc. 1667 (Scroll 4)


def _is_valid_scale(scale: Any) -> bool:
    if not isinstance(scale, (list, tuple)) or len(scale) != 2:
        return False
    try:
        sy, sx = float(scale[0]), float(scale[1])
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(sy) and np.isfinite(sx) and sy > 0.0 and sx > 0.0)


def estimate_scale_from_grid(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    valid: np.ndarray,
) -> tuple[float, float]:
    """Estimate VC3D `[scale_y, scale_x]` (`1.0 / median_step_voxels`) from valid adjacent edges."""
    pts = np.stack([x, y, z], axis=-1).astype(np.float64, copy=False)

    h_valid = valid[:, :-1] & valid[:, 1:]
    v_valid = valid[:-1, :] & valid[1:, :]

    sx = 0.05
    sy = 0.05
    if np.any(h_valid):
        du = np.linalg.norm(pts[:, 1:] - pts[:, :-1], axis=-1)[h_valid]
        du = du[np.isfinite(du) & (du > 1e-6)]
        if du.size > 0:
            med_u = float(np.median(du))
            if med_u > 1e-6:
                sx = 1.0 / med_u

    if np.any(v_valid):
        dv = np.linalg.norm(pts[1:, :] - pts[:-1, :], axis=-1)[v_valid]
        dv = dv[np.isfinite(dv) & (dv > 1e-6)]
        if dv.size > 0:
            med_v = float(np.median(dv))
            if med_v > 1e-6:
                sy = 1.0 / med_v

    return (float(sy), float(sx))


def area_vx2_to_cm2(area_vx2: float, voxelsize_um: float = DEFAULT_VOXELSIZE_UM) -> float:
    """Convert surface area in squared voxels to square centimeters."""
    cm_per_vx = float(voxelsize_um) * 1e-4
    return float(area_vx2) * (cm_per_vx * cm_per_vx)


@dataclass
class TifxyzSurface:
    """In-memory representation of a VC3D `tifxyz` regular 2D quad surface."""

    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    valid: np.ndarray
    scale: tuple[float, float] = (0.05, 0.05)
    uuid: str = field(default_factory=lambda: str(uuid_lib.uuid4()))
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.x = np.asarray(self.x, dtype=np.float32)
        self.y = np.asarray(self.y, dtype=np.float32)
        self.z = np.asarray(self.z, dtype=np.float32)
        self.valid = np.asarray(self.valid, dtype=bool)
        if not (self.x.ndim == 2 and self.x.shape == self.y.shape == self.z.shape == self.valid.shape):
            raise ValueError(
                f"Expected matching 2D arrays; got x={self.x.shape}, y={self.y.shape}, "
                f"z={self.z.shape}, valid={self.valid.shape}"
            )
        if not _is_valid_scale(self.scale):
            raise ValueError(f"scale must be two positive finite floats, got {self.scale!r}")
        self.scale = (float(self.scale[0]), float(self.scale[1]))
        # Guarantee finite coordinates wherever valid is True
        finite = np.isfinite(self.x) & np.isfinite(self.y) & np.isfinite(self.z)
        self.valid = self.valid & finite

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.x.shape[0]), int(self.x.shape[1]))

    @property
    def height(self) -> int:
        return int(self.x.shape[0])

    @property
    def width(self) -> int:
        return int(self.x.shape[1])

    @property
    def step_sizes(self) -> tuple[float, float]:
        """Nominal voxel spacing `(step_v, step_u) = (1 / scale_y, 1 / scale_x)`."""
        return (1.0 / self.scale[0], 1.0 / self.scale[1])

    @property
    def points(self) -> np.ndarray:
        """Return `(H, W, 3)` float64 coordinate array."""
        return np.stack([self.x, self.y, self.z], axis=-1).astype(np.float64)

    @property
    def valid_count(self) -> int:
        return int(np.count_nonzero(self.valid))

    def valid_quad_mask(self) -> np.ndarray:
        """Return `(H-1, W-1)` boolean mask where all four quad corners are valid."""
        if self.height < 2 or self.width < 2:
            return np.zeros((max(0, self.height - 1), max(0, self.width - 1)), dtype=bool)
        v = self.valid
        return v[:-1, :-1] & v[:-1, 1:] & v[1:, :-1] & v[1:, 1:]

    def compute_bbox(self) -> list[list[float]]:
        """Compute VC3D-format 3D bounding box `[[min_x, min_y, min_z], [max_x, max_y, max_z]]`."""
        if not np.any(self.valid):
            return [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        vx = self.x[self.valid]
        vy = self.y[self.valid]
        vz = self.z[self.valid]
        return [
            [float(np.min(vx)), float(np.min(vy)), float(np.min(vz))],
            [float(np.max(vx)), float(np.max(vy)), float(np.max(vz))],
        ]

    def compute_area(self, voxelsize_um: float | None = None) -> tuple[float, float]:
        """Compute diagonal-averaged surface area in `(area_vx2, area_cm2)`."""
        if voxelsize_um is None:
            voxelsize_um = float(self.meta.get("voxelsize_um", DEFAULT_VOXELSIZE_UM))
        qmask = self.valid_quad_mask()
        if not np.any(qmask):
            return (0.0, 0.0)

        pts = self.points
        p00 = pts[:-1, :-1][qmask]
        p01 = pts[:-1, 1:][qmask]
        p10 = pts[1:, :-1][qmask]
        p11 = pts[1:, 1:][qmask]

        # Average both diagonal splits for diagonal-invariant quad area
        a1 = 0.5 * (
            np.linalg.norm(np.cross(p01 - p00, p11 - p00), axis=-1)
            + np.linalg.norm(np.cross(p11 - p00, p10 - p00), axis=-1)
        )
        a2 = 0.5 * (
            np.linalg.norm(np.cross(p01 - p00, p10 - p00), axis=-1)
            + np.linalg.norm(np.cross(p10 - p11, p01 - p11), axis=-1)
        )
        area_vx2 = float(np.sum(0.5 * (a1 + a2)))
        return (area_vx2, area_vx2_to_cm2(area_vx2, voxelsize_um=voxelsize_um))

    def copy(self) -> TifxyzSurface:
        return TifxyzSurface(
            x=self.x.copy(),
            y=self.y.copy(),
            z=self.z.copy(),
            valid=self.valid.copy(),
            scale=self.scale,
            uuid=self.uuid,
            meta=json.loads(json.dumps(self.meta)),
        )


def read_tifxyz(
    surface_dir: str | Path,
    *,
    treat_origin_as_invalid: bool = True,
    strict_positive: bool = False,
    sentinel: float = SENTINEL_VALUE,
) -> TifxyzSurface:
    """Read a VC3D `tifxyz` directory (`x.tif`, `y.tif`, `z.tif`, optional `mask.tif`, `meta.json`)."""
    root = Path(surface_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"tifxyz directory does not exist: {root}")

    for name in ("x.tif", "y.tif", "z.tif"):
        if not (root / name).is_file():
            raise FileNotFoundError(f"Missing required channel {name} in {root}")

    x = np.asarray(tifffile.imread(root / "x.tif"), dtype=np.float32)
    y = np.asarray(tifffile.imread(root / "y.tif"), dtype=np.float32)
    z = np.asarray(tifffile.imread(root / "z.tif"), dtype=np.float32)

    if x.ndim != 2 or not (x.shape == y.shape == z.shape):
        raise ValueError(
            f"Expected 2D channels with matching shapes; got x={x.shape}, y={y.shape}, z={z.shape}"
        )

    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)

    mask_path = root / "mask.tif"
    has_mask = mask_path.is_file()
    if has_mask:
        mask_arr = np.asarray(tifffile.imread(mask_path))
        if mask_arr.shape != x.shape:
            raise ValueError(f"mask.tif shape {mask_arr.shape} does not match x.tif shape {x.shape}")
        valid &= mask_arr > 0

    # Standard VC3D (-1, -1, -1) sentinel exclusion
    is_sentinel = (
        np.isclose(x, sentinel, atol=1e-4)
        & np.isclose(y, sentinel, atol=1e-4)
        & np.isclose(z, sentinel, atol=1e-4)
    )
    valid &= ~is_sentinel

    if treat_origin_as_invalid and not has_mask:
        is_origin = (x == 0.0) & (y == 0.0) & (z == 0.0)
        valid &= ~is_origin

    if strict_positive:
        valid &= (x > 0.0) & (y > 0.0) & (z > 0.0)

    meta: dict[str, Any] = {}
    meta_path = root / "meta.json"
    if meta_path.is_file():
        with meta_path.open("r", encoding="utf-8") as fh:
            loaded = json.load(fh)
            if isinstance(loaded, dict):
                meta = loaded

    if _is_valid_scale(meta.get("scale")):
        scale = (float(meta["scale"][0]), float(meta["scale"][1]))
    else:
        scale = estimate_scale_from_grid(x, y, z, valid)

    surface_uuid = str(meta.get("uuid") or uuid_lib.uuid4())
    return TifxyzSurface(
        x=x,
        y=y,
        z=z,
        valid=valid,
        scale=scale,
        uuid=surface_uuid,
        meta=meta,
    )


def write_tifxyz(
    surface: TifxyzSurface,
    out_dir: str | Path,
    *,
    compression: str | None = "lzw",
    write_mask: bool = True,
    voxelsize_um: float | None = None,
    tiled: bool = False,
    tile_size: int = 256,
) -> Path:
    """Write a `TifxyzSurface` to disk in exact VC3D `tifxyz` format."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    x_out = surface.x.astype(np.float32, copy=True)
    y_out = surface.y.astype(np.float32, copy=True)
    z_out = surface.z.astype(np.float32, copy=True)

    invalid = ~surface.valid
    x_out[invalid] = np.float32(SENTINEL_VALUE)
    y_out[invalid] = np.float32(SENTINEL_VALUE)
    z_out[invalid] = np.float32(SENTINEL_VALUE)

    tif_kwargs: dict[str, Any] = {}
    if compression and compression.lower() != "none":
        tif_kwargs["compression"] = compression
    if tiled and surface.height >= tile_size and surface.width >= tile_size:
        tif_kwargs["tile"] = (tile_size, tile_size)

    try:
        tifffile.imwrite(root / "x.tif", x_out, **tif_kwargs)
        tifffile.imwrite(root / "y.tif", y_out, **tif_kwargs)
        tifffile.imwrite(root / "z.tif", z_out, **tif_kwargs)
    except Exception:
        # Graceful fallback to zlib if LZW codec is unavailable on a minimal install
        if tif_kwargs.get("compression") == "lzw":
            tif_kwargs["compression"] = "zlib"
            tifffile.imwrite(root / "x.tif", x_out, **tif_kwargs)
            tifffile.imwrite(root / "y.tif", y_out, **tif_kwargs)
            tifffile.imwrite(root / "z.tif", z_out, **tif_kwargs)
        else:
            raise

    if write_mask:
        mask_u8 = np.where(surface.valid, np.uint8(255), np.uint8(0))
        mask_kwargs = {k: v for k, v in tif_kwargs.items() if k != "tile"}
        tifffile.imwrite(root / "mask.tif", mask_u8, **mask_kwargs)

    vx_um = float(
        voxelsize_um
        if voxelsize_um is not None
        else surface.meta.get("voxelsize_um", DEFAULT_VOXELSIZE_UM)
    )
    area_vx2, area_cm2 = surface.compute_area(voxelsize_um=vx_um)

    meta_out = dict(surface.meta)
    meta_out.update(
        {
            "format": "tifxyz",
            "type": str(surface.meta.get("type", "seg")),
            "uuid": surface.uuid,
            "scale": [float(surface.scale[0]), float(surface.scale[1])],
            "bbox": surface.compute_bbox(),
            "area_vx2": round(area_vx2, 4),
            "area_cm2": round(area_cm2, 6),
            "voxelsize_um": vx_um,
            "source": str(surface.meta.get("source", "scrollmesh-kit")),
        }
    )

    with (root / "meta.json").open("w", encoding="utf-8") as fh:
        json.dump(meta_out, fh, indent=2)
        fh.write("\n")

    return root


def _compute_vertex_normals(surface: TifxyzSurface) -> np.ndarray:
    """Compute area-weighted smooth unit normals `(H, W, 3)` for valid vertices."""
    H, W = surface.shape
    normals = np.zeros((H, W, 3), dtype=np.float64)
    qmask = surface.valid_quad_mask()
    if not np.any(qmask):
        return normals

    pts = surface.points
    p00 = pts[:-1, :-1]
    p01 = pts[:-1, 1:]
    p10 = pts[1:, :-1]
    p11 = pts[1:, 1:]

    # Consistent quad normal via diagonals (matches (du x dv) orientation)
    qnorm = np.cross(p01 - p00, p10 - p00) + np.cross(p10 - p11, p01 - p11)
    qnorm = np.where(qmask[..., None], qnorm, 0.0)

    normals[:-1, :-1] += qnorm
    normals[:-1, 1:] += qnorm
    normals[1:, :-1] += qnorm
    normals[1:, 1:] += qnorm

    lengths = np.linalg.norm(normals, axis=-1, keepdims=True)
    good = lengths[..., 0] > 1e-12
    normals[good] /= lengths[good]
    return normals


def export_obj(
    surface: TifxyzSurface,
    obj_path: str | Path,
    *,
    include_uv: bool = True,
    include_normals: bool = True,
    flip_v: bool = True,
) -> dict[str, int]:
    """Export a `TifxyzSurface` to Wavefront `.obj` for Blender / MeshLab / VC3D inspection."""
    out_path = Path(obj_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    H, W = surface.shape
    qmask = surface.valid_quad_mask()

    # Keep only vertices participating in at least one valid quad
    used = np.zeros((H, W), dtype=bool)
    if np.any(qmask):
        used[:-1, :-1] |= qmask
        used[:-1, 1:] |= qmask
        used[1:, :-1] |= qmask
        used[1:, 1:] |= qmask

    vid_map = np.zeros((H, W), dtype=np.int64)
    rr, cc = np.nonzero(used)
    n_verts = int(rr.size)
    vid_map[rr, cc] = np.arange(1, n_verts + 1, dtype=np.int64)

    normals = _compute_vertex_normals(surface) if include_normals else None

    lines: list[str] = [
        "# Exported by scrollmesh-kit (WebinStudio, MIT License)",
        f"# uuid: {surface.uuid}",
        f"# grid_shape: {H}x{W} scale: {surface.scale}",
    ]

    vx = surface.x[rr, cc]
    vy = surface.y[rr, cc]
    vz = surface.z[rr, cc]
    for xi, yi, zi in zip(vx, vy, vz):
        lines.append(f"v {xi:.6f} {yi:.6f} {zi:.6f}")

    if include_uv:
        denom_u = max(1, W - 1)
        denom_v = max(1, H - 1)
        us = cc.astype(np.float64) / denom_u
        vs = (1.0 - rr.astype(np.float64) / denom_v) if flip_v else (rr.astype(np.float64) / denom_v)
        for ui, vi in zip(us, vs):
            lines.append(f"vt {ui:.6f} {vi:.6f}")

    if include_normals and normals is not None:
        nrm = normals[rr, cc]
        for nx, ny, nz in nrm:
            lines.append(f"vn {nx:.6f} {ny:.6f} {nz:.6f}")

    qr, qc = np.nonzero(qmask)
    n_faces = int(qr.size * 2)
    i00 = vid_map[qr, qc]
    i01 = vid_map[qr, qc + 1]
    i10 = vid_map[qr + 1, qc]
    i11 = vid_map[qr + 1, qc + 1]

    if include_uv and include_normals:
        for a, b, c, d in zip(i00, i01, i11, i10):
            lines.append(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}")
            lines.append(f"f {a}/{a}/{a} {c}/{c}/{c} {d}/{d}/{d}")
    elif include_uv:
        for a, b, c, d in zip(i00, i01, i11, i10):
            lines.append(f"f {a}/{a} {b}/{b} {c}/{c}")
            lines.append(f"f {a}/{a} {c}/{c} {d}/{d}")
    elif include_normals:
        for a, b, c, d in zip(i00, i01, i11, i10):
            lines.append(f"f {a}//{a} {b}//{b} {c}//{c}")
            lines.append(f"f {a}//{a} {c}//{c} {d}//{d}")
    else:
        for a, b, c, d in zip(i00, i01, i11, i10):
            lines.append(f"f {a} {b} {c}")
            lines.append(f"f {a} {c} {d}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"vertices": n_verts, "faces": n_faces}
