"""Unit tests for VC3D-compatible `tifxyz` I/O and Wavefront OBJ export."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import tifffile

from scrollmesh_kit.tifxyz_io import (
    DEFAULT_VOXELSIZE_UM,
    SENTINEL_VALUE,
    TifxyzSurface,
    area_vx2_to_cm2,
    export_obj,
    read_tifxyz,
    write_tifxyz,
)


def _make_plane(h: int = 20, w: int = 30, step: float = 20.0, offset: float = 500.0) -> TifxyzSurface:
    rr, cc = np.indices((h, w), dtype=np.float32)
    x = offset + cc * step
    y = offset + rr * step
    z = np.full((h, w), offset + 100.0, dtype=np.float32)
    valid = np.ones((h, w), dtype=bool)
    return TifxyzSurface(
        x=x,
        y=y,
        z=z,
        valid=valid,
        scale=(1.0 / step, 1.0 / step),
        uuid="test-plane-001",
        meta={"type": "seg", "custom_tag": "scroll1_test"},
    )


@pytest.mark.parametrize("compression", ["lzw", "zlib", "none"])
def test_tifxyz_roundtrip_and_vc3d_metadata(tmp_path: Path, compression: str) -> None:
    surf = _make_plane(h=21, w=31, step=10.0)
    # Punch a hole
    surf.valid[5:9, 10:15] = False

    out_dir = tmp_path / f"seg_{compression}"
    write_tifxyz(surf, out_dir, compression=compression, write_mask=True)

    # Check required files
    for fname in ("x.tif", "y.tif", "z.tif", "mask.tif", "meta.json"):
        assert (out_dir / fname).is_file()

    # Check raw sentinel values on disk match exact VC3D (-1.0, -1.0, -1.0)
    raw_x = tifffile.imread(out_dir / "x.tif")
    raw_y = tifffile.imread(out_dir / "y.tif")
    raw_z = tifffile.imread(out_dir / "z.tif")
    raw_m = tifffile.imread(out_dir / "mask.tif")
    assert raw_x.dtype == np.float32
    assert raw_m.dtype == np.uint8
    assert np.all(raw_x[~surf.valid] == np.float32(SENTINEL_VALUE))
    assert np.all(raw_y[~surf.valid] == np.float32(SENTINEL_VALUE))
    assert np.all(raw_z[~surf.valid] == np.float32(SENTINEL_VALUE))
    assert np.all(raw_m[surf.valid] == 255)
    assert np.all(raw_m[~surf.valid] == 0)

    # Check meta.json matches VC3D schema
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["format"] == "tifxyz"
    assert meta["type"] == "seg"
    assert meta["uuid"] == "test-plane-001"
    assert meta["custom_tag"] == "scroll1_test"
    assert meta["scale"] == pytest.approx([0.1, 0.1])
    assert len(meta["bbox"]) == 2 and len(meta["bbox"][0]) == 3
    assert meta["bbox"][0] == pytest.approx([500.0, 500.0, 600.0])
    assert meta["bbox"][1] == pytest.approx([800.0, 700.0, 600.0])

    # Round-trip read
    reloaded = read_tifxyz(out_dir)
    assert reloaded.shape == surf.shape
    assert reloaded.uuid == surf.uuid
    assert reloaded.scale == pytest.approx(surf.scale)
    assert np.array_equal(reloaded.valid, surf.valid)
    np.testing.assert_allclose(reloaded.x[surf.valid], surf.x[surf.valid], atol=1e-6)
    np.testing.assert_allclose(reloaded.y[surf.valid], surf.y[surf.valid], atol=1e-6)
    np.testing.assert_allclose(reloaded.z[surf.valid], surf.z[surf.valid], atol=1e-6)


def test_exact_planar_area_calculation() -> None:
    # 11x21 vertices with step=10 => 10x20 quads => 100 x 200 = 20,000 vx^2
    surf = _make_plane(h=11, w=21, step=10.0)
    area_vx2, area_cm2 = surf.compute_area(voxelsize_um=DEFAULT_VOXELSIZE_UM)
    assert area_vx2 == pytest.approx(20_000.0, rel=1e-6)
    assert area_cm2 == pytest.approx(area_vx2_to_cm2(20_000.0, DEFAULT_VOXELSIZE_UM), rel=1e-6)


def test_missing_or_invalid_meta_scale_fallback(tmp_path: Path) -> None:
    surf = _make_plane(h=16, w=16, step=20.0)
    out_dir = tmp_path / "bad_meta"
    write_tifxyz(surf, out_dir, write_mask=False)

    # Corrupt meta.json scale to invalid values as seen in legacy VC3D exports
    meta_path = out_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["scale"] = [0.0, -1.0]
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    reloaded = read_tifxyz(out_dir)
    assert reloaded.scale == pytest.approx((0.05, 0.05), rel=1e-4)

    # Completely remove meta.json
    meta_path.unlink()
    reloaded_nometa = read_tifxyz(out_dir)
    assert reloaded_nometa.scale == pytest.approx((0.05, 0.05), rel=1e-4)


def test_legacy_invalid_sentinels_and_nan(tmp_path: Path) -> None:
    surf = _make_plane(h=12, w=12, step=15.0)
    out_dir = tmp_path / "legacy"
    write_tifxyz(surf, out_dir, write_mask=False)

    x = tifffile.imread(out_dir / "x.tif")
    y = tifffile.imread(out_dir / "y.tif")
    z = tifffile.imread(out_dir / "z.tif")
    x[2, 2] = y[2, 2] = z[2, 2] = 0.0        # legacy (0,0,0)
    x[3, 3] = y[3, 3] = z[3, 3] = -1.0       # VC3D (-1,-1,-1)
    x[4, 4] = np.nan                         # NaN corruption
    tifffile.imwrite(out_dir / "x.tif", x)
    tifffile.imwrite(out_dir / "y.tif", y)
    tifffile.imwrite(out_dir / "z.tif", z)

    reloaded = read_tifxyz(out_dir, treat_origin_as_invalid=True)
    assert not reloaded.valid[2, 2]
    assert not reloaded.valid[3, 3]
    assert not reloaded.valid[4, 4]
    assert reloaded.valid_count == 12 * 12 - 3


def test_export_obj_counts_and_structure(tmp_path: Path) -> None:
    surf = _make_plane(h=10, w=12, step=10.0)
    surf.valid[4:6, 5:7] = False
    obj_path = tmp_path / "mesh.obj"
    counts = export_obj(surf, obj_path, include_uv=True, include_normals=True)

    expected_quads = int(np.count_nonzero(surf.valid_quad_mask()))
    assert counts["faces"] == expected_quads * 2
    assert counts["vertices"] > 0

    text = obj_path.read_text(encoding="utf-8")
    v_lines = [ln for ln in text.splitlines() if ln.startswith("v ")]
    vt_lines = [ln for ln in text.splitlines() if ln.startswith("vt ")]
    vn_lines = [ln for ln in text.splitlines() if ln.startswith("vn ")]
    f_lines = [ln for ln in text.splitlines() if ln.startswith("f ")]
    assert len(v_lines) == counts["vertices"]
    assert len(vt_lines) == counts["vertices"]
    assert len(vn_lines) == counts["vertices"]
    assert len(f_lines) == counts["faces"]
