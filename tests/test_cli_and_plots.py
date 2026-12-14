"""End-to-end CLI and diagnostic figure generation tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scrollmesh_kit.benchmark import SpiralGeometry
from scrollmesh_kit.cli import main as cli_main
from scrollmesh_kit.tifxyz_io import TifxyzSurface, read_tifxyz, write_tifxyz


def _write_corrupted_sample(base_dir: Path) -> Path:
    geom = SpiralGeometry()
    surf, th, z = geom.make_clean_surface(50, 60, theta_start=0.4, uuid="cli-test-uuid")
    wrap_ids = np.zeros((50, 60), dtype=np.int32)
    wrap_ids[18:26, 22:32] = 1
    pts, _ = geom.eval_point_and_normal(th, z, wrap_offset=wrap_ids.astype(np.float64))
    corrupted = TifxyzSurface(pts[..., 0], pts[..., 1], pts[..., 2], surf.valid, surf.scale, uuid="cli-test-uuid")
    in_dir = base_dir / "input_tifxyz"
    write_tifxyz(corrupted, in_dir)
    return in_dir


def test_cli_audit_repair_split_obj_and_report(tmp_path: Path) -> None:
    in_dir = _write_corrupted_sample(tmp_path)

    # 1. audit
    audit_json = tmp_path / "audit.json"
    audit_png = tmp_path / "audit.png"
    rc = cli_main(["audit", str(in_dir), "--json-out", str(audit_json), "--plot", str(audit_png)])
    assert rc == 0
    assert audit_json.is_file()
    assert audit_png.is_file() and audit_png.stat().st_size > 5_000
    audit_data = json.loads(audit_json.read_text(encoding="utf-8"))
    assert audit_data["sheet_jump_edges"] > 0

    # 2. repair
    rep_dir = tmp_path / "repaired_tifxyz"
    rep_obj = tmp_path / "repaired.obj"
    rep_png = tmp_path / "compare.png"
    rep_json = tmp_path / "repair.json"
    rc = cli_main(
        [
            "repair",
            str(in_dir),
            str(rep_dir),
            "--relax-iters",
            "8",
            "--obj-out",
            str(rep_obj),
            "--plot",
            str(rep_png),
            "--json-out",
            str(rep_json),
        ]
    )
    assert rc == 0
    assert (rep_dir / "meta.json").is_file()
    assert rep_obj.is_file() and rep_obj.stat().st_size > 1_000
    assert rep_png.is_file() and rep_png.stat().st_size > 5_000
    reloaded = read_tifxyz(rep_dir)
    assert reloaded.uuid == "cli-test-uuid"
    rep_data = json.loads(rep_json.read_text(encoding="utf-8"))
    assert rep_data["repair_stats"]["after_sheet_jump_edges"] == 0

    # 3. split
    split_dir = tmp_path / "splits"
    rc = cli_main(["split", str(in_dir), str(split_dir), "--min-vertices", "30"])
    assert rc == 0
    assert (split_dir / "sheet_00" / "meta.json").is_file()
    assert (split_dir / "sheet_01" / "meta.json").is_file()

    # 4. export-obj
    obj2 = tmp_path / "raw.obj"
    rc = cli_main(["export-obj", str(in_dir), str(obj2)])
    assert rc == 0
    assert obj2.is_file() and obj2.stat().st_size > 1_000

    # 5. report
    bundle_dir = tmp_path / "bundle"
    rc = cli_main(["report", str(in_dir), str(bundle_dir), "--relax-iters", "6"])
    assert rc == 0
    for fname in ("report.json", "audit_before.png", "audit_after.png", "before_after_comparison.png"):
        assert (bundle_dir / fname).is_file()
