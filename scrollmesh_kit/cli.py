"""Command-line interface (`scrollmesh`) for auditing, repairing, exporting, and benchmarking VC3D tifxyz surfaces."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from scrollmesh_kit.benchmark import run_benchmark_suite
from scrollmesh_kit.diagnostics import AuditConfig, audit_surface
from scrollmesh_kit.plotting import save_audit_figure, save_before_after_figure
from scrollmesh_kit.repair import RepairConfig, repair_surface, split_sheet_components
from scrollmesh_kit.tifxyz_io import export_obj, read_tifxyz, write_tifxyz


def _cmd_audit(args: argparse.Namespace) -> int:
    surf = read_tifxyz(args.input)
    cfg = AuditConfig(
        normal_jump_min_voxels=args.normal_jump_min_voxels,
        normal_jump_angle_deg=args.normal_jump_angle_deg,
        normal_flip_deg=args.normal_flip_deg,
    )
    report = audit_surface(surf, config=cfg)
    payload = report.to_dict()

    if args.json_out:
        out_j = Path(args.json_out)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if args.plot:
        save_audit_figure(report, args.plot)

    print(json.dumps(payload, indent=2))
    return 0


def _cmd_repair(args: argparse.Namespace) -> int:
    surf = read_tifxyz(args.input)
    cfg = RepairConfig(
        excise_sheet_jumps=not args.no_excise_jumps,
        excise_foldovers=not args.no_excise_folds,
        inpaint_holes=not args.no_inpaint,
        max_hole_pixels=args.max_hole_pixels,
        relax_isometry=not args.no_relax,
        relax_iterations=args.relax_iters,
        project_to_surface=not args.no_project,
    )
    result = repair_surface(surf, config=cfg)

    write_tifxyz(
        result.surface,
        args.output,
        compression=args.compression,
        write_mask=not args.no_mask,
    )

    if args.obj_out:
        export_obj(result.surface, args.obj_out)

    if args.plot:
        save_before_after_figure(result, args.plot)

    report_payload = {
        "input": str(Path(args.input).resolve()),
        "output": str(Path(args.output).resolve()),
        "repair_stats": result.stats,
        "before": result.before_audit.to_dict(),
        "after": result.after_audit.to_dict(),
    }
    if args.json_out:
        out_j = Path(args.json_out)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(report_payload, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(result.stats, indent=2))
    return 0


def _cmd_split(args: argparse.Namespace) -> int:
    surf = read_tifxyz(args.input)
    comps = split_sheet_components(surf, min_component_vertices=args.min_vertices)
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    written = []
    for idx, comp in enumerate(comps):
        comp_dir = out_root / f"sheet_{idx:02d}"
        write_tifxyz(comp, comp_dir, compression=args.compression)
        written.append(
            {
                "path": str(comp_dir),
                "valid_vertices": comp.valid_count,
                "area_vx2": round(comp.compute_area()[0], 2),
            }
        )
    print(json.dumps({"components_written": len(written), "components": written}, indent=2))
    return 0


def _cmd_export_obj(args: argparse.Namespace) -> int:
    surf = read_tifxyz(args.input)
    counts = export_obj(
        surf,
        args.output,
        include_uv=not args.no_uv,
        include_normals=not args.no_normals,
    )
    print(json.dumps({"output": str(Path(args.output).resolve()), **counts}, indent=2))
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    """Generate a full audit + repair diagnostic bundle (JSON + PNGs + optional repaired tifxyz)."""
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    surf = read_tifxyz(args.input)
    result = repair_surface(surf, config=RepairConfig(relax_iterations=args.relax_iters))

    repaired_dir = out_dir / "repaired_tifxyz"
    write_tifxyz(result.surface, repaired_dir)
    save_audit_figure(result.before_audit, out_dir / "audit_before.png", title="Before Repair — scrollmesh-kit Audit")
    save_audit_figure(result.after_audit, out_dir / "audit_after.png", title="After Repair — scrollmesh-kit Audit")
    save_before_after_figure(result, out_dir / "before_after_comparison.png")

    telemetry = {
        "repair_stats": result.stats,
        "before": result.before_audit.to_dict(),
        "after": result.after_audit.to_dict(),
    }
    (out_dir / "report.json").write_text(json.dumps(telemetry, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report_dir": str(out_dir.resolve()), "repair_stats": result.stats}, indent=2))
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    summary = run_benchmark_suite(
        out_dir=args.out_dir,
        save_figures=not args.no_plots,
        save_sample_tifxyz=not args.no_samples,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scrollmesh",
        description="scrollmesh-kit: TifxyzGuard & Isometric Unwrap Repair Kit for VC3D tifxyz surfaces.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # audit
    p_aud = sub.add_parser("audit", help="Audit a tifxyz surface for distortion, sheet jumps, and folds.")
    p_aud.add_argument("input", help="Path to VC3D tifxyz directory")
    p_aud.add_argument("--json-out", help="Optional path to write JSON telemetry report")
    p_aud.add_argument("--plot", help="Optional path to save 2x2 diagnostic PNG figure")
    p_aud.add_argument("--normal-jump-min-voxels", type=float, default=5.5)
    p_aud.add_argument("--normal-jump-angle-deg", type=float, default=20.0)
    p_aud.add_argument("--normal-flip-deg", type=float, default=65.0)
    p_aud.set_defaults(func=_cmd_audit)

    # repair
    p_rep = sub.add_parser("repair", help="Repair sheet jumps, fold-overs, holes, and UV stretch.")
    p_rep.add_argument("input", help="Input tifxyz directory")
    p_rep.add_argument("output", help="Output repaired tifxyz directory")
    p_rep.add_argument("--relax-iters", type=int, default=15)
    p_rep.add_argument("--max-hole-pixels", type=int, default=600)
    p_rep.add_argument("--compression", choices=["lzw", "zlib", "none"], default="lzw")
    p_rep.add_argument("--no-mask", action="store_true", help="Do not write optional mask.tif")
    p_rep.add_argument("--no-excise-jumps", action="store_true")
    p_rep.add_argument("--no-excise-folds", action="store_true")
    p_rep.add_argument("--no-inpaint", action="store_true")
    p_rep.add_argument("--no-relax", action="store_true")
    p_rep.add_argument("--no-project", action="store_true")
    p_rep.add_argument("--obj-out", help="Optional Wavefront OBJ export path")
    p_rep.add_argument("--plot", help="Optional before/after comparison PNG path")
    p_rep.add_argument("--json-out", help="Optional full JSON report path")
    p_rep.set_defaults(func=_cmd_repair)

    # split
    p_spl = sub.add_parser("split", help="Split a multi-wrap surface along detected sheet-jump seams.")
    p_spl.add_argument("input", help="Input tifxyz directory")
    p_spl.add_argument("output_dir", help="Directory where sheet_XX/ tifxyz folders are written")
    p_spl.add_argument("--min-vertices", type=int, default=25)
    p_spl.add_argument("--compression", choices=["lzw", "zlib", "none"], default="lzw")
    p_spl.set_defaults(func=_cmd_split)

    # export-obj
    p_obj = sub.add_parser("export-obj", help="Convert a tifxyz surface directory to Wavefront OBJ.")
    p_obj.add_argument("input", help="Input tifxyz directory")
    p_obj.add_argument("output", help="Output .obj file path")
    p_obj.add_argument("--no-uv", action="store_true")
    p_obj.add_argument("--no-normals", action="store_true")
    p_obj.set_defaults(func=_cmd_export_obj)

    # report
    p_rpt = sub.add_parser("report", help="Run audit + repair and export full diagnostic bundle.")
    p_rpt.add_argument("input", help="Input tifxyz directory")
    p_rpt.add_argument("output_dir", help="Output directory for report.json, PNGs, and repaired tifxyz")
    p_rpt.add_argument("--relax-iters", type=int, default=15)
    p_rpt.set_defaults(func=_cmd_report)

    # benchmark
    p_bmk = sub.add_parser("benchmark", help="Run Herculaneum rolled-papyrus quantitative benchmark suite.")
    p_bmk.add_argument("--out-dir", default="benchmarks/results", help="Output directory for JSON and figures")
    p_bmk.add_argument("--seed", type=int, default=202612)
    p_bmk.add_argument("--no-plots", action="store_true")
    p_bmk.add_argument("--no-samples", action="store_true")
    p_bmk.set_defaults(func=_cmd_benchmark)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
