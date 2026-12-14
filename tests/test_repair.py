"""Unit tests for topology-preserving surface repair, splitting, inpainting, and ARAP relaxation."""

from __future__ import annotations

import numpy as np

from scrollmesh_kit.benchmark import SpiralGeometry, _apply_smooth_uv_warp, _inject_foldover, _inject_fringe_spikes
from scrollmesh_kit.diagnostics import audit_surface
from scrollmesh_kit.repair import RepairConfig, repair_surface, split_sheet_components
from scrollmesh_kit.tifxyz_io import TifxyzSurface


def test_repair_blister_jumps_and_inpaint_on_curved_spiral() -> None:
    geom = SpiralGeometry()
    surf, th, z = geom.make_clean_surface(80, 100, theta_start=0.4)
    wrap_ids = np.zeros((80, 100), dtype=np.int32)
    wrap_ids[24:34, 30:42] = 1
    wrap_ids[50:58, 62:72] = -1
    pts, _ = geom.eval_point_and_normal(th, z, wrap_offset=wrap_ids.astype(np.float64))
    corrupted = TifxyzSurface(pts[..., 0], pts[..., 1], pts[..., 2], surf.valid, surf.scale)

    res = repair_surface(corrupted, RepairConfig(relax_iterations=10))
    assert res.stats["before_sheet_jump_edges"] > 40
    assert res.stats["after_sheet_jump_edges"] == 0
    assert res.stats["after_flipped_quads"] == 0
    assert res.stats["inpainted_vertices"] > 0
    assert res.stats["surface_drift_rmse_vx"] < 0.25

    # Verify analytic manifold fidelity across ALL valid repaired pixels (including inpainted scars!)
    v = res.surface.valid
    m_dist = geom.signed_distance_to_manifold(res.surface.points[v], th[v])
    rmse = float(np.sqrt(np.mean(m_dist**2)))
    assert rmse < 1.0, f"Expected analytic manifold RMSE < 1.0 vx, got {rmse:.3f}"


def test_split_sheet_components_recovers_both_wraps() -> None:
    geom = SpiralGeometry()
    surf, th, z = geom.make_clean_surface(70, 90, theta_start=0.6)
    rr, cc = np.indices((70, 90))
    wrap_ids = ((cc + 0.25 * rr) > 55).astype(np.int32)
    pts, _ = geom.eval_point_and_normal(th, z, wrap_offset=wrap_ids.astype(np.float64))
    merged = TifxyzSurface(pts[..., 0], pts[..., 1], pts[..., 2], surf.valid, surf.scale)

    comps = split_sheet_components(merged, min_component_vertices=100)
    assert len(comps) == 2
    for comp in comps:
        rep = audit_surface(comp)
        assert rep.summary["sheet_jump_edges"] == 0


def test_foldover_and_self_intersection_100pct_elimination() -> None:
    geom = SpiralGeometry()
    surf, th, z = geom.make_clean_surface(70, 90, theta_start=0.7)
    pts, nrm = geom.eval_point_and_normal(th, z, wrap_offset=0.0)
    _inject_foldover(pts, nrm, 25, 35, 36, 48)
    folded = TifxyzSurface(pts[..., 0], pts[..., 1], pts[..., 2], surf.valid, surf.scale)

    res = repair_surface(folded, RepairConfig(relax_iterations=12))
    assert res.stats["before_flipped_quads"] > 0
    assert res.stats["after_flipped_quads"] == 0
    assert res.stats["after_self_intersection_vertices"] == 0
    assert res.stats["after_health_score"] > 95.0


def test_surface_projected_arap_reduces_distortion_with_subvoxel_drift() -> None:
    geom = SpiralGeometry()
    surf, th, z = geom.make_clean_surface(80, 100, theta_start=0.5)
    th_w, z_w = _apply_smooth_uv_warp(geom, th, z, amp_u=0.45, amp_v=0.38, shear_amp=0.22)
    pts, _ = geom.eval_point_and_normal(th_w, z_w, wrap_offset=0.0)
    warped = TifxyzSurface(pts[..., 0], pts[..., 1], pts[..., 2], surf.valid, surf.scale)

    res = repair_surface(warped, RepairConfig(relax_iterations=20))
    b_p95 = res.stats["before_iso_stretch_p95"]
    a_p95 = res.stats["after_iso_stretch_p95"]
    assert a_p95 < b_p95 * 0.85, f"Expected substantial p95 stretch drop: {b_p95} -> {a_p95}"
    assert res.stats["after_sym_dirichlet_p95"] < res.stats["before_sym_dirichlet_p95"]
    assert res.stats["surface_drift_rmse_vx"] < 0.05

    # Distance to exact analytic curved spiral stays sub-voxel!
    v = res.surface.valid
    m_dist = geom.signed_distance_to_manifold(res.surface.points[v], th_w[v])
    rmse = float(np.sqrt(np.mean(m_dist**2)))
    assert rmse < 0.5, f"Expected analytic spiral RMSE < 0.5 vx, got {rmse:.3f}"


def test_biharmonic_hole_inpainting_and_fringe_pruning() -> None:
    rng = np.random.default_rng(42)
    geom = SpiralGeometry()
    surf, th, z = geom.make_clean_surface(70, 80, theta_start=0.5)
    pts = surf.points.copy()
    valid = surf.valid.copy()
    # Punch interior hole & add noisy 1-pixel fringe spikes
    valid[30:38, 35:43] = False
    _inject_fringe_spikes(valid, pts, rng)
    holed = TifxyzSurface(pts[..., 0], pts[..., 1], pts[..., 2], valid, surf.scale)

    res = repair_surface(holed, RepairConfig(relax_iterations=5))
    assert res.stats["inpainted_vertices"] == 64
    # Verify outer spike rows/cols were completely pruned
    assert not np.any(res.surface.valid[0, :])
    assert not np.any(res.surface.valid[:, 0])
    # Verify inpainted interior hole sits accurately on the curved spiral
    m_dist = geom.signed_distance_to_manifold(res.surface.points[30:38, 35:43], th[30:38, 35:43])
    assert float(np.sqrt(np.mean(m_dist**2))) < 0.5
