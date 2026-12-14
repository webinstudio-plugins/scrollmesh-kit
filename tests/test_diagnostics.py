"""Unit tests for differential geometry, sheet-jump, fold-over, and self-intersection diagnostics."""

from __future__ import annotations

import numpy as np
import pytest

from scrollmesh_kit.benchmark import SpiralGeometry, _apply_smooth_uv_warp, _gt_jump_edges_from_wrap_ids, _inject_foldover
from scrollmesh_kit.diagnostics import audit_surface
from scrollmesh_kit.tifxyz_io import TifxyzSurface


def test_analytic_isometric_plane_exact_metrics() -> None:
    h, w, step = 25, 35, 20.0
    rr, cc = np.indices((h, w), dtype=np.float32)
    surf = TifxyzSurface(
        x=1000.0 + cc * step,
        y=1000.0 + rr * step,
        z=np.full((h, w), 500.0, dtype=np.float32),
        valid=np.ones((h, w), dtype=bool),
        scale=(1.0 / step, 1.0 / step),
    )
    rep = audit_surface(surf)
    s = rep.summary
    assert s["isometric_stretch"]["median"] == pytest.approx(1.0, abs=1e-6)
    assert s["isometric_stretch"]["max"] == pytest.approx(1.0, abs=1e-6)
    assert s["conformal_distortion"]["max"] == pytest.approx(1.0, abs=1e-6)
    assert s["symmetric_dirichlet"]["median"] == pytest.approx(2.0, abs=1e-6)
    assert s["area_ratio"]["median"] == pytest.approx(1.0, abs=1e-6)
    assert s["shear_deg"]["max"] == pytest.approx(0.0, abs=1e-5)
    assert s["fiber_coherence"]["median"] == pytest.approx(1.0, abs=1e-6)
    assert s["sheet_jump_edges"] == 0
    assert s["flipped_quads"] == 0
    assert s["self_intersection_vertices"] == 0
    assert s["health_score"] == pytest.approx(100.0, abs=1e-4)


def test_analytic_affine_jacobian_svd_accuracy() -> None:
    # Known linear map J = [[1.6, 0.35], [0.0, 0.75]] embedded in 3D
    J_true = np.array([[1.6, 0.35], [0.0, 0.75]], dtype=np.float64)
    s_true = np.linalg.svd(J_true, compute_uv=False)

    h, w, step = 20, 20, 20.0
    rr, cc = np.indices((h, w), dtype=np.float64)
    u = cc * step
    v = rr * step
    x = 1000.0 + J_true[0, 0] * u + J_true[0, 1] * v
    y = 1000.0 + J_true[1, 0] * u + J_true[1, 1] * v
    z = np.full((h, w), 800.0, dtype=np.float64)

    surf = TifxyzSurface(x, y, z, np.ones((h, w), dtype=bool), scale=(1.0 / step, 1.0 / step))
    rep = audit_surface(surf)
    assert np.nanmedian(rep.sigma1) == pytest.approx(s_true[0], rel=1e-4)
    assert np.nanmedian(rep.sigma2) == pytest.approx(s_true[1], rel=1e-4)
    expected_iso = max(s_true[0], 1.0 / s_true[1])
    assert rep.summary["isometric_stretch"]["median"] == pytest.approx(expected_iso, rel=1e-4)
    assert rep.summary["area_ratio"]["median"] == pytest.approx(s_true[0] * s_true[1], rel=1e-4)
    assert rep.summary["sheet_jump_edges"] == 0


def test_clean_rolled_cylinder_zero_false_positives_and_curvature() -> None:
    R = 300.0
    h, w, step = 40, 60, 20.0
    theta = (np.arange(w, dtype=np.float64) * step) / R
    z_1d = np.arange(h, dtype=np.float64) * step
    th, zz = np.meshgrid(theta, z_1d)
    x = 2000.0 + R * np.cos(th)
    y = 2000.0 + R * np.sin(th)
    z = 1000.0 + zz

    surf = TifxyzSurface(x, y, z, np.ones((h, w), dtype=bool), scale=(1.0 / step, 1.0 / step))
    rep = audit_surface(surf)
    assert rep.summary["sheet_jump_edges"] == 0
    assert rep.summary["flipped_quads"] == 0
    assert rep.summary["self_intersection_vertices"] == 0
    assert rep.summary["isometric_stretch"]["p95"] < 1.01
    # Discrete curvature along u is ~1/R and along v is 0 => average neighbor proxy ~= 0.5 / R
    assert rep.summary["mean_curvature_proxy"]["median"] == pytest.approx(0.5 / R, rel=0.05)


def test_sheet_jump_detection_high_f1_on_spiral() -> None:
    geom = SpiralGeometry()
    surf, th, z = geom.make_clean_surface(80, 100, theta_start=0.5)
    wrap_ids = np.zeros((80, 100), dtype=np.int32)
    wrap_ids[20:32, 25:40] = 1
    wrap_ids[52:62, 60:74] = -1
    pts, _ = geom.eval_point_and_normal(th, z, wrap_offset=wrap_ids.astype(np.float64))
    corrupted = TifxyzSurface(pts[..., 0], pts[..., 1], pts[..., 2], surf.valid, surf.scale)

    rep = audit_surface(corrupted)
    gt_h, gt_v = _gt_jump_edges_from_wrap_ids(wrap_ids, surf.valid)
    tp = int(np.count_nonzero(rep.h_jump_edges & gt_h) + np.count_nonzero(rep.v_jump_edges & gt_v))
    fp = int(np.count_nonzero(rep.h_jump_edges & ~gt_h) + np.count_nonzero(rep.v_jump_edges & ~gt_v))
    fn = int(np.count_nonzero(~rep.h_jump_edges & gt_h) + np.count_nonzero(~rep.v_jump_edges & gt_v))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    assert f1 >= 0.95, f"Expected F1 >= 0.95, got prec={prec:.3f}, rec={rec:.3f}, f1={f1:.3f}"


def test_smooth_severe_uv_stretch_zero_jump_false_positives() -> None:
    geom = SpiralGeometry()
    surf, th, z = geom.make_clean_surface(70, 90, theta_start=0.4)
    th_w, z_w = _apply_smooth_uv_warp(geom, th, z, amp_u=0.42, amp_v=0.35, shear_amp=0.20)
    pts, _ = geom.eval_point_and_normal(th_w, z_w, wrap_offset=0.0)
    warped = TifxyzSurface(pts[..., 0], pts[..., 1], pts[..., 2], surf.valid, surf.scale)

    rep = audit_surface(warped)
    assert rep.summary["isometric_stretch"]["p95"] > 1.35
    assert rep.summary["sheet_jump_edges"] == 0
    assert rep.summary["flipped_quads"] == 0


def test_foldover_and_self_intersection_detection() -> None:
    geom = SpiralGeometry()
    surf, th, z = geom.make_clean_surface(70, 90, theta_start=0.8)
    pts, nrm = geom.eval_point_and_normal(th, z, wrap_offset=0.0)
    _inject_foldover(pts, nrm, 25, 36, 35, 48)
    folded = TifxyzSurface(pts[..., 0], pts[..., 1], pts[..., 2], surf.valid, surf.scale)

    rep = audit_surface(folded)
    assert rep.summary["flipped_quads"] > 20
    assert rep.summary["self_intersection_vertices"] > 0
