"""Physically realistic Herculaneum rolled-papyrus benchmark suite for `scrollmesh-kit`.

Generates squashed Archimedean-spiral multi-wrap papyrus patches matching Scroll 1 / Scroll 4
voxel scales (7.91 um/vx, scale=[0.05, 0.05], 16-20 vx inter-wrap spacing) injected with
realistic VC3D segmentation failure modes, and computes exact quantitative before/after metrics.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.integrate import cumulative_trapezoid

from scrollmesh_kit.diagnostics import AuditConfig, audit_surface
from scrollmesh_kit.plotting import save_audit_figure, save_before_after_figure
from scrollmesh_kit.repair import RepairConfig, repair_surface, split_sheet_components
from scrollmesh_kit.tifxyz_io import TifxyzSurface, write_tifxyz


@dataclass
class SpiralGeometry:
    """Parametric squashed Archimedean spiral mimicking a carbonized Herculaneum scroll."""

    center_x: float = 3200.0
    center_y: float = 3200.0
    center_z: float = 1800.0
    r0: float = 280.0                # inner scroll radius (voxels)
    wrap_gap: float = 18.0           # radial spacing between adjacent wraps (voxels, ~142 um)
    ellip_x: float = 1.08            # realistic squashed oval cross-section
    ellip_y: float = 0.93
    axial_ripple_amp: float = 8.0    # gentle axial undulation along scroll length
    axial_ripple_period: float = 1800.0
    step_u: float = 20.0             # nominal VC3D step (scale = 0.05)
    step_v: float = 20.0

    def _radius(self, theta: np.ndarray, z_rel: np.ndarray) -> np.ndarray:
        return (
            self.r0
            + (self.wrap_gap / (2.0 * np.pi)) * theta
            + self.axial_ripple_amp * np.sin(2.0 * np.pi * z_rel / self.axial_ripple_period)
        )

    def eval_point_and_normal(
        self,
        theta: np.ndarray,
        z_rel: np.ndarray,
        wrap_offset: float | np.ndarray = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate 3D point `(..., 3)` and outward unit normal `(..., 3)` on the spiral."""
        r = self._radius(theta, z_rel)
        dr_dtheta = self.wrap_gap / (2.0 * np.pi)
        dr_dz = (
            self.axial_ripple_amp
            * (2.0 * np.pi / self.axial_ripple_period)
            * np.cos(2.0 * np.pi * z_rel / self.axial_ripple_period)
        )

        ct = np.cos(theta)
        st = np.sin(theta)

        x = self.center_x + self.ellip_x * r * ct
        y = self.center_y + self.ellip_y * r * st
        z = self.center_z + z_rel

        # Tangent vectors dP/dtheta and dP/dz
        dx_dt = self.ellip_x * (dr_dtheta * ct - r * st)
        dy_dt = self.ellip_y * (dr_dtheta * st + r * ct)
        dz_dt = np.zeros_like(dx_dt)

        dx_dz = self.ellip_x * dr_dz * ct
        dy_dz = self.ellip_y * dr_dz * st
        dz_dz = np.ones_like(dx_dz)

        t_theta = np.stack([dx_dt, dy_dt, dz_dt], axis=-1)
        t_z = np.stack([dx_dz, dy_dz, dz_dz], axis=-1)
        n = np.cross(t_theta, t_z)
        n_len = np.linalg.norm(n, axis=-1, keepdims=True)
        n_unit = n / np.maximum(n_len, 1e-12)

        pts = np.stack([x, y, z], axis=-1)
        if np.any(wrap_offset != 0.0):
            pts = pts + np.asarray(wrap_offset)[..., None] * self.wrap_gap * n_unit
        return pts, n_unit

    def theta_for_arclength(self, s_vals: np.ndarray, theta_start: float = 0.0) -> np.ndarray:
        """Invert arc-length `s(theta)` at `z_rel = 0` via dense quadrature so `||dP/ds|| == 1`."""
        s_max = float(np.max(s_vals)) * 1.25 + 200.0
        # Conservative upper bound for theta
        theta_max = theta_start + s_max / (0.8 * self.r0) + 2.0
        thetas = np.linspace(theta_start, theta_max, 20_000)
        r = self.r0 + (self.wrap_gap / (2.0 * np.pi)) * thetas
        dr = self.wrap_gap / (2.0 * np.pi)
        dx = self.ellip_x * (dr * np.cos(thetas) - r * np.sin(thetas))
        dy = self.ellip_y * (dr * np.sin(thetas) + r * np.cos(thetas))
        speed = np.sqrt(dx * dx + dy * dy)
        s_grid = np.concatenate([[0.0], cumulative_trapezoid(speed, thetas)])
        return np.interp(s_vals, s_grid, thetas)

    def make_clean_surface(
        self,
        height: int = 120,
        width: int = 160,
        theta_start: float = 0.5,
        uuid: str = "herculaneum-clean",
    ) -> tuple[TifxyzSurface, np.ndarray, np.ndarray]:
        """Generate an exact unit-isometry curved papyrus patch on the squashed spiral."""
        u_arc = np.arange(width, dtype=np.float64) * self.step_u
        theta_1d = self.theta_for_arclength(u_arc, theta_start=theta_start)
        z_1d = (np.arange(height, dtype=np.float64) - 0.5 * (height - 1)) * self.step_v

        theta_grid = np.broadcast_to(theta_1d[None, :], (height, width)).copy()
        z_grid = np.broadcast_to(z_1d[:, None], (height, width)).copy()
        pts, _ = self.eval_point_and_normal(theta_grid, z_grid, wrap_offset=0.0)

        surf = TifxyzSurface(
            x=pts[..., 0].astype(np.float32),
            y=pts[..., 1].astype(np.float32),
            z=pts[..., 2].astype(np.float32),
            valid=np.ones((height, width), dtype=bool),
            scale=(1.0 / self.step_v, 1.0 / self.step_u),
            uuid=uuid,
            meta={"type": "seg", "source": "scrollmesh-kit-benchmark", "voxelsize_um": 7.91},
        )
        return surf, theta_grid, z_grid

    def signed_distance_to_manifold(self, pts: np.ndarray, theta_hint: np.ndarray) -> np.ndarray:
        """Compute accurate normal distance from arbitrary 3D points to the true analytic spiral wrap.

        Uses 4 Newton-Raphson iterations minimizing ||P - S(theta, z_rel)||^2 starting from theta_hint.
        """
        z_rel = pts[..., 2] - self.center_z
        theta = theta_hint.astype(np.float64).copy()

        for _ in range(5):
            r = self._radius(theta, z_rel)
            dr = self.wrap_gap / (2.0 * np.pi)
            ct = np.cos(theta)
            st = np.sin(theta)
            sx = self.center_x + self.ellip_x * r * ct
            sy = self.center_y + self.ellip_y * r * st
            dx = self.ellip_x * (dr * ct - r * st)
            dy = self.ellip_y * (dr * st + r * ct)
            rx = sx - pts[..., 0]
            ry = sy - pts[..., 1]
            denom = np.maximum(dx * dx + dy * dy, 1e-12)
            step = (rx * dx + ry * dy) / denom
            theta -= np.clip(step, -0.3, 0.3)

        surf_pts, n_unit = self.eval_point_and_normal(theta, z_rel, wrap_offset=0.0)
        return np.linalg.norm(pts - surf_pts, axis=-1)


def _gt_jump_edges_from_wrap_ids(
    wrap_ids: np.ndarray,
    valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact ground-truth horizontal & vertical cross-wrap jump edge masks."""
    h_gt = valid[:, :-1] & valid[:, 1:] & (wrap_ids[:, :-1] != wrap_ids[:, 1:])
    v_gt = valid[:-1, :] & valid[1:, :] & (wrap_ids[:-1, :] != wrap_ids[1:, :])
    return h_gt, v_gt


def _edge_prf1(
    pred_h: np.ndarray,
    pred_v: np.ndarray,
    gt_h: np.ndarray,
    gt_v: np.ndarray,
) -> dict[str, float | int]:
    tp = int(np.count_nonzero(pred_h & gt_h) + np.count_nonzero(pred_v & gt_v))
    fp = int(np.count_nonzero(pred_h & ~gt_h) + np.count_nonzero(pred_v & ~gt_v))
    fn = int(np.count_nonzero(~pred_h & gt_h) + np.count_nonzero(~pred_v & gt_v))
    prec = tp / max(tp + fp, 1) if (tp + fp) > 0 else 1.0
    rec = tp / max(tp + fn, 1) if (tp + fn) > 0 else 1.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def _apply_smooth_uv_warp(
    geom: SpiralGeometry,
    theta_grid: np.ndarray,
    z_grid: np.ndarray,
    amp_u: float = 0.28,
    amp_v: float = 0.24,
    shear_amp: float = 0.14,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a smooth, boundary-vanishing non-isometric UV warp directly on the spiral manifold."""
    H, W = theta_grid.shape
    v_norm = np.linspace(0.0, 1.0, H)[:, None]
    u_norm = np.linspace(0.0, 1.0, W)[None, :]

    # Boundary-preserving smooth diffeomorphic warp in normalized (u, v)
    env = np.sin(np.pi * v_norm) * np.sin(np.pi * u_norm)
    du_arc = (
        amp_u * (W * geom.step_u / (2.0 * np.pi)) * np.sin(2.0 * np.pi * u_norm) * np.sin(np.pi * v_norm)
        + shear_amp * (W * geom.step_u / (2.0 * np.pi)) * np.sin(2.0 * np.pi * v_norm) * env
    )
    dv_z = (
        amp_v * (H * geom.step_v / (2.0 * np.pi)) * np.sin(2.0 * np.pi * v_norm) * np.sin(np.pi * u_norm)
    )

    u_arc_base = np.broadcast_to(np.arange(W, dtype=np.float64)[None, :] * geom.step_u, (H, W))
    u_arc_warped = np.clip(u_arc_base + du_arc, 0.0, (W - 1) * geom.step_u)
    theta_warped = geom.theta_for_arclength(u_arc_warped, theta_start=float(theta_grid[0, 0]))
    z_warped = z_grid + dv_z
    return theta_warped, z_warped


def _inject_foldover(
    pts: np.ndarray,
    normals: np.ndarray,
    r0: int,
    r1: int,
    c0: int,
    c1: int,
) -> None:
    """Inject a continuous S-curve papyrus Z-fold / pleat (inverted normals & 3D self-overlap, no teleport)."""
    band = pts[r0:r1, c0:c1].copy()
    n_band = normals[r0:r1, c0:c1]
    h_b, w_b, _ = band.shape

    # Estimate unit tangent along u across the band
    t_u = np.gradient(band, axis=1)
    t_len = np.linalg.norm(t_u, axis=-1, keepdims=True)
    step_est = float(np.median(t_len))
    t_unit = t_u / np.maximum(t_len, 1e-8)

    t = np.linspace(0.0, 1.0, w_b)[None, :, None]
    s = np.linspace(0.0, 1.0, h_b)[:, None, None]
    env_v = np.sin(np.pi * s) ** 2

    # S-curve pleat: du/dt = L * (1 + 2*pi*0.30*cos(2*pi*t)) < 0 in the middle => true fold-over!
    band_len = (w_b - 1) * step_est
    disp_u = (0.30 * band_len) * env_v * np.sin(2.0 * np.pi * t)
    # Small in-layer pleat lift (~2.4 vx, staying within the same wrap while overlapping in 3D)
    lift_n = 2.4 * env_v * np.sin(np.pi * t)

    pts[r0:r1, c0:c1] = band + disp_u * t_unit + lift_n * n_band


def _inject_fringe_spikes(valid: np.ndarray, pts: np.ndarray, rng: np.random.Generator) -> None:
    """Carve outer border and leave isolated 1-pixel noisy boundary spikes (no valid outer quads)."""
    H, W = valid.shape
    valid[0, :] = False
    valid[-1, :] = False
    valid[:, 0] = False
    valid[:, -1] = False
    # Add non-adjacent 1-pixel dangling spikes sticking out from the border
    cand_cols = np.arange(4, W - 4, 3)
    spike_cols = rng.choice(cand_cols, size=min(16, cand_cols.size), replace=False)
    for c in spike_cols:
        valid[0, c] = True
        pts[0, c] += rng.normal(0.0, 1.2, size=3)
    cand_rows = np.arange(4, H - 4, 3)
    spike_rows = rng.choice(cand_rows, size=min(12, cand_rows.size), replace=False)
    for r in spike_rows:
        valid[r, 0] = True
        pts[r, 0] += rng.normal(0.0, 1.2, size=3)


def _get_rss_mb() -> float:
    try:
        import psutil

        return float(psutil.Process().memory_info().rss / (1024.0 * 1024.0))
    except Exception:
        return 0.0


def run_benchmark_suite(
    out_dir: str | Path | None = None,
    *,
    save_figures: bool = True,
    save_sample_tifxyz: bool = True,
    seed: int = 202612,
) -> dict[str, Any]:
    """Run all 5 Herculaneum rolled-papyrus benchmark scenarios and return deterministic telemetry."""
    rng = np.random.default_rng(seed)
    geom = SpiralGeometry()
    out_root = Path(out_dir) if out_dir is not None else None
    if out_root is not None:
        out_root.mkdir(parents=True, exist_ok=True)

    scenarios_out: list[dict[str, Any]] = []
    peak_rss_mb = _get_rss_mb()

    def _evaluate_scenario(
        name: str,
        surf: TifxyzSurface,
        theta_ref: np.ndarray,
        gt_h_jumps: np.ndarray | None,
        gt_v_jumps: np.ndarray | None,
        repair_cfg: RepairConfig | None = None,
        also_test_split: bool = False,
        export_figs: bool = False,
    ) -> dict[str, Any]:
        nonlocal peak_rss_mb
        t0 = time.perf_counter()
        res = repair_surface(surf, config=repair_cfg or RepairConfig())
        wall_ms = (time.perf_counter() - t0) * 1000.0
        peak_rss_mb = max(peak_rss_mb, _get_rss_mb())

        entry: dict[str, Any] = {
            "scenario": name,
            "grid_shape": list(surf.shape),
            "valid_vertices_before": surf.valid_count,
            "valid_vertices_after": res.surface.valid_count,
            "wall_ms": round(wall_ms, 2),
            "vertices_per_sec": round(res.surface.valid_count / max(wall_ms / 1000.0, 1e-6), 1),
            "repair_stats": res.stats,
        }

        if gt_h_jumps is not None and gt_v_jumps is not None:
            entry["sheet_jump_detection"] = _edge_prf1(
                res.before_audit.h_jump_edges,
                res.before_audit.v_jump_edges,
                gt_h_jumps,
                gt_v_jumps,
            )
        else:
            entry["sheet_jump_detection"] = {
                "gt_jumps": 0,
                "false_positive_edges": int(res.before_audit.summary["sheet_jump_edges"]),
            }

        # Exact analytic manifold fidelity on repaired valid vertices!
        rep_pts = res.surface.points
        v_mask = res.surface.valid
        if np.any(v_mask):
            m_dists = geom.signed_distance_to_manifold(rep_pts[v_mask], theta_ref[v_mask])
            entry["analytic_manifold_rmse_vx"] = round(float(np.sqrt(np.mean(m_dists**2))), 4)
            entry["analytic_manifold_p95_vx"] = round(float(np.percentile(m_dists, 95.0)), 4)
            entry["analytic_manifold_max_vx"] = round(float(np.max(m_dists)), 4)
        else:
            entry["analytic_manifold_rmse_vx"] = 0.0
            entry["analytic_manifold_p95_vx"] = 0.0
            entry["analytic_manifold_max_vx"] = 0.0

        # Elimination rates
        b_flips = res.before_audit.summary["flipped_quads"]
        a_flips = res.after_audit.summary["flipped_quads"]
        b_self = res.before_audit.summary["self_intersection_vertices"]
        a_self = res.after_audit.summary["self_intersection_vertices"]
        b_jumps = res.before_audit.summary["sheet_jump_edges"]
        a_jumps = res.after_audit.summary["sheet_jump_edges"]

        entry["jump_elimination_pct"] = (
            round(100.0 * (b_jumps - a_jumps) / b_jumps, 2) if b_jumps > 0 else 100.0
        )
        entry["flip_elimination_pct"] = (
            round(100.0 * (b_flips - a_flips) / b_flips, 2) if b_flips > 0 else 100.0
        )
        entry["self_intersection_elimination_pct"] = (
            round(100.0 * (b_self - a_self) / b_self, 2) if b_self > 0 else 100.0
        )

        if also_test_split:
            comps = split_sheet_components(surf, min_component_vertices=100)
            entry["split_components_recovered"] = len(comps)
            entry["split_component_sizes"] = [c.valid_count for c in comps]

        if out_root is not None and save_figures and export_figs:
            save_audit_figure(
                res.before_audit,
                out_root / f"{name}_audit_before.png",
                title=f"{name} — BEFORE Repair (Health {res.stats['before_health_score']:.1f}/100)",
            )
            save_before_after_figure(
                res,
                out_root / f"{name}_before_after.png",
                title=(
                    f"{name} — Health {res.stats['before_health_score']:.1f} -> "
                    f"{res.stats['after_health_score']:.1f} | "
                    f"Analytic RMSE {entry['analytic_manifold_rmse_vx']:.3f} vx"
                ),
            )

        if out_root is not None and save_sample_tifxyz and export_figs and name == "combined_herculaneum_stress":
            write_tifxyz(surf, out_root / "sample_corrupted_tifxyz")
            write_tifxyz(res.surface, out_root / "sample_repaired_tifxyz")

        return entry

    # --- Scenario 1: Cross-Wrap Sheet-Jump Blisters (120x160) ---
    s1, th1, z1 = geom.make_clean_surface(120, 160, theta_start=0.4, uuid="bench-s1-blisters")
    wrap_ids1 = np.zeros((120, 160), dtype=np.int32)
    wrap_ids1[22:34, 30:44] = 1    # +1 wrap (+18 vx)
    wrap_ids1[65:75, 95:111] = -1  # -1 wrap (-18 vx)
    wrap_ids1[85:94, 40:50] = 1    # +1 wrap (+18 vx)
    pts1, _ = geom.eval_point_and_normal(th1, z1, wrap_offset=wrap_ids1.astype(np.float64))
    s1 = TifxyzSurface(pts1[..., 0], pts1[..., 1], pts1[..., 2], s1.valid, s1.scale, s1.uuid, s1.meta)
    gt_h1, gt_v1 = _gt_jump_edges_from_wrap_ids(wrap_ids1, s1.valid)
    scenarios_out.append(_evaluate_scenario("cross_wrap_blister", s1, th1, gt_h1, gt_v1, export_figs=True))

    # --- Scenario 2: Half-Sheet Cross-Wrap Switch Seam (120x160) ---
    s2, th2, z2 = geom.make_clean_surface(120, 160, theta_start=0.8, uuid="bench-s2-wrap-switch")
    rr2, cc2 = np.indices((120, 160))
    wrap_ids2 = ((cc2 + 0.35 * rr2) > 128).astype(np.int32)  # ~30% oblique sheet switch to wrap k+1
    pts2, _ = geom.eval_point_and_normal(th2, z2, wrap_offset=wrap_ids2.astype(np.float64))
    s2 = TifxyzSurface(pts2[..., 0], pts2[..., 1], pts2[..., 2], s2.valid, s2.scale, s2.uuid, s2.meta)
    gt_h2, gt_v2 = _gt_jump_edges_from_wrap_ids(wrap_ids2, s2.valid)
    scenarios_out.append(
        _evaluate_scenario("half_sheet_wrap_switch", s2, th2, gt_h2, gt_v2, also_test_split=True, export_figs=True)
    )

    # --- Scenario 3: Local Fold-Over & 3D Self-Intersection Crease (120x160) ---
    s3, th3, z3 = geom.make_clean_surface(120, 160, theta_start=1.1, uuid="bench-s3-foldover")
    pts3, n3 = geom.eval_point_and_normal(th3, z3, wrap_offset=0.0)
    _inject_foldover(pts3, n3, 45, 58, 68, 82)
    _inject_foldover(pts3, n3, 82, 92, 112, 124)
    s3 = TifxyzSurface(pts3[..., 0], pts3[..., 1], pts3[..., 2], s3.valid, s3.scale, s3.uuid, s3.meta)
    scenarios_out.append(_evaluate_scenario("local_foldover_selfx", s3, th3, None, None, export_figs=False))

    # --- Scenario 4: Severe Non-Isometric UV Distortion (No Sheet Jumps) (120x160) ---
    s4, th4, z4 = geom.make_clean_surface(120, 160, theta_start=0.6, uuid="bench-s4-uv-stretch")
    th4_w, z4_w = _apply_smooth_uv_warp(geom, th4, z4, amp_u=0.45, amp_v=0.38, shear_amp=0.22)
    pts4, _ = geom.eval_point_and_normal(th4_w, z4_w, wrap_offset=0.0)
    s4 = TifxyzSurface(pts4[..., 0], pts4[..., 1], pts4[..., 2], s4.valid, s4.scale, s4.uuid, s4.meta)
    scenarios_out.append(
        _evaluate_scenario(
            "severe_uv_distortion",
            s4,
            th4_w,
            None,
            None,
            repair_cfg=RepairConfig(relax_iterations=20),
            export_figs=True,
        )
    )

    # --- Scenario 5: Combined Herculaneum Stress Test (160x200 = 32,000 verts) ---
    s5, th5, z5 = geom.make_clean_surface(160, 200, theta_start=0.3, uuid="bench-s5-combined")
    th5_w, z5_w = _apply_smooth_uv_warp(geom, th5, z5, amp_u=0.40, amp_v=0.34, shear_amp=0.18)
    wrap_ids5 = np.zeros((160, 200), dtype=np.int32)
    wrap_ids5[28:39, 36:49] = 1    # +1 wrap jump blister
    wrap_ids5[105:115, 132:146] = -1  # -1 wrap jump blister
    pts5, n5 = geom.eval_point_and_normal(th5_w, z5_w, wrap_offset=wrap_ids5.astype(np.float64))
    _inject_foldover(pts5, n5, 72, 83, 88, 100)  # local fold-over crease
    valid5 = s5.valid.copy()
    valid5[42:51, 138:148] = False  # interior hole 1
    valid5[116:124, 52:60] = False  # interior hole 2
    _inject_fringe_spikes(valid5, pts5, rng)
    s5 = TifxyzSurface(pts5[..., 0], pts5[..., 1], pts5[..., 2], valid5, s5.scale, s5.uuid, s5.meta)
    gt_h5, gt_v5 = _gt_jump_edges_from_wrap_ids(wrap_ids5, valid5)
    scenarios_out.append(
        _evaluate_scenario(
            "combined_herculaneum_stress",
            s5,
            th5_w,
            gt_h5,
            gt_v5,
            repair_cfg=RepairConfig(relax_iterations=20),
            export_figs=True,
        )
    )

    peak_rss_mb = max(peak_rss_mb, _get_rss_mb())
    summary = {
        "benchmark_version": "0.1.0",
        "seed": seed,
        "physical_model": {
            "voxelsize_um": 7.91,
            "scale": [0.05, 0.05],
            "nominal_step_vx": 20.0,
            "inner_radius_vx": geom.r0,
            "inter_wrap_gap_vx": geom.wrap_gap,
            "ellipticity": [geom.ellip_x, geom.ellip_y],
        },
        "peak_rss_mb": round(peak_rss_mb, 2),
        "scenarios": scenarios_out,
    }

    if out_root is not None:
        (out_root / "benchmark_results.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )

    return summary
