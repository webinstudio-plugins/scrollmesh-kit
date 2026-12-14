"""Differential-geometry & papyrus-integrity diagnostic engine for VC3D `tifxyz` surfaces.

Computes exact scale-normalized first fundamental form (E, F, G), closed-form Jacobian
singular values (sigma_1, sigma_2), conformal/isometric/Symmetric-Dirichlet/area/shear
distortion fields, fiber-orientation coherence, and multi-cue sheet-jump, fold-over,
and 3D spatial self-intersection detection on CPU.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree

from scrollmesh_kit.tifxyz_io import TifxyzSurface

EPS = 1e-9


@dataclass
class AuditConfig:
    """Thresholds and parameters for `audit_surface`."""

    # Multi-cue sheet-jump thresholds
    normal_jump_ratio: float = 0.30          # |d · n_ref| > ratio * ref_step
    normal_jump_min_voxels: float = 5.5      # absolute floor in voxels for out-of-plane jump
    normal_jump_angle_deg: float = 20.0      # out-of-plane elevation angle threshold (deg)
    local_step_ratio: float = 2.20           # edge_len / local_5x5_median_edge_len
    global_step_ratio: float = 1.85          # edge_len / global_median_edge_len (paired with local ratio)
    normal_window: int = 5                   # robust median filter window for local sheet normal

    # Fold-over / normal inversion thresholds
    normal_flip_deg: float = 65.0            # adjacent quad normal angle threshold (deg)
    local_normal_dev_deg: float = 42.0       # deviation from local median normal (deg)

    # Spatial self-intersection (cKDTree) thresholds
    collision_radius_ratio: float = 0.50     # 3D collision radius as fraction of min(ref_step)
    collision_min_grid_sep: int = 3          # minimum Chebyshev grid separation
    collision_detour_ratio: float = 0.55     # dist_3d / grid_path_3d < ratio confirms fold/collision
    max_collision_pairs: int = 200_000       # safety cap for degenerate pathological meshes


@dataclass
class AuditReport:
    """Comprehensive diagnostic telemetry and per-quad / per-vertex maps."""

    summary: dict[str, Any]
    valid_quads: np.ndarray                  # (H-1, W-1) bool
    sigma1: np.ndarray                       # (H-1, W-1) float64
    sigma2: np.ndarray                       # (H-1, W-1) float64
    conformal_distortion: np.ndarray         # (H-1, W-1) float64  sigma1 / sigma2
    isometric_stretch: np.ndarray            # (H-1, W-1) float64  max(sigma1, 1/sigma2)
    symmetric_dirichlet: np.ndarray          # (H-1, W-1) float64  0.5*(s1^2 + s1^-2 + s2^2 + s2^-2)
    area_ratio: np.ndarray                   # (H-1, W-1) float64  sigma1 * sigma2
    shear_deg: np.ndarray                    # (H-1, W-1) float64  |angle - 90 deg|
    quad_normals: np.ndarray                 # (H-1, W-1, 3) float64
    mean_curvature_proxy: np.ndarray         # (H-1, W-1) float64  normal variation / step (1/vx)
    fiber_coherence: np.ndarray              # (H-1, W-1) float64  [0, 1] local tangent alignment

    # Anomaly masks
    h_jump_edges: np.ndarray                 # (H, W-1) bool horizontal sheet-jump edges
    v_jump_edges: np.ndarray                 # (H-1, W) bool vertical sheet-jump edges
    sheet_jump_vertices: np.ndarray          # (H, W) bool vertices touching any jump edge
    flipped_quads: np.ndarray                # (H-1, W-1) bool normal-flip / bowtie quads
    bowtie_quads: np.ndarray                 # (H-1, W-1) bool intra-quad twisted quads
    self_intersect_vertices: np.ndarray      # (H, W) bool cKDTree spatial self-intersections
    collision_pairs: np.ndarray = field(default_factory=lambda: np.empty((0, 2), dtype=np.int64))

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable summary telemetry dictionary."""
        return dict(self.summary)


def _safe_quantiles(arr: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    vals = arr[mask]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return {"mean": 0.0, "median": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    q = np.percentile(vals, [50.0, 90.0, 95.0, 99.0])
    return {
        "mean": float(np.mean(vals)),
        "median": float(q[0]),
        "p90": float(q[1]),
        "p95": float(q[2]),
        "p99": float(q[3]),
        "max": float(np.max(vals)),
    }


def _robust_local_normals(
    quad_normals: np.ndarray,
    valid_quads: np.ndarray,
    window: int = 5,
) -> np.ndarray:
    """Compute component-wise median local normal `(H-1, W-1, 3)` robust to jump seams & blisters."""
    qh, qw = valid_quads.shape
    if qh == 0 or qw == 0 or not np.any(valid_quads):
        return np.zeros((qh, qw, 3), dtype=np.float64)

    win = max(3, int(window) | 1)
    # Fill invalid quads with 0 before median? Careful: if >50% in a border window are invalid,
    # median would become 0. Instead, compute component-wise median on filled values where invalid
    # quads copy nearest valid neighbor via distance_transform_edt indices!
    from scipy.ndimage import distance_transform_edt

    if np.all(valid_quads):
        filled = quad_normals
    else:
        _, idx = distance_transform_edt(~valid_quads, return_indices=True)
        filled = quad_normals[idx[0], idx[1]]

    out = np.empty_like(filled)
    for k in range(3):
        out[..., k] = median_filter(filled[..., k], size=win, mode="nearest")

    norms = np.linalg.norm(out, axis=-1, keepdims=True)
    good = norms[..., 0] > 1e-8
    out[good] /= norms[good]
    out[~good] = filled[~good]
    return out


def _estimate_grid_path_length(
    pts: np.ndarray,
    valid: np.ndarray,
    r1: np.ndarray,
    c1: np.ndarray,
    r2: np.ndarray,
    c2: np.ndarray,
    ref_step: float,
) -> np.ndarray:
    """Estimate Manhattan-interpolated 3D arc length along the grid between candidate pairs.

    Used to distinguish true spatial fold-overs/self-intersections (dist_3d << path_3d)
    from monotone tangential compression (dist_3d ~= path_3d).
    """
    n = r1.size
    if n == 0:
        return np.empty((0,), dtype=np.float64)

    # Precompute cumulative horizontal and vertical edge lengths with safe fallback on gaps
    h_len = np.linalg.norm(pts[:, 1:] - pts[:, :-1], axis=-1)
    h_ok = valid[:, :-1] & valid[:, 1:]
    h_len = np.where(h_ok, h_len, ref_step)
    h_cum = np.concatenate([np.zeros((pts.shape[0], 1), dtype=np.float64), np.cumsum(h_len, axis=1)], axis=1)

    v_len = np.linalg.norm(pts[1:, :] - pts[:-1, :], axis=-1)
    v_ok = valid[:-1, :] & valid[1:, :]
    v_len = np.where(v_ok, v_len, ref_step)
    v_cum = np.concatenate([np.zeros((1, pts.shape[1]), dtype=np.float64), np.cumsum(v_len, axis=0)], axis=0)

    # Minimum of two L-shaped paths on the grid: (r1,c1)->(r1,c2)->(r2,c2) and (r1,c1)->(r2,c1)->(r2,c2)
    path_a = np.abs(h_cum[r1, c2] - h_cum[r1, c1]) + np.abs(v_cum[r2, c2] - v_cum[r1, c2])
    path_b = np.abs(v_cum[r2, c1] - v_cum[r1, c1]) + np.abs(h_cum[r2, c2] - h_cum[r2, c1])
    return np.minimum(path_a, path_b)


def audit_surface(
    surface: TifxyzSurface,
    config: AuditConfig | None = None,
) -> AuditReport:
    """Run full differential-geometry, sheet-jump, fold-over, and self-intersection audit."""
    cfg = config or AuditConfig()
    H, W = surface.shape
    pts = surface.points
    valid = surface.valid
    qmask = surface.valid_quad_mask()
    qh, qw = qmask.shape
    sy, sx = surface.scale

    # --- 1. First Fundamental Form & Exact Closed-Form Jacobian SVD per Quad ---
    sigma1 = np.full((qh, qw), np.nan, dtype=np.float64)
    sigma2 = np.full((qh, qw), np.nan, dtype=np.float64)
    conformal = np.full((qh, qw), np.nan, dtype=np.float64)
    iso_stretch = np.full((qh, qw), np.nan, dtype=np.float64)
    sym_dir = np.full((qh, qw), np.nan, dtype=np.float64)
    area_ratio = np.full((qh, qw), np.nan, dtype=np.float64)
    shear_deg = np.full((qh, qw), np.nan, dtype=np.float64)
    quad_normals = np.zeros((qh, qw, 3), dtype=np.float64)
    bowtie_quads = np.zeros((qh, qw), dtype=bool)
    mean_curv = np.full((qh, qw), np.nan, dtype=np.float64)
    fiber_coh = np.full((qh, qw), np.nan, dtype=np.float64)

    if qh > 0 and qw > 0 and np.any(qmask):
        p00 = pts[:-1, :-1]
        p01 = pts[:-1, 1:]
        p10 = pts[1:, :-1]
        p11 = pts[1:, 1:]

        # Symmetric bilinear quad tangents
        eu = 0.5 * ((p01 - p00) + (p11 - p10))
        ev = 0.5 * ((p10 - p00) + (p11 - p01))

        # Scale-normalized Jacobian columns: J = [sx * eu, sy * ev]
        ju = sx * eu
        jv = sy * ev

        E = np.sum(ju * ju, axis=-1)
        F = np.sum(ju * jv, axis=-1)
        G = np.sum(jv * jv, axis=-1)

        trace = E + G
        disc = np.sqrt(np.maximum(0.0, (E - G) ** 2 + 4.0 * (F ** 2)))
        lam1 = np.maximum(0.5 * (trace + disc), 0.0)
        lam2 = np.maximum(0.5 * (trace - disc), 0.0)

        s1 = np.sqrt(lam1)
        s2 = np.sqrt(lam2)
        s1_safe = np.maximum(s1, 1e-4)
        s2_safe = np.maximum(s2, 1e-4)

        sigma1[qmask] = s1[qmask]
        sigma2[qmask] = s2[qmask]
        conformal[qmask] = (s1_safe / s2_safe)[qmask]
        iso_stretch[qmask] = np.maximum(s1_safe, 1.0 / s2_safe)[qmask]
        sd_val = 0.5 * (s1_safe**2 + 1.0 / (s1_safe**2) + s2_safe**2 + 1.0 / (s2_safe**2))
        sym_dir[qmask] = np.minimum(sd_val, 1e6)[qmask]
        area_ratio[qmask] = (s1 * s2)[qmask]

        denom_eg = np.sqrt(np.maximum(E * G, EPS))
        cos_ang = np.clip(F / denom_eg, -1.0, 1.0)
        ang_deg = np.degrees(np.arccos(cos_ang))
        shear_deg[qmask] = np.abs(ang_deg - 90.0)[qmask]

        # Quad unit normals & intra-quad bowtie check
        cross_q = np.cross(eu, ev)
        cnorm = np.linalg.norm(cross_q, axis=-1, keepdims=True)
        good_n = qmask & (cnorm[..., 0] > 1e-10)
        quad_normals[good_n] = cross_q[good_n] / cnorm[good_n]

        # Two-triangle split normal agreement (detects intra-quad twist/bowtie)
        n_t1 = np.cross(p01 - p00, p11 - p00)
        n_t2 = np.cross(p11 - p00, p10 - p00)
        n_t3 = np.cross(p01 - p00, p10 - p00)
        n_t4 = np.cross(p10 - p11, p01 - p11)
        l1 = np.linalg.norm(n_t1, axis=-1)
        l2 = np.linalg.norm(n_t2, axis=-1)
        l3 = np.linalg.norm(n_t3, axis=-1)
        l4 = np.linalg.norm(n_t4, axis=-1)
        dot12 = np.sum(n_t1 * n_t2, axis=-1)
        dot34 = np.sum(n_t3 * n_t4, axis=-1)
        degenerate_q = qmask & ((l1 < 1e-9) | (l2 < 1e-9) | (l3 < 1e-9) | (l4 < 1e-9))
        twisted_q = qmask & ((dot12 < 0.0) | (dot34 < 0.0))
        bowtie_quads = degenerate_q | twisted_q

        # Fiber-orientation coherence (smoothness of unit u, v tangent fields)
        eu_norm = np.linalg.norm(eu, axis=-1, keepdims=True)
        ev_norm = np.linalg.norm(ev, axis=-1, keepdims=True)
        hu = np.where(eu_norm > 1e-10, eu / np.maximum(eu_norm, 1e-10), 0.0)
        hv = np.where(ev_norm > 1e-10, ev / np.maximum(ev_norm, 1e-10), 0.0)

        coh_sum = np.zeros((qh, qw), dtype=np.float64)
        coh_cnt = np.zeros((qh, qw), dtype=np.float64)
        curv_sum = np.zeros((qh, qw), dtype=np.float64)
        curv_cnt = np.zeros((qh, qw), dtype=np.float64)

        step_u_nom = 1.0 / sx
        step_v_nom = 1.0 / sy

        if qw > 1:
            pair_h = qmask[:, :-1] & qmask[:, 1:]
            align_h = 0.5 * (
                np.sum(hu[:, :-1] * hu[:, 1:], axis=-1) + np.sum(hv[:, :-1] * hv[:, 1:], axis=-1)
            )
            align_h = np.clip(align_h, -1.0, 1.0)
            coh_sum[:, :-1] += np.where(pair_h, align_h, 0.0)
            coh_sum[:, 1:] += np.where(pair_h, align_h, 0.0)
            coh_cnt[:, :-1] += pair_h
            coh_cnt[:, 1:] += pair_h

            dn_h = np.linalg.norm(quad_normals[:, 1:] - quad_normals[:, :-1], axis=-1) / max(step_u_nom, EPS)
            curv_sum[:, :-1] += np.where(pair_h, dn_h, 0.0)
            curv_sum[:, 1:] += np.where(pair_h, dn_h, 0.0)
            curv_cnt[:, :-1] += pair_h
            curv_cnt[:, 1:] += pair_h

        if qh > 1:
            pair_v = qmask[:-1, :] & qmask[1:, :]
            align_v = 0.5 * (
                np.sum(hu[:-1, :] * hu[1:, :], axis=-1) + np.sum(hv[:-1, :] * hv[1:, :], axis=-1)
            )
            align_v = np.clip(align_v, -1.0, 1.0)
            coh_sum[:-1, :] += np.where(pair_v, align_v, 0.0)
            coh_sum[1:, :] += np.where(pair_v, align_v, 0.0)
            coh_cnt[:-1, :] += pair_v
            coh_cnt[1:, :] += pair_v

            dn_v = np.linalg.norm(quad_normals[1:, :] - quad_normals[:-1, :], axis=-1) / max(step_v_nom, EPS)
            curv_sum[:-1, :] += np.where(pair_v, dn_v, 0.0)
            curv_sum[1:, :] += np.where(pair_v, dn_v, 0.0)
            curv_cnt[:-1, :] += pair_v
            curv_cnt[1:, :] += pair_v

        has_coh = qmask & (coh_cnt > 0)
        fiber_coh[has_coh] = np.clip(0.5 * (coh_sum[has_coh] / coh_cnt[has_coh] + 1.0), 0.0, 1.0)
        has_curv = qmask & (curv_cnt > 0)
        mean_curv[has_curv] = curv_sum[has_curv] / curv_cnt[has_curv]

    # --- 2. Robust Local Reference Normals & Fold-Over Detection ---
    robust_normals = _robust_local_normals(quad_normals, qmask, window=cfg.normal_window)
    flipped_quads = bowtie_quads.copy()
    cos_flip = float(np.cos(np.radians(cfg.normal_flip_deg)))
    cos_dev = float(np.cos(np.radians(cfg.local_normal_dev_deg)))

    if qh > 0 and qw > 0 and np.any(qmask):
        # Adjacent quad normal inversions
        if qw > 1:
            pair_h = qmask[:, :-1] & qmask[:, 1:]
            dot_h = np.sum(quad_normals[:, :-1] * quad_normals[:, 1:], axis=-1)
            bad_h = pair_h & (dot_h < cos_flip)
            # Mark the side deviating more from robust local normal (or both if strongly opposed)
            dev_l = np.sum(quad_normals[:, :-1] * robust_normals[:, :-1], axis=-1)
            dev_r = np.sum(quad_normals[:, 1:] * robust_normals[:, 1:], axis=-1)
            hard_flip_h = bad_h & (dot_h < 0.0)
            flipped_quads[:, :-1] |= bad_h & ((dev_l <= dev_r) | hard_flip_h)
            flipped_quads[:, 1:] |= bad_h & ((dev_r <= dev_l) | hard_flip_h)

        if qh > 1:
            pair_v = qmask[:-1, :] & qmask[1:, :]
            dot_v = np.sum(quad_normals[:-1, :] * quad_normals[1:, :], axis=-1)
            bad_v = pair_v & (dot_v < cos_flip)
            dev_t = np.sum(quad_normals[:-1, :] * robust_normals[:-1, :], axis=-1)
            dev_b = np.sum(quad_normals[1:, :] * robust_normals[1:, :], axis=-1)
            hard_flip_v = bad_v & (dot_v < 0.0)
            flipped_quads[:-1, :] |= bad_v & ((dev_t <= dev_b) | hard_flip_v)
            flipped_quads[1:, :] |= bad_v & ((dev_b <= dev_t) | hard_flip_v)

        # Strong local deviation from smooth neighborhood normal (catches inverted islands & sharp ramps)
        dot_rob = np.sum(quad_normals * robust_normals, axis=-1)
        flipped_quads |= qmask & (dot_rob < cos_dev)

    # --- 3. Multi-Cue Cross-Wrap Sheet-Jump Detection ---
    h_valid = valid[:, :-1] & valid[:, 1:] if W > 1 else np.zeros((H, 0), dtype=bool)
    v_valid = valid[:-1, :] & valid[1:, :] if H > 1 else np.zeros((0, W), dtype=bool)

    h_vec = (pts[:, 1:] - pts[:, :-1]) if W > 1 else np.zeros((H, 0, 3), dtype=np.float64)
    v_vec = (pts[1:, :] - pts[:-1, :]) if H > 1 else np.zeros((0, W, 3), dtype=np.float64)
    h_len = np.linalg.norm(h_vec, axis=-1) if W > 1 else np.zeros((H, 0), dtype=np.float64)
    v_len = np.linalg.norm(v_vec, axis=-1) if H > 1 else np.zeros((0, W), dtype=np.float64)

    ref_step_u = float(np.median(h_len[h_valid])) if np.any(h_valid) else (1.0 / sx)
    ref_step_v = float(np.median(v_len[v_valid])) if np.any(v_valid) else (1.0 / sy)
    ref_step_u = max(ref_step_u, 1e-3)
    ref_step_v = max(ref_step_v, 1e-3)
    ref_step_min = min(ref_step_u, ref_step_v)

    # Vertex-level robust normals averaged from incident robust quad normals
    vert_robust_n = np.zeros((H, W, 3), dtype=np.float64)
    if qh > 0 and qw > 0 and np.any(qmask):
        rn_masked = np.where(qmask[..., None], robust_normals, 0.0)
        vert_robust_n[:-1, :-1] += rn_masked
        vert_robust_n[:-1, 1:] += rn_masked
        vert_robust_n[1:, :-1] += rn_masked
        vert_robust_n[1:, 1:] += rn_masked
        vn_len = np.linalg.norm(vert_robust_n, axis=-1, keepdims=True)
        good_vn = vn_len[..., 0] > 1e-8
        vert_robust_n[good_vn] /= vn_len[good_vn]

    sin_angle_thresh = float(np.sin(np.radians(cfg.normal_jump_angle_deg)))

    h_jump_edges = np.zeros_like(h_valid, dtype=bool)
    if W > 1 and np.any(h_valid):
        # Local 5x5 median edge length (immune to smooth UV stretch)
        h_filled = np.where(h_valid, h_len, ref_step_u)
        h_loc_med = np.maximum(median_filter(h_filled, size=5, mode="nearest"), 1e-3)
        cue_len_h = (
            (h_len > cfg.local_step_ratio * h_loc_med)
            & (h_len > cfg.global_step_ratio * ref_step_u)
        )

        # Out-of-plane normal-jump cue (catches subtle 12-25 vx cross-wrap jumps)
        en_h = vert_robust_n[:, :-1] + vert_robust_n[:, 1:]
        en_h_norm = np.linalg.norm(en_h, axis=-1, keepdims=True)
        has_en_h = en_h_norm[..., 0] > 1e-6
        en_h_unit = np.where(has_en_h[..., None], en_h / np.maximum(en_h_norm, 1e-8), 0.0)
        d_perp_h = np.abs(np.sum(h_vec * en_h_unit, axis=-1))
        sin_phi_h = d_perp_h / np.maximum(h_len, EPS)
        perp_thresh_h = max(cfg.normal_jump_min_voxels, cfg.normal_jump_ratio * ref_step_u)
        cue_norm_h = has_en_h & (d_perp_h > perp_thresh_h) & (sin_phi_h > sin_angle_thresh)

        h_jump_edges = h_valid & (cue_len_h | cue_norm_h)

    v_jump_edges = np.zeros_like(v_valid, dtype=bool)
    if H > 1 and np.any(v_valid):
        v_filled = np.where(v_valid, v_len, ref_step_v)
        v_loc_med = np.maximum(median_filter(v_filled, size=5, mode="nearest"), 1e-3)
        cue_len_v = (
            (v_len > cfg.local_step_ratio * v_loc_med)
            & (v_len > cfg.global_step_ratio * ref_step_v)
        )

        en_v = vert_robust_n[:-1, :] + vert_robust_n[1:, :]
        en_v_norm = np.linalg.norm(en_v, axis=-1, keepdims=True)
        has_en_v = en_v_norm[..., 0] > 1e-6
        en_v_unit = np.where(has_en_v[..., None], en_v / np.maximum(en_v_norm, 1e-8), 0.0)
        d_perp_v = np.abs(np.sum(v_vec * en_v_unit, axis=-1))
        sin_phi_v = d_perp_v / np.maximum(v_len, EPS)
        perp_thresh_v = max(cfg.normal_jump_min_voxels, cfg.normal_jump_ratio * ref_step_v)
        cue_norm_v = has_en_v & (d_perp_v > perp_thresh_v) & (sin_phi_v > sin_angle_thresh)

        v_jump_edges = v_valid & (cue_len_v | cue_norm_v)

    sheet_jump_vertices = np.zeros((H, W), dtype=bool)
    if W > 1:
        sheet_jump_vertices[:, :-1] |= h_jump_edges
        sheet_jump_vertices[:, 1:] |= h_jump_edges
    if H > 1:
        sheet_jump_vertices[:-1, :] |= v_jump_edges
        sheet_jump_vertices[1:, :] |= v_jump_edges

    # --- 4. Spatial Self-Intersection / Near-Wrap Collision via cKDTree ---
    self_intersect_vertices = np.zeros((H, W), dtype=bool)
    collision_pairs = np.empty((0, 2), dtype=np.int64)
    vr, vc = np.nonzero(valid)
    if vr.size > 16:
        vpts = pts[vr, vc]
        tree = cKDTree(vpts)
        col_r = cfg.collision_radius_ratio * ref_step_min
        raw_pairs = tree.query_pairs(r=col_r, output_type="ndarray")
        if raw_pairs.size > 0:
            if raw_pairs.shape[0] > cfg.max_collision_pairs:
                raw_pairs = raw_pairs[: cfg.max_collision_pairs]
            i_idx = raw_pairs[:, 0]
            j_idx = raw_pairs[:, 1]
            r1, c1 = vr[i_idx], vc[i_idx]
            r2, c2 = vr[j_idx], vc[j_idx]
            cheb = np.maximum(np.abs(r1 - r2), np.abs(c1 - c2))
            far_grid = cheb >= cfg.collision_min_grid_sep
            if np.any(far_grid):
                i_f, j_f = i_idx[far_grid], j_idx[far_grid]
                r1_f, c1_f, r2_f, c2_f = r1[far_grid], c1[far_grid], r2[far_grid], c2[far_grid]
                dist_3d = np.linalg.norm(vpts[i_f] - vpts[j_f], axis=-1)
                path_3d = _estimate_grid_path_length(
                    pts, valid, r1_f, c1_f, r2_f, c2_f, ref_step_min
                )
                is_fold_col = dist_3d < (cfg.collision_detour_ratio * np.maximum(path_3d, EPS))
                if np.any(is_fold_col):
                    kept = np.stack([i_f[is_fold_col], j_f[is_fold_col]], axis=-1)
                    collision_pairs = kept
                    hit_r = np.concatenate([r1_f[is_fold_col], r2_f[is_fold_col]])
                    hit_c = np.concatenate([c1_f[is_fold_col], c2_f[is_fold_col]])
                    self_intersect_vertices[hit_r, hit_c] = True

    # --- 5. Assemble Summary Telemetry ---
    n_valid_verts = int(np.count_nonzero(valid))
    n_valid_quads = int(np.count_nonzero(qmask))
    n_h_jumps = int(np.count_nonzero(h_jump_edges))
    n_v_jumps = int(np.count_nonzero(v_jump_edges))
    n_jump_edges = n_h_jumps + n_v_jumps
    n_jump_verts = int(np.count_nonzero(sheet_jump_vertices))
    n_flipped_quads = int(np.count_nonzero(flipped_quads))
    n_bowtie_quads = int(np.count_nonzero(bowtie_quads))
    n_self_verts = int(np.count_nonzero(self_intersect_vertices))
    n_col_pairs = int(collision_pairs.shape[0])

    area_vx2, area_cm2 = surface.compute_area()

    iso_stats = _safe_quantiles(iso_stretch, qmask)
    conf_stats = _safe_quantiles(conformal, qmask)
    sd_stats = _safe_quantiles(sym_dir, qmask)
    area_stats = _safe_quantiles(area_ratio, qmask)
    shear_stats = _safe_quantiles(shear_deg, qmask)
    curv_stats = _safe_quantiles(mean_curv, qmask)
    coh_stats = _safe_quantiles(fiber_coh, qmask)

    # Composite quality score [0, 100] for quick triage across thousands of patches
    jump_penalty = min(40.0, 400.0 * n_jump_verts / max(n_valid_verts, 1))
    flip_penalty = min(30.0, 300.0 * n_flipped_quads / max(n_valid_quads, 1))
    self_penalty = min(20.0, 200.0 * n_self_verts / max(n_valid_verts, 1))
    stretch_penalty = min(25.0, 20.0 * max(0.0, iso_stats["p95"] - 1.05))
    health_score = float(max(0.0, 100.0 - jump_penalty - flip_penalty - self_penalty - stretch_penalty))

    summary: dict[str, Any] = {
        "uuid": surface.uuid,
        "grid_shape": [H, W],
        "scale": [float(sy), float(sx)],
        "nominal_step_voxels": [float(1.0 / sy), float(1.0 / sx)],
        "observed_median_step_voxels": [float(ref_step_v), float(ref_step_u)],
        "valid_vertices": n_valid_verts,
        "valid_quads": n_valid_quads,
        "area_vx2": round(area_vx2, 4),
        "area_cm2": round(area_cm2, 6),
        "sheet_jump_edges": n_jump_edges,
        "sheet_jump_edges_h": n_h_jumps,
        "sheet_jump_edges_v": n_v_jumps,
        "sheet_jump_vertices": n_jump_verts,
        "flipped_quads": n_flipped_quads,
        "bowtie_quads": n_bowtie_quads,
        "self_intersection_vertices": n_self_verts,
        "self_intersection_pairs": n_col_pairs,
        "isometric_stretch": iso_stats,
        "conformal_distortion": conf_stats,
        "symmetric_dirichlet": sd_stats,
        "area_ratio": area_stats,
        "shear_deg": shear_stats,
        "mean_curvature_proxy": curv_stats,
        "fiber_coherence": coh_stats,
        "health_score": round(health_score, 2),
    }

    return AuditReport(
        summary=summary,
        valid_quads=qmask,
        sigma1=sigma1,
        sigma2=sigma2,
        conformal_distortion=conformal,
        isometric_stretch=iso_stretch,
        symmetric_dirichlet=sym_dir,
        area_ratio=area_ratio,
        shear_deg=shear_deg,
        quad_normals=quad_normals,
        mean_curvature_proxy=mean_curv,
        fiber_coherence=fiber_coh,
        h_jump_edges=h_jump_edges,
        v_jump_edges=v_jump_edges,
        sheet_jump_vertices=sheet_jump_vertices,
        flipped_quads=flipped_quads,
        bowtie_quads=bowtie_quads,
        self_intersect_vertices=self_intersect_vertices,
        collision_pairs=collision_pairs,
    )
