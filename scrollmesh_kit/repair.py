"""Topology-preserving papyrus surface repair & surface-projected quasi-isometric relaxation.

Four-stage CPU-only repair pipeline for VC3D `tifxyz` surfaces:
  1. Multi-cue sheet-jump graph cut, fold-over/self-intersection excision, & fringe pruning.
  2. Regularized thin-plate (biharmonic + membrane) sparse inpainting for enclosed interior holes
     (preserving curved scroll tangent-plane continuity across excised scars & holes).
  3. Local-global quasi-isometric ARAP relaxation using exact closed-form 3x2 Stiefel polar
     decomposition per quad with pre-factorized sparse Poisson solves.
  4. Exact vectorized closest-point projection onto the reference 3D papyrus triangle mesh
     at every relaxation step, guaranteeing sub-voxel normal-direction surface fidelity.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import sparse
from scipy.ndimage import binary_dilation, label as ndimage_label
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import cg, splu, spsolve

from scrollmesh_kit.diagnostics import AuditConfig, AuditReport, audit_surface
from scrollmesh_kit.tifxyz_io import TifxyzSurface

EPS = 1e-10


@dataclass
class RepairConfig:
    """Configuration for `repair_surface`."""

    audit_config: AuditConfig = field(default_factory=AuditConfig)

    # Stage 1: Sheet-jump excision & cleanup
    excise_sheet_jumps: bool = True
    excise_foldovers: bool = True
    excise_self_intersections: bool = True
    prune_fringe: bool = True
    keep_largest_component: bool = True

    # Stage 2: Thin-plate / biharmonic hole inpainting
    inpaint_holes: bool = True
    max_hole_pixels: int = 600
    membrane_weight: float = 0.008

    # Stage 3: Surface-projected quasi-isometric ARAP relaxation
    relax_isometry: bool = True
    relax_iterations: int = 15
    interior_proximal_weight: float = 0.02
    boundary_anchor_weight: float = 0.12
    project_to_surface: bool = True
    projection_k_neighbors: int = 2
    convergence_tol_ratio: float = 2e-3
    direct_solver_max_verts: int = 60_000
    kdtree_workers: int = 2


@dataclass
class RepairResult:
    """Outputs and verification telemetry from `repair_surface`."""

    surface: TifxyzSurface
    before_audit: AuditReport
    after_audit: AuditReport
    excised_mask: np.ndarray                 # (H, W) bool: originally valid vertices excised
    inpainted_mask: np.ndarray               # (H, W) bool: hole pixels filled by biharmonic solver
    stats: dict[str, Any]


def _build_4conn_graph(
    valid: np.ndarray,
    cut_h: np.ndarray | None = None,
    cut_v: np.ndarray | None = None,
) -> sparse.csr_matrix:
    """Build 4-connected adjacency matrix over all grid cells `(H*W)` excluding cut edges."""
    H, W = valid.shape
    n = H * W
    rows_list: list[np.ndarray] = []
    cols_list: list[np.ndarray] = []

    if W > 1:
        h_ok = valid[:, :-1] & valid[:, 1:]
        if cut_h is not None:
            h_ok = h_ok & ~cut_h
        hr, hc = np.nonzero(h_ok)
        if hr.size > 0:
            u = hr * W + hc
            v = u + 1
            rows_list.extend([u, v])
            cols_list.extend([v, u])

    if H > 1:
        v_ok = valid[:-1, :] & valid[1:, :]
        if cut_v is not None:
            v_ok = v_ok & ~cut_v
        vr, vc = np.nonzero(v_ok)
        if vr.size > 0:
            u = vr * W + vc
            v = u + W
            rows_list.extend([u, v])
            cols_list.extend([v, u])

    if not rows_list:
        return sparse.csr_matrix((n, n), dtype=np.int8)

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    data = np.ones(rows.size, dtype=np.int8)
    return sparse.csr_matrix((data, (rows, cols)), shape=(n, n))


def _largest_component_mask(
    valid: np.ndarray,
    cut_h: np.ndarray | None = None,
    cut_v: np.ndarray | None = None,
) -> np.ndarray:
    """Return boolean mask of the largest 4-connected valid component (with optional edge cuts)."""
    H, W = valid.shape
    if not np.any(valid):
        return valid.copy()

    graph = _build_4conn_graph(valid, cut_h=cut_h, cut_v=cut_v)
    _, labels = connected_components(graph, directed=False)
    labels_2d = labels.reshape(H, W)
    valid_labels = labels_2d[valid]
    if valid_labels.size == 0:
        return np.zeros_like(valid)

    counts = np.bincount(valid_labels)
    best_label = int(np.argmax(counts))
    return valid & (labels_2d == best_label)


def split_sheet_components(
    surface: TifxyzSurface,
    audit_config: AuditConfig | None = None,
    min_component_vertices: int = 25,
) -> list[TifxyzSurface]:
    """Split a surface across detected sheet-jump seams into separate clean `TifxyzSurface` patches."""
    report = audit_surface(surface, config=audit_config)
    H, W = surface.shape
    graph = _build_4conn_graph(
        surface.valid,
        cut_h=report.h_jump_edges,
        cut_v=report.v_jump_edges,
    )
    _, labels = connected_components(graph, directed=False)
    labels_2d = labels.reshape(H, W)

    valid_labels = labels_2d[surface.valid]
    if valid_labels.size == 0:
        return []

    uniq, counts = np.unique(valid_labels, return_counts=True)
    order = np.argsort(-counts)
    components: list[TifxyzSurface] = []
    for idx in order:
        lbl = int(uniq[idx])
        cnt = int(counts[idx])
        if cnt < min_component_vertices:
            continue
        comp_mask = surface.valid & (labels_2d == lbl)
        comp = surface.copy()
        comp.valid = comp_mask
        comp.meta["split_component_index"] = len(components)
        comp.meta["parent_uuid"] = surface.uuid
        components.append(comp)
    return components


def _prune_fringe_vertices(valid: np.ndarray, max_passes: int = 4) -> np.ndarray:
    """Iteratively remove dangling valid pixels not participating in any valid quad."""
    out = valid.copy()
    H, W = out.shape
    if H < 2 or W < 2:
        return np.zeros_like(out)

    for _ in range(max_passes):
        qmask = out[:-1, :-1] & out[:-1, 1:] & out[1:, :-1] & out[1:, 1:]
        used = np.zeros_like(out)
        used[:-1, :-1] |= qmask
        used[:-1, 1:] |= qmask
        used[1:, :-1] |= qmask
        used[1:, 1:] |= qmask
        if np.array_equal(used, out):
            break
        out = used
    return out


def _inpaint_interior_holes(
    pts: np.ndarray,
    valid: np.ndarray,
    max_hole_pixels: int = 600,
    membrane_weight: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fill enclosed interior holes via regularized thin-plate (biharmonic + membrane) sparse solve."""
    H, W = valid.shape
    out_pts = pts.copy()
    out_valid = valid.copy()
    inpainted = np.zeros((H, W), dtype=bool)

    invalid = ~valid
    if not np.any(invalid):
        return out_pts, out_valid, inpainted

    # 4-connected labeling of invalid regions
    struct = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
    comp_map, n_comp = ndimage_label(invalid, structure=struct)
    if n_comp == 0:
        return out_pts, out_valid, inpainted

    # Identify exterior components touching the outer grid boundary
    border_labels = set(np.unique(comp_map[0, :]).tolist())
    border_labels.update(np.unique(comp_map[-1, :]).tolist())
    border_labels.update(np.unique(comp_map[:, 0]).tolist())
    border_labels.update(np.unique(comp_map[:, -1]).tolist())
    border_labels.discard(0)

    counts = np.bincount(comp_map.ravel())
    hole_mask = np.zeros((H, W), dtype=bool)
    for lbl in range(1, n_comp + 1):
        if lbl in border_labels:
            continue
        if 0 < counts[lbl] <= max_hole_pixels:
            hole_mask |= comp_map == lbl

    if not np.any(hole_mask):
        return out_pts, out_valid, inpainted

    hr, hc = np.nonzero(hole_mask)
    M = int(hr.size)
    hole_id = np.full((H, W), -1, dtype=np.int64)
    hole_id[hr, hc] = np.arange(M, dtype=np.int64)

    filled_domain = valid | hole_mask

    # --- 1. Discrete Laplacian rows (biharmonic thin-plate term) ---
    # Include every center (r, c) whose 5-point stencil lies inside filled_domain AND
    # touches at least one hole pixel (interior + 1-ring boundary for C1 tangent continuity).
    inner_ok = np.zeros((H, W), dtype=bool)
    if H >= 3 and W >= 3:
        st_valid = (
            filled_domain[1:-1, 1:-1]
            & filled_domain[:-2, 1:-1]
            & filled_domain[2:, 1:-1]
            & filled_domain[1:-1, :-2]
            & filled_domain[1:-1, 2:]
        )
        touches_hole = (
            hole_mask[1:-1, 1:-1]
            | hole_mask[:-2, 1:-1]
            | hole_mask[2:, 1:-1]
            | hole_mask[1:-1, :-2]
            | hole_mask[1:-1, 2:]
        )
        inner_ok[1:-1, 1:-1] = st_valid & touches_hole

    sr, sc = np.nonzero(inner_ok)
    n_lap = int(sr.size)

    L_rows: list[np.ndarray] = []
    L_cols: list[np.ndarray] = []
    L_vals: list[np.ndarray] = []
    rhs_lap = np.zeros((n_lap, 3), dtype=np.float64)

    if n_lap > 0:
        row_ids = np.arange(n_lap, dtype=np.int64)
        offsets = [
            (0, 0, -4.0),
            (-1, 0, 1.0),
            (1, 0, 1.0),
            (0, -1, 1.0),
            (0, 1, 1.0),
        ]
        for dr, dc, w in offsets:
            nr = sr + dr
            nc = sc + dc
            hid = hole_id[nr, nc]
            is_h = hid >= 0
            if np.any(is_h):
                L_rows.append(row_ids[is_h])
                L_cols.append(hid[is_h])
                L_vals.append(np.full(int(np.count_nonzero(is_h)), w, dtype=np.float64))
            is_fixed = ~is_h
            if np.any(is_fixed):
                rhs_lap[is_fixed] -= w * pts[nr[is_fixed], nc[is_fixed]]

    if L_rows:
        L_mat = sparse.csr_matrix(
            (np.concatenate(L_vals), (np.concatenate(L_rows), np.concatenate(L_cols))),
            shape=(n_lap, M),
        )
    else:
        L_mat = sparse.csr_matrix((0, M), dtype=np.float64)

    # --- 2. First-order membrane gradient rows (guarantees strict SPD & prevents overshoot) ---
    D_rows: list[np.ndarray] = []
    D_cols: list[np.ndarray] = []
    D_vals: list[np.ndarray] = []
    rhs_mem_list: list[np.ndarray] = []
    edge_row_offset = 0

    for dr, dc in ((0, 1), (1, 0)):
        r_slice = slice(0, H - dr)
        c_slice = slice(0, W - dc)
        r2_slice = slice(dr, H)
        c2_slice = slice(dc, W)
        e_valid = filled_domain[r_slice, c_slice] & filled_domain[r2_slice, c2_slice]
        e_touch = hole_mask[r_slice, c_slice] | hole_mask[r2_slice, c2_slice]
        er, ec = np.nonzero(e_valid & e_touch)
        n_e = int(er.size)
        if n_e == 0:
            continue
        rids = np.arange(edge_row_offset, edge_row_offset + n_e, dtype=np.int64)
        edge_row_offset += n_e
        rhs_e = np.zeros((n_e, 3), dtype=np.float64)

        hid1 = hole_id[er, ec]
        hid2 = hole_id[er + dr, ec + dc]

        h1 = hid1 >= 0
        if np.any(h1):
            D_rows.append(rids[h1])
            D_cols.append(hid1[h1])
            D_vals.append(np.ones(int(np.count_nonzero(h1)), dtype=np.float64))
        if np.any(~h1):
            rhs_e[~h1] -= pts[er[~h1], ec[~h1]]

        h2 = hid2 >= 0
        if np.any(h2):
            D_rows.append(rids[h2])
            D_cols.append(hid2[h2])
            D_vals.append(np.full(int(np.count_nonzero(h2)), -1.0, dtype=np.float64))
        if np.any(~h2):
            rhs_e[~h2] += pts[er[~h2] + dr, ec[~h2] + dc]

        rhs_mem_list.append(rhs_e)

    n_edges = edge_row_offset
    if D_rows:
        D_mat = sparse.csr_matrix(
            (np.concatenate(D_vals), (np.concatenate(D_rows), np.concatenate(D_cols))),
            shape=(n_edges, M),
        )
        rhs_mem = np.vstack(rhs_mem_list)
    else:
        return out_pts, out_valid, inpainted

    w_mem = max(float(membrane_weight), 1e-4)
    A = (L_mat.T @ L_mat) + w_mem * (D_mat.T @ D_mat)
    A = A.tocsc()
    b = (L_mat.T @ rhs_lap) + w_mem * (D_mat.T @ rhs_mem)

    solved = spsolve(A, b)
    if solved.ndim == 1:
        solved = solved.reshape(M, 3)

    if np.all(np.isfinite(solved)):
        out_pts[hr, hc] = solved
        out_valid[hr, hc] = True
        inpainted[hr, hc] = True

    return out_pts, out_valid, inpainted


def _closest_point_on_triangles_batch(
    p: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> np.ndarray:
    """Exact vectorized closest point from `p` to triangles `(a, b, c)` (Ericson algorithm).

    Shapes: `p`, `a`, `b`, `c` all `(..., 3)` float64. Returns closest points `(..., 3)`.
    """
    ab = b - a
    ac = c - a
    ap = p - a

    d1 = np.sum(ab * ap, axis=-1)
    d2 = np.sum(ac * ap, axis=-1)

    bp = p - b
    d3 = np.sum(ab * bp, axis=-1)
    d4 = np.sum(ac * bp, axis=-1)

    cp = p - c
    d5 = np.sum(ab * cp, axis=-1)
    d6 = np.sum(ac * cp, axis=-1)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    # Default interior barycentric region
    denom = va + vb + vc
    safe_denom = np.where(np.abs(denom) > 1e-14, denom, 1.0)
    v_in = vb / safe_denom
    w_in = vc / safe_denom
    out = a + v_in[..., None] * ab + w_in[..., None] * ac

    # Edge BC
    m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    if np.any(m_bc):
        denom_bc = (d4 - d3) + (d5 - d6)
        w_bc = np.where(np.abs(denom_bc) > 1e-14, (d4 - d3) / np.where(np.abs(denom_bc) > 1e-14, denom_bc, 1.0), 0.0)
        q_bc = b + w_bc[..., None] * (c - b)
        out = np.where(m_bc[..., None], q_bc, out)

    # Edge AC
    m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if np.any(m_ac):
        denom_ac = d2 - d6
        w_ac = np.where(np.abs(denom_ac) > 1e-14, d2 / np.where(np.abs(denom_ac) > 1e-14, denom_ac, 1.0), 0.0)
        q_ac = a + w_ac[..., None] * ac
        out = np.where(m_ac[..., None], q_ac, out)

    # Edge AB
    m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if np.any(m_ab):
        denom_ab = d1 - d3
        v_ab = np.where(np.abs(denom_ab) > 1e-14, d1 / np.where(np.abs(denom_ab) > 1e-14, denom_ab, 1.0), 0.0)
        q_ab = a + v_ab[..., None] * ab
        out = np.where(m_ab[..., None], q_ab, out)

    # Vertex regions (highest priority)
    m_c = (d6 >= 0.0) & (d5 <= d6)
    out = np.where(m_c[..., None], c, out)

    m_b = (d3 >= 0.0) & (d4 <= d3)
    out = np.where(m_b[..., None], b, out)

    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    out = np.where(m_a[..., None], a, out)

    return out


class _LocalChartProjector:
    """Wrap-safe UV-tracked local triangle-mesh projector for multi-turn rolled scrolls.

    Unlike unconstrained global 3D k-d tree projection (which can accidentally snap a
    vertex across a 15-20 vx inter-wrap air gap onto an adjacent scroll turn), this
    projector tracks each vertex's local quad cell `(ref_r, ref_c)` on the reference
    surface and projects strictly onto the local `(2*radius+1) x (2*radius+1)` quad
    neighborhood on the SAME papyrus wrap.
    """

    def __init__(self, pts: np.ndarray, valid: np.ndarray, radius: int = 1) -> None:
        H, W = valid.shape
        self.H = H
        self.W = W
        self.qh = max(0, H - 1)
        self.qw = max(0, W - 1)
        self.radius = max(1, int(radius))

        if self.qh == 0 or self.qw == 0:
            self.valid_projector = False
            return

        qmask = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
        self.qmask = qmask
        self.valid_projector = bool(np.any(qmask))
        if not self.valid_projector:
            return

        # Precompute triangle vertices (qh, qw, 2, 3) -> two triangles per quad
        p00 = pts[:-1, :-1].astype(np.float64, copy=True)
        p01 = pts[:-1, 1:].astype(np.float64, copy=True)
        p10 = pts[1:, :-1].astype(np.float64, copy=True)
        p11 = pts[1:, 1:].astype(np.float64, copy=True)

        # Tri 0: (p00, p01, p11), Tri 1: (p00, p11, p10)
        self.tri_a = np.stack([p00, p00], axis=2)  # (qh, qw, 2, 3)
        self.tri_b = np.stack([p01, p11], axis=2)
        self.tri_c = np.stack([p11, p10], axis=2)

        offs = [
            (dr, dc)
            for dr in range(-self.radius, self.radius + 1)
            for dc in range(-self.radius, self.radius + 1)
        ]
        self.off_r = np.array([o[0] for o in offs], dtype=np.int64)
        self.off_c = np.array([o[1] for o in offs], dtype=np.int64)

    def init_cells(self, vr: np.ndarray, vc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Initialize each vertex `(vr, vc)` to a valid incident reference quad cell."""
        n = vr.size
        qr = np.clip(vr, 0, self.qh - 1).astype(np.int64)
        qc = np.clip(vc, 0, self.qw - 1).astype(np.int64)
        if not self.valid_projector or n == 0:
            return qr, qc

        # Check all 4 incident quad positions (r, c), (r-1, c), (r, c-1), (r-1, c-1)
        ok = self.qmask[qr, qc]
        for dr, dc in ((-1, 0), (0, -1), (-1, -1)):
            need = ~ok
            if not np.any(need):
                break
            cand_r = np.clip(vr[need] + dr, 0, self.qh - 1)
            cand_c = np.clip(vc[need] + dc, 0, self.qw - 1)
            cand_ok = self.qmask[cand_r, cand_c]
            idx_need = np.nonzero(need)[0]
            hit = idx_need[cand_ok]
            qr[hit] = cand_r[cand_ok]
            qc[hit] = cand_c[cand_ok]
            ok[hit] = True
        return qr, qc

    def project(
        self,
        query_pts: np.ndarray,
        ref_r: np.ndarray,
        ref_c: np.ndarray,
        chunk_size: int = 8_192,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Project `query_pts` onto local reference chart triangles and update `(ref_r, ref_c)`.

        Returns `(projected_pts, distances, new_ref_r, new_ref_c)`.
        """
        n = query_pts.shape[0]
        if not self.valid_projector or n == 0:
            return query_pts.copy(), np.zeros((n,), dtype=np.float64), ref_r.copy(), ref_c.copy()

        n_cells = int(self.off_r.size)
        proj_out = np.empty_like(query_pts, dtype=np.float64)
        dist_out = np.empty((n,), dtype=np.float64)
        new_r = ref_r.copy()
        new_c = ref_c.copy()

        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            B = end - start
            P = query_pts[start:end]  # (B, 3)

            cand_r = ref_r[start:end, None] + self.off_r[None, :]  # (B, n_cells)
            cand_c = ref_c[start:end, None] + self.off_c[None, :]
            in_bounds = (cand_r >= 0) & (cand_r < self.qh) & (cand_c >= 0) & (cand_c < self.qw)
            sr = np.clip(cand_r, 0, self.qh - 1)
            sc = np.clip(cand_c, 0, self.qw - 1)
            valid_cell = in_bounds & self.qmask[sr, sc]  # (B, n_cells)

            # Gather 2 triangles per candidate quad -> (B, n_cells * 2, 3)
            A = self.tri_a[sr, sc].reshape(B, n_cells * 2, 3)
            Bb = self.tri_b[sr, sc].reshape(B, n_cells * 2, 3)
            C = self.tri_c[sr, sc].reshape(B, n_cells * 2, 3)
            valid_tri = np.repeat(valid_cell, 2, axis=1)  # (B, n_cells * 2)

            P_exp = np.broadcast_to(P[:, None, :], A.shape)
            Q = _closest_point_on_triangles_batch(P_exp, A, Bb, C)
            d2 = np.sum((Q - P_exp) ** 2, axis=-1)
            d2 = np.where(valid_tri, d2, np.inf)

            best_t = np.argmin(d2, axis=1)
            rows = np.arange(B)
            best_d2 = d2[rows, best_t]
            has_proj = np.isfinite(best_d2)

            proj_chunk = np.where(has_proj[:, None], Q[rows, best_t], P)
            proj_out[start:end] = proj_chunk
            dist_out[start:end] = np.where(has_proj, np.sqrt(np.maximum(best_d2, 0.0)), 0.0)

            best_cell = best_t // 2
            new_r[start:end] = np.where(has_proj, sr[rows, best_cell], ref_r[start:end])
            new_c[start:end] = np.where(has_proj, sc[rows, best_cell], ref_c[start:end])

        return proj_out, dist_out, new_r, new_c


def _relax_quasi_isometric(
    pts: np.ndarray,
    valid: np.ndarray,
    scale: tuple[float, float],
    cfg: RepairConfig,
    projector: _LocalChartProjector | None = None,
) -> tuple[np.ndarray, int, np.ndarray, np.ndarray]:
    """Local-global surface-projected ARAP relaxation driving quads toward unit isometry.

    Returns `(relaxed_pts, iters_done, final_ref_r_grid, final_ref_c_grid)`.
    """
    H, W = valid.shape
    ref_r_grid = np.zeros((H, W), dtype=np.int64)
    ref_c_grid = np.zeros((H, W), dtype=np.int64)
    qmask = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    if not np.any(qmask):
        return pts.copy(), 0, ref_r_grid, ref_c_grid

    sy, sx = scale
    step_v = 1.0 / sy
    step_u = 1.0 / sx

    # Active vertices participating in at least one valid quad
    active = np.zeros((H, W), dtype=bool)
    active[:-1, :-1] |= qmask
    active[:-1, 1:] |= qmask
    active[1:, :-1] |= qmask
    active[1:, 1:] |= qmask

    ar, ac = np.nonzero(active)
    N = int(ar.size)
    if N < 4:
        return pts.copy(), 0, ref_r_grid, ref_c_grid

    vid = np.full((H, W), -1, dtype=np.int64)
    vid[ar, ac] = np.arange(N, dtype=np.int64)

    # Identify outer boundary vertices (those lacking all 4 incident valid quads)
    q_inc = np.zeros((H, W), dtype=np.int32)
    q_inc[:-1, :-1] += qmask
    q_inc[:-1, 1:] += qmask
    q_inc[1:, :-1] += qmask
    q_inc[1:, 1:] += qmask
    is_boundary = (q_inc[ar, ac] < 4)

    # Build constant edge incidence for edges belonging to at least one valid quad
    h_quad_cnt = np.zeros((H, W - 1), dtype=np.int32)
    h_quad_cnt[:-1, :] += qmask
    h_quad_cnt[1:, :] += qmask
    h_active = h_quad_cnt > 0
    hr, hc = np.nonzero(h_active)
    hu = vid[hr, hc]
    hv = vid[hr, hc + 1]
    hw = h_quad_cnt[hr, hc].astype(np.float64)

    v_quad_cnt = np.zeros((H - 1, W), dtype=np.int32)
    v_quad_cnt[:, :-1] += qmask
    v_quad_cnt[:, 1:] += qmask
    v_active = v_quad_cnt > 0
    vr, vc = np.nonzero(v_active)
    vu = vid[vr, vc]
    vv = vid[vr + 1, vc]
    vw = v_quad_cnt[vr, vc].astype(np.float64)

    # Assemble constant sparse Laplacian L = B^T W B
    e_u = np.concatenate([hu, vu])
    e_v = np.concatenate([hv, vv])
    e_w = np.concatenate([hw, vw])

    rows = np.concatenate([e_u, e_v, e_u, e_v])
    cols = np.concatenate([e_u, e_v, e_v, e_u])
    vals = np.concatenate([e_w, e_w, -e_w, -e_w])
    L_mat = sparse.coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsc()

    mu_vec = np.where(is_boundary, cfg.boundary_anchor_weight, cfg.interior_proximal_weight)
    A_mat = (L_mat + sparse.diags(mu_vec, format="csc")).tocsc()

    use_direct = N <= cfg.direct_solver_max_verts
    lu_solver = splu(A_mat) if use_direct else None

    cur_pts = pts.copy()
    init_v = cur_pts[ar, ac].copy()
    tol_vox = cfg.convergence_tol_ratio * min(step_u, step_v)
    iters_done = 0

    ref_r, ref_c = (
        projector.init_cells(ar, ac)
        if (projector is not None and projector.valid_projector)
        else (np.zeros(N, dtype=np.int64), np.zeros(N, dtype=np.int64))
    )

    for _it in range(max(1, int(cfg.relax_iterations))):
        iters_done += 1
        # --- Local step: exact closed-form 3x2 Stiefel polar projection per valid quad ---
        p00 = cur_pts[:-1, :-1]
        p01 = cur_pts[:-1, 1:]
        p10 = cur_pts[1:, :-1]
        p11 = cur_pts[1:, 1:]

        eu = 0.5 * ((p01 - p00) + (p11 - p10))
        ev = 0.5 * ((p10 - p00) + (p11 - p01))

        ju = sx * eu
        jv = sy * ev

        E = np.sum(ju * ju, axis=-1)
        F = np.sum(ju * jv, axis=-1)
        G = np.sum(jv * jv, axis=-1)

        det_sq = np.maximum(E * G - F * F, EPS)
        delta = np.sqrt(det_sq)
        s = np.sqrt(np.maximum(E + G + 2.0 * delta, EPS))
        inv_s_delta = 1.0 / np.maximum(s * delta, EPS)

        # Exact orthonormal frame R = J S^{-1/2} = [ru, rv]
        ru = inv_s_delta[..., None] * ((G + delta)[..., None] * ju - F[..., None] * jv)
        rv = inv_s_delta[..., None] * (-F[..., None] * ju + (E + delta)[..., None] * jv)

        tu = np.where(qmask[..., None], step_u * ru, 0.0)
        tv = np.where(qmask[..., None], step_v * rv, 0.0)

        # Accumulate edge targets (already weighted by incident quad count!)
        th_sum = np.zeros((H, W - 1, 3), dtype=np.float64)
        th_sum[:-1, :] += tu
        th_sum[1:, :] += tu
        th_edge = th_sum[hr, hc]  # equals hw * avg_tu

        tv_sum = np.zeros((H - 1, W, 3), dtype=np.float64)
        tv_sum[:, :-1] += tv
        tv_sum[:, 1:] += tv
        tv_edge = tv_sum[vr, vc]  # equals vw * avg_tv

        # --- Global step: assemble RHS for (L + diag(mu)) X = rhs ---
        # For edge (i -> j) with target t_ij = x_j - x_i:
        # d/dx_i ||x_j - x_i - t||^2 = 2 (x_i - x_j + t) => RHS[i] -= t, RHS[j] += t
        rhs = np.zeros((N, 3), dtype=np.float64)
        np.add.at(rhs, hu, -th_edge)
        np.add.at(rhs, hv, th_edge)
        np.add.at(rhs, vu, -tv_edge)
        np.add.at(rhs, vv, tv_edge)

        prev_v = cur_pts[ar, ac]
        anchor_v = np.where(is_boundary[:, None], init_v, prev_v)
        rhs += mu_vec[:, None] * anchor_v

        if use_direct and lu_solver is not None:
            new_v = lu_solver.solve(rhs)
        else:
            new_v = np.empty_like(prev_v)
            for dim in range(3):
                sol, _ = cg(A_mat, rhs[:, dim], x0=prev_v[:, dim], rtol=1e-5, maxiter=250)
                new_v[:, dim] = sol

        # --- Wrap-Safe Local Chart Surface Projection Step ---
        if cfg.project_to_surface and projector is not None and projector.valid_projector:
            new_v, _, ref_r, ref_c = projector.project(new_v, ref_r, ref_c)

        disp = np.linalg.norm(new_v - prev_v, axis=-1)
        mean_disp = float(np.mean(disp))
        cur_pts[ar, ac] = new_v

        if mean_disp < tol_vox:
            break

    ref_r_grid[ar, ac] = ref_r
    ref_c_grid[ar, ac] = ref_c
    return cur_pts, iters_done, ref_r_grid, ref_c_grid


def repair_surface(
    surface: TifxyzSurface,
    config: RepairConfig | None = None,
) -> RepairResult:
    """Repair a VC3D `tifxyz` surface: excise jumps/folds, inpaint holes, and relax isometry."""
    t0 = time.perf_counter()
    cfg = config or RepairConfig()

    before_audit = audit_surface(surface, config=cfg.audit_config)
    H, W = surface.shape
    pts = surface.points.copy()
    orig_valid = surface.valid.copy()
    valid = orig_valid.copy()

    # --- Stage 1: Sheet-Jump Graph Cut, Fold-Over Excision & Fringe Pruning ---
    if cfg.excise_sheet_jumps and cfg.keep_largest_component:
        valid = _largest_component_mask(
            valid,
            cut_h=before_audit.h_jump_edges,
            cut_v=before_audit.v_jump_edges,
        )

    fold_excised_seed = np.zeros((H, W), dtype=bool)
    if cfg.excise_self_intersections and before_audit.collision_pairs.size > 0:
        # Only excise self-intersection pairs where BOTH colliding vertices survived Stage 1a
        # (prevents a wrong-wrap blister that collided with an adjacent turn from punching a hole
        # in the intact neighboring turn after the blister itself has already been excised!)
        orig_vr, orig_vc = np.nonzero(orig_valid)
        p_i = before_audit.collision_pairs[:, 0]
        p_j = before_audit.collision_pairs[:, 1]
        r1, c1 = orig_vr[p_i], orig_vc[p_i]
        r2, c2 = orig_vr[p_j], orig_vc[p_j]
        both_alive = valid[r1, c1] & valid[r2, c2]
        if np.any(both_alive):
            fold_excised_seed[r1[both_alive], c1[both_alive]] = True
            fold_excised_seed[r2[both_alive], c2[both_alive]] = True
            valid[r1[both_alive], c1[both_alive]] = False
            valid[r2[both_alive], c2[both_alive]] = False

    def _excise_flips_on_current(cur_pts: np.ndarray, cur_valid: np.ndarray, rep: AuditReport) -> tuple[np.ndarray, np.ndarray]:
        v_out = cur_valid.copy()
        removed = np.zeros((H, W), dtype=bool)
        bt = rep.bowtie_quads
        if np.any(bt):
            for dr, dc in ((0, 0), (0, 1), (1, 0), (1, 1)):
                removed[dr : H - 1 + dr, dc : W - 1 + dc] |= bt
            v_out &= ~removed

        fq = rep.flipped_quads
        if np.any(fq):
            flip_cnt = np.zeros((H, W), dtype=np.int32)
            flip_cnt[:-1, :-1] += fq
            flip_cnt[:-1, 1:] += fq
            flip_cnt[1:, :-1] += fq
            flip_cnt[1:, 1:] += fq

            q_cnt = np.zeros((H, W), dtype=np.int32)
            qm = rep.valid_quads
            q_cnt[:-1, :-1] += qm
            q_cnt[:-1, 1:] += qm
            q_cnt[1:, :-1] += qm
            q_cnt[1:, 1:] += qm

            bad_fold_v = (flip_cnt >= 2) | ((flip_cnt >= 1) & (2 * flip_cnt >= q_cnt))
            removed |= bad_fold_v & v_out
            v_out &= ~bad_fold_v

            rem_q = fq & v_out[:-1, :-1] & v_out[:-1, 1:] & v_out[1:, :-1] & v_out[1:, 1:]
            if np.any(rem_q):
                rr, cc = np.nonzero(rem_q)
                for r, c in zip(rr.tolist(), cc.tolist()):
                    v_out[r, c] = False
                    removed[r, c] = True
        return v_out, removed

    if cfg.excise_foldovers and np.any(before_audit.flipped_quads):
        valid, flip_removed = _excise_flips_on_current(pts, valid, before_audit)
        fold_excised_seed |= flip_removed

    # Dilate fold-over / self-intersection scars by 1 pixel so biharmonic inpainting anchors
    # strictly on undistorted papyrus instead of tilted fold-crease shoulders.
    if np.any(fold_excised_seed):
        shoulder = binary_dilation(fold_excised_seed, iterations=1)
        valid &= ~shoulder

    if cfg.prune_fringe:
        valid = _prune_fringe_vertices(valid)

    if cfg.keep_largest_component and np.any(valid):
        valid = _largest_component_mask(valid)
        if cfg.prune_fringe:
            valid = _prune_fringe_vertices(valid)

    # Secondary cleanup check: if excising a fold-over exposed distorted crease shoulders,
    # remove those residual shoulder flips cleanly before hole inpainting!
    if cfg.excise_foldovers and np.any(before_audit.flipped_quads) and np.any(valid):
        mid_surf = TifxyzSurface(
            pts[..., 0].astype(np.float32),
            pts[..., 1].astype(np.float32),
            pts[..., 2].astype(np.float32),
            valid,
            surface.scale,
            surface.uuid,
        )
        mid_rep = audit_surface(mid_surf, config=cfg.audit_config)
        if mid_rep.summary["flipped_quads"] > 0 or mid_rep.summary["sheet_jump_edges"] > 0:
            if cfg.excise_sheet_jumps and cfg.keep_largest_component and mid_rep.summary["sheet_jump_edges"] > 0:
                valid = _largest_component_mask(valid, cut_h=mid_rep.h_jump_edges, cut_v=mid_rep.v_jump_edges)
            if mid_rep.summary["flipped_quads"] > 0:
                # Excise all corners of remaining crease-shoulder flipped quads cleanly
                fq2 = mid_rep.flipped_quads
                valid[:-1, :-1] &= ~fq2
                valid[:-1, 1:] &= ~fq2
                valid[1:, :-1] &= ~fq2
                valid[1:, 1:] &= ~fq2
            if cfg.prune_fringe:
                valid = _prune_fringe_vertices(valid)
            if cfg.keep_largest_component and np.any(valid):
                valid = _largest_component_mask(valid)
                if cfg.prune_fringe:
                    valid = _prune_fringe_vertices(valid)

    excised_mask = orig_valid & ~valid
    clean_orig_valid = valid.copy()

    # Build wrap-safe local chart projector on clean original intact surface (for fidelity metric)
    orig_ref_projector = _LocalChartProjector(pts, clean_orig_valid, radius=1)

    # --- Stage 2: Curvature-Preserving Biharmonic Hole Inpainting ---
    inpainted_mask = np.zeros((H, W), dtype=bool)
    if cfg.inpaint_holes and np.any(valid):
        pts, valid, inpainted_mask = _inpaint_interior_holes(
            pts,
            valid,
            max_hole_pixels=cfg.max_hole_pixels,
            membrane_weight=cfg.membrane_weight,
        )

    # Build wrap-safe projection surface including smooth inpainted holes so relaxation stays on manifold
    relax_projector = (
        _LocalChartProjector(pts, valid, radius=1)
        if (cfg.relax_isometry and cfg.project_to_surface)
        else None
    )

    # --- Stage 3: Surface-Projected Quasi-Isometric ARAP Relaxation ---
    relax_iters = 0
    final_ref_r = np.zeros((H, W), dtype=np.int64)
    final_ref_c = np.zeros((H, W), dtype=np.int64)
    if cfg.relax_isometry and np.any(valid):
        pts, relax_iters, final_ref_r, final_ref_c = _relax_quasi_isometric(
            pts,
            valid,
            surface.scale,
            cfg,
            projector=relax_projector,
        )

    # Compute 3D surface fidelity against the intact original papyrus mesh over vertices
    # projecting onto intact original quads (excluding rim vertices that glided onto inpainted holes)
    drift_rmse = 0.0
    drift_p95 = 0.0
    drift_max = 0.0
    if orig_ref_projector.valid_projector and np.any(clean_orig_valid):
        cr, cc = np.nonzero(clean_orig_valid)
        check_pts = pts[cr, cc]
        if cfg.relax_isometry and cfg.project_to_surface and relax_iters > 0:
            cur_r = np.clip(final_ref_r[cr, cc], 0, max(0, H - 2))
            cur_c = np.clip(final_ref_c[cr, cc], 0, max(0, W - 2))
            over_orig = orig_ref_projector.qmask[cur_r, cur_c]
            check_pts = check_pts[over_orig]
            cur_r = cur_r[over_orig]
            cur_c = cur_c[over_orig]
        else:
            cur_r, cur_c = orig_ref_projector.init_cells(cr, cc)
        if check_pts.shape[0] > 0:
            _, dists, _, _ = orig_ref_projector.project(check_pts, cur_r, cur_c)
            if dists.size > 0:
                drift_rmse = float(np.sqrt(np.mean(dists**2)))
                drift_p95 = float(np.percentile(dists, 95.0))
                drift_max = float(np.max(dists))

    repaired_meta = dict(surface.meta)
    repaired_meta["repaired_by"] = "scrollmesh-kit"
    repaired_surface = TifxyzSurface(
        x=pts[..., 0].astype(np.float32),
        y=pts[..., 1].astype(np.float32),
        z=pts[..., 2].astype(np.float32),
        valid=valid,
        scale=surface.scale,
        uuid=surface.uuid,
        meta=repaired_meta,
    )

    after_audit = audit_surface(repaired_surface, config=cfg.audit_config)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    stats: dict[str, Any] = {
        "elapsed_ms": round(elapsed_ms, 2),
        "vertices_per_sec": round(repaired_surface.valid_count / max(elapsed_ms / 1000.0, 1e-6), 1),
        "excised_vertices": int(np.count_nonzero(excised_mask)),
        "inpainted_vertices": int(np.count_nonzero(inpainted_mask)),
        "relax_iterations": int(relax_iters),
        "surface_drift_rmse_vx": round(drift_rmse, 5),
        "surface_drift_p95_vx": round(drift_p95, 5),
        "surface_drift_max_vx": round(drift_max, 5),
        "before_health_score": before_audit.summary["health_score"],
        "after_health_score": after_audit.summary["health_score"],
        "before_sheet_jump_edges": before_audit.summary["sheet_jump_edges"],
        "after_sheet_jump_edges": after_audit.summary["sheet_jump_edges"],
        "before_flipped_quads": before_audit.summary["flipped_quads"],
        "after_flipped_quads": after_audit.summary["flipped_quads"],
        "before_self_intersection_vertices": before_audit.summary["self_intersection_vertices"],
        "after_self_intersection_vertices": after_audit.summary["self_intersection_vertices"],
        "before_iso_stretch_median": round(before_audit.summary["isometric_stretch"]["median"], 4),
        "after_iso_stretch_median": round(after_audit.summary["isometric_stretch"]["median"], 4),
        "before_iso_stretch_p95": round(before_audit.summary["isometric_stretch"]["p95"], 4),
        "after_iso_stretch_p95": round(after_audit.summary["isometric_stretch"]["p95"], 4),
        "before_sym_dirichlet_p95": round(before_audit.summary["symmetric_dirichlet"]["p95"], 4),
        "after_sym_dirichlet_p95": round(after_audit.summary["symmetric_dirichlet"]["p95"], 4),
    }

    return RepairResult(
        surface=repaired_surface,
        before_audit=before_audit,
        after_audit=after_audit,
        excised_mask=excised_mask,
        inpainted_mask=inpainted_mask,
        stats=stats,
    )
