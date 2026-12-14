"""Publication-grade diagnostic visualizations for VC3D `tifxyz` papyrus surfaces."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Headless CPU-only rendering
import matplotlib.pyplot as plt
import numpy as np

from scrollmesh_kit.diagnostics import AuditReport
from scrollmesh_kit.repair import RepairResult


def _styled_ax(ax: plt.Axes, title: str) -> None:
    ax.set_title(title, fontsize=10.5, fontweight="bold", color="#111827", pad=7)
    ax.set_xlabel("u (grid col)", fontsize=8.5, color="#374151")
    ax.set_ylabel("v (grid row)", fontsize=8.5, color="#374151")
    ax.tick_params(labelsize=8, colors="#374151")


def save_audit_figure(
    report: AuditReport,
    out_path: str | Path,
    *,
    title: str | None = None,
    dpi: int = 160,
) -> Path:
    """Save a 2x2 diagnostic panel: isometric stretch, anomalies overlay, shear, fiber coherence."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.5), facecolor="white")
    fig.suptitle(
        title or f"scrollmesh-kit Audit — Health {report.summary['health_score']:.1f}/100",
        fontsize=13,
        fontweight="bold",
        color="#0f172a",
        y=0.98,
    )

    # Panel 1: Isometric Stretch Heatmap
    ax = axes[0, 0]
    iso = np.where(report.valid_quads, report.isometric_stretch, np.nan)
    cmap_iso = plt.get_cmap("magma").with_extremes(bad="#e5e7eb")
    vmax = float(min(3.5, max(1.5, report.summary["isometric_stretch"]["p99"])))
    im1 = ax.imshow(iso, cmap=cmap_iso, vmin=1.0, vmax=vmax, interpolation="nearest")
    cbar1 = fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.04)
    cbar1.set_label(r"$\max(\sigma_1, 1/\sigma_2)$", fontsize=8.5)
    _styled_ax(
        ax,
        f"Isometric Stretch (med={report.summary['isometric_stretch']['median']:.3f}, "
        f"p95={report.summary['isometric_stretch']['p95']:.3f})",
    )

    # Panel 2: Sheet-Jump / Fold-Over / Self-Intersection Overlay
    ax = axes[0, 1]
    qh, qw = report.valid_quads.shape
    rgb = np.full((qh, qw, 3), 0.90, dtype=np.float32)  # invalid background
    rgb[report.valid_quads] = np.array([0.86, 0.93, 0.96], dtype=np.float32)  # healthy sheet

    # Highlight jump-touching quads in vivid crimson, flipped quads in amber, self-intersections in purple
    jump_q = np.zeros((qh, qw), dtype=bool)
    if qh > 0 and qw > 0:
        jv = report.sheet_jump_vertices
        jump_q = jv[:-1, :-1] | jv[:-1, 1:] | jv[1:, :-1] | jv[1:, 1:]
        si = report.self_intersect_vertices
        si_q = si[:-1, :-1] | si[:-1, 1:] | si[1:, :-1] | si[1:, 1:]
    else:
        si_q = np.zeros((qh, qw), dtype=bool)

    rgb[report.flipped_quads] = np.array([0.96, 0.62, 0.04], dtype=np.float32)   # amber
    rgb[si_q & report.valid_quads] = np.array([0.58, 0.20, 0.92], dtype=np.float32)  # purple
    rgb[jump_q & report.valid_quads] = np.array([0.86, 0.15, 0.15], dtype=np.float32)  # red

    ax.imshow(rgb, interpolation="nearest")
    _styled_ax(
        ax,
        f"Anomalies: Jumps={report.summary['sheet_jump_edges']}e, "
        f"Flips={report.summary['flipped_quads']}q, "
        f"SelfX={report.summary['self_intersection_vertices']}v",
    )
    from matplotlib.patches import Patch

    legend_elems = [
        Patch(facecolor=(0.86, 0.93, 0.96), edgecolor="#64748b", label="Healthy papyrus"),
        Patch(facecolor=(0.86, 0.15, 0.15), label="Sheet jump"),
        Patch(facecolor=(0.96, 0.62, 0.04), label="Fold-over / normal flip"),
        Patch(facecolor=(0.58, 0.20, 0.92), label="3D self-intersection"),
    ]
    ax.legend(handles=legend_elems, loc="lower right", fontsize=7.5, framealpha=0.92)

    # Panel 3: Angular Shear (deg from 90 deg)
    ax = axes[1, 0]
    shear = np.where(report.valid_quads, report.shear_deg, np.nan)
    cmap_sh = plt.get_cmap("viridis").with_extremes(bad="#e5e7eb")
    im3 = ax.imshow(shear, cmap=cmap_sh, vmin=0.0, vmax=max(15.0, min(45.0, report.summary["shear_deg"]["p99"])), interpolation="nearest")
    cbar3 = fig.colorbar(im3, ax=ax, fraction=0.046, pad=0.04)
    cbar3.set_label("|angle - 90°| (deg)", fontsize=8.5)
    _styled_ax(ax, f"Angular Shear (p95={report.summary['shear_deg']['p95']:.2f}°)")

    # Panel 4: Fiber-Orientation Coherence
    ax = axes[1, 1]
    coh = np.where(report.valid_quads, report.fiber_coherence, np.nan)
    cmap_c = plt.get_cmap("cividis").with_extremes(bad="#e5e7eb")
    im4 = ax.imshow(coh, cmap=cmap_c, vmin=0.5, vmax=1.0, interpolation="nearest")
    cbar4 = fig.colorbar(im4, ax=ax, fraction=0.046, pad=0.04)
    cbar4.set_label("Coherence [0, 1]", fontsize=8.5)
    _styled_ax(ax, f"Tangent / Fiber Coherence (med={report.summary['fiber_coherence']['median']:.4f})")

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return out


def save_before_after_figure(
    result: RepairResult,
    out_path: str | Path,
    *,
    title: str | None = None,
    dpi: int = 160,
) -> Path:
    """Save a publication-grade 1x3 Before vs After comparison (stretch maps + distortion histogram)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    b = result.before_audit
    a = result.after_audit
    st = result.stats

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), facecolor="white")
    fig.suptitle(
        title
        or (
            f"scrollmesh-kit Before vs After Repair — Health {st['before_health_score']:.1f} -> "
            f"{st['after_health_score']:.1f} | Drift RMSE {st['surface_drift_rmse_vx']:.3f} vx"
        ),
        fontsize=12.5,
        fontweight="bold",
        color="#0f172a",
        y=0.98,
    )

    cmap = plt.get_cmap("magma").with_extremes(bad="#e5e7eb")
    vmax = float(min(3.5, max(1.6, b.summary["isometric_stretch"]["p95"] * 1.2)))

    # 1. Before Isometric Stretch + Jump Overlay
    ax = axes[0]
    iso_b = np.where(b.valid_quads, b.isometric_stretch, np.nan)
    im0 = ax.imshow(iso_b, cmap=cmap, vmin=1.0, vmax=vmax, interpolation="nearest")
    jr, jc = np.nonzero(b.sheet_jump_vertices)
    if jr.size > 0:
        ax.scatter(jc, jr, s=2.2, c="#22d3ee", alpha=0.85, linewidths=0, label="Detected jumps")
        ax.legend(loc="lower right", fontsize=7.5, framealpha=0.9)
    fig.colorbar(im0, ax=ax, fraction=0.046, pad=0.04)
    _styled_ax(
        ax,
        f"BEFORE: Stretch p95={st['before_iso_stretch_p95']:.3f}\n"
        f"Jumps={st['before_sheet_jump_edges']}e, Flips={st['before_flipped_quads']}q",
    )

    # 2. After Isometric Stretch
    ax = axes[1]
    iso_a = np.where(a.valid_quads, a.isometric_stretch, np.nan)
    im1 = ax.imshow(iso_a, cmap=cmap, vmin=1.0, vmax=vmax, interpolation="nearest")
    fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.04)
    _styled_ax(
        ax,
        f"AFTER: Stretch p95={st['after_iso_stretch_p95']:.3f}\n"
        f"Jumps={st['after_sheet_jump_edges']}e, Flips={st['after_flipped_quads']}q",
    )

    # 3. Distortion Histogram Comparison
    ax = axes[2]
    vb = b.isometric_stretch[b.valid_quads]
    va = a.isometric_stretch[a.valid_quads]
    vb = np.clip(vb[np.isfinite(vb)], 1.0, 3.0)
    va = np.clip(va[np.isfinite(va)], 1.0, 3.0)
    bins = np.linspace(1.0, 2.5, 45)
    ax.hist(vb, bins=bins, alpha=0.55, color="#dc2626", density=True, label="Before repair")
    ax.hist(va, bins=bins, alpha=0.70, color="#0284c7", density=True, label="After scrollmesh-kit")
    ax.axvline(1.0, color="#16a34a", linestyle="--", linewidth=1.3, label="Exact isometry (1.0)")
    ax.set_title("Isometric Stretch Distribution", fontsize=10.5, fontweight="bold", color="#111827", pad=7)
    ax.set_xlabel(r"$\max(\sigma_1, 1/\sigma_2)$ (lower is better)", fontsize=8.5, color="#374151")
    ax.set_ylabel("Density", fontsize=8.5, color="#374151")
    ax.grid(alpha=0.25, linestyle=":")
    ax.legend(fontsize=8, framealpha=0.92)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return out
