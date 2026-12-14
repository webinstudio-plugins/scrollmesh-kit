# `scrollmesh-kit` — TifxyzGuard & Isometric Unwrap Repair Kit for Vesuvius Challenge VC3D Surfaces

**Fast, 100% CPU-only, MIT-licensed geometric audit, cross-wrap sheet-jump repair, and wrap-safe quasi-isometric relaxation for Volume Cartographer 3D (`VC3D`) `tifxyz` papyrus surfaces.**

Built by **WebinStudio** (`MIT` License) for the Vesuvius Challenge open-source segmentation, flattening, and ink-detection community (`ScrollPrize/villa` / `VC3D` / `ScrollFiesta` / `lasagna` / `flatboi`).

---

## Why `scrollmesh-kit`?

Automated Herculaneum scroll segmentation pipelines (`ScrollFiesta`, `lasagna`, fiber-tracking, winding fields, and VC3D auto-grow) now produce thousands of `tifxyz` surface patches per scroll. Between **3D segmentation** and **2D flattening / ink detection**, four recurring geometric failure modes silently corrupt flattened papyrus renders or stall downstream SLIM/ARAP flatteners:

1. **Cross-wrap sheet jumps (sheet-switching):** Adjacent compressed wraps in Scroll 1 (`PHerc. Paris 4`) and Scroll 4 (`PHerc. 1667`) are separated by only **12–25 voxels** (`~95–200 μm` at `7.91 μm/vx`) — often *smaller* than a single `20`-voxel `tifxyz` grid step (`scale = [0.05, 0.05]`). Naive edge-length thresholds miss subtle cross-wrap jumps, while unconstrained 3D nearest-neighbor mesh projection snaps relaxed vertices onto the *wrong* adjacent wrap.
2. **Local papyrus pleats / fold-overs & 3D self-intersections:** Crushed creases invert quad normals ($\mathbf{n}_i \cdot \mathbf{n}_j < 0$) and double layers back onto themselves.
3. **Severe non-isometric UV stretch & shear:** Tangential grid drift warps Greek character aspect ratios and degrades ink-detection CNN accuracy.
4. **Missing interior holes & ragged 1-pixel fringe spikes:** Plain planar/harmonic hole fills pull curved scroll layers flat across the chord (up to `>10 vx` off-sheet drift!).

`scrollmesh-kit` solves all four in **pure Python (`numpy`, `scipy`, `tifffile`, `matplotlib`)** with **zero GPU/CUDA requirements**, `< 200 MB` RAM, and byte-exact `VC3D` `tifxyz` round-trip compatibility.

![Before vs After Combined Herculaneum Stress Test](benchmarks/results/combined_herculaneum_stress_before_after.png)

---

## Key Technical Innovations

1. **Exact VC3D `tifxyz` Format Compatibility (`scrollmesh_kit/tifxyz_io.py`):**
   - Reads and writes official `ScrollPrize/villa` directories: 2D `float32` `x.tif`, `y.tif`, `z.tif` (LZW/Deflate/uncompressed), optional `uint8` `mask.tif` (`255`/`0`), and complete `meta.json` (`format="tifxyz"`, `type="seg"`, `uuid`, `scale=[scale_y, scale_x]`, `bbox`, `area_vx2`, `area_cm2`, `voxelsize_um`).
   - Writes standard VC3D `(-1.0, -1.0, -1.0)` invalid sentinels while safely parsing legacy `(0, 0, 0)`, `NaN`/`Inf`, missing/corrupt `scale` metadata (automatic median-step scale fallback), and `mask.tif`.
   - Includes a built-in Wavefront `.obj` exporter (`v`, `vt`, `vn`, triangulated faces) matching `vc_tifxyz2obj` conventions.
2. **Multi-Cue Differential-Geometry & Sheet-Jump Audit (`scrollmesh_kit/diagnostics.py`):**
   - Computes exact scale-normalized first fundamental form $(E, F, G)$ and **closed-form 2×2 Jacobian SVD** $(\sigma_1, \sigma_2)$ across all quads -> isometric stretch $\max(\sigma_1, 1/\sigma_2)$, conformal distortion $\sigma_1/\sigma_2$, SLIM Symmetric Dirichlet energy $\frac{1}{2}(\sigma_1^2 + \sigma_1^{-2} + \sigma_2^2 + \sigma_2^{-2})$, area ratio, angular shear, discrete curvature proxy, and fiber-orientation coherence.
   - **Out-of-Plane Normal-Jump Detector:** Compares each edge displacement $\mathbf{d}$ against the robust `5×5` neighborhood median normal $\bar{\mathbf{n}}$ (uncontaminated right across a parallel-wrap seam!), catching subtle `12–25 vx` cross-wrap jumps with **1.000 F1** while producing **0 false positives** on heavily stretched smooth UV warps.
   - **Detour-Verified `cKDTree` Self-Intersection Detector:** Distinguishes true 3D fold-overs/wrap collisions ($\text{dist}_{3D} \ll \text{path}_{\text{grid}}$) from monotone tangential compression.
3. **Wrap-Safe Surface-Projected Quasi-Isometric Repair (`scrollmesh_kit/repair.py`):**
   - **Graph-Cut Sheet-Jump Excision & Multi-Wrap Splitting (`split_sheet_components`):** Cuts jump seams cleanly to either isolate the dominant wrap or export *every* clean wrap as its own `tifxyz` patch.
   - **Curvature-Preserving Biharmonic Thin-Plate Hole Inpainting:** Solves regularized $\min \|L \mathbf{p}\|^2 + \lambda_{\text{mem}} \|D \mathbf{p}\|^2$ with C1 boundary-rim tangents (`membrane_weight=0.008`), cutting curved-scroll hole error by `>15×` compared to flat harmonic fills.
   - **Closed-Form Stiefel Polar ARAP + UV-Tracked Local Chart Triangle Projection:** Computes exact 3×2 orthonormal Procrustes frames $R_q = J_q S^{-1/2}$ in 6 vectorized NumPy ops per iteration, solves a pre-factorized sparse Poisson system (`splu` / `cg`), and projects every vertex strictly onto its **tracked local `(3×3)` reference quad chart** — making cross-wrap snapping **mathematically impossible** on multi-turn rolled scrolls while keeping 3D manifold error sub-voxel!

---

## Quantitative Benchmark Results (Herculaneum Multi-Wrap Spiral Suite)

Evaluated on a physically realistic squashed Archimedean spiral matching Scroll 1 / Scroll 4 scans (`7.91 μm/vx`, `scale = [0.05, 0.05]`, `step = 20 vx`, inner radius `280 vx`, inter-wrap spacing `18 vx`, ellipticity `[1.08, 0.93]`) on **2 CPU threads (`CUDA_VISIBLE_DEVICES=""`)**, peak RSS RAM **`190.95 MB`**:

| Benchmark Scenario | Grid (`H×W`) | Sheet-Jump Det. `P / R / F1` | Jump Elim. | Flip Elim. | Self-X Elim. | Iso Stretch Med (`B → A`) | Iso Stretch p95 (`B → A`) | SymDir p95 (`B → A`) | Surface Drift RMSE | Analytic Spiral RMSE | Health (`B → A`) | CPU Wall (2T) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cross_wrap_blister` | 120×160 (19.2k) | **1.000 / 1.000 / 1.000** | **100%** (142→0) | **100%** (10→0) | **100%** (826→0) | 1.018 → 1.015 | 1.028 → 1.028 | 2.002 → 2.002 | **0.000 vx** | **0.083 vx** (`0.65 μm`) | 85.6 → **100.0** | `1.06 s` |
| `half_sheet_wrap_switch` | 120×160 (19.2k) | **1.000 / 1.000 / 1.000** | **100%** (162→0) | **100%** (0→0) | **100%** (0→0) | 1.024 → 1.015 | 1.080 → **1.028** | 2.012 → 2.002 | **0.000 vx** | **0.021 vx** (`0.17 μm`) | 94.4 → **100.0** | `0.81 s` |
| `local_foldover_selfx` | 120×160 (19.2k) | 0 GT (fold edges cut) | **100%** (11→0) | **100%** (49→0) | **100%** (56→0) | 1.017 → 1.015 | 1.028 → 1.028 | 2.002 → 2.002 | **0.000 vx** | **0.511 vx** (`4.04 μm`) | 98.3 → **100.0** | `1.09 s` |
| `severe_uv_distortion` | 120×160 (19.2k) | **0 FP** (smooth stretch) | **100%** (0→0) | **100%** (0→0) | **100%** (0→0) | 1.336 → **1.050** | 1.833 → **1.118** | 2.938 → **2.025** | **0.000 vx** | **0.158 vx** (`1.25 μm`) | 84.3 → **98.7** | `3.04 s` |
| `combined_herculaneum_stress` | 160×200 (32.0k) | **1.000 / 1.000 / 1.000** | **100%** (96→0) | **100%** (74→0) | **100%** (422→0) | 1.293 → **1.074** | 1.655 → **1.161** | 2.657 → **2.045** | **0.000 vx** | **0.178 vx** (`1.41 μm`) | 82.1 → **97.8** | `5.25 s` |

- On `half_sheet_wrap_switch`, `scrollmesh split` recovered **both wraps cleanly** (`12,924` and `6,276` vertices, `0` internal jumps).
- Full reproducible telemetry JSON: [`benchmarks/results/benchmark_results.json`](benchmarks/results/benchmark_results.json).

### Additional Diagnostic Views

| Severe UV Distortion Relaxation | Half-Sheet Cross-Wrap Switch Excision |
|---|---|
| ![Severe UV Distortion](benchmarks/results/severe_uv_distortion_before_after.png) | ![Half-Sheet Wrap Switch](benchmarks/results/half_sheet_wrap_switch_before_after.png) |

---

## Installation

```bash
# Lightweight CPU-only install (no PyTorch / CUDA / C++ compiler needed)
pip install -e ".[lzw,dev]"
```

Requires Python `>=3.10`, `numpy`, `scipy`, `tifffile`, `matplotlib` (plus optional `imagecodecs` for LZW TIFF compression; gracefully falls back to stdlib `zlib` compression if omitted).

---

## Quickstart CLI (`scrollmesh`)

```bash
# 1. Audit a VC3D tifxyz segment (emits JSON telemetry + 2x2 diagnostic PNG)
scrollmesh audit path/to/segment_tifxyz --json-out audit.json --plot audit.png

# 2. Repair sheet jumps, fold-overs, holes, and UV stretch -> VC3D-ready tifxyz + OBJ + comparison plot
scrollmesh repair path/to/segment_tifxyz path/to/repaired_tifxyz \
  --relax-iters 20 \
  --obj-out repaired.obj \
  --plot before_after.png \
  --json-out repair_stats.json

# 3. Split a merged multi-wrap segment into clean separate tifxyz patches (one per wrap)
scrollmesh split path/to/merged_tifxyz path/to/split_sheets/ --min-vertices 100

# 4. Generate a full diagnostic report bundle (repaired tifxyz + audit PNGs + report.json)
scrollmesh report path/to/segment_tifxyz path/to/report_bundle/

# 5. Export any tifxyz directory to Wavefront OBJ for Blender / MeshLab / VC3D inspection
scrollmesh export-obj path/to/segment_tifxyz output.obj

# 6. Reproduce the Herculaneum rolled-papyrus benchmark suite
scrollmesh benchmark --out-dir benchmarks/results
```

---

## Python API & VC3D Pipeline Integration

```python
from scrollmesh_kit import (
    RepairConfig,
    audit_surface,
    read_tifxyz,
    repair_surface,
    split_sheet_components,
    write_tifxyz,
)

# Load any VC3D / ScrollFiesta / lasagna tifxyz directory
surf = read_tifxyz("segments/20261201_patch_042")

# Fast pre-flight triage across thousands of patches
audit = audit_surface(surf)
print("Health:", audit.summary["health_score"], "Jumps:", audit.summary["sheet_jump_edges"])

# Repair topology + relax UV distortion with zero cross-wrap snapping
res = repair_surface(surf, RepairConfig(relax_iterations=20))
print("Drift RMSE (vx):", res.stats["surface_drift_rmse_vx"])
print("Stretch p95:", res.stats["before_iso_stretch_p95"], "->", res.stats["after_iso_stretch_p95"])

# Drop-in VC3D round-trip output (ready for vc_render_tifxyz / flatboi / ink models)
write_tifxyz(res.surface, "segments_clean/20261201_patch_042")

# Or split a 50/50 multi-wrap merge into clean individual wrap patches
for idx, wrap_surf in enumerate(split_sheet_components(surf, min_component_vertices=100)):
    write_tifxyz(wrap_surf, f"segments_split/patch_042_wrap_{idx:02d}")
```

---

## Running Verification Tests

```bash
pytest -v
# 19 passed in ~6.6s (zero warnings, 100% CPU-only)
```

---

## License & Attribution

Released under the **MIT License** (`LICENSE`).  
Copyright © 2026 **WebinStudio**.
