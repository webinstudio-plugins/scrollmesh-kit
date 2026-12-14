# Build & Verification Report — `scrollmesh-kit` (Vesuvius Challenge Monthly Progress Prize, Dec 2026)

- **Build Date:** 2026-12-14
- **Author / Publisher:** WebinStudio (`웹인스튜디오`, `145-65-00656`)
- **License:** MIT (`LICENSE`)
- **Workspace Root:** `C:\Users\user\Desktop\work\수익실행_202612\vesuvius-monthly-20k`
- **Execution Mode:** 100% Native Antigravity, CPU-Only (`CUDA_VISIBLE_DEVICES=""`), 2 CPU threads (`OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`)

---

## 1. Official VC3D `tifxyz` Format Compatibility Verification

Verified against `ScrollPrize/villa` (`QuadSurface.cpp`, `vcr::tifxyz`, `grow_track_graph.py`, `render_ink.py`):

| Spec Dimension | Official VC3D Convention | `scrollmesh-kit` Implementation | Verification |
|---|---|---|---|
| Channel files | `x.tif`, `y.tif`, `z.tif` (`float32`, 2D `(H, W)`) | Exact 2D `float32` LZW/Deflate/None TIFFs | Tested (`test_tifxyz_io.py`) |
| Invalid sentinel | `(-1.0, -1.0, -1.0)` (plus optional `mask.tif` `uint8`, legacy `(0,0,0)` / `NaN`) | Writes exact `(-1.0, -1.0, -1.0)` + optional `mask.tif` (`255`/`0`); reads all conventions safely | Tested (`test_tifxyz_io.py`) |
| `meta.json` schema | `format="tifxyz"`, `type="seg"`, `uuid`, `scale=[sy, sx]`, `bbox=[[min],[max]]`, `area_vx2`, `area_cm2` | Exact schema preserved & updated; auto-estimates `scale` fallback if missing/invalid | Tested (`test_tifxyz_io.py`) |
| Voxel scale & area | `7.91 μm/vx` (Scroll 1 / Scroll 4), `scale = 1.0 / step_vx` | Diagonal-invariant quad area (`area_vx2`, `area_cm2`) exact to `1e-6` | Tested (`test_tifxyz_io.py`) |
| Mesh interchange | `vc_tifxyz2obj` Wavefront OBJ | `export_obj()` writes `v`, `vt`, `vn`, triangulated valid-quad faces | Tested (`test_tifxyz_io.py`, `test_cli_and_plots.py`) |

---

## 2. Quantitative Benchmark Receipts (`benchmarks/results/benchmark_results.json`)

- **Command:** `scrollmesh benchmark --out-dir benchmarks/results` (`seed=202612`, CPU-Only, 2 threads)
- **Peak Process RSS RAM:** **`190.95 MB`** (Limit: `< 1,800 MB` -> **89.4% headroom**)
- **Physical Model:** Squashed Archimedean multi-wrap Herculaneum spiral (`voxelsize=7.91 μm`, `scale=[0.05, 0.05]`, `step=20 vx`, `r0=280 vx`, `wrap_gap=18 vx`, `ellipticity=[1.08, 0.93]`)

| Scenario | Grid | Jump Det. `P/R/F1` | Jump Elim | Flip Elim | SelfX Elim | Iso Med (`B→A`) | Iso p95 (`B→A`) | SymDir p95 (`B→A`) | Drift RMSE (vx) | Analytic RMSE (vx) | Health (`B→A`) | Wall (ms) | Throughput (v/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cross_wrap_blister` | 120×160 | 1.000/1.000/1.000 | 100.0% | 100.0% | 100.0% | 1.0176 → 1.0154 | 1.0280 → 1.0279 | 2.0015 → 2.0015 | 0.0000 | 0.0828 | 85.57 → 100.00 | 1058.4 | 18,139.9 |
| `half_sheet_wrap_switch` | 120×160 | 1.000/1.000/1.000 | 100.0% | 100.0% | 100.0% | 1.0237 → 1.0151 | 1.0803 → 1.0278 | 2.0120 → 2.0015 | 0.0000 | 0.0212 | 94.39 → 100.00 | 809.7 | 15,960.7 |
| `local_foldover_selfx` | 120×160 | 0 GT (11 fold cut) | 100.0% | 100.0% | 100.0% | 1.0174 → 1.0150 | 1.0275 → 1.0280 | 2.0015 → 2.0015 | 0.0000 | 0.5111 | 98.26 → 100.00 | 1093.8 | 17,553.0 |
| `severe_uv_distortion` | 120×160 | 0 FP (smooth) | 100.0% | 100.0% | 100.0% | 1.3358 → 1.0496 | 1.8334 → 1.1175 | 2.9382 → 2.0252 | 0.0000 | 0.1575 | 84.33 → 98.65 | 3037.8 | 6,320.4 |
| `combined_herculaneum_stress` | 160×200 | 1.000/1.000/1.000 | 100.0% | 100.0% | 100.0% | 1.2926 → 1.0737 | 1.6552 → 1.1614 | 2.6574 → 2.0452 | 0.0000 | 0.1779 | 82.10 → 97.77 | 5246.7 | 5,962.7 |

- `half_sheet_wrap_switch` split recovery: `2` clean components recovered (`12,924` and `6,276` vertices).

---

## 3. Pytest Verification Receipt

- **Command:** `.venv\Scripts\pytest.exe -v`
- **Result:** **`19 passed in 6.58s`** (0 failed, 0 skipped, 0 warnings)
  - `tests/test_tifxyz_io.py`: 7 passed (LZW/zlib/none round-trips, VC3D metadata, exact area, invalid/missing `scale` fallback, legacy sentinels/NaN, Wavefront OBJ export)
  - `tests/test_diagnostics.py`: 6 passed (analytic isometric plane, exact affine Jacobian SVD, rolled cylinder curvature, spiral sheet-jump F1, smooth UV stretch 0 FP, fold-over & self-intersection)
  - `tests/test_repair.py`: 5 passed (blister repair + analytic RMSE, 2-wrap split recovery, 100% fold-over elimination, wrap-safe ARAP stretch reduction & sub-voxel fidelity, biharmonic hole inpainting + fringe pruning)
  - `tests/test_cli_and_plots.py`: 1 passed (end-to-end `audit`, `repair`, `split`, `export-obj`, `report` CLI + PNG/OBJ/JSON/tifxyz verification)

---

## 4. Deliverables Manifest

- Package source:
  - `scrollmesh_kit/__init__.py`
  - `scrollmesh_kit/tifxyz_io.py`
  - `scrollmesh_kit/diagnostics.py`
  - `scrollmesh_kit/repair.py`
  - `scrollmesh_kit/plotting.py`
  - `scrollmesh_kit/benchmark.py`
  - `scrollmesh_kit/cli.py`
- Benchmarks & generated outputs:
  - `benchmarks/papyrus_bench.py`
  - `benchmarks/results/benchmark_results.json`
  - `benchmarks/results/combined_herculaneum_stress_audit_before.png`
  - `benchmarks/results/combined_herculaneum_stress_before_after.png`
  - `benchmarks/results/cross_wrap_blister_audit_before.png`
  - `benchmarks/results/cross_wrap_blister_before_after.png`
  - `benchmarks/results/half_sheet_wrap_switch_audit_before.png`
  - `benchmarks/results/half_sheet_wrap_switch_before_after.png`
  - `benchmarks/results/severe_uv_distortion_audit_before.png`
  - `benchmarks/results/severe_uv_distortion_before_after.png`
  - `benchmarks/results/sample_corrupted_tifxyz/` (VC3D `tifxyz` directory)
  - `benchmarks/results/sample_repaired_tifxyz/` (VC3D `tifxyz` directory)
- Tests:
  - `tests/test_tifxyz_io.py`
  - `tests/test_diagnostics.py`
  - `tests/test_repair.py`
  - `tests/test_cli_and_plots.py`
- Release & submission documents:
  - `pyproject.toml`, `LICENSE` (MIT, WebinStudio), `.gitignore`, `README.md`
  - `COMPETITION_INTEL.md`, `SUBMISSION_PACKET_DEC2026.md`, `BUILD_REPORT.md`

---

## 5. Firewall & Attribution Audit

- **Attribution check:** Verified zero occurrences of forbidden non-WebinStudio entity strings across all files in `vesuvius-monthly-20k/` (see automated grep check below).
- **Privacy & collision firewall:** Zero sibling directories touched; zero external git pushes or PRs executed.
