"""Standalone runner for the Herculaneum rolled-papyrus benchmark suite.

Usage:
    python benchmarks/papyrus_bench.py --out-dir benchmarks/results
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scrollmesh_kit.benchmark import run_benchmark_suite


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Herculaneum rolled-papyrus benchmark suite.")
    parser.add_argument("--out-dir", default=str(ROOT / "benchmarks" / "results"))
    parser.add_argument("--seed", type=int, default=202612)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--no-samples", action="store_true")
    args = parser.parse_args()

    summary = run_benchmark_suite(
        out_dir=args.out_dir,
        save_figures=not args.no_plots,
        save_sample_tifxyz=not args.no_samples,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
