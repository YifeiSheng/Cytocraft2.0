#!/usr/bin/env python3
"""Run one research simulation task from a manifest."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from cytocraft2.analysis.research_simulation import run_manifest_task, write_task_output


def build_parser():
    p = argparse.ArgumentParser(
        description="Run one Cytocraft 2.0 research simulation manifest row",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--manifest", default="results/simulation_benchmark_research/task_manifest.csv")
    p.add_argument("--task_id", type=int, default=None)
    p.add_argument("--task_index", type=int, default=None,
                   help="Zero-based row index in the manifest; useful for requeue manifests")
    p.add_argument("--out_dir", default="results/simulation_benchmark_research")
    p.add_argument("--resume", action="store_true")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.task_id is None and args.task_index is None:
        raise SystemExit("Either --task_id or --task_index is required")
    manifest = pd.read_csv(args.manifest, keep_default_na=False)
    if args.task_index is not None:
        if args.task_index < 0 or args.task_index >= len(manifest):
            raise SystemExit(f"task_index {args.task_index} outside manifest with {len(manifest)} rows")
        rows = manifest.iloc[[args.task_index]]
    else:
        rows = manifest.loc[manifest["task_id"] == args.task_id]
    if rows.empty:
        raise SystemExit(f"task_id {args.task_id} not found in {args.manifest}")
    out_dir = Path(args.out_dir)
    original_task_id = int(rows.iloc[0]["task_id"])
    metrics_path = out_dir / "tasks" / f"task_{original_task_id:06d}" / "metrics.csv"
    if args.resume and metrics_path.exists():
        print(f"Task {original_task_id} already complete: {metrics_path}")
        return
    metrics = run_manifest_task(rows.iloc[0])
    path = write_task_output(metrics, out_dir)
    (path.parent / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str) + "\n")
    print(f"Wrote task metrics: {path}")


if __name__ == "__main__":
    main()
