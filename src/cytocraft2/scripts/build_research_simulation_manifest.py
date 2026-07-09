#!/usr/bin/env python3
"""Build the research-grade Cytocraft 2.0 simulation benchmark manifest."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from cytocraft2.analysis.research_simulation import RESEARCH_METHODS, build_research_manifest


def build_parser():
    p = argparse.ArgumentParser(
        description="Create one-task-per-condition/method/seed benchmark manifest",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--out", default="results/simulation_benchmark_research/task_manifest.csv")
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--methods", nargs="+", default=RESEARCH_METHODS)
    p.add_argument("--quick", action="store_true", help="Write a tiny manifest for tests/debugging")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = build_research_manifest(
        seeds_per_condition=args.seeds,
        methods=args.methods,
        quick=args.quick,
    )
    manifest.to_csv(out, index=False)
    meta = {
        "seeds_per_condition": args.seeds,
        "methods": args.methods,
        "quick": bool(args.quick),
        "n_tasks": int(len(manifest)),
        "n_conditions": int(manifest[["benchmark_module", "condition_id", "seed"]].drop_duplicates().shape[0]),
        "task_granularity": "one row per benchmark_module/condition/method/seed",
    }
    (out.parent / "manifest_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Wrote {len(manifest)} tasks to {out}")


if __name__ == "__main__":
    main()
