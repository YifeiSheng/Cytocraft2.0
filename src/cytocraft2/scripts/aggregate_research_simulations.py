#!/usr/bin/env python3
"""Aggregate research simulation task outputs and evaluate gates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from cytocraft2.analysis.research_simulation import aggregate_task_outputs


def build_parser():
    p = argparse.ArgumentParser(
        description="Aggregate Cytocraft 2.0 research simulation benchmark tasks",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--manifest", default="results/simulation_benchmark_research/task_manifest.csv")
    p.add_argument("--out_dir", default="results/simulation_benchmark_research")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    manifest = pd.read_csv(args.manifest, keep_default_na=False)
    result = aggregate_task_outputs(manifest, out_dir)
    result["per_run"].to_csv(out_dir / "research_simulation_per_run_metrics.csv", index=False)
    result["summary"].to_csv(out_dir / "research_simulation_summary.csv", index=False)
    result["missing"].to_csv(out_dir / "research_simulation_missing_tasks.csv", index=False)
    (out_dir / "research_simulation_gate_summary.json").write_text(
        json.dumps(result["gate_summary"], indent=2) + "\n"
    )
    print(
        "Aggregated "
        f"{len(result['per_run'])} completed tasks; "
        f"{len(result['missing'])} missing tasks; "
        f"overall_pass={result['gate_summary']['overall_pass']}"
    )


if __name__ == "__main__":
    main()
