#!/usr/bin/env python3
"""Validate research-grade Cytocraft 2.0 outputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from pandas.errors import EmptyDataError

from cytocraft2.analysis.research_simulation import RESEARCH_METHODS


REQUIRED_CONTROL_FILES = [
    "final_marker_table.csv",
    "egfr_positive_control_summary.json",
    "negative_control_probe_summary.csv",
    "label_permutation_null_summary.csv",
    "leave_one_sample_out_marker_stability.csv",
    "leave_one_sample_out_egfr_summary.csv",
    "parameter_sensitivity_summary.csv",
    "egfr_blinded_marker_ranking.csv",
    "final_marker_interpretation_table.csv",
    "nsclc_research_controls_manifest.json",
]

REQUIRED_MANUSCRIPT_FILES = [
    "main_text.md",
    "supplementary_materials.md",
]


def build_parser():
    p = argparse.ArgumentParser(
        description="Validate research-grade Cytocraft 2.0 benchmark, controls and manuscript outputs",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--simulation_dir", default="results/simulation_benchmark_research")
    p.add_argument("--controls_dir", default="results/NSCLC/research_controls")
    p.add_argument("--manuscript_dir", default="manuscript/cytocraft2_research")
    p.add_argument("--method_log", default="METHOD_MODIFICATION_LOG.md")
    p.add_argument("--out", default="results/research_validation_status.json")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    result = validate_research_outputs(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"overall_pass={result['overall_pass']} wrote {out}")
    if not result["overall_pass"]:
        raise SystemExit(1)


def validate_research_outputs(args) -> dict:
    checks = []
    simulation_dir = Path(args.simulation_dir)
    controls_dir = Path(args.controls_dir)
    manuscript_dir = Path(args.manuscript_dir)
    checks.extend(_simulation_checks(simulation_dir))
    checks.extend(_control_checks(controls_dir))
    checks.extend(_manuscript_checks(manuscript_dir))
    method_log = Path(args.method_log)
    checks.append({
        "name": "method_log_updated",
        "passed": method_log.exists() and method_log.stat().st_size > 0,
        "detail": str(method_log),
    })
    return {
        "overall_pass": bool(all(check["passed"] for check in checks)),
        "checks": checks,
    }


def _simulation_checks(simulation_dir: Path) -> list[dict]:
    checks = []
    manifest_path = simulation_dir / "task_manifest.csv"
    summary_path = simulation_dir / "research_simulation_summary.csv"
    per_run_path = simulation_dir / "research_simulation_per_run_metrics.csv"
    gates_path = simulation_dir / "research_simulation_gate_summary.json"
    missing_path = simulation_dir / "research_simulation_missing_tasks.csv"
    for path in [manifest_path, summary_path, per_run_path, gates_path, missing_path]:
        checks.append(_file_check(path.name, path))
    if not manifest_path.exists():
        return checks
    manifest = pd.read_csv(manifest_path, keep_default_na=False)
    seed_counts = manifest.groupby(
        ["benchmark_module", "condition_id", "method"], dropna=False
    )["seed"].nunique()
    checks.append({
        "name": "simulation_manifest_min_10_seeds",
        "passed": len(seed_counts) > 0 and bool((seed_counts >= 10).all()),
        "detail": f"minimum={int(seed_counts.min()) if len(seed_counts) else 0}",
    })
    checks.append({
        "name": "simulation_manifest_all_methods",
        "passed": set(RESEARCH_METHODS).issubset(set(manifest["method"])),
        "detail": ",".join(sorted(set(manifest["method"]))),
    })
    checks.append({
        "name": "simulation_manifest_all_modules",
        "passed": {"reconstruction_robustness", "scale_grid", "translocation_detection"}.issubset(set(manifest["benchmark_module"])),
        "detail": ",".join(sorted(set(manifest["benchmark_module"]))),
    })
    if summary_path.exists():
        summary = pd.read_csv(summary_path)
        checks.append({
            "name": "benchmark_confidence_intervals_present",
            "passed": any(col.endswith("_ci_low") for col in summary.columns) and any(col.endswith("_ci_high") for col in summary.columns),
            "detail": "CI columns required in research_simulation_summary.csv",
        })
    if gates_path.exists():
        gates = json.loads(gates_path.read_text())
        checks.append({
            "name": "simulation_gates_pass",
            "passed": bool(gates.get("overall_pass")),
            "detail": str(gates.get("overall_pass")),
        })
    if missing_path.exists():
        try:
            missing = pd.read_csv(missing_path)
        except EmptyDataError:
            missing = pd.DataFrame()
        checks.append({
            "name": "all_simulation_tasks_complete",
            "passed": missing.empty,
            "detail": f"missing={len(missing)}",
        })
    return checks


def _control_checks(controls_dir: Path) -> list[dict]:
    checks = [_file_check(name, controls_dir / name) for name in REQUIRED_CONTROL_FILES]
    for name in [
        "negative_control_probe_summary.csv",
        "label_permutation_null_summary.csv",
    ]:
        path = controls_dir / name
        if path.exists():
            table = pd.read_csv(path)
            checks.append({
                "name": f"{name}_complete",
                "passed": "status" not in table.columns or not (table["status"].astype(str) == "pending").any(),
                "detail": f"rows={len(table)}",
            })
    return checks


def _manuscript_checks(manuscript_dir: Path) -> list[dict]:
    checks = [_file_check(name, manuscript_dir / name) for name in REQUIRED_MANUSCRIPT_FILES]
    for name in REQUIRED_MANUSCRIPT_FILES:
        path = manuscript_dir / name
        if path.exists():
            checks.append({
                "name": f"{name}_substantive",
                "passed": path.stat().st_size > 1000,
                "detail": f"bytes={path.stat().st_size}",
            })
    return checks


def _file_check(name: str, path: Path) -> dict:
    return {
        "name": f"{name}_present",
        "passed": path.exists() and path.stat().st_size > 0,
        "detail": str(path),
    }


if __name__ == "__main__":
    main()
