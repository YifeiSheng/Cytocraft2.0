#!/usr/bin/env python3
"""Validate Cytocraft 2.0 final-run artifacts against pre-specified gates."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


def build_parser():
    p = argparse.ArgumentParser(
        description="Validate Cytocraft 2.0 simulation, NSCLC, and report outputs",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--run_dir", required=True,
                   help="NSCLC translocation workflow output directory")
    p.add_argument("--report_dir", required=True,
                   help="NSCLC report directory produced by make_nsclc_report.py")
    p.add_argument("--simulation_metrics",
                   default="results/simulation_benchmark/simulation_benchmark_metrics.csv")
    p.add_argument("--manifest", default=None,
                   help="Optional NSCLC input manifest CSV")
    p.add_argument("--manuscript_dir", default=None,
                   help="Optional manuscript package directory to validate")
    p.add_argument("--out", required=True,
                   help="JSON validation report path")
    p.add_argument("--control_gene", default="EGFR")
    p.add_argument("--qvalue_threshold", type=float, default=0.05)
    p.add_argument("--min_distance_correlation", type=float, default=0.95)
    p.add_argument("--max_relative_distance_error", type=float, default=0.10)
    p.add_argument("--min_n_perm", type=int, default=1000)
    p.add_argument("--min_n_starts", type=int, default=5)
    p.add_argument("--min_additional_markers", type=int, default=1)
    p.add_argument("--allow_pilot", action="store_true",
                   help="Allow max_cells_per_stage runs to pass final-run checks")
    p.add_argument("--require_figures", action="store_true",
                   help="Require report figure artifacts in addition to report tables")
    p.add_argument("--strict", action="store_true",
                   help="Exit with code 1 if any required check fails")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    report = validate_outputs(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True))
    if args.strict and not report["overall_pass"]:
        return 1
    return 0


def validate_outputs(args):
    checks = []
    run_dir = Path(args.run_dir)
    report_dir = Path(args.report_dir)

    manifest_json = _read_json(run_dir / "run_manifest.json")
    checks.extend(_check_run_manifest(args, manifest_json, run_dir))
    samples = manifest_json.get("samples", []) if manifest_json else []
    checks.extend(_check_per_sample_tables(run_dir, samples))
    checks.extend(_check_aggregated_markers(args, run_dir))
    checks.extend(_check_egfr(args, run_dir))
    checks.extend(_check_simulation(args))
    checks.extend(_check_report(report_dir))
    if getattr(args, "require_figures", False):
        checks.extend(_check_figures(report_dir))
    manuscript_dir = getattr(args, "manuscript_dir", None)
    if manuscript_dir:
        checks.extend(_check_manuscript(Path(manuscript_dir)))
    if args.manifest:
        checks.extend(_check_input_manifest(Path(args.manifest)))

    return {
        "overall_pass": all(item["passed"] for item in checks),
        "checks": checks,
    }


def _check_run_manifest(args, manifest, run_dir: Path):
    path = run_dir / "run_manifest.json"
    if manifest is None:
        return [_fail("run_manifest_exists", f"Missing {path}")]

    params = manifest.get("fixed_parameters", {})
    flags = manifest.get("execution_flags", {})
    samples = manifest.get("samples", [])
    checks = [
        _check("run_manifest_exists", True, str(path)),
        _check("workflow_complete", manifest.get("status") == "complete",
               f"status={manifest.get('status')}"),
        _check("sample_list_nonempty", len(samples) > 0,
               f"samples={len(samples)}"),
        _check("not_pilot_run", args.allow_pilot or not manifest.get("is_pilot", True),
               f"is_pilot={manifest.get('is_pilot')}"),
        _check("control_gene_preregistered", params.get("control_gene") == args.control_gene,
               f"control_gene={params.get('control_gene')}"),
        _check("qvalue_threshold_fixed", float(params.get("qvalue_threshold", -1)) == args.qvalue_threshold,
               f"qvalue_threshold={params.get('qvalue_threshold')}"),
        _check("permutation_count_final", int(params.get("n_perm", 0)) >= args.min_n_perm,
               f"n_perm={params.get('n_perm')}"),
        _check("multistart_count_final", int(params.get("n_starts", 0)) >= args.min_n_starts,
               f"n_starts={params.get('n_starts')}"),
        _check("not_prepare_only", not flags.get("prepare_only", False),
               f"prepare_only={flags.get('prepare_only')}"),
    ]
    return checks


def _check_per_sample_tables(run_dir: Path, samples):
    checks = []
    for sample in samples:
        path = run_dir / sample / "translocation_markers.csv"
        ok = path.exists() and path.stat().st_size > 0
        checks.append(_check(f"per_sample_marker_table:{sample}", ok, str(path)))
    return checks


def _check_aggregated_markers(args, run_dir: Path):
    path = run_dir / "nsclc_translocation_markers_aggregated.csv"
    if not path.exists():
        return [_fail("aggregated_marker_table_exists", f"Missing {path}")]
    markers = pd.read_csv(path)
    required = {"gene", "significant_samples", "best_qvalue", "dominant_direction"}
    has_cols = required.issubset(markers.columns)
    checks = [_check("aggregated_marker_table_schema", has_cols, str(path))]
    if not has_cols:
        return checks

    sig = markers[
        (markers["gene"] != args.control_gene)
        & (markers["significant_samples"] > 0)
        & (markers["best_qvalue"] < args.qvalue_threshold)
    ]
    checks.append(_check(
        "additional_non_control_markers",
        len(sig) >= args.min_additional_markers,
        f"additional_markers={len(sig)}",
    ))
    return checks


def _check_egfr(args, run_dir: Path):
    path = run_dir / "egfr_positive_control_summary.json"
    egfr = _read_json(path)
    if egfr is None:
        return [_fail("egfr_summary_exists", f"Missing {path}")]
    return [
        _check("egfr_summary_exists", True, str(path)),
        _check("egfr_recovered", bool(egfr.get("recovered")),
               f"recovered={egfr.get('recovered')}"),
        _check("egfr_majority_direction", bool(egfr.get("majority_consistent")),
               f"majority_consistent={egfr.get('majority_consistent')}"),
        _check("egfr_significant_samples",
               int(egfr.get("significant_samples", 0)) > 0,
               f"significant_samples={egfr.get('significant_samples')}"),
    ]


def _check_simulation(args):
    path = Path(args.simulation_metrics)
    if not path.exists():
        return [_fail("simulation_metrics_exist", f"Missing {path}")]
    sim = pd.read_csv(path)
    has_cols = {"distance_correlation", "relative_distance_error"}.issubset(sim.columns)
    checks = [_check("simulation_metrics_schema", has_cols, str(path))]
    if not has_cols or sim.empty:
        checks.append(_fail("simulation_metrics_nonempty", f"rows={len(sim)}"))
        return checks
    checks.extend([
        _check("simulation_distance_recovery",
               float(sim["distance_correlation"].min()) >= args.min_distance_correlation,
               f"min_distance_correlation={sim['distance_correlation'].min():.4f}"),
        _check("simulation_relative_error",
               float(sim["relative_distance_error"].max()) <= args.max_relative_distance_error,
               f"max_relative_distance_error={sim['relative_distance_error'].max():.4f}"),
    ])
    return checks


def _check_report(report_dir: Path):
    required = [
        report_dir / "nsclc_report_summary.md",
        report_dir / "tables" / "table_top_translocation_markers.csv",
        report_dir / "tables" / "table_egfr_positive_control.csv",
        report_dir / "tables" / "table_simulation_benchmark_metrics.csv",
    ]
    return [
        _check(f"report_artifact:{path.name}", path.exists() and path.stat().st_size > 0, str(path))
        for path in required
    ]


def _check_figures(report_dir: Path):
    figs_dir = report_dir / "figures"
    stems = [
        "figure_nsclc_input_cells",
        "figure_simulation_benchmark",
        "figure_top_translocation_markers",
    ]
    checks = []
    for stem in stems:
        candidates = [figs_dir / f"{stem}.png", figs_dir / f"{stem}.svg"]
        ok = any(path.exists() and path.stat().st_size > 0 for path in candidates)
        evidence = " or ".join(str(path) for path in candidates)
        checks.append(_check(f"figure_artifact:{stem}", ok, evidence))
    return checks


def _check_manuscript(manuscript_dir: Path):
    required = [
        manuscript_dir / "main_text.md",
        manuscript_dir / "supplementary_text.md",
        manuscript_dir / "artifact_index.md",
    ]
    return [
        _check(f"manuscript_artifact:{path.name}", path.exists() and path.stat().st_size > 0, str(path))
        for path in required
    ]


def _check_input_manifest(path: Path):
    if not path.exists():
        return [_fail("input_manifest_exists", f"Missing {path}")]
    try:
        manifest = pd.read_csv(path)
    except (pd.errors.ParserError, UnicodeDecodeError, OSError, ValueError) as exc:
        return [
            _check("input_manifest_exists", True, str(path)),
            _fail("input_manifest_readable", f"{type(exc).__name__}: {exc}"),
        ]
    required = {"sample", "stage", "cells", "control_gene_rows"}
    has_cols = required.issubset(manifest.columns)
    checks = [_check("input_manifest_schema", has_cols, str(path))]
    if has_cols:
        stage_counts = manifest.pivot_table(
            index="sample", columns="stage", values="cells", aggfunc="sum", fill_value=0
        )
        evaluable = int(((stage_counts.get(0, 0) > 0) & (stage_counts.get(1, 0) > 0)).sum())
        control = int((manifest.groupby("sample")["control_gene_rows"].sum() > 0).sum())
        checks.extend([
            _check("input_manifest_evaluable_samples", evaluable > 0,
                   f"evaluable_samples={evaluable}"),
            _check("input_manifest_control_gene_detected", control > 0,
                   f"control_gene_samples={control}"),
        ])
    return checks


def _read_json(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return None


def _check(name, passed, evidence):
    return {"name": name, "passed": bool(passed), "evidence": evidence}


def _fail(name, evidence):
    return _check(name, False, evidence)


if __name__ == "__main__":
    sys.exit(main())
