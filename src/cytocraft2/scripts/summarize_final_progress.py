#!/usr/bin/env python3
"""Summarize progress of a Cytocraft 2.0 NSCLC workflow directory."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from cytocraft2.scripts.run_nsclc_translocation import (
    _fit_complete,
    _prepared_complete,
    _score_complete,
)


def build_parser():
    p = argparse.ArgumentParser(
        description="Summarize per-sample progress for a Cytocraft 2.0 NSCLC run",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--run_dir", required=True)
    p.add_argument("--out_csv", default=None)
    p.add_argument("--out_json", default=None)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    summary = summarize_run(Path(args.run_dir))
    if args.out_csv:
        out_csv = Path(args.out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        summary["samples"].to_csv(out_csv, index=False)
    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary["run"], indent=2, sort_keys=True))
    if not args.out_csv and not args.out_json:
        print(summary["samples"].to_string(index=False))
        print(json.dumps(summary["run"], indent=2, sort_keys=True))


def summarize_run(run_dir: Path):
    manifest_path = run_dir / "run_manifest.json"
    manifest = _read_json(manifest_path) or {}
    samples = manifest.get("samples") or _discover_sample_dirs(run_dir)
    rows = [_summarize_sample(run_dir, sample) for sample in samples]
    table = pd.DataFrame(rows)

    run_summary = {
        "run_dir": str(run_dir),
        "manifest_exists": manifest_path.exists(),
        "workflow_status": manifest.get("status"),
        "is_pilot": manifest.get("is_pilot"),
        "n_samples": len(samples),
        "prepared_samples": int(table["prepared_complete"].sum()) if not table.empty else 0,
        "fit_complete_samples": int(table["fit_complete"].sum()) if not table.empty else 0,
        "scored_samples": int(table["score_complete"].sum()) if not table.empty else 0,
        "aggregate_markers_exists": _nonempty(run_dir / "nsclc_translocation_markers_aggregated.csv"),
        "egfr_summary_exists": _nonempty(run_dir / "egfr_positive_control_summary.json"),
        "fixed_parameters": manifest.get("fixed_parameters", {}),
    }
    return {"run": run_summary, "samples": table}


def _summarize_sample(run_dir: Path, sample: str):
    prep_dir = run_dir / sample / "prepared"
    fit_dir = run_dir / sample / "pipeline" / "fit"
    score_path = run_dir / sample / "translocation_markers.csv"
    gem_path = prep_dir / f"{sample}.epithelial_vs_tumor.gem.tsv"
    stages_path = prep_dir / f"{sample}.epithelial_vs_tumor.stages.csv"
    diagnostics_path = fit_dir / "diagnostics.csv"
    return {
        "sample": sample,
        "prepared_complete": _prepared_complete(gem_path, stages_path),
        "fit_complete": _fit_complete(fit_dir),
        "score_complete": _score_complete(score_path),
        "prepared_rows": _prepared_rows(prep_dir / f"{sample}.epithelial_vs_tumor.manifest.csv"),
        "fit_diagnostics_exists": _nonempty(diagnostics_path),
        "score_path": str(score_path),
    }


def _prepared_rows(path: Path):
    if not path.exists():
        return 0
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return 0
    return int(df["rows"].sum()) if "rows" in df.columns else 0


def _discover_sample_dirs(run_dir: Path):
    return sorted(path.name for path in run_dir.iterdir() if path.is_dir())


def _nonempty(path: Path):
    return path.exists() and path.stat().st_size > 0


def _read_json(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return None


if __name__ == "__main__":
    main()
