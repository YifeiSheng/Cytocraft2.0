#!/usr/bin/env python3
"""Write a compact Markdown dashboard for the active Cytocraft 2.0 final run."""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd


def build_parser():
    p = argparse.ArgumentParser(
        description="Write Cytocraft 2.0 final-run status dashboard",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--progress_csv", default="results/NSCLC/final_progress_by_sample.csv")
    p.add_argument("--progress_json", default="results/NSCLC/final_progress_summary.json")
    p.add_argument("--log_progress_json", default="results/NSCLC/final_log_progress.json")
    p.add_argument("--validation_json", default="results/NSCLC/final_validation_status.json")
    p.add_argument("--slurm_queue", default="results/NSCLC/final_slurm_queue.txt")
    p.add_argument("--slurm_resources", default="results/NSCLC/final_slurm_resources.txt")
    p.add_argument("--out", default="results/NSCLC/final_status_dashboard.md")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    text = build_dashboard(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)


def build_dashboard(args):
    run = _read_json(Path(args.progress_json)) or {}
    log = _read_json(Path(args.log_progress_json)) or {}
    validation = _read_json(Path(args.validation_json))
    queue = _read_text(Path(args.slurm_queue))
    resources = _read_text(Path(args.slurm_resources))
    table = _read_csv(Path(args.progress_csv))

    latest = log.get("latest_iteration") or {}
    lines = [
        "# Cytocraft 2.0 Final NSCLC Run Status",
        "",
        "## Run Summary",
        f"- Run directory: `{run.get('run_dir', 'pending')}`",
        f"- Pilot run: {run.get('is_pilot')}",
        f"- Workflow status: {run.get('workflow_status')}",
        f"- Samples: {run.get('n_samples', 0)}",
        f"- Prepared samples: {run.get('prepared_samples', 0)}",
        f"- Fit-complete samples: {run.get('fit_complete_samples', 0)}",
        f"- Scored samples: {run.get('scored_samples', 0)}",
        f"- Aggregated markers exist: {run.get('aggregate_markers_exists')}",
        f"- EGFR summary exists: {run.get('egfr_summary_exists')}",
        "",
        "## Current Log Progress",
        f"- Current sample: {log.get('current_sample', 'pending')}",
        f"- Current pipeline phase: {log.get('current_phase', 'pending')}",
        f"- Current pipeline step: {_step_text(log.get('current_step'))}",
        f"- Latest iteration: {_iteration_text(latest)}",
        f"- Latest loss: {latest.get('loss', 'pending')}",
        f"- Latest event timestamp: {log.get('latest_event_timestamp', 'pending')}",
        f"- Latest log event: {_log_event_text(log.get('latest_log_event'))}",
        f"- Latest log event age: {_log_event_age_text(log.get('latest_log_event'))}",
        f"- Log mtime: {log.get('log_mtime', 'pending')}",
        f"- Estimated remaining seconds for current fit: {log.get('estimated_remaining_seconds', 'pending')}",
        "",
        "## Slurm Snapshot",
        _slurm_block(queue, resources),
        "",
        "## Per-Sample Progress",
        _sample_table_markdown(table),
        "",
        "## Validation",
        _validation_text(validation, run),
    ]
    return "\n".join(lines) + "\n"


def _iteration_text(latest):
    if not latest:
        return "pending"
    return f"{latest.get('iteration')}/{latest.get('total_iterations')}"


def _step_text(step):
    if not step:
        return "pending"
    return f"{step.get('step')}: {step.get('name')}"


def _log_event_text(event):
    if not event:
        return "pending"
    timestamp = event.get("timestamp", "pending")
    name = event.get("event", "pending")
    detail = event.get("name")
    if detail:
        return f"{timestamp} {name} ({detail})"
    return f"{timestamp} {name}"


def _log_event_age_text(event):
    if not event or not event.get("timestamp"):
        return "pending"
    try:
        event_ts = datetime.strptime(event["timestamp"], "%Y-%m-%d %H:%M:%S,%f")
    except ValueError:
        return "unavailable"
    age_seconds = max(0, int((datetime.now() - event_ts).total_seconds()))
    if age_seconds < 3600:
        return f"{age_seconds}s"
    return f"{age_seconds}s ({age_seconds / 3600:.2f}h)"


def _sample_table_markdown(table):
    if table is None or table.empty:
        return "Per-sample progress is pending."
    cols = ["sample", "prepared_complete", "fit_complete", "score_complete", "prepared_rows"]
    rows = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in table[cols].iterrows():
        rows.append("| " + " | ".join(str(row[col]) for col in cols) + " |")
    return "\n".join(rows)


def _validation_text(validation, run):
    if validation is None:
        if not run.get("aggregate_markers_exists"):
            return "Final validation is pending until aggregated marker outputs exist."
        return "Final validation JSON is not available."
    mismatch = _validation_run_mismatch(validation, run)
    if mismatch:
        return mismatch
    checks = validation.get("checks", [])
    failed = [item for item in checks if not item.get("passed")]
    passed = len(checks) - len(failed)
    lines = [
        f"Overall pass: {validation.get('overall_pass')}",
        f"Passed checks: {passed}",
        f"Failed checks: {len(failed)}",
    ]
    if failed:
        lines.append("Current failing checks:")
        for item in failed[:12]:
            lines.append(f"- {item.get('name')}: {item.get('evidence')}")
        if len(failed) > 12:
            lines.append(f"- ... {len(failed) - 12} more")
    return "\n".join(lines)


def _validation_run_mismatch(validation, run):
    run_dir = run.get("run_dir")
    if not run_dir:
        return None
    for item in validation.get("checks", []):
        if item.get("name") == "run_manifest_exists":
            evidence = str(item.get("evidence", ""))
            if run_dir not in evidence:
                return (
                    "Validation JSON appears stale or mismatched for this run.\n"
                    f"- Dashboard run_dir: {run_dir}\n"
                    f"- Validation evidence: {evidence}"
                )
            return None
    return None


def _slurm_block(queue, resources):
    if not queue and not resources:
        return "Slurm status snapshot is pending."
    parts = []
    if queue:
        parts.append("Queue:\n\n```text\n" + queue.strip() + "\n```")
    if resources:
        parts.append("Resources:\n\n```text\n" + resources.strip() + "\n```")
    return "\n\n".join(parts)


def _read_json(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return None


def _read_csv(path: Path):
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return None


def _read_text(path: Path):
    if not path.exists() or path.stat().st_size == 0:
        return None
    return path.read_text()


if __name__ == "__main__":
    main()
