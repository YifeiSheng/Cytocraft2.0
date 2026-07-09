#!/usr/bin/env python3
"""Parse Cytocraft 2.0 NSCLC final-run logs into a compact progress summary."""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path


RUN_RE = re.compile(r"Running Cytocraft fit: .*?/([^/]+)/prepared/")
ITER_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}).*?"
    r"iter (?P<iter>\d+)/(?P<total>\d+)\s+loss=(?P<loss>[0-9.eE+-]+)"
)
PREP_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}).*?"
    r"Prepared sample (?P<sample>\S+): (?P<molecules>\d+) molecules, (?P<cells>\d+) cells"
)
STEP_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}).*?"
    r"STEP (?P<step>\d+): (?P<name>.+)$"
)
PHASE_PATTERNS = [
    ("architecture_rewiring_permutation", "Running permutation test"),
    ("architecture_consensus", "Extracting consensus weights"),
    ("geometry_initialization", "Running initialiser"),
    ("geometry_optimization", "Starting alternating optimisation"),
    ("geometry_fit_done", "Done. Outputs written"),
]


def build_parser():
    p = argparse.ArgumentParser(
        description="Parse Cytocraft 2.0 final NSCLC Slurm log progress",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--log", nargs="+", required=True)
    p.add_argument("--out_json", default=None)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    paths = [Path(log) for log in args.log]
    summary = parse_log(paths[0]) if len(paths) == 1 else parse_logs(paths)
    if args.out_json:
        out = Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(json.dumps(summary, indent=2, sort_keys=True))


def parse_log(path: Path):
    current_sample = None
    current_step = None
    current_phase = None
    latest_log_event = None
    prepared = []
    iterations = []
    if not path.exists():
        return {"log": str(path), "exists": False}
    log_mtime = datetime.fromtimestamp(path.stat().st_mtime)

    for line in path.read_text(errors="replace").splitlines():
        prep = PREP_RE.search(line)
        if prep:
            latest_log_event = {"timestamp": prep.group("ts"), "event": "prepared_sample"}
            prepared.append({
                "sample": prep.group("sample"),
                "timestamp": prep.group("ts"),
                "molecules": int(prep.group("molecules")),
                "cells": int(prep.group("cells")),
            })
        run = RUN_RE.search(line)
        if run:
            current_sample = run.group(1)
        it = ITER_RE.search(line)
        if it:
            current_phase = "geometry_optimization"
            latest_log_event = {"timestamp": it.group("ts"), "event": "geometry_iteration"}
            iterations.append({
                "sample": current_sample,
                "timestamp": it.group("ts"),
                "iteration": int(it.group("iter")),
                "total_iterations": int(it.group("total")),
                "loss": float(it.group("loss")),
            })
        step = STEP_RE.search(line)
        if step:
            current_step = {
                "timestamp": step.group("ts"),
                "step": int(step.group("step")),
                "name": step.group("name"),
            }
            current_phase = _phase_from_step(current_step)
            latest_log_event = {
                "timestamp": step.group("ts"),
                "event": "pipeline_step",
                "name": current_step["name"],
            }
            continue
        phase = _phase_from_line(line)
        if phase:
            ts = line[:23]
            if _looks_like_timestamp(ts):
                current_phase = phase
                latest_log_event = {"timestamp": ts, "event": phase}

    summary = {
        "log": str(path),
        "exists": True,
        "log_mtime": _format_ts(log_mtime),
        "current_sample": current_sample,
        "prepared": prepared,
        "iterations": iterations,
        "latest_iteration": iterations[-1] if iterations else None,
        "latest_event_timestamp": _latest_event_timestamp(prepared, iterations),
        "current_step": current_step,
        "current_phase": current_phase,
        "latest_log_event": latest_log_event,
    }
    summary.update(_eta_summary(iterations))
    return summary


def parse_logs(paths):
    summaries = [parse_log(Path(path)) for path in paths]
    existing = [item for item in summaries if item.get("exists")]
    if not existing:
        return {
            "log": [str(path) for path in paths],
            "exists": False,
            "logs": summaries,
        }
    latest = max(existing, key=_summary_sort_key)
    merged = dict(latest)
    merged["log"] = [str(path) for path in paths]
    merged["logs"] = summaries
    merged["active_logs"] = [
        {
            "log": item.get("log"),
            "current_sample": item.get("current_sample"),
            "current_phase": item.get("current_phase"),
            "latest_iteration": item.get("latest_iteration"),
            "latest_log_event": item.get("latest_log_event"),
            "log_mtime": item.get("log_mtime"),
        }
        for item in existing
    ]
    return merged


def _summary_sort_key(summary):
    event = summary.get("latest_log_event") or {}
    if event.get("timestamp"):
        return _parse_ts(event["timestamp"])
    if summary.get("log_mtime"):
        return _parse_ts(summary["log_mtime"])
    return datetime.min


def _eta_summary(iterations):
    if len(iterations) < 2:
        return {"iteration_rate_seconds": None, "estimated_remaining_seconds": None}
    last = iterations[-1]
    current_sample = last.get("sample")
    sample_iterations = [
        item for item in iterations
        if item.get("sample") == current_sample
    ]
    if len(sample_iterations) < 2:
        return {"iteration_rate_seconds": None, "estimated_remaining_seconds": None}
    first = sample_iterations[0]
    first_ts = _parse_ts(first["timestamp"])
    last_ts = _parse_ts(last["timestamp"])
    delta_iter = last["iteration"] - first["iteration"]
    if delta_iter <= 0:
        return {"iteration_rate_seconds": None, "estimated_remaining_seconds": None}
    seconds_per_iter = (last_ts - first_ts).total_seconds() / delta_iter
    remaining = max(0, last["total_iterations"] - last["iteration"]) * seconds_per_iter
    return {
        "iteration_rate_seconds": seconds_per_iter,
        "estimated_remaining_seconds": remaining,
    }


def _parse_ts(text):
    return datetime.strptime(text, "%Y-%m-%d %H:%M:%S,%f")


def _format_ts(ts):
    return ts.strftime("%Y-%m-%d %H:%M:%S,%f")[:-3]


def _latest_event_timestamp(prepared, iterations):
    timestamps = [item["timestamp"] for item in prepared] + [
        item["timestamp"] for item in iterations
    ]
    if not timestamps:
        return None
    return max(timestamps, key=lambda text: _parse_ts(text))


def _phase_from_step(step):
    name = str(step.get("name", "")).lower()
    if "architecture" in name:
        return "architecture_extraction"
    if "geometry" in name:
        return "geometry_fit"
    if "imputation" in name:
        return "imputation"
    return "pipeline_step"


def _phase_from_line(line: str):
    for phase, pattern in PHASE_PATTERNS:
        if pattern in line:
            return phase
    return None


def _looks_like_timestamp(text: str):
    try:
        _parse_ts(text)
    except ValueError:
        return False
    return True


if __name__ == "__main__":
    main()
