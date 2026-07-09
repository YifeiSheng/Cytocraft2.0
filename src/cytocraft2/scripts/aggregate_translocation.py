#!/usr/bin/env python3
"""Aggregate per-sample Cytocraft 2.0 translocation marker tables."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def build_parser():
    p = argparse.ArgumentParser(
        description="Aggregate NSCLC translocation markers and report EGFR control status",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--tables", nargs="+", required=True,
                   help="Per-sample translocation CSV files")
    p.add_argument("--sample_names", nargs="+", default=None,
                   help="Sample names matching --tables; defaults to file stems")
    p.add_argument("--out_markers", required=True,
                   help="Aggregated marker CSV path")
    p.add_argument("--out_positive_control", required=True,
                   help="JSON summary path for the pre-registered control gene")
    p.add_argument("--control_gene", default="EGFR")
    p.add_argument("--qvalue_threshold", type=float, default=0.05)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    sample_names = args.sample_names
    if sample_names is None:
        sample_names = [Path(p).stem for p in args.tables]
    if len(sample_names) != len(args.tables):
        raise ValueError("--sample_names must have the same length as --tables")

    from cytocraft2.analysis.translocation import (
        aggregate_marker_tables,
        summarize_positive_control,
    )

    tables = [pd.read_csv(path) for path in args.tables]
    markers = aggregate_marker_tables(
        tables,
        sample_names,
        qvalue_threshold=args.qvalue_threshold,
    )
    summary = summarize_positive_control(
        markers,
        gene=args.control_gene,
        qvalue_threshold=args.qvalue_threshold,
    )

    out_markers = Path(args.out_markers)
    out_markers.parent.mkdir(parents=True, exist_ok=True)
    markers.to_csv(out_markers, index=False)

    out_control = Path(args.out_positive_control)
    out_control.parent.mkdir(parents=True, exist_ok=True)
    out_control.write_text(json.dumps(summary.__dict__, indent=2, sort_keys=True))

    logger.info("Wrote aggregated markers: %s (%d genes)", out_markers, len(markers))
    logger.info("Wrote positive-control summary: %s", out_control)


if __name__ == "__main__":
    main()
