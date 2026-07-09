#!/usr/bin/env python3
"""Score gene-level spatial translocation from a Cytocraft 2.0 fit."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def build_parser():
    p = argparse.ArgumentParser(
        description="Score per-gene stage1-vs-stage0 spatial translocation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--fit_dir", required=True,
                   help="Directory produced by fit_geometry.py")
    p.add_argument("--out", required=True,
                   help="Output CSV path")
    p.add_argument("--stage0", type=int, default=0,
                   help="Baseline stage label")
    p.add_argument("--stage1", type=int, default=1,
                   help="Tumor/target stage label")
    p.add_argument("--n_perm", type=int, default=1000,
                   help="Number of label permutations")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--include_control_probes", action="store_true",
                   help="Include non-gene control probes such as NegPrb* in marker scoring")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    from cytocraft2.analysis.translocation import (
        load_fit_for_translocation,
        score_gene_translocation,
    )

    S, gene_ids, _, stage_labels = load_fit_for_translocation(args.fit_dir)
    result = score_gene_translocation(
        S,
        gene_ids,
        stage_labels,
        n_perm=args.n_perm,
        seed=args.seed,
        stage0=args.stage0,
        stage1=args.stage1,
        exclude_control_probes=not args.include_control_probes,
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False)
    logger.info("Wrote translocation marker table: %s (%d genes)", out, len(result))


if __name__ == "__main__":
    main()
