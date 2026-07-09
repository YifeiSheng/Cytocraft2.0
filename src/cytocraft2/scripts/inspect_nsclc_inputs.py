#!/usr/bin/env python3
"""Inspect NSCLC split GEM inputs without materializing merged files."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def build_parser():
    p = argparse.ArgumentParser(
        description="Create an epithelial-vs-tumor NSCLC input manifest",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--nsclc_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--normal_cell_type", default="epithelial")
    p.add_argument("--tumor_glob", default="tumor_*")
    p.add_argument("--control_gene", default="EGFR")
    p.add_argument("--chunksize", type=int, default=500_000)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    nsclc_dir = Path(args.nsclc_dir)
    from cytocraft2.scripts.run_nsclc_translocation import discover_nsclc_samples

    rows = []
    for sample in discover_nsclc_samples(nsclc_dir, args.normal_cell_type):
        normal_path = nsclc_dir / f"{sample}.gem.txt.cell_type.{args.normal_cell_type}.tsv"
        rows.append(inspect_split(normal_path, sample, 0, args.normal_cell_type,
                                  args.control_gene, args.chunksize))

        tumor_paths = sorted(nsclc_dir.glob(f"{sample}.gem.txt.cell_type.{args.tumor_glob}.tsv"))
        for path in tumor_paths:
            cell_type = _cell_type_from_path(sample, path)
            rows.append(inspect_split(path, sample, 1, cell_type,
                                      args.control_gene, args.chunksize))

    manifest = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(out, index=False)
    logger.info("Wrote NSCLC input manifest: %s (%d rows)", out, len(manifest))


def inspect_split(
    path: Path,
    sample: str,
    stage: int,
    cell_type: str,
    control_gene: str = "EGFR",
    chunksize: int = 500_000,
) -> dict:
    """Inspect one split GEM with bounded memory."""
    if not path.exists():
        return {
            "sample": sample,
            "stage": stage,
            "cell_type": cell_type,
            "path": str(path),
            "exists": False,
            "rows": 0,
            "cells": 0,
            "genes": 0,
            "control_gene_rows": 0,
            "control_gene_cells": 0,
            "size_bytes": 0,
        }

    cells = set()
    genes = set()
    control_cells = set()
    rows = 0
    control_rows = 0
    usecols = ["CellID", "geneID"]
    for chunk in pd.read_csv(path, sep="\t", usecols=usecols, chunksize=chunksize):
        rows += len(chunk)
        cell_values = chunk["CellID"].astype(str)
        gene_values = chunk["geneID"].astype(str)
        cells.update(cell_values.unique())
        genes.update(gene_values.unique())
        mask = gene_values == control_gene
        control_rows += int(mask.sum())
        if mask.any():
            control_cells.update(cell_values[mask].unique())

    return {
        "sample": sample,
        "stage": stage,
        "cell_type": cell_type,
        "path": str(path),
        "exists": True,
        "rows": rows,
        "cells": len(cells),
        "genes": len(genes),
        "control_gene": control_gene,
        "control_gene_rows": control_rows,
        "control_gene_cells": len(control_cells),
        "size_bytes": path.stat().st_size,
    }


def _cell_type_from_path(sample: str, path: Path) -> str:
    prefix = f"{sample}.gem.txt.cell_type."
    name = path.name
    if name.startswith(prefix) and name.endswith(".tsv"):
        return name[len(prefix):-4]
    return path.stem


if __name__ == "__main__":
    main()
