#!/usr/bin/env python3
"""
Prepare two-stage NSCLC GEM inputs for Cytocraft 2.0.

The primary Cytocraft 2.0 NSCLC analysis compares normal/epithelial-like
cells (stage 0) against tumor cells (stage 1).  This helper combines the
pre-split CosMx files produced by the Cytocraft 1.0 workflow into one GEM
file plus a matching CellID,stage table.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Iterable, List, Tuple

import pandas as pd

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def build_parser():
    p = argparse.ArgumentParser(
        description="Prepare epithelial-vs-tumor NSCLC inputs for Cytocraft 2.0",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--nsclc_dir", required=True,
                   help="Directory containing sample.gem.txt.cell_type.*.tsv files")
    p.add_argument("--sample", required=True,
                   help="Sample prefix, e.g. Lung5_Rep1")
    p.add_argument("--out_dir", required=True,
                   help="Output directory")
    p.add_argument("--normal_cell_type", default="epithelial",
                   help="Cell-type split used as stage 0")
    p.add_argument("--tumor_glob", default="tumor_*",
                   help="Cell-type split glob used as stage 1")
    p.add_argument("--max_cells_per_stage", type=int, default=None,
                   help="Optional pilot-mode cap for stage 0 and stage 1 cells")
    p.add_argument("--seed", type=int, default=42,
                   help="Random seed for pilot-mode cell sampling")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gem, stages, sources = prepare_two_stage_nsclc(
        Path(args.nsclc_dir),
        args.sample,
        args.normal_cell_type,
        args.tumor_glob,
        max_cells_per_stage=args.max_cells_per_stage,
        seed=args.seed,
    )

    gem_path = out_dir / f"{args.sample}.epithelial_vs_tumor.gem.tsv"
    stages_path = out_dir / f"{args.sample}.epithelial_vs_tumor.stages.csv"
    manifest_path = out_dir / f"{args.sample}.epithelial_vs_tumor.manifest.csv"

    gem.to_csv(gem_path, sep="\t", index=False)
    stages.to_csv(stages_path, index=False)
    pd.DataFrame(sources, columns=["stage", "cell_type", "path", "rows"]).to_csv(
        manifest_path, index=False
    )

    logger.info("Wrote GEM: %s (%d rows)", gem_path, len(gem))
    logger.info("Wrote stages: %s (%d cells)", stages_path, len(stages))
    logger.info("Wrote manifest: %s", manifest_path)


def prepare_two_stage_nsclc(
    nsclc_dir: Path,
    sample: str,
    normal_cell_type: str = "epithelial",
    tumor_glob: str = "tumor_*",
    max_cells_per_stage: int | None = None,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[Tuple[int, str, str, int]]]:
    normal_path = nsclc_dir / f"{sample}.gem.txt.cell_type.{normal_cell_type}.tsv"
    if not normal_path.exists():
        raise FileNotFoundError(f"Normal/epithelial split not found: {normal_path}")

    tumor_paths = sorted(nsclc_dir.glob(f"{sample}.gem.txt.cell_type.{tumor_glob}.tsv"))
    if not tumor_paths:
        raise FileNotFoundError(
            f"No tumor splits matched {sample}.gem.txt.cell_type.{tumor_glob}.tsv"
        )

    frames = []
    stage_frames = []
    sources: List[Tuple[int, str, str, int]] = []

    normal = _read_split(normal_path)
    normal = _sample_cells(normal, max_cells_per_stage, seed)
    frames.append(normal)
    stage_frames.append(_stage_frame(normal["CellID"], 0))
    sources.append((0, normal_cell_type, str(normal_path), len(normal)))

    tumor_frames = []
    tumor_sources = []
    for path in tumor_paths:
        cell_type = _cell_type_from_split_path(sample, path)
        tumor = _read_split(path)
        if tumor.empty:
            continue
        tumor_frames.append(tumor)
        tumor_sources.append((cell_type, path, len(tumor)))

    tumor_all = pd.concat(tumor_frames, ignore_index=True) if tumor_frames else pd.DataFrame()
    tumor_all = _sample_cells(tumor_all, max_cells_per_stage, seed + 1)
    if not tumor_all.empty:
        frames.append(tumor_all)
        stage_frames.append(_stage_frame(tumor_all["CellID"], 1))
    for cell_type, path, n_rows in tumor_sources:
        kept_rows = int((tumor_all["_source_path"] == str(path)).sum()) if "_source_path" in tumor_all.columns else n_rows
        sources.append((1, cell_type, str(path), kept_rows))

    gem = pd.concat(frames, ignore_index=True)
    if "_source_path" in gem.columns:
        gem = gem.drop(columns=["_source_path"])
    stages = (
        pd.concat(stage_frames, ignore_index=True)
        .drop_duplicates("CellID", keep="first")
        .sort_values(["stage", "CellID"])
        .reset_index(drop=True)
    )
    return gem, stages, sources


def _read_split(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    required = {"CellID", "x", "y", "geneID", "MIDCount"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required GEM columns: {sorted(missing)}")
    out = df.loc[:, ["CellID", "x", "y", "geneID", "MIDCount"]].copy()
    out["_source_path"] = str(path)
    return out


def _stage_frame(cell_ids: Iterable[str], stage: int) -> pd.DataFrame:
    return pd.DataFrame({
        "CellID": pd.Series(cell_ids, dtype=str).drop_duplicates(),
        "stage": stage,
    })


def _sample_cells(df: pd.DataFrame, max_cells: int | None, seed: int) -> pd.DataFrame:
    if max_cells is None or df.empty:
        return df
    cell_ids = pd.Series(df["CellID"].astype(str).unique())
    if len(cell_ids) <= max_cells:
        return df
    chosen = set(cell_ids.sample(n=max_cells, random_state=seed).astype(str))
    return df[df["CellID"].astype(str).isin(chosen)].copy()


def _cell_type_from_split_path(sample: str, path: Path) -> str:
    prefix = f"{sample}.gem.txt.cell_type."
    name = path.name
    if name.startswith(prefix) and name.endswith(".tsv"):
        return name[len(prefix):-4]
    return path.stem


if __name__ == "__main__":
    main()
