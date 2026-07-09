"""
GEM I/O – v1-compatible reader plus header validation helpers.

Supports the column-name variants produced by different spatial
transcriptomics pipelines (Stereo-seq, Xenium, CosMx, MERFISH) and
normalises them to the v1 canonical form:
  CellID | geneID | x | y | MIDCount

Public API
----------
read_gem_as_csv(path, sep="\t") -> pd.DataFrame
check_gem_header(header) -> bool
read_gem_header(path, sep="\t") -> list[str]
split_gem_by_celltype(gem, obs, ctkey, cikey) -> dict[str, pd.DataFrame]
get_gene_uids(gem) -> list[str]
get_cell_uids(gem) -> list[str]
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Column normalisation helpers
# ---------------------------------------------------------------------------

_CELL_COL_ALIASES = ("cell", "cell_id", "CellID")
_GENE_COL_ALIASES = ("gene", "GeneID", "geneID")
_COUNT_COL_ALIASES = ("MIDCounts", "expr", "count", "counts", "MIDCount")


def _normalise_columns(gem: pd.DataFrame) -> pd.DataFrame:
    """Rename alternative column names to the v1 canonical names."""
    for alias in _CELL_COL_ALIASES:
        if alias in gem.columns and alias != "CellID":
            gem = gem.rename(columns={alias: "CellID"})
            break
    for alias in _GENE_COL_ALIASES:
        if alias in gem.columns and alias != "geneID":
            gem = gem.rename(columns={alias: "geneID"})
            break
    for alias in _COUNT_COL_ALIASES:
        if alias in gem.columns and alias != "MIDCount":
            gem = gem.rename(columns={alias: "MIDCount"})
            break
    return gem


# ---------------------------------------------------------------------------
# Header helpers
# ---------------------------------------------------------------------------

def read_gem_header(path: str | Path, sep: str = "\t") -> List[str]:
    """Return the column names of the GEM file (skip comment lines)."""
    with open(path, "r") as fh:
        reader = csv.reader(fh, delimiter=sep)
        for row in reader:
            if not row[0].startswith("#"):
                return row
    return []


def check_gem_header(header: List[str]) -> bool:
    """Validate that all required columns (after normalisation) are present."""
    required = {"geneID", "CellID", "x", "y", "MIDCount"}
    normalised = set(header)
    # accept aliases too
    _alias_map = {
        "cell": "CellID", "cell_id": "CellID",
        "gene": "geneID", "GeneID": "geneID",
        "MIDCounts": "MIDCount", "expr": "MIDCount",
        "count": "MIDCount", "counts": "MIDCount",
    }
    mapped = {_alias_map.get(c, c) for c in normalised}
    return required <= mapped


# ---------------------------------------------------------------------------
# Main reader
# ---------------------------------------------------------------------------

def read_gem_as_csv(path: str | Path, sep: str = "\t") -> pd.DataFrame:
    """
    Read a GEM file and return a normalised DataFrame.

    Parameters
    ----------
    path : str | Path
        Path to the GEM/CSV file.
    sep : str
        Column separator (default: tab).

    Returns
    -------
    pd.DataFrame
        Columns: CellID (str), geneID (str), x (int), y (int),
        MIDCount (float).  Comment lines (starting with '#') are skipped.
    """
    gem = pd.read_csv(
        path,
        sep=sep,
        comment="#",
        dtype=str,
        converters={
            "x": _to_int, "y": _to_int,
            "MIDCount": _to_float, "MIDCounts": _to_float,
            "expr": _to_float, "count": _to_float, "counts": _to_float,
        },
    )
    gem = _normalise_columns(gem)

    # Ensure numeric types
    gem["x"] = pd.to_numeric(gem["x"], errors="coerce").fillna(0).astype(int)
    gem["y"] = pd.to_numeric(gem["y"], errors="coerce").fillna(0).astype(int)
    if "MIDCount" not in gem.columns:
        raise ValueError(
            "GEM file must contain a count column (MIDCount / MIDCounts / expr). "
            f"Found columns: {list(gem.columns)}"
        )
    gem["MIDCount"] = pd.to_numeric(gem["MIDCount"], errors="coerce").fillna(0.0)

    return gem


def _to_int(v):
    try:
        return int(float(str(v)))
    except (ValueError, TypeError):
        return 0


def _to_float(v):
    try:
        return float(str(v))
    except (ValueError, TypeError):
        return 0.0


# ---------------------------------------------------------------------------
# UID helpers
# ---------------------------------------------------------------------------

def get_gene_uids(gem: pd.DataFrame) -> List[str]:
    """Return gene IDs sorted by decreasing total molecule count (v1 convention)."""
    return list(
        gem.groupby("geneID")["MIDCount"]
        .sum()
        .sort_values(ascending=False)
        .index
    )


def get_cell_uids(gem: pd.DataFrame) -> List[str]:
    """Return unique cell IDs in the order they first appear in the GEM."""
    return list(gem["CellID"].drop_duplicates())


# ---------------------------------------------------------------------------
# Multi-cell-type split
# ---------------------------------------------------------------------------

def split_gem_by_celltype(
    gem: pd.DataFrame,
    obs: pd.DataFrame,
    ctkey: str,
    cikey: str,
) -> Dict[str, pd.DataFrame]:
    """
    Split a GEM DataFrame by cell type.

    Parameters
    ----------
    gem : pd.DataFrame   Normalised GEM.
    obs : pd.DataFrame   Annotation table with at least two columns.
    ctkey : str          Column name for cell type in ``obs``.
    cikey : str          Column name for cell ID in ``obs``.

    Returns
    -------
    dict[str, pd.DataFrame]
        Mapping cell_type → sub-GEM DataFrame.
    """
    obs = obs[[cikey, ctkey]].copy()
    obs[cikey] = obs[cikey].astype(str)
    merged = gem.merge(obs, left_on="CellID", right_on=cikey, how="left")
    result: Dict[str, pd.DataFrame] = {}
    for ct, grp in merged.groupby(ctkey):
        result[str(ct)] = (
            grp.drop(columns=[cikey, ctkey])
            .reset_index(drop=True)
        )
    return result


# ---------------------------------------------------------------------------
# Filter utilities (mirror v1 for downstream compatibility)
# ---------------------------------------------------------------------------

def filter_by_min_count(gem: pd.DataFrame, min_exp: float = 1.0) -> pd.DataFrame:
    """Remove (cell, gene) pairs whose total MIDCount ≤ min_exp."""
    totals = gem.groupby(["CellID", "geneID"])["MIDCount"].sum()
    keep = totals[totals > min_exp].index
    mask = gem.set_index(["CellID", "geneID"]).index.isin(keep)
    return gem[mask].reset_index(drop=True)
