"""
Grid I/O – within-cell fixed spot grid helpers for the NB imputation
extension (Section 4.10 in the manuscript).

A grid is defined by a set of 2-D coordinates {r_s} in the same
normalised coordinate system as the effective localisation points Z^i.
Observed binned spot counts y^i_{j,s} are optional and only needed for
NB refinement; if absent, the model runs in allocation-only mode.

Public API
----------
make_regular_grid(cell_mask, n_bins) -> np.ndarray          (S×2)
load_spot_counts(path, sep="\t")    -> pd.DataFrame
spot_count_tensor(df, cell_ids, gene_ids, grid_size)
    -> np.ndarray (N×M×S), np.ndarray observed mask (N×M×S)
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Grid construction
# ---------------------------------------------------------------------------

def make_regular_grid(
    n_bins_x: int = 10,
    n_bins_y: int = 10,
    x_range: Tuple[float, float] = (-1.0, 1.0),
    y_range: Tuple[float, float] = (-1.0, 1.0),
) -> np.ndarray:
    """
    Build a regular 2-D grid of spot centres.

    Parameters
    ----------
    n_bins_x, n_bins_y : int   Number of bins along each axis.
    x_range, y_range   : tuple Coordinate range for each axis.

    Returns
    -------
    np.ndarray, shape (S, 2)
        Row s is (x_s, y_s) for spot s, where S = n_bins_x * n_bins_y.
    """
    xs = np.linspace(x_range[0], x_range[1], n_bins_x)
    ys = np.linspace(y_range[0], y_range[1], n_bins_y)
    xv, yv = np.meshgrid(xs, ys, indexing="ij")
    return np.stack([xv.ravel(), yv.ravel()], axis=1)  # (S, 2)


def make_grid_from_cell_bounds(
    x_min: float, x_max: float,
    y_min: float, y_max: float,
    n_bins_x: int = 10,
    n_bins_y: int = 10,
) -> np.ndarray:
    """
    Build a regular grid bounded by the provided coordinate extents.
    Useful when cell boundaries are available.
    """
    return make_regular_grid(
        n_bins_x, n_bins_y,
        x_range=(x_min, x_max),
        y_range=(y_min, y_max),
    )


# ---------------------------------------------------------------------------
# Spot count I/O
# ---------------------------------------------------------------------------

def load_spot_counts(path: str | Path, sep: str = "\t") -> pd.DataFrame:
    """
    Load a spot-count table.

    Expected columns (any separator):
        cell_id | gene_id | spot_id | count

    Returns a DataFrame with those four columns normalised to canonical names.
    """
    df = pd.read_csv(path, sep=sep, comment="#", dtype=str)
    col_map = {
        "cell": "cell_id", "CellID": "cell_id",
        "geneID": "gene_id", "gene": "gene_id",
        "spot": "spot_id", "bin_id": "spot_id",
        "MIDCount": "count", "MIDCounts": "count",
        "expr": "count", "counts": "count",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    df["count"] = pd.to_numeric(df["count"], errors="coerce").fillna(0).astype(float)
    return df


def spot_count_tensor(
    df: pd.DataFrame,
    cell_ids: List[str],
    gene_ids: List[str],
    n_spots: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Assemble a dense count tensor and an observed-entry mask.

    Parameters
    ----------
    df        : pd.DataFrame  Output of load_spot_counts().
    cell_ids  : list[str]     Ordered cell IDs  (N).
    gene_ids  : list[str]     Ordered gene IDs  (M).
    n_spots   : int           Number of grid spots S.

    Returns
    -------
    Y      : np.ndarray, shape (N, M, S)   Observed counts (0 where absent).
    O_mask : np.ndarray, shape (N, M, S)   Bool, True where observed.
    """
    N, M, S = len(cell_ids), len(gene_ids), n_spots
    Y = np.zeros((N, M, S), dtype=np.float32)
    O_mask = np.zeros((N, M, S), dtype=bool)

    cell_idx = {c: i for i, c in enumerate(cell_ids)}
    gene_idx = {g: j for j, g in enumerate(gene_ids)}

    for _, row in df.iterrows():
        ci = cell_idx.get(str(row["cell_id"]))
        gi = gene_idx.get(str(row["gene_id"]))
        si = int(row["spot_id"])
        if ci is not None and gi is not None and 0 <= si < S:
            Y[ci, gi, si] = float(row["count"])
            O_mask[ci, gi, si] = True

    return Y, O_mask
