"""
Reliability weights and optional boundary normalisation.

Public API
----------
count_based_weights(gem, cell_ids, gene_ids, cfg)
    -> W (N×M float32)  weights proportional to sqrt(n_mol); 0 if absent.

dispersion_penalised_weights(Z, W_base, Omega, cfg)
    -> W (N×M float32)  W_base multiplied by 1/(1+CV²) dispersion penalty.

normalise_to_cell_frame(Z, Omega, cell_boundaries=None)
    -> Z_norm  Optional: transform coordinates into cell-shape-normalised
               frame; returns Z unchanged when boundaries are unavailable.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from cytocraft2.config import Cytocraft2Config


def count_based_weights(
    gem: pd.DataFrame,
    cell_ids: List[str],
    gene_ids: List[str],
    cfg: Cytocraft2Config,
) -> np.ndarray:
    """
    Compute per-(cell, gene) reliability weights proportional to sqrt(n_mol).

    Weights are 0 for (cell, gene) pairs with fewer than cfg.min_molecules
    detected molecules.
    """
    N, M = len(cell_ids), len(gene_ids)
    W = np.zeros((N, M), dtype=np.float32)
    ci = {c: i for i, c in enumerate(cell_ids)}
    gi = {g: j for j, g in enumerate(gene_ids)}

    counts = gem.groupby(["CellID", "geneID"]).size().reset_index(name="n")
    for _, row in counts.iterrows():
        i = ci.get(str(row["CellID"]))
        j = gi.get(str(row["geneID"]))
        if i is not None and j is not None:
            n = int(row["n"])
            if n >= cfg.min_molecules:
                W[i, j] = float(np.sqrt(n))
    return W


def dispersion_penalised_weights(
    Z: np.ndarray,       # (2N, M)
    W_base: np.ndarray,  # (N, M)
    Omega: np.ndarray,   # (N, M) bool
    cfg: Cytocraft2Config,
) -> np.ndarray:
    """
    Down-weight (cell, gene) pairs where molecule coordinates are highly
    dispersed (high CV²), following the manuscript recommendation.

    CV² = Var / Mean²  of molecule coordinates; computed per (cell, gene)
    from the off-diagonal entries of Z (i.e. z^i_j itself is the centroid;
    we approximate dispersion from the centroid spread across repeats by
    using the per-gene cross-cell standard deviation as a proxy when only
    centroids are available).

    W_penalty[i,j] = W_base[i,j] / (1 + cross_cell_cv2[j])
    """
    N, M = W_base.shape
    W = W_base.copy()

    # Cross-cell coefficient of variation per gene (x and y axes)
    for j in range(M):
        x_vals = Z[0::2, j]   # shape (N,)
        y_vals = Z[1::2, j]
        obs = Omega[:, j]
        if obs.sum() < 2:
            continue
        x_obs = x_vals[obs]
        y_obs = y_vals[obs]
        mean_x, mean_y = np.nanmean(x_obs), np.nanmean(y_obs)
        var_x = np.nanvar(x_obs)
        var_y = np.nanvar(y_obs)
        denom = mean_x ** 2 + mean_y ** 2 + 1e-10
        cv2 = (var_x + var_y) / denom
        W[obs, j] /= (1.0 + cv2)

    return W.astype(np.float32)


def normalise_to_cell_frame(
    Z: np.ndarray,
    Omega: np.ndarray,
    cell_boundaries: Optional[List] = None,
) -> np.ndarray:
    """
    Optionally transform coordinates into a cell-shape-normalised frame.

    When ``cell_boundaries`` is None (the common case), the function
    returns Z unchanged; inference proceeds in the raw coordinate frame.
    Boundary normalisation is a preprocessing convenience; all downstream
    modules work identically with or without it.

    Parameters
    ----------
    Z               : (2N, M)  effective localisation point matrix.
    Omega           : (N, M)   bool observed mask.
    cell_boundaries : list of N polygon/array boundaries (optional).

    Returns
    -------
    Z_norm : (2N, M)
    """
    if cell_boundaries is None:
        return Z.copy()

    N = Z.shape[0] // 2
    Z_norm = Z.copy()

    for i in range(N):
        bnd = cell_boundaries[i]
        if bnd is None:
            continue
        bnd = np.asarray(bnd, dtype=float)
        # Centre and scale to unit bounding box
        x_min, y_min = bnd[:, 0].min(), bnd[:, 1].min()
        x_max, y_max = bnd[:, 0].max(), bnd[:, 1].max()
        span = max(x_max - x_min, y_max - y_min, 1e-10)
        obs_j = np.where(Omega[i])[0]
        for j in obs_j:
            Z_norm[i * 2, j] = (Z[i * 2, j] - x_min) / span
            Z_norm[i * 2 + 1, j] = (Z[i * 2 + 1, j] - y_min) / span

    return Z_norm
