"""
Step-0: Effective localisation point construction (Section 4.2).

Implements
----------
1. Single-point centroid summarisation (default).
2. Optional multi-focal BIC-based focus counting for intronic/nuclear
   signals (diploid cells, K ∈ {0,1,2,...,max_foci}).
3. Optional Bayesian hierarchical focus counting with variational
   inference (full posterior over K^i_j, recommended for rigorous
   uncertainty quantification).

Public API
----------
build_localization_points(gem, cell_ids, gene_ids, cfg)
    -> Z (N_cell*2 × M), Omega (N_cell × M bool), W (N_cell × M float),
       aux (dict with focus_K, focus_coords etc. when use_multifocal=True)

filter_genes_by_nan(Z, gene_ids, nan_threshold)
    -> Z_filtered, gene_ids_filtered

normalise_Z(Z)
    -> Z_normalised  (per-row mean subtraction, mirrors v1)
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal

from cytocraft2.config import Cytocraft2Config


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def build_localization_points(
    gem: pd.DataFrame,
    cell_ids: List[str],
    gene_ids: List[str],
    cfg: Cytocraft2Config,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """
    Construct effective localisation points from raw molecule coordinates.

    Parameters
    ----------
    gem       : Normalised GEM DataFrame (columns: CellID, geneID, x, y, MIDCount).
    cell_ids  : Ordered list of N cell IDs.
    gene_ids  : Ordered list of M gene IDs.
    cfg       : Cytocraft2Config.

    Returns
    -------
    Z     : np.ndarray, shape (2N, M)
            Observed effective localisation points (x in even rows, y in
            odd rows), NaN where a gene is absent in a cell.
    Omega : np.ndarray, shape (N, M), dtype bool
            True where gene j is present in cell i.
    W     : np.ndarray, shape (N, M)
            Reliability weights w^i_j (counts-based by default).
    aux   : dict  Auxiliary outputs when multi-focal mode is active:
              'focus_K'     np.ndarray (N, M) – inferred K^i_j
              'focus_sep'   np.ndarray (N, M) – inter-focus distance (0 for K=1)
              'focus_prob'  np.ndarray (N, M, max_foci+1) – posterior over K
                            (only when use_bayesian_foci=True)
    """
    N, M = len(cell_ids), len(gene_ids)
    Z = np.full((2 * N, M), np.nan)
    Omega = np.zeros((N, M), dtype=bool)
    W = np.zeros((N, M), dtype=float)

    # Pre-build lookup for speed
    gem_idx: Dict[str, pd.DataFrame] = {}
    for cid, grp in gem.groupby("CellID"):
        gem_idx[str(cid)] = grp

    gene_set = set(gene_ids)
    gene_pos = {g: j for j, g in enumerate(gene_ids)}

    aux: Dict = {}
    if cfg.use_multifocal:
        aux["focus_K"] = np.zeros((N, M), dtype=int)
        aux["focus_sep"] = np.zeros((N, M), dtype=float)
        if cfg.use_bayesian_foci:
            aux["focus_prob"] = np.zeros((N, M, cfg.max_foci + 1), dtype=float)

    for i, cid in enumerate(cell_ids):
        cell_df = gem_idx.get(str(cid))
        if cell_df is None:
            continue
        for gene, gene_df in cell_df.groupby("geneID"):
            if gene not in gene_set:
                continue
            j = gene_pos[gene]
            n_mol = len(gene_df)
            if n_mol < cfg.min_molecules:
                continue

            xs = gene_df["x"].values.astype(float)
            ys = gene_df["y"].values.astype(float)
            counts = gene_df["MIDCount"].values.astype(float)
            counts = np.maximum(counts, 0.0)
            total = counts.sum()
            if total <= 0:
                continue

            if cfg.use_multifocal and n_mol >= cfg.min_mols_for_focal:
                pts = np.stack([xs, ys], axis=1)
                if cfg.use_bayesian_foci:
                    cx, cy, k_best, sep, probs = _bayesian_focal(
                        pts, counts, cfg.max_foci
                    )
                    aux["focus_prob"][i, j, : len(probs)] = probs
                else:
                    cx, cy, k_best, sep = _bic_focal(
                        pts, counts, cfg.max_foci, cfg.focal_separation_min
                    )
                aux["focus_K"][i, j] = k_best
                aux["focus_sep"][i, j] = sep
            else:
                # Default: weighted centroid
                cx = np.average(xs, weights=counts)
                cy = np.average(ys, weights=counts)

            Z[i * 2, j] = cx
            Z[i * 2 + 1, j] = cy
            Omega[i, j] = True

            # Reliability weight: proportional to sqrt(n_mol),
            # can be overridden by caller
            W[i, j] = float(np.sqrt(n_mol))

    return Z, Omega, W, aux


# ---------------------------------------------------------------------------
# Gene filtering and normalisation
# ---------------------------------------------------------------------------

def filter_genes_by_nan(
    Z: np.ndarray,
    gene_ids: List[str],
    nan_threshold: float,
) -> Tuple[np.ndarray, List[str], List[int]]:
    """
    Drop gene columns whose NaN fraction exceeds ``nan_threshold``.

    Parameters
    ----------
    Z           : (2N, M) observation matrix with NaN for missing entries.
    gene_ids    : List of M gene ID strings.
    nan_threshold : Maximum allowed fraction of NaN per gene column.

    Returns
    -------
    Z_filt      : (2N, M') filtered observation matrix.
    gene_filt   : List of M' gene IDs that survive the filter.
    keep        : List of original column indices that survived (for
                  filtering Omega and other M-dimensioned arrays).
    """
    rows = Z.shape[0]
    keep = []
    for j in range(Z.shape[1]):
        nan_frac = np.isnan(Z[:, j]).sum() / rows
        if nan_frac < nan_threshold:
            keep.append(j)
    return Z[:, keep], [gene_ids[k] for k in keep], keep


def normalise_Z(Z: np.ndarray) -> np.ndarray:
    """
    Per-row mean subtraction (mirrors v1 normaliseZ).

    Each row of Z (representing the x- or y-coordinates of all genes
    for a given cell-coordinate) is centred at zero.
    """
    out = np.empty_like(Z)
    for i in range(Z.shape[0]):
        out[i] = Z[i] - np.nanmean(Z[i])
    return out


# ---------------------------------------------------------------------------
# BIC-based multi-focal fitting (heuristic, Sec. 4.2)
# ---------------------------------------------------------------------------

def _bic_focal(
    pts: np.ndarray,      # (n, 2)
    weights: np.ndarray,  # (n,)
    max_k: int,
    min_sep: float,
) -> Tuple[float, float, int, float]:
    """
    Select K ∈ {1, …, max_k} foci via BIC for molecule coordinates.

    Returns (cx, cy, k_best, inter_focus_separation).
    """
    from cytocraft2.preprocess._gmm import weighted_gmm_bic

    k_best, means, _ = weighted_gmm_bic(pts, weights, max_k, min_sep)
    if k_best == 1:
        return means[0, 0], means[0, 1], 1, 0.0
    # Use mean of focus means as single summary for base model
    sep = float(np.linalg.norm(means[0] - means[1]))
    cx, cy = means.mean(axis=0)
    return cx, cy, k_best, sep


def _bayesian_focal(
    pts: np.ndarray,
    weights: np.ndarray,
    max_k: int,
) -> Tuple[float, float, int, float, np.ndarray]:
    """
    Variational Bayesian GMM with Dirichlet prior over number of foci.

    Returns (cx, cy, k_MAP, separation, posterior_probs).
    """
    from cytocraft2.preprocess._gmm import variational_gmm_posterior

    probs, means_per_k = variational_gmm_posterior(pts, weights, max_k)
    k_map = int(np.argmax(probs)) + 1  # probs is indexed from 0 ≡ K=1
    means = means_per_k[k_map - 1]
    if k_map == 1:
        return means[0, 0], means[0, 1], 1, 0.0, probs
    sep = float(np.linalg.norm(means[0] - means[1]))
    cx, cy = means.mean(axis=0)
    return cx, cy, k_map, sep, probs
