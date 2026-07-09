"""
Geometry-based spatial allocation on a fixed within-cell grid (Section 4.10).

Implements
----------
rbf_allocation(X_i, grid_coords, rho) -> pi  (M, S)
    RBF softmax allocation of predicted anchor x^i_j over S grid spots (Eq. 24).

boundary_aware_allocation(X_i, grid_coords, rho,
                          compartment_ids, gene_prefs) -> pi  (M, S)
    Compartment-masked RBF allocation (Eq. 25).

allocation_all_cells(X_batch, grid_coords, rho) -> pi  (N, M, S)
    Vectorised allocation for all N cells.
"""
from __future__ import annotations

from typing import List, Optional
import numpy as np


# ---------------------------------------------------------------------------
# RBF allocation (Eq. 24)
# ---------------------------------------------------------------------------

def rbf_allocation(
    X_i: np.ndarray,        # (M, 2) predicted 2D anchors for cell i
    grid_coords: np.ndarray,# (S, 2) grid spot coordinates
    rho: float = 1.0,
) -> np.ndarray:             # (M, S)
    """
    Compute geometry-based soft allocation weights π^i_{j,s} (Eq. 24).

      π^i_{j,s} = exp(-‖r_s - x^i_j‖² / (2ρ²)) / Z_j

    Parameters
    ----------
    X_i         : (M, 2)  predicted 2D anchor per gene.
    grid_coords : (S, 2)  fixed grid spot coordinates.
    rho         : float   RBF bandwidth (same units as coordinates).

    Returns
    -------
    pi : (M, S)  softmax-normalised allocation weights (rows sum to 1).
    """
    M = X_i.shape[0]
    S = grid_coords.shape[0]

    # Squared distances: (M, S)
    diff = X_i[:, None, :] - grid_coords[None, :, :]   # (M, S, 2)
    sq_dist = (diff ** 2).sum(axis=-1)                  # (M, S)

    log_pi = -sq_dist / (2.0 * rho ** 2)

    # Numerically stable softmax per gene
    log_pi -= log_pi.max(axis=1, keepdims=True)
    pi = np.exp(log_pi)
    pi /= pi.sum(axis=1, keepdims=True)
    return pi.astype(np.float32)


# ---------------------------------------------------------------------------
# Boundary-aware allocation (Eq. 25)
# ---------------------------------------------------------------------------

def boundary_aware_allocation(
    X_i: np.ndarray,             # (M, 2)
    grid_coords: np.ndarray,     # (S, 2)
    rho: float,
    compartment_ids: np.ndarray, # (S,) int – compartment index per spot
    gene_prefs: np.ndarray,      # (M, K_C) float – gene×compartment weights
) -> np.ndarray:                 # (M, S)
    """
    Compartment-masked RBF allocation (Eq. 25).

      π^{i,bdry}_{j,s} ∝ c_{j, C_s} exp(-‖r_s - x^i_j‖² / (2ρ²))

    Parameters
    ----------
    X_i             : (M, 2)
    grid_coords     : (S, 2)
    rho             : float
    compartment_ids : (S,) int  0-based compartment index per spot.
    gene_prefs      : (M, K_C) float  gene-compartment preference weights
                      (rows need not sum to 1).

    Returns
    -------
    pi : (M, S)
    """
    M = X_i.shape[0]
    S = grid_coords.shape[0]
    K_C = gene_prefs.shape[1]

    diff = X_i[:, None, :] - grid_coords[None, :, :]   # (M, S, 2)
    sq_dist = (diff ** 2).sum(axis=-1)                  # (M, S)
    rbf = np.exp(-sq_dist / (2.0 * rho ** 2))           # (M, S)

    # Compartment mask: broadcast gene_prefs (M, K_C) -> (M, S)
    comp_weight = gene_prefs[:, compartment_ids]         # (M, S)
    pi_unnorm = rbf * comp_weight                        # (M, S)

    # Normalise; fall back to uniform if all zero (undefined preference)
    row_sum = pi_unnorm.sum(axis=1, keepdims=True)
    zero_rows = (row_sum < 1e-30).squeeze(axis=1)
    pi = np.where(row_sum > 1e-30, pi_unnorm / row_sum, 1.0 / S)
    pi[zero_rows] = 1.0 / S
    return pi.astype(np.float32)


# ---------------------------------------------------------------------------
# Batch allocation (all cells)
# ---------------------------------------------------------------------------

def allocation_all_cells(
    X_batch: np.ndarray,    # (N, M, 2)
    grid_coords: np.ndarray,# (S, 2)
    rho: float = 1.0,
    compartment_ids: Optional[np.ndarray] = None,
    gene_prefs: Optional[np.ndarray] = None,
) -> np.ndarray:            # (N, M, S)
    """
    Vectorised allocation for all N cells.

    If compartment_ids and gene_prefs are provided, uses boundary-aware
    allocation; otherwise uses standard isotropic RBF.
    """
    N, M, _ = X_batch.shape
    S = grid_coords.shape[0]
    use_boundary = (compartment_ids is not None and gene_prefs is not None)

    pi_all = np.zeros((N, M, S), dtype=np.float32)
    for i in range(N):
        if use_boundary:
            pi_all[i] = boundary_aware_allocation(
                X_batch[i], grid_coords, rho, compartment_ids, gene_prefs
            )
        else:
            pi_all[i] = rbf_allocation(X_batch[i], grid_coords, rho)
    return pi_all


# ---------------------------------------------------------------------------
# Imputation prediction (Eq. 36)
# ---------------------------------------------------------------------------

def impute_mean_counts(
    mu_total: np.ndarray,   # (N, M) expected per-cell gene total μ^i_j
    pi: np.ndarray,         # (N, M, S) allocation weights
) -> np.ndarray:            # (N, M, S)
    """
    Expected subcellular counts for all (i, j, s) (Eq. 36).

      μ^i_{j,s} = μ^i_j · π^i_{j,s}
    """
    return mu_total[:, :, None] * pi
