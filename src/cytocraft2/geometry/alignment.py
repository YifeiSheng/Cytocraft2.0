"""
Per-cell alignment: weighted 2-D Procrustes (Kabsch) update.

This implements the **Alignment step** of Algorithm 1 (Section 4.4):

  (θ^i*, l^i*) = argmin_{θ,l} Σ_j  W_{ij} ‖z^i_j - T(s^i_j R^{iT} + 1 l^{iT})‖²

where R^i is a 2×2 in-plane rotation parameterised by θ^i.  The closed-form
solution is the weighted Kabsch algorithm (same as v1, now exposed explicitly).

Public API
----------
update_alignment(z_i, S_i, W_i, omega_i, d, init_theta, max_iter, tol)
    -> (theta: float, l: ndarray (d,), rmsd: float)

update_alignment_batch(Z, S_batch, W, Omega, d, thetas, translations)
    -> (thetas_new (N,), translations_new (N, d), rmsd (N,))
"""
from __future__ import annotations

import numpy as np
from scipy import linalg as LA

from cytocraft2.geometry.projection import rotation_matrix


# ---------------------------------------------------------------------------
# Per-cell alignment
# ---------------------------------------------------------------------------

def update_alignment(
    z_i: np.ndarray,       # (M, 2)  observed 2-D centroids for cell i
    S_i: np.ndarray,       # (M, d)  latent configuration for cell i
    W_i: np.ndarray,       # (M,)    weights
    omega_i: np.ndarray,   # (M,)    bool observed mask
    d: int = 3,
    *,
    return_rmsd: bool = False,
) -> tuple:
    """
    Closed-form weighted Kabsch alignment.

    Projects S_i to 2D first, then solves the Procrustes problem.

    Returns
    -------
    (theta, l, rmsd) if return_rmsd else (theta, l)
    """
    obs = np.where(omega_i)[0]
    if len(obs) < 2:
        return (0.0, np.zeros(d), np.inf) if return_rmsd else (0.0, np.zeros(d))

    w = W_i[obs]
    P = S_i[obs, :2]   # use first 2 columns as the projected template
    Q = z_i[obs]       # observed 2D

    # Drop any rows where S, Z, or W contain NaN/Inf (e.g. from sparse init)
    valid = (np.isfinite(P).all(axis=1)
             & np.isfinite(Q).all(axis=1)
             & np.isfinite(w))
    if valid.sum() < 2:
        return (0.0, np.zeros(d), np.inf) if return_rmsd else (0.0, np.zeros(d))
    w, P, Q = w[valid], P[valid], Q[valid]

    R2, t2, rmsd = _kabsch_weighted_2d(P, Q, w)
    theta = float(np.arctan2(R2[1, 0], R2[0, 0]))

    l = np.zeros(d)
    l[0] = t2[0]
    l[1] = t2[1]

    if return_rmsd:
        return theta, l, rmsd
    return theta, l


def update_alignment_batch(
    Z: np.ndarray,              # (2N, M)  full observation matrix
    S_batch: np.ndarray,        # (N, M, d)
    W: np.ndarray,              # (N, M)
    Omega: np.ndarray,          # (N, M) bool
    d: int = 3,
) -> tuple:
    """
    Vectorised per-cell alignment for all N cells.

    Returns
    -------
    thetas        : (N,)  angles in radians
    translations  : (N, d)
    rmsds         : (N,)
    """
    N = Z.shape[0] // 2
    thetas = np.zeros(N)
    translations = np.zeros((N, d))
    rmsds = np.full(N, np.inf)

    for i in range(N):
        z_i = np.stack([Z[i * 2], Z[i * 2 + 1]], axis=1)   # (M, 2)
        theta, l, rmsd = update_alignment(
            z_i, S_batch[i], W[i], Omega[i], d, return_rmsd=True
        )
        thetas[i] = theta
        translations[i] = l
        rmsds[i] = rmsd

    return thetas, translations, rmsds


# ---------------------------------------------------------------------------
# Weighted Kabsch (2D)
# ---------------------------------------------------------------------------

def _kabsch_weighted_2d(
    P: np.ndarray,   # (k, 2) source
    Q: np.ndarray,   # (k, 2) target
    w: np.ndarray,   # (k,)   weights
) -> tuple:
    """
    Weighted Procrustes: find R∈SO(2), t∈ℝ² minimising Σ wᵢ ‖Pᵢ R + t - Qᵢ‖².
    Returns (R (2×2), t (2,), rmsd float).
    """
    w = np.maximum(w, 0.0)
    wtot = w.sum()
    if wtot < 1e-12:
        return np.eye(2), np.zeros(2), np.inf

    wn = w / wtot
    cp = (wn[:, None] * P).sum(axis=0)
    cq = (wn[:, None] * Q).sum(axis=0)
    Pc = P - cp
    Qc = Q - cq

    H = (wn[:, None] * Pc).T @ Qc   # (2, 2)
    U, s, Vt = LA.svd(H)

    det_sign = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, det_sign])
    R = Vt.T @ D @ U.T              # (2, 2) – proper rotation

    t = cq - cp @ R.T

    residuals = Q - (P @ R.T + t)
    rmsd = float(np.sqrt((w * (residuals ** 2).sum(axis=1)).sum() / wtot))
    return R, t, rmsd
