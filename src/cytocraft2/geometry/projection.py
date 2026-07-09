"""
Orthographic projection and in-plane rotation utilities (Section 3.4–3.6).

Implements
----------
rotation_matrix(theta, d=3) -> np.ndarray  (d×d)
    In-plane rotation restricted to the xy-plane (Eq. 2).

project(S, R, l, d=3) -> np.ndarray  (M, 2)
    Aligned, projected 2-D prediction X^i = T(S^i R^{iT} + 1 l^{iT}).

project_batch(S_batch, thetas, translations, d=3) -> np.ndarray  (N, M, 2)
    Vectorised batch projection for all N cells.

project_template(mu, d=3) -> np.ndarray  (M, 2)
    Project a template configuration to 2D.

distance_lower_bound(X_2d) -> np.ndarray  (M, M)
    Pairwise 2-D distances; lower-bounds 3-D distances (Eq. 3).
"""
from __future__ import annotations

import numpy as np


# Projection matrix T: (d, 2)
def _T(d: int) -> np.ndarray:
    """Return the d×2 orthographic projection matrix."""
    T = np.zeros((d, 2))
    T[0, 0] = 1.0
    T[1, 1] = 1.0
    return T


def rotation_matrix(theta: float, d: int = 3) -> np.ndarray:
    """
    In-plane rotation matrix restricted to the xy-plane (Eq. 2).

    Parameters
    ----------
    theta : float   Rotation angle in radians.
    d     : int     Embedding dimension (2 or 3).

    Returns
    -------
    R : np.ndarray, shape (d, d)
    """
    R = np.eye(d)
    c, s = float(np.cos(theta)), float(np.sin(theta))
    R[0, 0] = c;  R[0, 1] = -s
    R[1, 0] = s;  R[1, 1] =  c
    return R


def rotation_matrix_batch(thetas: np.ndarray, d: int = 3) -> np.ndarray:
    """
    Vectorised in-plane rotation matrices for N cells.

    Parameters
    ----------
    thetas : (N,)  angles in radians.

    Returns
    -------
    R_batch : (N, d, d)
    """
    N = len(thetas)
    R_batch = np.tile(np.eye(d), (N, 1, 1))
    c = np.cos(thetas)
    s = np.sin(thetas)
    R_batch[:, 0, 0] = c;  R_batch[:, 0, 1] = -s
    R_batch[:, 1, 0] = s;  R_batch[:, 1, 1] =  c
    return R_batch


def project(
    S: np.ndarray,        # (M, d)
    theta: float,
    l: np.ndarray,        # (d,)
    d: int = 3,
) -> np.ndarray:          # (M, 2)
    """
    Compute the aligned, projected 2-D prediction X^i (Eq. 1).

      X^i = T( S^i R^{i T} + 1 l^{i T} )

    Parameters
    ----------
    S     : (M, d)  Latent configuration for one cell.
    theta : float   In-plane rotation angle for this cell.
    l     : (d,)    Translation vector; z-component is ignored when d=3.
    d     : int     Embedding dimension.

    Returns
    -------
    X : (M, 2)
    """
    R = rotation_matrix(theta, d)           # (d, d)
    # aligned = S R^T + 1 l^T  → shape (M, d)
    aligned = S @ R.T + l[None, :]
    # project to 2D
    return aligned @ _T(d)                  # (M, 2)


def project_batch(
    S_batch: np.ndarray,       # (N, M, d)
    thetas: np.ndarray,        # (N,)
    translations: np.ndarray,  # (N, d)
    d: int = 3,
) -> np.ndarray:               # (N, M, 2)
    """
    Vectorised projection for all N cells.
    """
    N, M, _ = S_batch.shape
    R_batch = rotation_matrix_batch(thetas, d)  # (N, d, d)
    T_mat = _T(d)                               # (d, 2)

    # aligned[i] = S[i] @ R[i].T + l[i]  → (N, M, d)
    aligned = np.einsum("nmd,nkd->nmk", S_batch, R_batch)
    aligned += translations[:, None, :]

    # project: (N, M, d) @ (d, 2) → (N, M, 2)
    X = aligned @ T_mat
    return X


def project_template(
    mu: np.ndarray,   # (M, d)
    d: int = 3,
) -> np.ndarray:      # (M, 2)
    """Project a template configuration to 2D (no rotation/translation)."""
    return mu @ _T(d)


def distance_lower_bound(
    X_2d: np.ndarray,  # (M, 2)
) -> np.ndarray:       # (M, M)
    """
    Pairwise Euclidean distances in 2-D.

    These are lower bounds on the corresponding latent 3-D distances (Eq. 3):
      ‖T(a) - T(b)‖₂  ≤  ‖a - b‖₂
    """
    diff = X_2d[:, None, :] - X_2d[None, :, :]   # (M, M, 2)
    return np.sqrt((diff ** 2).sum(axis=-1))
