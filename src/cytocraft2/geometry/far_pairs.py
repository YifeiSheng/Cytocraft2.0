"""
Far-pair graph construction and architecture affinity utilities.

This implements the construction of the far-pair set F̃ (Section 4.6) and
the per-cell architectural indicator b^i_jj' (Eq. 10), as well as optional
soft-edge weighting (Section 4.8).

Public API
----------
build_far_pair_set(mu_2d, k_far, fixed_graph=True) -> frozenset
    Build the set F̃ of (j, j') locus pairs that are far apart in the
    template 2-D projection.

compute_cell_affinities(S_i, pairs, delta, kappa) -> dict[tuple, float]
    Compute latent 3-D pairwise distances and derive binary/soft indicators
    b^i_{jj'} for one cell.

compute_cell_affinities_batch(S_batch, pairs, delta, kappa) -> ndarray (N, |F̃|)
    Vectorised version for all N cells.

soft_edge_weights(mu_2d, tau, kappa_e) -> ndarray (M, M)
    Continuous edge-weight matrix for the soft-edge extension (Eq. 12).

pair_index(pairs) -> dict[tuple, int]
    Build a canonical (j, j') → index mapping for F̃.
"""
from __future__ import annotations

from typing import FrozenSet, List, Tuple, Dict
import numpy as np


Pair = Tuple[int, int]


# ---------------------------------------------------------------------------
# Far-pair set
# ---------------------------------------------------------------------------

def build_far_pair_set(
    mu_2d: np.ndarray,     # (M, 2) template projected to 2D
    k_far: int = 30,
    fixed_graph: bool = True,
) -> FrozenSet[Pair]:
    """
    Build the far-pair set F̃ (Section 4.6).

    For each locus j, take its k_far nearest neighbours in 2-D; those that
    rank in the *top half* of distances are considered "far" and collected.
    The set is made symmetric and de-duplicated.

    Parameters
    ----------
    mu_2d       : (M, 2)   Template 2-D projection.
    k_far       : int      Number of neighbours to test per locus.
    fixed_graph : bool     If True the graph is computed once from the
                           template and never updated.  (Always True here
                           since the template updates each iteration; the
                           caller controls when to recompute.)

    Returns
    -------
    frozenset of (j, j') pairs with j < j'.
    """
    M = mu_2d.shape[0]
    if M < 2:
        return frozenset()

    # Pairwise distances
    diff = mu_2d[:, None, :] - mu_2d[None, :, :]   # (M, M, 2)
    dist = np.sqrt((diff ** 2).sum(axis=-1))         # (M, M)
    np.fill_diagonal(dist, np.inf)

    k = min(k_far, M - 1)
    pairs: List[Pair] = []
    for j in range(M):
        row = dist[j]
        nn_idx = np.argpartition(row, k)[:k]
        nn_dist = row[nn_idx]
        median_d = np.median(nn_dist)
        far_idx = nn_idx[nn_dist >= median_d]
        for jp in far_idx:
            a, b = (int(j), int(jp)) if j < jp else (int(jp), int(j))
            pairs.append((a, b))

    return frozenset(pairs)


# ---------------------------------------------------------------------------
# Per-cell affinities
# ---------------------------------------------------------------------------

def compute_cell_affinities(
    S_i: np.ndarray,        # (M, d)
    pairs: FrozenSet[Pair],
    delta: float = 0.0,
    kappa: float = 1.0,
) -> Dict[Pair, float]:
    """
    Compute per-cell architectural indicator b^i_{jj'} (Eq. 10).

      b^i_{jj'} = σ(κ (‖s^i_j - s^i_{j'}‖ - δ))
                = 1 / (1 + exp(-κ (d_{jj'}^i - δ)))

    Parameters
    ----------
    S_i    : (M, d)   Latent configuration of cell i.
    pairs  : far-pair set F̃.
    delta  : float    Decision boundary distance (Eq. 10).
    kappa  : float    Slope of the sigmoid.

    Returns
    -------
    dict mapping (j, j') -> b^i_{jj'}  (float in (0, 1))
    """
    result: Dict[Pair, float] = {}
    for j, jp in pairs:
        diff = S_i[j] - S_i[jp]
        d = float(np.linalg.norm(diff))
        b = _sigmoid(kappa * (d - delta))
        result[(j, jp)] = b
    return result


def compute_cell_affinities_batch(
    S_batch: np.ndarray,        # (N, M, d)
    pairs: FrozenSet[Pair],
    delta: float = 0.0,
    kappa: float = 1.0,
) -> np.ndarray:                # (N, |F̃|)
    """
    Vectorised architectural affinities for all N cells.

    Returns a float array of shape (N, |F̃|) in the canonical pair order
    given by pair_index(pairs).
    """
    pair_list = sorted(pairs)
    if not pair_list:
        N = S_batch.shape[0]
        return np.zeros((N, 0), dtype=np.float32)

    j_arr = np.array([p[0] for p in pair_list], dtype=int)
    jp_arr = np.array([p[1] for p in pair_list], dtype=int)

    # Latent distances: (N, |F̃|)
    diffs = S_batch[:, j_arr, :] - S_batch[:, jp_arr, :]   # (N, |F̃|, d)
    dists = np.linalg.norm(diffs, axis=-1)                   # (N, |F̃|)
    B = _sigmoid(kappa * (dists - delta))                    # (N, |F̃|)
    return B.astype(np.float32)


# ---------------------------------------------------------------------------
# Soft-edge weights (Section 4.8)
# ---------------------------------------------------------------------------

def soft_edge_weights(
    mu_2d: np.ndarray,   # (M, 2)
    tau: float = 0.5,
    kappa_e: float = 1.0,
) -> np.ndarray:          # (M, M)
    """
    Continuous edge-weight matrix A for the soft-edge extension (Eq. 12).

      A_{jj'} = 1 / (1 + exp(κ_e (‖μ_j - μ_{j'}‖ - τ)))

    Larger weight for loci close in template 2D; near-zero for distant pairs.

    Parameters
    ----------
    mu_2d  : (M, 2)   Template 2-D projection.
    tau    : float    Distance threshold (same units as mu_2d).
    kappa_e: float    Slope of the sigmoid.

    Returns
    -------
    A : (M, M) float, symmetric, zero diagonal.
    """
    diff = mu_2d[:, None, :] - mu_2d[None, :, :]   # (M, M, 2)
    dist = np.sqrt((diff ** 2).sum(axis=-1))         # (M, M)
    A = _sigmoid(-kappa_e * (dist - tau))
    np.fill_diagonal(A, 0.0)
    return A.astype(np.float32)


# ---------------------------------------------------------------------------
# Index helper
# ---------------------------------------------------------------------------

def pair_index(pairs: FrozenSet[Pair]) -> Dict[Pair, int]:
    """Return a canonical (j, j') → integer-index mapping."""
    return {p: idx for idx, p in enumerate(sorted(pairs))}


# ---------------------------------------------------------------------------
# Internal
# ---------------------------------------------------------------------------

def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    pos = x >= 0
    result = np.empty_like(x, dtype=float)
    result[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    result[~pos] = ex / (1.0 + ex)
    return result
