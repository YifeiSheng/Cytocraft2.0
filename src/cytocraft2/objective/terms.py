"""
Cytocraft 2.0 objective terms (Sections 4.5–4.5.5 of the manuscript).

All functions are pure NumPy, differentiable wrt S_batch (and optionally
wrt theta / l) via explicit gradient expressions.

Notation
--------
N   number of cells
M   number of genes
d   embedding dimension (2 or 3)
T   number of stages / conditions

Public API
----------
L_data(X, Z, W, Omega, sigma)            -> scalar  (Eq. 7)
L_data_aniso(X, Z, W, Omega, Sigma_inv)  -> scalar  (Eq. 9)
L_tmpl(S_batch, template, stage_labels)  -> scalar  (Eq. 11)
L_arch(S_batch, pairs, h, Omega,
       stage_labels, delta, kappa)       -> scalar  (Eq. 14)
L_arch_soft(S_batch, A, h, Omega,
            stage_labels, delta, kappa)  -> scalar  (soft-edge Eq. 12/14)
L_depth(S_batch)                         -> scalar  (Eq. 13 – d=3 only)
L_dyn(template)                          -> scalar  (Eq. 15)
L_dyn_arch(h_list, pairs_list)           -> scalar  (Eq. 16)

total_loss(S_batch, X, Z, W, Omega,
           template, stage_labels,
           pairs_per_stage, h_per_stage,
           cfg, Sigma_inv=None)          -> (loss scalar, grads_S (N,M,d))

grad_S_data(X, Z, W, Omega, S_batch,
            thetas, translations, sigma, d) -> (N,M,d)
"""
from __future__ import annotations

from typing import Dict, FrozenSet, List, Optional, Tuple
import numpy as np


Pair = Tuple[int, int]


# ---------------------------------------------------------------------------
# Term 1: weighted data-fit  (Eq. 7)
# ---------------------------------------------------------------------------

def L_data(
    X: np.ndarray,        # (N, M, 2) predicted 2D positions
    Z: np.ndarray,        # (2N, M) observed localisation points
    W: np.ndarray,        # (N, M) weights
    Omega: np.ndarray,    # (N, M) bool observed mask
    sigma: float = 1.0,
) -> float:
    """
    Weighted isotropic Gaussian data-fit (Eq. 7).

      L_data = 1/(2σ²) Σ_i Σ_{j∈Ω_i} w^i_j ‖z^i_j - x^i_j‖²
    """
    N = X.shape[0]
    total = 0.0
    for i in range(N):
        obs = Omega[i]
        if not obs.any():
            continue
        z_i = np.stack([Z[i * 2], Z[i * 2 + 1]], axis=1)   # (M, 2)
        diff = z_i[obs] - X[i][obs]                           # (k, 2)
        w = W[i][obs]
        total += float(np.dot(w, (diff ** 2).sum(axis=1)))

    return total / (2.0 * sigma ** 2)


def L_data_batch(
    X: np.ndarray,        # (N, M, 2)
    Z: np.ndarray,        # (2N, M)
    W: np.ndarray,        # (N, M)
    Omega: np.ndarray,    # (N, M) bool
    sigma: float = 1.0,
) -> float:
    """Vectorised equivalent of L_data (same result, faster)."""
    N, M = W.shape
    z_x = Z[0::2]   # (N, M)
    z_y = Z[1::2]   # (N, M)
    diff_x = np.where(Omega, z_x - X[:, :, 0], 0.0)
    diff_y = np.where(Omega, z_y - X[:, :, 1], 0.0)
    sq_err = (diff_x ** 2 + diff_y ** 2) * W
    return float(sq_err.sum()) / (2.0 * sigma ** 2)


# ---------------------------------------------------------------------------
# Term 1 (optional): anisotropic data-fit  (Eq. 9)
# ---------------------------------------------------------------------------

def L_data_aniso(
    X: np.ndarray,           # (N, M, 2)
    Z: np.ndarray,           # (2N, M)
    W: np.ndarray,           # (N, M)
    Omega: np.ndarray,       # (N, M) bool
    Sigma_inv: np.ndarray,   # (N, M, 2, 2) precision matrices
) -> float:
    """
    Anisotropic / Mahalanobis data-fit (Eq. 9).

      L_data_aniso = 1/2 Σ_i Σ_{j∈Ω_i} w^i_j (z-x)^T Σ^{-1}_{ij} (z-x)
    """
    N, M = W.shape
    z_x = Z[0::2]   # (N, M)
    z_y = Z[1::2]
    d_x = np.where(Omega, z_x - X[:, :, 0], 0.0)   # (N, M)
    d_y = np.where(Omega, z_y - X[:, :, 1], 0.0)   # (N, M)
    # (N, M, 2)
    d_vec = np.stack([d_x, d_y], axis=-1)
    # Mahalanobis:  d @ Sigma_inv @ d^T  per (i,j)
    Sd = np.einsum("nmpq,nmq->nmp", Sigma_inv, d_vec)   # (N, M, 2)
    maha = (d_vec * Sd).sum(axis=-1)                     # (N, M)
    return float((W * Omega * maha).sum()) / 2.0


# ---------------------------------------------------------------------------
# Term 2: template proximity  (Eq. 11)
# ---------------------------------------------------------------------------

def L_tmpl(
    S_batch: np.ndarray,    # (N, M, d)
    template: np.ndarray,   # (n_stages, M, d)
    stage_labels: Optional[np.ndarray] = None,  # (N,) int, None → all stage 0
) -> float:
    """
    Template proximity regularisation (Eq. 11).

      L_tmpl = Σ_i 1/M ‖S^i - μ^{t(i)}‖_F²
    """
    N, M, d = S_batch.shape
    if stage_labels is None:
        mu = template[0]   # (M, d)
        diff = S_batch - mu[None]
    else:
        mu_i = template[stage_labels]   # (N, M, d)
        diff = S_batch - mu_i
    return float((diff ** 2).sum()) / M


# ---------------------------------------------------------------------------
# Term 3: architecture-consistency  (Eq. 14)
# ---------------------------------------------------------------------------

def _sigmoid(x):
    """Numerically stable element-wise sigmoid."""
    pos = x >= 0
    result = np.empty_like(x, dtype=float)
    result[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    result[~pos] = ex / (1.0 + ex)
    return result


def _affinity_batch(
    S_batch: np.ndarray,       # (N, M, d)
    pair_list: List[Pair],
    delta: float,
    kappa: float,
) -> np.ndarray:               # (N, |F|)
    """Compute b^i_{jj'} for all cells and pairs simultaneously."""
    j_arr = np.array([p[0] for p in pair_list], dtype=int)
    jp_arr = np.array([p[1] for p in pair_list], dtype=int)
    diffs = S_batch[:, j_arr, :] - S_batch[:, jp_arr, :]   # (N, |F|, d)
    dists = np.linalg.norm(diffs, axis=-1)                   # (N, |F|)
    return _sigmoid(kappa * (dists - delta))


def L_arch(
    S_batch: np.ndarray,                         # (N, M, d)
    pairs_per_stage: List[FrozenSet[Pair]],       # length n_stages
    h_per_stage: List[np.ndarray],               # each (|F^t|,), stage-ordered
    Omega: np.ndarray,                           # (N, M) bool
    stage_labels: Optional[np.ndarray] = None,   # (N,) int
    delta: float = 0.0,
    kappa: float = 1.0,
) -> float:
    """
    Architecture-consistency on sparse far pairs (Eq. 14).

      L_arch = Σ_i 1/|F^{t(i)}| Σ_{(j,j')∈F^{t(i)}} 𝟏{j∈Ω_i, j'∈Ω_i}
                    (b^i_{jj'} - h^{t(i)}_{jj'})²
    """
    N = S_batch.shape[0]
    if stage_labels is None:
        stage_labels = np.zeros(N, dtype=int)

    n_stages = len(pairs_per_stage)
    total = 0.0

    for t in range(n_stages):
        pairs = pairs_per_stage[t]
        if not pairs:
            continue
        h_t = h_per_stage[t]                        # (|F^t|,)
        pair_list = sorted(pairs)
        F_sz = len(pair_list)

        idx_t = np.where(stage_labels == t)[0]
        if len(idx_t) == 0:
            continue

        S_t = S_batch[idx_t]
        Omega_t = Omega[idx_t]

        j_arr = np.array([p[0] for p in pair_list], dtype=int)
        jp_arr = np.array([p[1] for p in pair_list], dtype=int)

        # Observed mask per pair: both genes must be observed
        obs_mask = Omega_t[:, j_arr] & Omega_t[:, jp_arr]   # (N_t, F_sz)

        # Affinities
        b = _affinity_batch(S_t, pair_list, delta, kappa)    # (N_t, F_sz)

        # Architecture loss: only observed pairs
        sq = obs_mask * (b - h_t[None, :]) ** 2              # (N_t, F_sz)
        n_obs_per_cell = obs_mask.sum(axis=1).clip(min=1)    # (N_t,)
        cell_loss = sq.sum(axis=1) / n_obs_per_cell           # (N_t,)
        total += float(cell_loss.sum())

    return total


def L_arch_soft(
    S_batch: np.ndarray,                        # (N, M, d)
    A: np.ndarray,                              # (M, M) soft-edge weights
    h_per_stage: List[np.ndarray],
    Omega: np.ndarray,                          # (N, M) bool
    pairs_per_stage: List[FrozenSet[Pair]],
    stage_labels: Optional[np.ndarray] = None,
    delta: float = 0.0,
    kappa: float = 1.0,
) -> float:
    """
    Soft-edge architecture-consistency (Eq. 12 / soft version of Eq. 14).

      L_arch_soft = Σ_i 1/Z Σ_{j<j'} ẽ_{jj'} 𝟏{j∈Ω_i, j'∈Ω_i}
                        (b^i_{jj'} - h^{t(i)}_{jj'})²
    """
    # For simplicity, we iterate over stage far-pair sets and weight by A_{jj'}
    N = S_batch.shape[0]
    if stage_labels is None:
        stage_labels = np.zeros(N, dtype=int)

    n_stages = len(pairs_per_stage)
    total = 0.0
    Z_norm = float(A.sum()) or 1.0

    for t in range(n_stages):
        pairs = pairs_per_stage[t]
        if not pairs:
            continue
        h_t = h_per_stage[t]
        pair_list = sorted(pairs)

        idx_t = np.where(stage_labels == t)[0]
        if len(idx_t) == 0:
            continue

        S_t = S_batch[idx_t]
        Omega_t = Omega[idx_t]

        j_arr = np.array([p[0] for p in pair_list], dtype=int)
        jp_arr = np.array([p[1] for p in pair_list], dtype=int)

        a_jjp = A[j_arr, jp_arr]                              # (|F|,)
        obs_mask = Omega_t[:, j_arr] & Omega_t[:, jp_arr]    # (N_t, |F|)

        b = _affinity_batch(S_t, pair_list, delta, kappa)     # (N_t, |F|)
        sq = obs_mask * a_jjp[None, :] * (b - h_t[None, :]) ** 2
        total += float(sq.sum())

    return total / Z_norm


# ---------------------------------------------------------------------------
# Term 4: depth regularisation  (Eq. 13)
# ---------------------------------------------------------------------------

def L_depth(
    S_batch: np.ndarray,   # (N, M, d)  d must be 3
) -> float:
    """
    Depth regularisation (Eq. 13).

      L_depth = Σ_i 1/M Σ_j (s^i_{j,3})²

    Returns 0 when d < 3.
    """
    if S_batch.shape[2] < 3:
        return 0.0
    depth = S_batch[:, :, 2]   # (N, M)
    N, M = depth.shape
    return float((depth ** 2).sum()) / M


# ---------------------------------------------------------------------------
# Term 5: dynamical smoothness  (Eq. 15, 16)
# ---------------------------------------------------------------------------

def L_dyn(
    template: np.ndarray,   # (n_stages, M, d)
) -> float:
    """
    Dynamical template smoothness (Eq. 15).

      L_dyn = Σ_{t=2}^T 1/M ‖μ^{(t)} - μ^{(t-1)}‖_F²
    """
    T, M, d = template.shape
    if T < 2:
        return 0.0
    diff = template[1:] - template[:-1]   # (T-1, M, d)
    return float((diff ** 2).sum()) / M


def L_dyn_arch(
    h_per_stage: List[np.ndarray],            # h^{(t)} arrays
    pairs_per_stage: List[FrozenSet[Pair]],
) -> float:
    """
    Dynamical architecture smoothness (Eq. 16).

      L_dyn-arch = Σ_{t=2}^T 1/|F^{(t)}∩F^{(t-1)}|
                    Σ_{(j,j')∈F^{(t)}∩F^{(t-1)}} (h^{(t)}_{jj'} - h^{(t-1)}_{jj'})²
    """
    T = len(h_per_stage)
    if T < 2:
        return 0.0
    total = 0.0
    for t in range(1, T):
        common = pairs_per_stage[t] & pairs_per_stage[t - 1]
        if not common:
            continue
        pair_list = sorted(common)
        idx_t = {p: k for k, p in enumerate(sorted(pairs_per_stage[t]))}
        idx_tm1 = {p: k for k, p in enumerate(sorted(pairs_per_stage[t - 1]))}
        h_curr = np.array([h_per_stage[t][idx_t[p]] for p in pair_list])
        h_prev = np.array([h_per_stage[t - 1][idx_tm1[p]] for p in pair_list])
        total += float(((h_curr - h_prev) ** 2).sum()) / len(pair_list)
    return total


# ---------------------------------------------------------------------------
# Complete objective + gradient wrt S
# ---------------------------------------------------------------------------

def total_loss(
    S_batch: np.ndarray,                          # (N, M, d)
    X: np.ndarray,                                # (N, M, 2) projected predictions
    Z: np.ndarray,                                # (2N, M)
    W: np.ndarray,                                # (N, M)
    Omega: np.ndarray,                            # (N, M) bool
    template: np.ndarray,                         # (n_stages, M, d)
    stage_labels: Optional[np.ndarray],           # (N,) int or None
    pairs_per_stage: List[FrozenSet[Pair]],
    h_per_stage: List[np.ndarray],
    cfg,
    Sigma_inv: Optional[np.ndarray] = None,       # (N, M, 2, 2) or None
    A_soft: Optional[np.ndarray] = None,          # (M, M) soft-edge weights or None
) -> Tuple[float, Dict[str, float]]:
    """
    Complete Cytocraft 2.0 objective (Eq. 17).

      L = L_data + β L_tmpl + λ L_arch + γ L_depth + η L_dyn + η_A L_dyn-arch

    Returns
    -------
    (total_loss float, components dict)
    """
    # Data term
    if cfg.use_anisotropic_fit and Sigma_inv is not None:
        ld = L_data_aniso(X, Z, W, Omega, Sigma_inv)
    else:
        ld = L_data_batch(X, Z, W, Omega, sigma=cfg.sigma)

    lt = L_tmpl(S_batch, template, stage_labels)

    if cfg.use_soft_edge and A_soft is not None:
        la = L_arch_soft(S_batch, A_soft, h_per_stage, Omega,
                         pairs_per_stage, stage_labels, cfg.delta, cfg.kappa)
    else:
        la = L_arch(S_batch, pairs_per_stage, h_per_stage, Omega,
                    stage_labels, cfg.delta, cfg.kappa)

    lgamma = L_depth(S_batch) if cfg.d == 3 else 0.0
    ldy = L_dyn(template)
    ldya = L_dyn_arch(h_per_stage, pairs_per_stage)

    total = (ld
             + cfg.beta * lt
             + cfg.lambda_arch * la
             + cfg.gamma * lgamma
             + cfg.eta * ldy
             + cfg.eta_A * ldya)

    components = {
        "data": ld,
        "tmpl": lt,
        "arch": la,
        "depth": lgamma,
        "dyn": ldy,
        "dyn_arch": ldya,
        "total": total,
    }
    return total, components


# ---------------------------------------------------------------------------
# Gradient of L_data wrt S_batch  (used by optimizer)
# ---------------------------------------------------------------------------

def grad_S_data(
    X: np.ndarray,                # (N, M, 2)
    Z: np.ndarray,                # (2N, M)
    W: np.ndarray,                # (N, M)
    Omega: np.ndarray,            # (N, M) bool
    S_batch: np.ndarray,          # (N, M, d)
    thetas: np.ndarray,           # (N,)
    sigma: float = 1.0,
    d: int = 3,
) -> np.ndarray:                  # (N, M, d)
    """
    Gradient ∂L_data / ∂S_batch.

    X^i_j = T (s^i_j R^{iT} + l^i)
    ∂L_data/∂s^i_j = 1/σ² w^i_j R^i T^T (x^i_j - z^i_j)

    where T is the (d×2) projection matrix (first two rows of identity),
    and R^i is the (d×d) rotation matrix.
    """
    from cytocraft2.geometry.projection import rotation_matrix, _T

    N, M, _ = S_batch.shape
    T_mat = _T(d)                    # (d, 2)
    grad = np.zeros_like(S_batch)

    z_x = Z[0::2]   # (N, M)
    z_y = Z[1::2]

    for i in range(N):
        R = rotation_matrix(thetas[i], d)   # (d, d)
        # residual: x - z  shape (M, 2), zeroed for unobserved
        obs = Omega[i]
        res = np.zeros((M, 2))
        res[obs, 0] = X[i, obs, 0] - z_x[i, obs]
        res[obs, 1] = X[i, obs, 1] - z_y[i, obs]

        # w (M,) applied element-wise
        w = W[i]   # (M,)
        # grad wrt s^i_j = 1/σ² * w_j * R @ T @ res_j
        # shape: R (d,d), T_mat.T (2,d), res[j] (2,) → (d,)
        # = R @ (T_mat @ res[j]) * w_j / σ²
        # RT_mat = R @ T_mat ... wait: we need ∂/∂s with X=T(sR^T + l)
        # x = s R^T T^T   → ∂x/∂s = R T^T (via chain rule, T projects x)
        # Actually: X = (S R^T + 1 l^T) @ T  → ∂x^i_j/∂s^i_j = R T
        # => ∂L/∂s^i_j = w_j/σ² * T^T R^T  res_j  (chain rule from squared loss)
        # Recall T^T = T_mat^T, shape (2, d); res_j (2,)
        # grad[i, j] = w_j/σ² * R @ T_mat @ res_j  but R^T T res  ...
        # Let's be careful:
        #   L_data = Σ w_j ‖z_j - x_j‖²/(2σ²)
        #   ∂/∂s_j = -w_j/σ² * (z_j - x_j) * ∂x_j/∂s_j
        #           = w_j/σ² * (x_j - z_j) * ∂x_j/∂s_j
        #   x_j = T (s_j R^T + l)  = s_j R^T T^T ... wait T is (d,2) so
        #   x_j = (s_j @ R.T) @ T_mat      [shape (d,) @ (d,d) → (d,) ; (d,) @ (d,2) → (2,)]
        #   ∂x_j/∂s_j = R.T @ T_mat    or T_mat.T @ R ?
        #   More carefully: x_j = T s_j^T R^T = (R s_j)^T T^T ... scalar so just:
        #   x_j = T @ R @ s_j   (2,) = (2,d)(d,d)(d,) ... hmm T is (d,2)
        # Actually: X = S @ R.T @ T_mat   elementwise per j:
        #   x_j = (s_j @ R.T) @ T_mat  since s_j is row vector (1,d)
        # But in matrix form for cell i:  X_i = S_i @ R^T @ T_mat  (M,2)
        # ∂L/∂S_i = 1/σ² diag(w_i obs) (X_i - Z_i) @ T_mat^T @ R
        # => grad[i] = w_i[:,None] * res_i @ T_mat.T @ R  ... (M,d)
        # = 1/σ² * W_i (masked) * res_i @ (T_mat.T @ R)
        RT = (T_mat.T @ R)          # (2, d) → but T_mat (d,2), T_mat.T (2,d), R (d,d)
        # (M, 2) @ (2, d) → (M, d)
        g = (w / (sigma ** 2))[:, None] * (res @ RT)
        grad[i] = g

    return grad


def grad_S_tmpl(
    S_batch: np.ndarray,    # (N, M, d)
    template: np.ndarray,   # (n_stages, M, d)
    stage_labels: Optional[np.ndarray],
    beta: float,
    M: int,
) -> np.ndarray:            # (N, M, d)
    """Gradient ∂(β L_tmpl) / ∂S_batch."""
    if stage_labels is None:
        mu_i = template[0][None]   # (1, M, d)
    else:
        mu_i = template[stage_labels]   # (N, M, d)
    return (2.0 * beta / M) * (S_batch - mu_i)


def grad_S_depth(
    S_batch: np.ndarray,   # (N, M, 3)
    gamma: float,
    M: int,
) -> np.ndarray:           # (N, M, 3)
    """Gradient ∂(γ L_depth) / ∂S_batch[:,:,2] only."""
    grad = np.zeros_like(S_batch)
    grad[:, :, 2] = (2.0 * gamma / M) * S_batch[:, :, 2]
    return grad


def grad_S_arch(
    S_batch: np.ndarray,
    pairs_per_stage: List[FrozenSet[Pair]],
    h_per_stage: List[np.ndarray],
    Omega: np.ndarray,
    stage_labels: Optional[np.ndarray],
    delta: float,
    kappa: float,
    lambda_arch: float,
) -> np.ndarray:            # (N, M, d)
    """
    Gradient ∂(λ L_arch) / ∂S_batch.

    b^i_{jj'} = σ(κ (‖Δ‖ - δ))  where Δ = s^i_j - s^i_{j'}
    ∂b/∂s^i_j  = κ · b·(1-b) · Δ / ‖Δ‖
    ∂b/∂s^i_{j'} = -κ · b·(1-b) · Δ / ‖Δ‖
    ∂L_arch/∂s^i_j = λ * 2(b-h) * ∂b/∂s^i_j  (for each pair involving j)
    """
    N, M, d = S_batch.shape
    if stage_labels is None:
        stage_labels = np.zeros(N, dtype=int)

    grad = np.zeros_like(S_batch)

    for t, pairs in enumerate(pairs_per_stage):
        if not pairs:
            continue
        pair_list = sorted(pairs)
        F_sz = len(pair_list)
        h_t = h_per_stage[t]

        idx_t = np.where(stage_labels == t)[0]
        if len(idx_t) == 0:
            continue

        j_arr = np.array([p[0] for p in pair_list], dtype=int)
        jp_arr = np.array([p[1] for p in pair_list], dtype=int)

        S_t = S_batch[idx_t]               # (N_t, M, d)
        Omega_t = Omega[idx_t]             # (N_t, M)

        obs_mask = Omega_t[:, j_arr] & Omega_t[:, jp_arr]  # (N_t, F_sz)
        n_obs = obs_mask.sum(axis=1).clip(min=1)             # (N_t,)

        delta_jjp = S_t[:, j_arr, :] - S_t[:, jp_arr, :]   # (N_t, F_sz, d)
        dists = np.linalg.norm(delta_jjp, axis=-1)           # (N_t, F_sz)
        safe_dists = np.maximum(dists, 1e-8)

        b = _sigmoid(kappa * (dists - delta))                # (N_t, F_sz)
        db_ddist = kappa * b * (1.0 - b)                    # (N_t, F_sz)

        # direction: (N_t, F_sz, d)
        direction = delta_jjp / safe_dists[:, :, None]

        # ∂b/∂s_j  per pair direction, shape (N_t, F_sz, d)
        db_dsj  =  db_ddist[:, :, None] * direction
        db_dsjp = -db_ddist[:, :, None] * direction

        # (b - h)   shape (N_t, F_sz)
        bh = (b - h_t[None, :]) * obs_mask   # masked

        # Weight by 2λ / n_obs_cell
        coeff = (2.0 * lambda_arch / n_obs[:, None]) * bh   # (N_t, F_sz)

        # Accumulate gradients
        g_jjp_j  = coeff[:, :, None] * db_dsj    # (N_t, F_sz, d)
        g_jjp_jp = coeff[:, :, None] * db_dsjp   # (N_t, F_sz, d)

        # Scatter to gene indices
        np.add.at(grad[idx_t], (slice(None), j_arr),  g_jjp_j)
        np.add.at(grad[idx_t], (slice(None), jp_arr), g_jjp_jp)

    return grad


def total_grad_S(
    S_batch: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    W: np.ndarray,
    Omega: np.ndarray,
    template: np.ndarray,
    stage_labels: Optional[np.ndarray],
    pairs_per_stage: List[FrozenSet[Pair]],
    h_per_stage: List[np.ndarray],
    thetas: np.ndarray,
    cfg,
) -> np.ndarray:    # (N, M, d)
    """
    Complete gradient ∂L / ∂S_batch.
    """
    N, M, d = S_batch.shape
    g = grad_S_data(X, Z, W, Omega, S_batch, thetas, sigma=cfg.sigma, d=d)
    g += grad_S_tmpl(S_batch, template, stage_labels, cfg.beta, M)
    if d == 3:
        g += grad_S_depth(S_batch, cfg.gamma, M)
    g += grad_S_arch(S_batch, pairs_per_stage, h_per_stage, Omega,
                     stage_labels, cfg.delta, cfg.kappa, cfg.lambda_arch)
    return g
