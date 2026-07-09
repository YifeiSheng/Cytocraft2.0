"""
NB grid-count model + optional low-rank residual (Section 4.10.3–4.10.5).

Implements Algorithm 2:
  Step 3 – Optional NB refinement (total correction Δ^i_j and dispersion φ_j).
  Step 4 – Optional low-rank residual factors (C, G, Sf) (Eq. 33).

Public API
----------
NBImputationModel
    Container for NB imputation parameters.

fit_nb_imputation(Y, O_mask, pi, mu_tilde, cfg)
    -> NBImputationModel

predict_nb_imputation(model, pi, mu_tilde)
    -> mu_hat  (N, M, S)
"""
from __future__ import annotations

from typing import Optional, NamedTuple, Dict, List
import logging
import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Model container
# ---------------------------------------------------------------------------

class NBImputationModel(NamedTuple):
    """Fitted NB imputation parameters."""
    log_delta: np.ndarray    # (N, M) log-scale correction; 0 = no correction
    log_phi: np.ndarray      # (M,) log dispersion per gene
    C_factor: Optional[np.ndarray]   # (N, K) cell factors; None if not used
    G_factor: Optional[np.ndarray]   # (M, K) gene factors
    Sf_factor: Optional[np.ndarray]  # (S, K) spot factors
    loss_trace: List[float]


# ---------------------------------------------------------------------------
# NB log-likelihood (scalar)
# ---------------------------------------------------------------------------

def _nb_loglik(
    y: np.ndarray,         # integer counts
    mu: np.ndarray,        # positive means
    phi: np.ndarray,       # positive dispersion (per gene, broadcast over (N,M,S))
) -> float:
    """
    NB negative log-likelihood (scalar).

      -log p(y | μ, φ) = lgamma(y+φ) - lgamma(φ) - lgamma(y+1)
                         - φ log(φ/(φ+μ)) - y log(μ/(φ+μ))
    """
    from scipy.special import gammaln
    phi_b = phi[None, :, None]          # broadcast (1, M, 1)
    t1 = gammaln(y + phi_b) - gammaln(phi_b) - gammaln(y + 1.0)
    t2 = phi_b * np.log(phi_b / (phi_b + mu + 1e-10))
    t3 = y * np.log(mu / (phi_b + mu + 1e-10) + 1e-10)
    return -float((t1 + t2 + t3).sum())


def _nb_loglik_masked(y, mu, phi, mask):
    """NB loglik evaluated only on observed entries."""
    from scipy.special import gammaln
    N, M, S = y.shape
    phi_b = phi[None, :, None]
    t1 = gammaln(y + phi_b) - gammaln(phi_b) - gammaln(y + 1.0)
    t2 = phi_b * np.log(phi_b / (phi_b + mu + 1e-10))
    t3 = y * np.log(mu / (phi_b + mu + 1e-10) + 1e-10)
    ll = (t1 + t2 + t3) * mask
    return -float(ll.sum())


# ---------------------------------------------------------------------------
# Gradient helpers
# ---------------------------------------------------------------------------

def _grad_loglik_wrt_log_mu(y, mu, phi, mask):
    """∂(-NB_loglik) / ∂log_mu  (same shape as mu)."""
    phi_b = phi[None, :, None]
    # d(-loglik)/d(mu) = phi_b/(phi_b+mu) - y/(mu+1e-10) + y/(phi_b+mu)
    # d(-loglik)/d(log_mu) = mu * d/d(mu)
    dldmu = (phi_b / (phi_b + mu + 1e-10)) - (y / (mu + 1e-10)) + (y / (phi_b + mu + 1e-10))
    return (dldmu * mu) * mask


def _grad_loglik_wrt_log_phi(y, mu, phi, mask):
    """∂(-NB_loglik) / ∂log_phi  shape (M,)."""
    from scipy.special import digamma
    phi_b = phi[None, :, None]
    # d(-loglik)/d(phi) = -(digamma(y+phi) - digamma(phi) + log(phi/(phi+mu)) + 1 - (phi+y)/(phi+mu))
    dldphi = -(digamma(y + phi_b) - digamma(phi_b)
               + np.log(phi_b / (phi_b + mu + 1e-10) + 1e-10)
               + 1.0 - (phi_b + y) / (phi_b + mu + 1e-10))
    # d/d(log_phi) = phi * d/d(phi); sum over N and S
    return (dldphi * phi_b * mask).sum(axis=(0, 2))   # (M,)


# ---------------------------------------------------------------------------
# Main fitting routine (Algorithm 2, Steps 3–4)
# ---------------------------------------------------------------------------

def fit_nb_imputation(
    Y: np.ndarray,              # (N, M, S) observed spot counts (integer)
    O_mask: np.ndarray,         # (N, M, S) bool – which entries are observed
    pi: np.ndarray,             # (N, M, S) allocation weights (fixed)
    mu_tilde: np.ndarray,       # (N, M) external per-cell gene totals (>0)
    cfg,
    lr: float = 0.01,
    n_iter: int = 200,
    refine_totals: bool = False,
    use_lowrank: bool = False,
) -> NBImputationModel:
    """
    Fit NB imputation parameters via gradient descent.

    Parameters
    ----------
    Y          : (N, M, S)  spot-level integer count tensor.
    O_mask     : (N, M, S)  bool  – entries included in NB likelihood.
    pi         : (N, M, S)  allocation weights from geometry step.
    mu_tilde   : (N, M)     external per-cell gene totals.
    cfg        : Cytocraft2Config (uses cfg.n_rank, cfg.alpha_tot, etc.)
    refine_totals : bool    If True, optimise Δ^i_j correction (Option 2).
    use_lowrank   : bool    If True, fit low-rank residual (Section 4.10.4).

    Returns
    -------
    NBImputationModel
    """
    N, M, S = Y.shape
    Y = Y.astype(float)
    O_mask = O_mask.astype(float)
    pi = np.maximum(pi, 1e-30)
    mu_tilde = np.maximum(mu_tilde, 1e-10)

    # Parameters
    log_delta = np.zeros((N, M))                  # correction to totals
    log_phi = np.zeros(M)                          # log dispersion

    K = getattr(cfg, "n_rank", 5)
    C_factor = np.random.randn(N, K) * 0.01 if use_lowrank else None
    G_factor = np.random.randn(M, K) * 0.01 if use_lowrank else None
    Sf_factor = np.random.randn(S, K) * 0.01 if use_lowrank else None

    # Adam states
    m_phi, v_phi = np.zeros(M), np.zeros(M)
    m_delta, v_delta = np.zeros((N, M)), np.zeros((N, M))
    m_C, v_C = (np.zeros((N, K)), np.zeros((N, K))) if use_lowrank else (None, None)
    m_G, v_G = (np.zeros((M, K)), np.zeros((M, K))) if use_lowrank else (None, None)
    m_Sf, v_Sf = (np.zeros((S, K)), np.zeros((S, K))) if use_lowrank else (None, None)

    alpha_tot = getattr(cfg, "alpha_tot", 1.0)
    lambda_C = getattr(cfg, "lambda_C", 0.1)
    lambda_G = getattr(cfg, "lambda_G", 0.1)
    lambda_S = getattr(cfg, "lambda_S", 0.1)

    loss_trace: List[float] = []

    for t_iter in range(1, n_iter + 1):
        phi = np.exp(log_phi)   # (M,)

        # Build mean: μ^i_{j,s} = μ^i_j · π^i_{j,s} · exp(residual)
        if refine_totals:
            mu_total = mu_tilde * np.exp(log_delta)   # (N, M)
        else:
            mu_total = mu_tilde

        mu = mu_total[:, :, None] * pi   # (N, M, S)

        if use_lowrank:
            residual = np.einsum("nk,mk,sk->nms", C_factor, G_factor, Sf_factor)
            mu = mu * np.exp(residual)

        # NB loss
        nb_loss = _nb_loglik_masked(Y, mu, phi, O_mask)

        # Regularisation
        if refine_totals:
            reg_delta = alpha_tot * float((log_delta ** 2).sum())
        else:
            reg_delta = 0.0

        if use_lowrank:
            reg_fact = (lambda_C * float((C_factor ** 2).sum())
                        + lambda_G * float((G_factor ** 2).sum())
                        + lambda_S * float((Sf_factor ** 2).sum()))
        else:
            reg_fact = 0.0

        total_loss = nb_loss + reg_delta + reg_fact
        loss_trace.append(total_loss)

        # Gradients
        g_logmu = _grad_loglik_wrt_log_mu(Y, mu, phi, O_mask)  # (N,M,S)
        g_logphi = _grad_loglik_wrt_log_phi(Y, mu, phi, O_mask)  # (M,)

        # phi update
        g_logphi_full = g_logphi + 0.0   # no phi reg for now
        m_phi, v_phi, log_phi, _ = _adam_step(
            log_phi, g_logphi_full, m_phi, v_phi, t_iter, lr
        )

        if refine_totals:
            # d(-loglik)/d(log_delta^i_j) = sum_s g_logmu^i_{j,s}  (since d log_mu/d log_delta = 1)
            g_ld = g_logmu.sum(axis=2) + 2.0 * alpha_tot * log_delta
            m_delta, v_delta, log_delta, _ = _adam_step(
                log_delta, g_ld, m_delta, v_delta, t_iter, lr
            )

        if use_lowrank:
            # dmu/dC^{i,k} = mu * Σ_{j,s} G_{jk} Sf_{sk}  (chain rule via residual)
            g_C = np.einsum("nms,mk,sk->nk", g_logmu, G_factor, Sf_factor) + 2.0 * lambda_C * C_factor
            g_G = np.einsum("nms,nk,sk->mk", g_logmu, C_factor, Sf_factor) + 2.0 * lambda_G * G_factor
            g_Sf = np.einsum("nms,nk,mk->sk", g_logmu, C_factor, G_factor) + 2.0 * lambda_S * Sf_factor
            m_C, v_C, C_factor, _ = _adam_step(C_factor, g_C, m_C, v_C, t_iter, lr)
            m_G, v_G, G_factor, _ = _adam_step(G_factor, g_G, m_G, v_G, t_iter, lr)
            m_Sf, v_Sf, Sf_factor, _ = _adam_step(Sf_factor, g_Sf, m_Sf, v_Sf, t_iter, lr)

        if t_iter % 50 == 0 or t_iter == n_iter:
            logger.debug("NB iter %d/%d  loss=%.4f", t_iter, n_iter, total_loss)

    return NBImputationModel(
        log_delta=log_delta,
        log_phi=log_phi,
        C_factor=C_factor,
        G_factor=G_factor,
        Sf_factor=Sf_factor,
        loss_trace=loss_trace,
    )


def predict_nb_imputation(
    model: NBImputationModel,
    pi: np.ndarray,         # (N, M, S)
    mu_tilde: np.ndarray,   # (N, M)
) -> np.ndarray:            # (N, M, S)
    """
    Compute fitted expected subcellular counts μ^i_{j,s} (Eq. 36).
    """
    mu_total = mu_tilde * np.exp(model.log_delta)
    mu = mu_total[:, :, None] * pi
    if model.C_factor is not None:
        residual = np.einsum("nk,mk,sk->nms", model.C_factor,
                             model.G_factor, model.Sf_factor)
        mu = mu * np.exp(residual)
    return mu


# ---------------------------------------------------------------------------
# Adam helper
# ---------------------------------------------------------------------------

def _adam_step(params, grads, m, v, t, lr,
               beta1=0.9, beta2=0.999, eps=1e-8):
    m_new = beta1 * m + (1.0 - beta1) * grads
    v_new = beta2 * v + (1.0 - beta2) * (grads ** 2)
    m_hat = m_new / (1.0 - beta1 ** t)
    v_hat = v_new / (1.0 - beta2 ** t)
    p_new = params - lr * m_hat / (np.sqrt(v_hat) + eps)
    return m_new, v_new, p_new, None
