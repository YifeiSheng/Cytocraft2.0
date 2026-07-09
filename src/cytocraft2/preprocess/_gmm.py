"""
Weighted Gaussian Mixture Model helpers for multi-focal focus counting.

These are internal helpers called by preprocess/localization.py.
Uses only numpy/scipy (no sklearn or torch required).
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
from scipy.special import gammaln, digamma


# ---------------------------------------------------------------------------
# BIC-based model selection
# ---------------------------------------------------------------------------

def _e_step(pts, pi, mu, sigma2):
    """Soft assignments for isotropic spherical GMM."""
    N, D = pts.shape
    K = len(pi)
    log_resp = np.zeros((N, K))
    for k in range(K):
        diff = pts - mu[k]
        log_resp[:, k] = (
            np.log(pi[k] + 1e-300)
            - 0.5 * D * np.log(2 * np.pi * sigma2[k])
            - 0.5 * np.sum(diff ** 2, axis=1) / sigma2[k]
        )
    log_resp -= log_resp.max(axis=1, keepdims=True)
    resp = np.exp(log_resp)
    resp /= resp.sum(axis=1, keepdims=True) + 1e-300
    return resp


def _m_step(pts, resp, weights):
    """M-step for weighted isotropic GMM."""
    N, K = resp.shape
    D = pts.shape[1]
    Nk = (resp * weights[:, None]).sum(axis=0) + 1e-10
    pi = Nk / Nk.sum()
    mu = (resp * weights[:, None])[:, :, None] * pts[:, None, :]
    mu = mu.sum(axis=0) / Nk[:, None]
    sigma2 = np.zeros(K)
    for k in range(K):
        diff = pts - mu[k]
        sigma2[k] = (
            resp[:, k] * weights * np.sum(diff ** 2, axis=1)
        ).sum() / (D * Nk[k])
    sigma2 = np.maximum(sigma2, 1e-6)
    return pi, mu, sigma2


def _gmm_log_likelihood(pts, weights, pi, mu, sigma2):
    N, D = pts.shape
    K = len(pi)
    ll = 0.0
    for n in range(N):
        comp = sum(
            pi[k] * _gauss_pdf(pts[n], mu[k], sigma2[k])
            for k in range(K)
        )
        ll += weights[n] * np.log(comp + 1e-300)
    return ll


def _gauss_pdf(x, mu, sigma2):
    D = len(x)
    return (
        (2 * np.pi * sigma2) ** (-D / 2)
        * np.exp(-0.5 * np.sum((x - mu) ** 2) / sigma2)
    )


def fit_gmm(pts, weights, K, n_init=3, n_iter=100):
    """Fit a K-component isotropic GMM with EM; return best-of-n_init."""
    N, D = pts.shape
    best_ll = -np.inf
    best_params = None
    for _ in range(n_init):
        # Initialise
        idx = np.random.choice(N, K, replace=False)
        mu = pts[idx].copy()
        sigma2 = np.full(K, np.var(pts) / K + 1e-6)
        pi = np.ones(K) / K
        prev_ll = -np.inf
        for it in range(n_iter):
            resp = _e_step(pts, pi, mu, sigma2)
            pi, mu, sigma2 = _m_step(pts, resp, weights)
            ll = _gmm_log_likelihood(pts, weights, pi, mu, sigma2)
            if abs(ll - prev_ll) < 1e-6 * abs(prev_ll) + 1e-10:
                break
            prev_ll = ll
        if ll > best_ll:
            best_ll = ll
            best_params = (pi.copy(), mu.copy(), sigma2.copy(), ll)
    return best_params  # (pi, mu, sigma2, ll)


def bic(log_ll, n_params, N):
    return -2 * log_ll + n_params * np.log(N)


def weighted_gmm_bic(
    pts: np.ndarray,
    weights: np.ndarray,
    max_k: int,
    min_sep: float,
) -> Tuple[int, np.ndarray, float]:
    """
    Select the number of foci K via BIC.

    Parameters
    ----------
    pts      : (n, 2)  molecule coordinates.
    weights  : (n,)    per-molecule weights (MIDCount).
    max_k    : maximum K to try.
    min_sep  : minimum inter-focus distance to count as distinct.

    Returns
    -------
    k_best : int
    means  : np.ndarray (k_best, 2)
    ll     : float
    """
    N, D = pts.shape
    best_bic = np.inf
    best_k = 1
    best_mu = pts.mean(axis=0, keepdims=True)

    for k in range(1, max_k + 1):
        params = fit_gmm(pts, weights, k)
        if params is None:
            continue
        pi, mu, sigma2, ll = params
        # number of free parameters: K*(D means + 1 sigma + 1 pi) - 1
        n_params = k * (D + 2) - 1
        b = bic(ll, n_params, N)
        if b < best_bic:
            # Check separation criterion
            if k >= 2:
                dists = [
                    np.linalg.norm(mu[a] - mu[b_])
                    for a in range(k) for b_ in range(a + 1, k)
                ]
                if min(dists) < min_sep:
                    continue  # foci too close – prefer simpler model
            best_bic = b
            best_k = k
            best_mu = mu

    return best_k, best_mu, best_bic


# ---------------------------------------------------------------------------
# Variational Bayes posterior over K
# ---------------------------------------------------------------------------

def variational_gmm_posterior(
    pts: np.ndarray,
    weights: np.ndarray,
    max_k: int,
    alpha_prior: float = 1.0,
    n_iter: int = 50,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Approximate posterior P(K | data) via marginal likelihood estimates.

    Uses empirical Bayes: for each K, estimate the log-marginal-likelihood
    via a variational lower bound, then normalise with a Dirichlet prior.

    Returns
    -------
    probs      : np.ndarray (max_k,) posterior probability for K=1…max_k.
    means_per_k: list of np.ndarray, means_per_k[k-1] has shape (k, 2).
    """
    log_marg = np.zeros(max_k)
    means_per_k: List[np.ndarray] = []

    for k in range(1, max_k + 1):
        params = fit_gmm(pts, weights, k, n_init=3, n_iter=n_iter)
        if params is None:
            log_marg[k - 1] = -np.inf
            means_per_k.append(pts[:1])
        else:
            pi, mu, sigma2, ll = params
            # Approx log-marginal: ll - 0.5 * BIC penalty
            n_params = k * (pts.shape[1] + 2) - 1
            log_marg[k - 1] = ll - 0.5 * n_params * np.log(len(pts))
            means_per_k.append(mu.copy())

    # Dirichlet prior with alpha_prior favouring K=1
    prior = np.array([alpha_prior / k for k in range(1, max_k + 1)])
    log_prior = np.log(prior / prior.sum())
    log_post = log_marg + log_prior
    log_post -= log_post.max()
    probs = np.exp(log_post)
    probs /= probs.sum()
    return probs, means_per_k
