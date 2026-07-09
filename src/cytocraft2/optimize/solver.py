"""
Cytocraft 2.0 alternating optimiser (Algorithm 1).

This module implements the full outer alternating loop described in
Section 4.6 of the manuscript, plus a pure-NumPy Adam inner solver for
the per-cell S^i update step.

Public API
----------
FitResult
    NamedTuple returned by fit_alternating.

fit_alternating(Z, Omega, W, stage_labels, cfg, init_result)
    -> FitResult

adam_update(params, grads, m, v, t, lr, beta1, beta2, eps)
    -> (params_new, m_new, v_new)
"""
from __future__ import annotations

import logging
from typing import Dict, FrozenSet, List, NamedTuple, Optional, Tuple

import numpy as np

from cytocraft2.config import Cytocraft2Config
from cytocraft2.init.v1_adapter import InitResult
from cytocraft2.geometry.projection import project_batch, project_template
from cytocraft2.geometry.alignment import update_alignment_batch
from cytocraft2.geometry.far_pairs import (
    build_far_pair_set,
    compute_cell_affinities_batch,
)
from cytocraft2.objective.terms import (
    total_loss,
    total_grad_S,
    L_dyn_arch,
)

logger = logging.getLogger(__name__)

Pair = Tuple[int, int]


# ---------------------------------------------------------------------------
# Return type
# ---------------------------------------------------------------------------

class FitResult(NamedTuple):
    """Cytocraft 2.0 fit output."""
    S: np.ndarray                       # (N, M, d) per-cell latent configs
    theta: np.ndarray                   # (N,) in-plane angles
    translation: np.ndarray             # (N, d) translations
    template: np.ndarray                # (n_stages, M, d) consensus templates
    h_per_stage: List[np.ndarray]       # per-stage consensus weights
    pairs_per_stage: List[FrozenSet[Pair]]
    gene_ids: List[str]
    cell_ids: List[str]
    loss_trace: List[float]             # total loss per outer iteration
    component_trace: List[Dict]         # per-iteration component breakdown
    n_iter: int


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def fit_alternating(
    Z: np.ndarray,                          # (2N, M)
    Omega: np.ndarray,                      # (N, M) bool
    W: np.ndarray,                          # (N, M) float
    stage_labels: Optional[np.ndarray],     # (N,) int or None
    cfg: Cytocraft2Config,
    init_result: InitResult,
) -> FitResult:
    """
    Run the Cytocraft 2.0 alternating optimiser (Algorithm 1).

    Parameters
    ----------
    Z           : (2N, M) localisation point matrix (NaN = missing).
    Omega       : (N, M) bool observed mask.
    W           : (N, M) reliability weights.
    stage_labels: (N,) int stage/condition per cell; None = single stage.
    cfg         : Cytocraft2Config hyperparameters.
    init_result : InitResult from the v1 adapter / GPA fallback.

    Returns
    -------
    FitResult
    """
    d = cfg.d
    gene_ids = init_result.gene_ids
    cell_ids = init_result.cell_ids
    N = len(cell_ids)
    M = len(gene_ids)

    if stage_labels is None:
        stage_labels = np.zeros(N, dtype=int)
    n_stages = int(stage_labels.max()) + 1

    # Working copies of optimisation variables
    S = init_result.S.copy().astype(float)            # (N, M, d)
    thetas = init_result.theta.copy().astype(float)   # (N,)
    translations = init_result.translation.copy().astype(float)  # (N, d)
    template = init_result.template.copy().astype(float)  # (n_stages, M, d)
    # Guard against NaN/Inf from init (e.g. genes with NaN localization coords)
    np.nan_to_num(S,        nan=0.0, posinf=0.0, neginf=0.0, copy=False)
    np.nan_to_num(template, nan=0.0, posinf=0.0, neginf=0.0, copy=False)

    # --- Build initial far-pair sets ---
    pairs_per_stage: List[FrozenSet[Pair]] = []
    h_per_stage: List[np.ndarray] = []
    for t in range(n_stages):
        mu_2d = project_template(template[t], d)
        pairs_t = build_far_pair_set(mu_2d, cfg.k_far, cfg.fixed_graph)
        pairs_per_stage.append(pairs_t)
        h_t = np.full(len(pairs_t), 0.5)
        h_per_stage.append(h_t)

    # Adam state for per-cell S update
    m_S = np.zeros_like(S)
    v_S = np.zeros_like(S)
    adam_t = 0

    loss_trace: List[float] = []
    component_trace: List[Dict] = []

    # Lambda warm-up schedule
    lambda_arch_final = cfg.lambda_arch
    warmup = cfg.warmup_lambda_iters

    for outer_it in range(cfg.n_iter):
        # Lambda warm-up
        lambda_now = (
            lambda_arch_final * min(1.0, outer_it / max(warmup, 1))
            if warmup > 0
            else lambda_arch_final
        )

        # ---------------------------------------------------------------
        # Step A: Alignment update (Kabsch per cell)
        # ---------------------------------------------------------------
        thetas, translations, _ = update_alignment_batch(
            Z, S, W, Omega, d
        )

        # ---------------------------------------------------------------
        # Step B: Compute projections X
        # ---------------------------------------------------------------
        X = project_batch(S, thetas, translations, d)   # (N, M, 2)

        # ---------------------------------------------------------------
        # Step C: Compute loss & gradients wrt S
        # ---------------------------------------------------------------
        # Temporarily override lambda for warm-up
        _orig_lambda = cfg.lambda_arch
        cfg_lam = _override_lambda(cfg, lambda_now)

        loss_val, components = total_loss(
            S, X, Z, W, Omega,
            template, stage_labels,
            pairs_per_stage, h_per_stage,
            cfg_lam,
        )
        g_S = total_grad_S(
            S, X, Z, W, Omega,
            template, stage_labels,
            pairs_per_stage, h_per_stage,
            thetas, cfg_lam,
        )
        cfg.lambda_arch = _orig_lambda  # restore

        loss_trace.append(float(loss_val))
        component_trace.append(components)

        # ---------------------------------------------------------------
        # Step D: Per-cell S update via Adam
        # ---------------------------------------------------------------
        adam_t += 1
        # Suppress NaN/Inf gradients (can arise from NaN localization coords)
        np.nan_to_num(g_S, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
        S, m_S, v_S = adam_update(S, g_S, m_S, v_S, adam_t, cfg.lr_S)
        np.nan_to_num(S, nan=0.0, posinf=0.0, neginf=0.0, copy=False)

        # ---------------------------------------------------------------
        # Step E: Template update
        # ---------------------------------------------------------------
        template = _update_templates(S, stage_labels, n_stages, cfg)

        # ---------------------------------------------------------------
        # Step F: Architecture update (consensus h)
        # ---------------------------------------------------------------
        for t in range(n_stages):
            idx_t = np.where(stage_labels == t)[0]
            if len(idx_t) == 0:
                continue
            pairs_t = pairs_per_stage[t]
            if not pairs_t:
                continue
            B_t = compute_cell_affinities_batch(
                S[idx_t], pairs_t, cfg.delta, cfg.kappa
            )   # (N_t, |F_t|)
            h_new = np.clip(B_t.mean(axis=0), cfg.eps_clip, 1.0 - cfg.eps_clip)
            h_per_stage[t] = h_new

        # ---------------------------------------------------------------
        # Step G: Optional far-pair refresh
        # ---------------------------------------------------------------
        if not cfg.fixed_graph and (outer_it + 1) % cfg.refresh_interval == 0:
            for t in range(n_stages):
                mu_2d = project_template(template[t], d)
                new_pairs = build_far_pair_set(mu_2d, cfg.k_far, False)
                # Union with previous for stability
                merged = pairs_per_stage[t] | new_pairs
                if len(merged) != len(pairs_per_stage[t]):
                    # Expand h array to include new pairs
                    old_pairs = pairs_per_stage[t]
                    pairs_per_stage[t] = merged
                    h_per_stage[t] = _expand_h(
                        h_per_stage[t], old_pairs, merged, cfg.eps_clip
                    )

        if outer_it % 10 == 0 or outer_it == cfg.n_iter - 1:
            logger.info(
                "iter %d/%d  loss=%.6f  data=%.4f  tmpl=%.4f  arch=%.4f  depth=%.4f",
                outer_it + 1, cfg.n_iter,
                components["total"], components["data"],
                components["tmpl"], components["arch"], components["depth"],
            )

    return FitResult(
        S=S,
        theta=thetas,
        translation=translations,
        template=template,
        h_per_stage=h_per_stage,
        pairs_per_stage=pairs_per_stage,
        gene_ids=gene_ids,
        cell_ids=cell_ids,
        loss_trace=loss_trace,
        component_trace=component_trace,
        n_iter=outer_it + 1,
    )


# ---------------------------------------------------------------------------
# Pure-NumPy Adam update
# ---------------------------------------------------------------------------

def adam_update(
    params: np.ndarray,
    grads: np.ndarray,
    m: np.ndarray,
    v: np.ndarray,
    t: int,
    lr: float = 0.01,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Adam parameter update (Kingma & Ba 2015).

    Returns (params_new, m_new, v_new).
    """
    m_new = beta1 * m + (1.0 - beta1) * grads
    v_new = beta2 * v + (1.0 - beta2) * (grads ** 2)
    m_hat = m_new / (1.0 - beta1 ** t)
    v_hat = v_new / (1.0 - beta2 ** t)
    params_new = params - lr * m_hat / (np.sqrt(v_hat) + eps)
    return params_new, m_new, v_new


# ---------------------------------------------------------------------------
# Template update
# ---------------------------------------------------------------------------

def _update_templates(
    S: np.ndarray,              # (N, M, d)
    stage_labels: np.ndarray,   # (N,)
    n_stages: int,
    cfg: Cytocraft2Config,
) -> np.ndarray:                # (n_stages, M, d)
    """
    Template update (Eq. 20 / 21).

    When cfg.eta == 0: simple per-stage mean.
    When cfg.eta > 0: solve the coupled tridiagonal system via gradient
    descent (cheaper for small T; efficient closed form for large T).
    """
    M, d = S.shape[1], S.shape[2]
    template = np.zeros((n_stages, M, d))

    # Stage means
    counts = np.zeros(n_stages, dtype=int)
    for t in range(n_stages):
        idx = np.where(stage_labels == t)[0]
        if len(idx):
            template[t] = S[idx].mean(axis=0)
            counts[t] = len(idx)

    if cfg.eta == 0.0 or n_stages < 2:
        return template

    # Smooth template via gradient descent on the joint quadratic
    mu = template.copy()
    np.nan_to_num(mu, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
    lr_mu = 0.1 / (n_stages + 1)
    for _ in range(200):
        grad_mu = np.zeros_like(mu)
        for t in range(n_stages):
            idx = np.where(stage_labels == t)[0]
            if len(idx):
                s_mean = S[idx].mean(axis=0)
                np.nan_to_num(s_mean, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
                grad_mu[t] += 2.0 * (mu[t] - s_mean) * len(idx)
        for t in range(1, n_stages):
            g = 2.0 * cfg.eta * (mu[t] - mu[t - 1])
            grad_mu[t] += g
            grad_mu[t - 1] -= g
        np.nan_to_num(grad_mu, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
        mu -= lr_mu * grad_mu
        np.nan_to_num(mu, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
    return mu


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _override_lambda(cfg: Cytocraft2Config, lambda_now: float):
    """Return a shallow config copy with a different lambda_arch."""
    import copy
    cfg2 = copy.copy(cfg)
    cfg2.lambda_arch = lambda_now
    return cfg2


def _expand_h(
    h_old: np.ndarray,
    old_pairs: FrozenSet[Pair],
    new_pairs: FrozenSet[Pair],
    eps_clip: float,
) -> np.ndarray:
    """
    Expand h array to include newly added pairs (initialised to 0.5).
    """
    old_list = sorted(old_pairs)
    new_list = sorted(new_pairs)
    h_new = np.full(len(new_list), 0.5)
    old_idx = {p: k for k, p in enumerate(old_list)}
    for k, p in enumerate(new_list):
        if p in old_idx:
            h_new[k] = h_old[old_idx[p]]
    return np.clip(h_new, eps_clip, 1.0 - eps_clip)
