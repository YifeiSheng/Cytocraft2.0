"""
Architecture consensus, rewiring statistics and permutation testing.

Sections 4.7–4.9 of the manuscript.

Public API
----------
extract_consensus(S_batch, pairs_per_stage, stage_labels, cfg)
    -> h_per_stage  (post-hoc Phase 2 computation from fit result)

rewiring_delta(h_t1, h_t2, pairs_t1, pairs_t2)
    -> delta_h dict[Pair, float]

permutation_test_rewiring(S_batch, stage_labels, pairs, cfg, n_perm)
    -> (pvalues dict[Pair, float], null_dist dict[Pair, array])

positional_conservation_test(S_batch, gene_ids, stage_labels, n_perm, seed)
    -> DataFrame with columns [gene, stat, pvalue]
"""
from __future__ import annotations

from typing import Callable, Dict, FrozenSet, List, Optional, Tuple
import numpy as np

from cytocraft2.geometry.far_pairs import compute_cell_affinities_batch


Pair = Tuple[int, int]


# ---------------------------------------------------------------------------
# Consensus extraction (Phase 2 post-hoc)
# ---------------------------------------------------------------------------

def extract_consensus(
    S_batch: np.ndarray,                         # (N, M, d)
    pairs_per_stage: List[FrozenSet[Pair]],
    stage_labels: np.ndarray,                    # (N,)
    cfg,
) -> List[np.ndarray]:
    """
    Post-hoc extraction of consensus weights h^{(t)} from a fitted S.

    Called after geometry optimisation to derive the sparse architecture
    without further geometry updates (Phase 2 of the manuscript).

    Returns list of h arrays (one per stage), aligned to pairs_per_stage.
    """
    n_stages = len(pairs_per_stage)
    h_per_stage: List[np.ndarray] = []

    for t in range(n_stages):
        pairs_t = pairs_per_stage[t]
        idx_t = np.where(stage_labels == t)[0]

        if not pairs_t or len(idx_t) == 0:
            h_per_stage.append(np.array([]))
            continue

        B = compute_cell_affinities_batch(
            S_batch[idx_t], pairs_t, cfg.delta, cfg.kappa
        )   # (N_t, |F_t|)

        h_t = np.clip(B.mean(axis=0), cfg.eps_clip, 1.0 - cfg.eps_clip)
        h_per_stage.append(h_t)

    return h_per_stage


# ---------------------------------------------------------------------------
# Rewiring delta between two stages
# ---------------------------------------------------------------------------

def rewiring_delta(
    h_t1: np.ndarray,
    h_t2: np.ndarray,
    pairs_t1: FrozenSet[Pair],
    pairs_t2: FrozenSet[Pair],
) -> Dict[Pair, float]:
    """
    Compute per-pair rewiring score Δh = h^{(t2)} - h^{(t1)} for pairs
    present in both stages.

    Returns
    -------
    dict mapping (j, j') -> delta_h (positive = more "far" in t2).
    """
    common = sorted(pairs_t1 & pairs_t2)
    if not common:
        return {}

    list_t1 = sorted(pairs_t1)
    list_t2 = sorted(pairs_t2)
    idx_t1 = {p: k for k, p in enumerate(list_t1)}
    idx_t2 = {p: k for k, p in enumerate(list_t2)}

    delta: Dict[Pair, float] = {}
    for p in common:
        delta[p] = float(h_t2[idx_t2[p]] - h_t1[idx_t1[p]])
    return delta


# ---------------------------------------------------------------------------
# Permutation test: rewiring significance
# ---------------------------------------------------------------------------

def permutation_test_rewiring(
    S_batch: np.ndarray,                        # (N, M, d)
    stage_labels: np.ndarray,                   # (N,)  binary (0/1 comparison)
    pairs: FrozenSet[Pair],                     # shared pairs to test
    cfg,
    n_perm: int = 1000,
    seed: int = 42,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    progress_every: int = 100,
) -> Tuple[Dict[Pair, float], Dict[Pair, np.ndarray]]:
    """
    Permutation test for rewiring significance (Section 4.9).

    Under H₀: cell labels are exchangeable. Permutes stage_labels and
    recomputes Δh, building a null distribution.

    Returns
    -------
    pvalues    : dict[Pair, float]
    null_dist  : dict[Pair, ndarray(n_perm,)]
    """
    rng = np.random.RandomState(seed)
    pair_list = sorted(pairs)
    if not pair_list:
        return {}, {}

    # Observed delta
    obs_delta = _compute_delta(S_batch, stage_labels, pairs, cfg)

    # Null
    null_dist = {p: np.zeros(n_perm) for p in pair_list}
    n = len(stage_labels)
    for perm_i in range(n_perm):
        perm_labels = rng.permutation(stage_labels)
        perm_delta = _compute_delta(S_batch, perm_labels, pairs, cfg)
        for p in pair_list:
            null_dist[p][perm_i] = abs(perm_delta.get(p, 0.0))
        _maybe_report_progress(perm_i + 1, n_perm, progress_callback, progress_every)

    pvalues: Dict[Pair, float] = {}
    for p in pair_list:
        obs_val = abs(obs_delta.get(p, 0.0))
        pvalues[p] = float((null_dist[p] >= obs_val).mean())

    return pvalues, null_dist


def _compute_delta(
    S_batch: np.ndarray,
    stage_labels: np.ndarray,
    pairs: FrozenSet[Pair],
    cfg,
) -> Dict[Pair, float]:
    """Helper: compute per-pair Δh between stage 1 and stage 0."""
    pair_list = sorted(pairs)

    def _h_for_stage(t):
        idx = np.where(stage_labels == t)[0]
        if len(idx) == 0:
            return None
        B = compute_cell_affinities_batch(S_batch[idx], pairs, cfg.delta, cfg.kappa)
        return np.clip(B.mean(axis=0), cfg.eps_clip, 1.0 - cfg.eps_clip)

    h0 = _h_for_stage(0)
    h1 = _h_for_stage(1)
    if h0 is None or h1 is None:
        return {}

    idx_map = {p: k for k, p in enumerate(pair_list)}
    return {p: float(h1[idx_map[p]] - h0[idx_map[p]]) for p in pair_list}


# ---------------------------------------------------------------------------
# Positional conservation test (per-gene cross-stage stability)
# ---------------------------------------------------------------------------

def positional_conservation_test(
    S_batch: np.ndarray,         # (N, M, d)
    gene_ids: List[str],
    stage_labels: np.ndarray,    # (N,)  values 0..T-1
    n_perm: int = 1000,
    seed: int = 42,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    progress_every: int = 100,
) -> "pd.DataFrame":
    """
    Per-gene permutation test for positional conservation across stages.

    Test statistic: negative mean pairwise distance between per-stage
    centroids.  Under H₀ stage labels are permuted.

    Returns a pandas DataFrame with columns:
        gene, stat (observed), pvalue
    """
    import pandas as pd

    rng = np.random.RandomState(seed)
    N, M, d = S_batch.shape
    n_stages = int(stage_labels.max()) + 1

    def _stat(s_labels):
        centroids = np.zeros((n_stages, M, d))
        for t in range(n_stages):
            idx = np.where(s_labels == t)[0]
            if len(idx):
                centroids[t] = S_batch[idx].mean(axis=0)
        # Mean pairwise distance between stage centroids per gene
        stats = np.zeros(M)
        count = 0
        for t1 in range(n_stages):
            for t2 in range(t1 + 1, n_stages):
                diff = centroids[t1] - centroids[t2]
                stats += (diff ** 2).sum(axis=-1)
                count += 1
        if count:
            stats /= count
        return -np.sqrt(stats)   # negative distance → large = conserved

    obs_stats = _stat(stage_labels)

    null_mat = np.zeros((n_perm, M))
    for perm_i in range(n_perm):
        perm_labels = rng.permutation(stage_labels)
        null_mat[perm_i] = _stat(perm_labels)
        _maybe_report_progress(perm_i + 1, n_perm, progress_callback, progress_every)

    pvalues = (null_mat >= obs_stats[None, :]).mean(axis=0)

    return pd.DataFrame({
        "gene": gene_ids,
        "stat": obs_stats,
        "pvalue": pvalues,
    })


def _maybe_report_progress(
    completed: int,
    total: int,
    callback: Optional[Callable[[int, int], None]],
    every: int,
) -> None:
    if callback is None or total <= 0:
        return
    interval = max(1, int(every))
    if completed == total or completed % interval == 0:
        callback(completed, total)
