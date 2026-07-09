"""
Cytocraft v1 initialiser bridge (Section 4.3).

This module wraps the Cytocraft v1 multi-start optimisation to produce:
  • An initial template configuration F_v1  (M × d)
  • Per-cell in-plane rotation angles θ^i_v1  (N,)
  • Convergence / quality metadata

It then converts these into Cytocraft 2.0 format:
  • Templates  μ^(t)  (n_stages × M × d)
  • Per-cell S^i initialised to the appropriate template (N × M × d)
  • Per-cell rotation matrices R^i  (N × d × d)  – in-plane restricted

If the v1 package is unavailable, a lightweight Generalised Procrustes
Analysis (GPA) fallback initialiser is used instead, which is always
available using only numpy/scipy.

Public API
----------
initialise_from_v1(Z, Omega, W, gene_ids, cell_ids, stage_labels, cfg)
    -> InitResult namedtuple

fallback_gpa_init(Z, Omega, W, d, n_starts, seed)
    -> InitResult namedtuple
"""
from __future__ import annotations

import sys
import logging
import time
import warnings
from pathlib import Path
from typing import List, Optional, NamedTuple

import numpy as np
from scipy import linalg as LA

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Return type
# ---------------------------------------------------------------------------

class InitResult(NamedTuple):
    """Cytocraft 2.0 initialisation package."""
    template: np.ndarray        # (n_stages, M, d) – v2 mu^(t) format
    S: np.ndarray               # (N, M, d) per-cell latent configurations
    theta: np.ndarray           # (N,) in-plane rotation angles (radians)
    translation: np.ndarray     # (N, d) per-cell translation vectors l^i
    gene_ids: List[str]         # M gene IDs (may be shorter after v1 filtering)
    cell_ids: List[str]         # N cell IDs (may be shorter after v1 filtering)
    omega: np.ndarray           # (N, M) bool observed mask (re-aligned)
    weights: np.ndarray         # (N, M) float reliability weights (re-aligned)
    rmsd_v1: float              # best RMSD from v1 multi-start
    meta: dict                  # additional metadata for logging


# ---------------------------------------------------------------------------
# Public: try v1 first, fall back to GPA
# ---------------------------------------------------------------------------

def initialise_from_v1(
    Z: np.ndarray,           # (2N, M) effective localisation points
    Omega: np.ndarray,       # (N, M) bool
    W: np.ndarray,           # (N, M) float
    gene_ids: List[str],
    cell_ids: List[str],
    stage_labels: Optional[np.ndarray],  # (N,) int stage index, None = single stage
    cfg,
) -> InitResult:
    """
    Primary initialiser: call Cytocraft v1 and convert its output to v2 format.

    Falls back to GPA if the v1 package cannot be imported.
    """
    n_stages = cfg.n_stages if stage_labels is not None else 1
    d = cfg.d

    v1_available = _ensure_v1_importable(cfg.v1_package_path)
    if v1_available:
        try:
            return _v1_init(Z, Omega, W, gene_ids, cell_ids,
                            stage_labels, n_stages, d, cfg)
        except Exception as exc:
            warnings.warn(
                f"Cytocraft v1 initialisation failed ({exc}); "
                "falling back to GPA initialiser.",
                stacklevel=2,
            )
    return fallback_gpa_init(Z, Omega, W, gene_ids, cell_ids,
                             stage_labels, n_stages, d, cfg)


# ---------------------------------------------------------------------------
# v1 bridge
# ---------------------------------------------------------------------------

def _ensure_v1_importable(v1_path: Optional[str]) -> bool:
    """Add v1 path to sys.path and attempt import."""
    if v1_path:
        v1_path_abs = str(Path(v1_path).resolve())
        if v1_path_abs not in sys.path:
            sys.path.insert(0, v1_path_abs)
    try:
        import cytocraft.craft  # noqa: F401
        return True
    except ImportError:
        return False


def _v1_init(Z, Omega, W, gene_ids, cell_ids,
             stage_labels, n_stages, d, cfg) -> InitResult:
    """Run the v1 multi-start optimiser and extract per-stage templates."""
    import cytocraft.craft as cc

    N = len(cell_ids)
    M = len(gene_ids)

    # v1 uses a (2N, M) Z with NaN for missing; our Z is already in that format
    Z_v1 = Z.copy()
    Z_v1 = cc.normalizeZ(Z_v1)
    Z_v1, gene_ids_v1 = cc.filterGenes(
        Z_v1, list(gene_ids), cfg.nan_threshold
    )

    # Build annotation adata for v1
    import anndata as ad
    import pandas as pd
    obs_df = pd.DataFrame(index=[str(c) for c in cell_ids])
    var_df = pd.DataFrame(index=list(gene_ids_v1))
    adata = ad.AnnData(
        X=np.zeros((N, len(gene_ids_v1))),
        obs=obs_df,
        var=var_df,
    )
    adata.uns["gene_list"] = gene_ids_v1
    adata.uns["cell_list"] = list(cell_ids)

    # Anchor mask
    n_anchor = cfg.n_anchor or max(
        10, int(cfg.percent_anchor * len(gene_ids_v1))
    )
    Mask = _build_mask(Z_v1, gene_ids_v1, cell_ids, n_anchor)

    # Run v1 multi-start
    adata_out = cc.craft(
        Z_v1, adata, "Human",    # species used for chr annotation only
        Mask=Mask,
        thresh_rmsd=cfg.thresh_rmsd_v1,
        seed=42,
        n_starts=cfg.n_starts,
    )

    # Extract configuration F and rotation matrices
    F_v1 = adata_out.uns["F"].values.astype(float)     # (M_v1, 3)
    RM = adata_out.obsm["Rotation"]                     # (N_v1, 3, 3)
    gene_ids_out = list(adata_out.uns["reconstruction_genelist"])
    cell_ids_out = list(adata_out.uns["reconstruction_celllist"])
    rmsd = float(adata_out.uns["multistart_info"]["best_rmsd"])

    return _pack_init_result(
        F_v1, RM, gene_ids_out, cell_ids_out,
        Z, Omega, W, gene_ids, cell_ids,
        stage_labels, n_stages, d, rmsd,
        meta={"source": "v1", "n_starts": cfg.n_starts},
    )


def _build_mask(Z, gene_ids, cell_ids, n_anchor):
    """Build boolean anchor mask (same logic as v1 MASK)."""
    import cytocraft.craft as cc
    # Reuse v1 pattern but via direct construction
    N = len(cell_ids)
    M = len(gene_ids)
    mask = np.zeros((N, M), dtype=bool)
    for i in range(N):
        row = Z[i * 2]
        not_nan = ~np.isnan(row)
        valid_j = np.where(not_nan)[0]
        chosen = valid_j[:n_anchor]
        mask[i, chosen] = True
    return mask


# ---------------------------------------------------------------------------
# GPA fallback (always available)
# ---------------------------------------------------------------------------

def fallback_gpa_init(
    Z: np.ndarray,
    Omega: np.ndarray,
    W: np.ndarray,
    gene_ids: List[str],
    cell_ids: List[str],
    stage_labels: Optional[np.ndarray],
    n_stages: int,
    d: int,
    cfg,
    seed: int = 42,
) -> InitResult:
    """
    Multi-start Generalised Procrustes Analysis (GPA) initialiser.

    Runs cfg.n_starts random initialisations and returns the one with
    the lowest reconstruction error as the v2 initialisation.
    """
    t0 = time.time()
    rng = np.random.RandomState(seed)
    N = len(cell_ids)
    M = len(gene_ids)
    logger.info(
        "GPA initialiser: cells=%d genes=%d d=%d starts=%d",
        N, M, d, cfg.n_starts,
    )

    best_err = np.inf
    best_params = None

    # Run GPA once to get a base template, then perturb it for each start.
    try:
        logger.info("GPA base run started")
        F_base, thetas_base, translations_base, _ = _run_gpa(Z, Omega, W, M, N, d)
        logger.info("GPA base run finished")
    except Exception:
        logger.exception("GPA base run failed; starts will use mean initialisation")
        F_base = None

    for start in range(cfg.n_starts):
        start_rng = np.random.RandomState(rng.randint(0, 2**31 - 1))
        start_t = time.time()
        try:
            if F_base is not None and start > 0:
                # Perturb the base GPA template so each start explores a
                # different basin. Scale jitter to data spread.
                scale = float(np.nanstd(Z)) * 0.3
                F_init = F_base + start_rng.randn(*F_base.shape) * scale
                logger.info("GPA start %d/%d with perturbed base", start + 1, cfg.n_starts)
                F, thetas, translations, err = _run_gpa(
                    Z, Omega, W, M, N, d, F_init=F_init
                )
            else:
                logger.info("GPA start %d/%d", start + 1, cfg.n_starts)
                F, thetas, translations, err = _run_gpa(Z, Omega, W, M, N, d)
        except Exception as exc:
            logger.warning(
                "GPA start %d/%d failed after %.1fs: %s",
                start + 1, cfg.n_starts, time.time() - start_t, exc,
            )
            continue
        logger.info(
            "GPA start %d/%d finished in %.1fs with error %.6f",
            start + 1, cfg.n_starts, time.time() - start_t, err,
        )
        if err < best_err:
            best_err = err
            best_params = (F.copy(), thetas.copy(), translations.copy())
            logger.info("GPA start %d is new best: %.6f", start + 1, best_err)

    if best_params is None:
        logger.warning("All GPA starts failed; using column-mean fallback template")
        # Last-resort: use column-mean of Z as flat template
        F = np.zeros((M, d))
        for j in range(M):
            xs = Z[0::2, j]
            ys = Z[1::2, j]
            F[j, 0] = np.nanmean(xs)
            F[j, 1] = np.nanmean(ys)
        thetas = np.zeros(N)
        translations = np.zeros((N, d))
        best_err = np.inf
        best_params = (F, thetas, translations)
    F, thetas, translations = best_params
    logger.info("GPA initialiser complete in %.1fs; best error %.6f", time.time() - t0, best_err)

    return _pack_init_result(
        F, None, list(gene_ids), list(cell_ids),
        Z, Omega, W, gene_ids, cell_ids,
        stage_labels, n_stages, d, best_err,
        meta={"source": "gpa", "n_starts": cfg.n_starts},
        thetas_ext=thetas,
        translations_ext=translations,
    )


def _run_gpa(Z, Omega, W, M, N, d, max_iter=50, tol=1e-4, F_init=None):
    """Single GPA run: iterative template averaging + per-cell Kabsch."""
    if F_init is not None:
        F = F_init.copy()
    else:
        # Initialise template as mean of observed centroids
        F = np.zeros((M, d))
        for j in range(M):
            xs = Z[0::2, j][Omega[:, j]]
            ys = Z[1::2, j][Omega[:, j]]
            if len(xs):
                F[j, 0] = np.nanmean(xs)
                F[j, 1] = np.nanmean(ys) if d >= 2 else 0.0
        if d == 3:
            F[:, 2] = 0.0

    thetas = np.zeros(N)
    translations = np.zeros((N, d))
    prev_err = np.inf

    for _ in range(max_iter):
        # Alignment step: per-cell 2D Procrustes onto F[:, :2]
        aligned = np.zeros((N, M, 2))
        for i in range(N):
            obs = np.where(Omega[i])[0]
            if len(obs) < 2:
                continue
            src = np.stack([Z[i * 2, obs], Z[i * 2 + 1, obs]], axis=1)
            ref = F[obs, :2]
            w = W[i, obs]
            R2, t2, _ = kabsch_weighted_2d(src, ref, w)
            thetas[i] = np.arctan2(R2[1, 0], R2[0, 0])
            if d == 3:
                translations[i, :2] = t2
            else:
                translations[i] = t2
            aligned[i, obs] = src @ R2.T + t2

        # Template update
        newF = np.zeros_like(F)
        for j in range(M):
            obs_i = np.where(Omega[:, j])[0]
            if len(obs_i) == 0:
                continue
            pts = aligned[obs_i, j]
            wts = W[obs_i, j]
            if wts.sum() > 0:
                newF[j, :2] = np.average(pts, weights=wts, axis=0)

        err = np.nanmean((newF[:, :2] - F[:, :2]) ** 2) ** 0.5
        F = newF
        if abs(err - prev_err) < tol:
            break
        prev_err = err

    return F, thetas, translations, prev_err


# ---------------------------------------------------------------------------
# Kabsch (2D weighted)
# ---------------------------------------------------------------------------

def kabsch_weighted_2d(
    P: np.ndarray,  # (k, 2) source
    Q: np.ndarray,  # (k, 2) target
    w: np.ndarray,  # (k,)   weights
) -> tuple:
    """
    Weighted 2D Kabsch alignment: find (R, t) minimising Σ w‖Q-PR^T-t‖².
    Returns (R, t, rmsd).
    """
    w = np.maximum(w, 0.0)
    wtot = w.sum()
    if wtot < 1e-12:
        return np.eye(2), np.zeros(2), np.inf

    w_norm = w / wtot
    cp = (w_norm[:, None] * P).sum(axis=0)
    cq = (w_norm[:, None] * Q).sum(axis=0)
    Pc = P - cp
    Qc = Q - cq

    H = (w_norm[:, None] * Pc).T @ Qc
    U, s, Vt = LA.svd(H)

    # Reflection check
    det_sign = LA.det(Vt.T @ U.T)
    D = np.diag([1.0, det_sign])
    R = (Vt.T @ D @ U.T)
    t = cq - cp @ R.T

    residuals = ((P @ R.T + t) - Q)
    rmsd = float(np.sqrt((w * (residuals ** 2).sum(axis=1)).sum() / wtot))
    return R, t, rmsd


# ---------------------------------------------------------------------------
# Packing helper
# ---------------------------------------------------------------------------

def _pack_init_result(
    F: np.ndarray,
    RM,
    gene_ids_out: List[str],
    cell_ids_out: List[str],
    Z_orig: np.ndarray,
    Omega_orig: np.ndarray,
    W_orig: np.ndarray,
    gene_ids_orig: List[str],
    cell_ids_orig: List[str],
    stage_labels,
    n_stages: int,
    d: int,
    rmsd: float,
    meta: dict,
    thetas_ext=None,
    translations_ext=None,
) -> InitResult:
    """Assemble an InitResult from raw v1/GPA outputs."""
    N_out = len(cell_ids_out)
    M_out = len(gene_ids_out)

    # Re-index Omega and W to the surviving genes/cells
    ci_map = {c: i for i, c in enumerate(cell_ids_orig)}
    gi_map = {g: j for j, g in enumerate(gene_ids_orig)}
    ci_out = [ci_map[c] for c in cell_ids_out if c in ci_map]
    gi_out = [gi_map[g] for g in gene_ids_out if g in gi_map]

    Omega_out = Omega_orig[np.ix_(ci_out, gi_out)]
    W_out = W_orig[np.ix_(ci_out, gi_out)]

    # Build d-dimensional F
    F_d = np.zeros((M_out, d))
    src_d = min(F.shape[1], d)
    F_d[:, :src_d] = F[:M_out, :src_d]

    # Templates: one per stage
    if n_stages == 1 or stage_labels is None:
        template = F_d[None]  # (1, M, d)
    else:
        stage_ids = stage_labels[ci_out]
        template = np.zeros((n_stages, M_out, d))
        for t in range(n_stages):
            idx = np.where(stage_ids == t)[0]
            template[t] = F_d

    # Per-cell latent configs S^i ← template[t(i)]
    S = np.zeros((N_out, M_out, d))
    for i in range(N_out):
        t = 0 if (stage_labels is None or n_stages == 1) else int(stage_labels[ci_out[i]])
        S[i] = template[t]

    # Per-cell rotation angles and translations
    if thetas_ext is not None:
        thetas = thetas_ext[ci_out]
        translations = translations_ext[ci_out]
    elif RM is not None:
        # Extract in-plane angle from 3×3 rotation matrix
        thetas = np.array([
            np.arctan2(float(RM[i, 1, 0]), float(RM[i, 0, 0]))
            for i in range(N_out)
        ])
        translations = np.zeros((N_out, d))
    else:
        thetas = np.zeros(N_out)
        translations = np.zeros((N_out, d))

    return InitResult(
        template=template,
        S=S,
        theta=thetas,
        translation=translations,
        gene_ids=gene_ids_out,
        cell_ids=cell_ids_out,
        omega=Omega_out,
        weights=W_out,
        rmsd_v1=rmsd,
        meta=meta,
    )
