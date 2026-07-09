"""
Diagnostics and metrics for Cytocraft 2.0 fit quality.

Public API
----------
reconstruction_error(X, Z, Omega, W) -> dict
    Per-cell and per-gene weighted RMSD.

depth_distribution(S_batch) -> dict
    Summary statistics of latent depth (third coordinate).

edge_support_histogram(h_per_stage, pairs_per_stage, bins) -> dict
    Distribution of consensus edge weights h.

objective_trace_summary(loss_trace, component_trace) -> dict
    Convergence diagnostics from the loss trace.

save_diagnostics_csv(diag_dict, path)
    Write diagnostics to a CSV file.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Tuple
import numpy as np


Pair = Tuple[int, int]


# ---------------------------------------------------------------------------
# Reconstruction error
# ---------------------------------------------------------------------------

def reconstruction_error(
    X: np.ndarray,        # (N, M, 2) predicted 2D
    Z: np.ndarray,        # (2N, M) observed
    Omega: np.ndarray,    # (N, M) bool
    W: np.ndarray,        # (N, M) weights
) -> Dict:
    """
    Per-cell and per-gene weighted RMSD.

    Returns
    -------
    dict with keys:
      per_cell_rmsd  : (N,) float
      per_gene_rmsd  : (M,) float
      overall_wmse   : float
    """
    N, M, _ = X.shape
    z_x = Z[0::2]   # (N, M)
    z_y = Z[1::2]

    diff_x = np.where(Omega, z_x - X[:, :, 0], 0.0)
    diff_y = np.where(Omega, z_y - X[:, :, 1], 0.0)
    sq_err = diff_x ** 2 + diff_y ** 2   # (N, M)
    w_sq = sq_err * W

    # per-cell
    n_obs_cell = Omega.sum(axis=1).clip(min=1)
    per_cell_rmsd = np.sqrt((sq_err * Omega).sum(axis=1) / n_obs_cell)

    # per-gene
    n_obs_gene = Omega.sum(axis=0).clip(min=1)
    per_gene_rmsd = np.sqrt((sq_err * Omega).sum(axis=0) / n_obs_gene)

    # overall weighted
    w_tot = (W * Omega).sum()
    overall_wmse = float((w_sq * Omega).sum() / max(w_tot, 1e-12))

    return {
        "per_cell_rmsd": per_cell_rmsd,
        "per_gene_rmsd": per_gene_rmsd,
        "overall_wmse": overall_wmse,
        "overall_wrmse": float(np.sqrt(overall_wmse)),
    }


# ---------------------------------------------------------------------------
# Depth distribution
# ---------------------------------------------------------------------------

def depth_distribution(
    S_batch: np.ndarray,  # (N, M, d)
) -> Dict:
    """
    Summary statistics of the latent depth (third coordinate, d=3 only).
    """
    if S_batch.shape[2] < 3:
        return {"note": "d<3, no depth coordinate"}

    depth = S_batch[:, :, 2].ravel()
    return {
        "depth_mean": float(np.mean(depth)),
        "depth_std": float(np.std(depth)),
        "depth_abs_mean": float(np.mean(np.abs(depth))),
        "depth_p95": float(np.percentile(np.abs(depth), 95)),
        "depth_max": float(np.max(np.abs(depth))),
    }


# ---------------------------------------------------------------------------
# Edge support histogram
# ---------------------------------------------------------------------------

def edge_support_histogram(
    h_per_stage: List[np.ndarray],
    pairs_per_stage: List[FrozenSet[Pair]],
    bins: int = 20,
) -> Dict:
    """
    Distribution of consensus edge weights h across all stages.
    """
    all_h = np.concatenate([h for h in h_per_stage if len(h) > 0])
    if len(all_h) == 0:
        return {"note": "no edges"}

    counts, edges = np.histogram(all_h, bins=bins, range=(0, 1))
    return {
        "hist_counts": counts.tolist(),
        "hist_edges": edges.tolist(),
        "n_edges_total": int(len(all_h)),
        "h_mean": float(all_h.mean()),
        "h_std": float(all_h.std()),
        "frac_high": float((all_h > 0.7).mean()),
        "frac_low": float((all_h < 0.3).mean()),
    }


# ---------------------------------------------------------------------------
# Objective trace summary
# ---------------------------------------------------------------------------

def objective_trace_summary(
    loss_trace: List[float],
    component_trace: Optional[List[Dict]] = None,
) -> Dict:
    """
    Convergence diagnostics from the loss trace.
    """
    arr = np.array(loss_trace)
    if len(arr) < 2:
        return {"note": "too few iterations"}

    rel_change = float(abs(arr[-1] - arr[-2]) / (abs(arr[-2]) + 1e-12))
    plateau_idx = _find_plateau(arr)

    result = {
        "n_iter": len(arr),
        "loss_start": float(arr[0]),
        "loss_end": float(arr[-1]),
        "rel_change_last": rel_change,
        "converged": rel_change < 1e-4,
        "plateau_iter": plateau_idx,
        "loss_trace": arr.tolist(),
    }

    if component_trace:
        last = component_trace[-1]
        result.update({
            "final_data": last.get("data", np.nan),
            "final_tmpl": last.get("tmpl", np.nan),
            "final_arch": last.get("arch", np.nan),
            "final_depth": last.get("depth", np.nan),
        })

    return result


def _find_plateau(arr: np.ndarray, tol: float = 1e-4) -> int:
    """Return iteration index where loss first enters the 'plateau' region."""
    for i in range(len(arr) - 1, 0, -1):
        if abs(arr[i] - arr[i - 1]) / (abs(arr[i - 1]) + 1e-12) > tol:
            return i + 1
    return 0


# ---------------------------------------------------------------------------
# Save to CSV
# ---------------------------------------------------------------------------

def save_diagnostics_csv(diag_dict: Dict, path: str) -> None:
    """
    Write flat diagnostics dict to a 2-column CSV (key, value).
    Array values are serialised as semicolon-separated floats.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for k, v in diag_dict.items():
            if isinstance(v, (list, np.ndarray)):
                val_str = ";".join(f"{x:.6f}" for x in np.asarray(v).ravel())
            else:
                val_str = str(v)
            writer.writerow([k, val_str])
