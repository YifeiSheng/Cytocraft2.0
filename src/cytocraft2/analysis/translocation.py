"""
Gene-level spatial translocation statistics.

The primary NSCLC endpoint compares fitted Cytocraft gene positions between
stage 0 (normal/epithelial-like) and stage 1 (tumor).  The main per-gene
effect is the Euclidean distance between stage centroids in the fitted
configuration.  Significance is assessed by permuting stage labels.

For cross-sample direction consistency, the module reports an orientation-
invariant radial direction: whether the gene moves farther from, or closer to,
the global within-stage gene centroid in tumor versus epithelial cells.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional
import re

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EgfrSummary:
    gene: str
    evaluable_samples: int
    significant_samples: int
    consistent_direction: Optional[str]
    consistent_direction_samples: int
    majority_consistent: bool
    recovered: bool


def score_gene_translocation(
    S: np.ndarray,
    gene_ids: List[str],
    stage_labels: np.ndarray,
    n_perm: int = 1000,
    seed: int = 42,
    stage0: int = 0,
    stage1: int = 1,
    exclude_control_probes: bool = True,
) -> pd.DataFrame:
    """
    Compute per-gene stage1-vs-stage0 translocation statistics.

    Returns a DataFrame with one row per gene.  `score` is the Euclidean norm
    of the fitted centroid shift from stage0 to stage1.  `radial_delta` is
    positive for outward movement in stage1 and negative for inward movement.
    """
    S = np.asarray(S, dtype=float)
    labels = np.asarray(stage_labels, dtype=int)
    if S.ndim != 3:
        raise ValueError(f"S must have shape (N, M, d), got {S.shape}")
    if len(labels) != S.shape[0]:
        raise ValueError(f"stage_labels length {len(labels)} does not match S cells {S.shape[0]}")
    if len(gene_ids) != S.shape[1]:
        raise ValueError(f"gene_ids length {len(gene_ids)} does not match S genes {S.shape[1]}")
    candidate_mask = _candidate_gene_mask(gene_ids, exclude_control_probes)
    if not candidate_mask.any():
        raise ValueError("No candidate genes remain after control-probe filtering")

    idx0 = np.where(labels == stage0)[0]
    idx1 = np.where(labels == stage1)[0]
    if len(idx0) == 0 or len(idx1) == 0:
        raise ValueError(f"Both stage {stage0} and stage {stage1} must contain cells")

    observed = _centroid_shift(S, labels, stage0, stage1)
    scores = np.linalg.norm(observed["delta"], axis=1)
    pvalues = _permutation_pvalues(S, labels, scores, n_perm, seed, stage0, stage1)
    qvalues = np.full_like(pvalues, np.nan, dtype=float)
    qvalues[candidate_mask] = benjamini_hochberg(pvalues[candidate_mask])

    radial_delta = observed["radial_delta"]
    radial_direction = np.where(
        radial_delta > 0, "outward",
        np.where(radial_delta < 0, "inward", "flat")
    )

    df = pd.DataFrame({
        "gene": np.asarray(gene_ids)[candidate_mask],
        "score": scores[candidate_mask],
        "pvalue": pvalues[candidate_mask],
        "qvalue": qvalues[candidate_mask],
        "delta_x": observed["delta"][candidate_mask, 0],
        "delta_y": observed["delta"][candidate_mask, 1],
        "radial_delta": radial_delta[candidate_mask],
        "radial_direction": radial_direction[candidate_mask],
        "stage0_mean_radius": observed["radius0"][candidate_mask],
        "stage1_mean_radius": observed["radius1"][candidate_mask],
        "n_stage0": len(idx0),
        "n_stage1": len(idx1),
    })
    if S.shape[2] > 2:
        df["delta_z"] = observed["delta"][candidate_mask, 2]

    return df.sort_values(["qvalue", "pvalue", "score"], ascending=[True, True, False]).reset_index(drop=True)


def benjamini_hochberg(pvalues: Iterable[float]) -> np.ndarray:
    """Return Benjamini-Hochberg adjusted q-values."""
    p = np.asarray(list(pvalues), dtype=float)
    if p.ndim != 1:
        raise ValueError("pvalues must be one-dimensional")
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order]
    adjusted_ranked = ranked * n / np.arange(1, n + 1)
    adjusted_ranked = np.minimum.accumulate(adjusted_ranked[::-1])[::-1]
    adjusted_ranked = np.clip(adjusted_ranked, 0.0, 1.0)
    out = np.empty_like(adjusted_ranked)
    out[order] = adjusted_ranked
    return out


def is_control_probe(gene: str) -> bool:
    """Return True for CosMx-style non-gene control probes."""
    value = str(gene).strip()
    return bool(
        re.match(r"^NegPrb\d+$", value, flags=re.IGNORECASE)
        or re.match(r"^NegProbe\d+$", value, flags=re.IGNORECASE)
        or re.match(r"^Blank[-_ ]?\d*$", value, flags=re.IGNORECASE)
    )


def _candidate_gene_mask(gene_ids: List[str], exclude_control_probes: bool) -> np.ndarray:
    if not exclude_control_probes:
        return np.ones(len(gene_ids), dtype=bool)
    return np.array([not is_control_probe(gene) for gene in gene_ids], dtype=bool)


def aggregate_marker_tables(
    tables: List[pd.DataFrame],
    sample_names: List[str],
    qvalue_threshold: float = 0.05,
) -> pd.DataFrame:
    """
    Aggregate per-sample marker tables into gene-level reproducibility stats.
    """
    if len(tables) != len(sample_names):
        raise ValueError("tables and sample_names must have the same length")

    rows = []
    for sample, table in zip(sample_names, tables):
        t = table.copy()
        t["sample"] = sample
        rows.append(t)
    all_df = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if all_df.empty:
        return pd.DataFrame(columns=[
            "gene", "evaluable_samples", "significant_samples",
            "best_qvalue", "median_score", "dominant_direction",
            "direction_consistency", "samples",
        ])

    out_rows = []
    for gene, grp in all_df.groupby("gene"):
        sig = grp[grp["qvalue"] < qvalue_threshold]
        dominant_direction = None
        direction_consistency = 0.0
        if not sig.empty:
            counts = sig["radial_direction"].value_counts()
            dominant_direction = str(counts.index[0])
            direction_consistency = float(counts.iloc[0] / len(sig))
        out_rows.append({
            "gene": gene,
            "evaluable_samples": int(grp["sample"].nunique()),
            "significant_samples": int(sig["sample"].nunique()),
            "best_qvalue": float(grp["qvalue"].min()),
            "median_score": float(grp["score"].median()),
            "dominant_direction": dominant_direction,
            "direction_consistency": direction_consistency,
            "samples": ";".join(sorted(grp["sample"].unique())),
        })

    result = pd.DataFrame(out_rows)
    return result.sort_values(
        ["significant_samples", "best_qvalue", "median_score"],
        ascending=[False, True, False],
    ).reset_index(drop=True)


def summarize_positive_control(
    aggregate_df: pd.DataFrame,
    gene: str = "EGFR",
    qvalue_threshold: float = 0.05,
) -> EgfrSummary:
    """Summarize whether a pre-registered positive-control gene was recovered."""
    if aggregate_df.empty or gene not in set(aggregate_df["gene"]):
        return EgfrSummary(gene, 0, 0, None, 0, False, False)

    row = aggregate_df.loc[aggregate_df["gene"] == gene].iloc[0]
    evaluable = int(row["evaluable_samples"])
    significant = int(row["significant_samples"])
    direction_consistency = float(row["direction_consistency"])
    consistent_samples = int(round(significant * direction_consistency))
    majority_consistent = evaluable > 0 and consistent_samples > evaluable / 2
    recovered = (
        evaluable > 0
        and significant > 0
        and float(row["best_qvalue"]) < qvalue_threshold
        and majority_consistent
    )
    return EgfrSummary(
        gene=gene,
        evaluable_samples=evaluable,
        significant_samples=significant,
        consistent_direction=row["dominant_direction"],
        consistent_direction_samples=consistent_samples,
        majority_consistent=majority_consistent,
        recovered=recovered,
    )


def load_fit_for_translocation(fit_dir: str | Path):
    """Load S, gene IDs, cell IDs, and stage labels from a fit directory."""
    fit_dir = Path(fit_dir)
    S = np.load(fit_dir / "S.npy")
    gene_ids = (fit_dir / "gene_ids.txt").read_text().strip().splitlines()
    cell_ids = (fit_dir / "cell_ids.txt").read_text().strip().splitlines()
    labels_path = fit_dir / "stage_labels.npy"
    if not labels_path.exists():
        raise FileNotFoundError(f"Missing stage labels: {labels_path}")
    stage_labels = np.load(labels_path).astype(int)
    return S, gene_ids, cell_ids, stage_labels


def _centroid_shift(S, labels, stage0, stage1):
    idx0 = np.where(labels == stage0)[0]
    idx1 = np.where(labels == stage1)[0]
    mean0 = S[idx0].mean(axis=0)
    mean1 = S[idx1].mean(axis=0)
    global0 = mean0.mean(axis=0)
    global1 = mean1.mean(axis=0)
    radius0 = np.linalg.norm(mean0 - global0[None, :], axis=1)
    radius1 = np.linalg.norm(mean1 - global1[None, :], axis=1)
    return {
        "delta": mean1 - mean0,
        "radius0": radius0,
        "radius1": radius1,
        "radial_delta": radius1 - radius0,
    }


def _permutation_pvalues(S, labels, scores, n_perm, seed, stage0, stage1):
    if n_perm <= 0:
        return np.ones_like(scores, dtype=float)
    rng = np.random.RandomState(seed)
    null_ge = np.ones_like(scores, dtype=float)
    for _ in range(n_perm):
        perm = rng.permutation(labels)
        perm_shift = _centroid_shift(S, perm, stage0, stage1)
        perm_scores = np.linalg.norm(perm_shift["delta"], axis=1)
        null_ge += perm_scores >= scores
    return null_ge / float(n_perm + 1)
