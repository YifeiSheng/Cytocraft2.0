#!/usr/bin/env python3
"""
fit_geometry.py – Cytocraft 2.0 geometry fit pipeline.

Usage
-----
python fit_geometry.py \\
    --gem data/cells.gem \\
    --out results/fit/ \\
    [--stages data/stage_labels.csv] \\
    [--d 3] [--n_iter 100] [--n_starts 5] \\
    [--beta 1.0] [--lambda_arch 0.5] [--gamma 2.0] \\
    [--sigma 1.0] [--k_far 30] \\
    [--lr_S 0.01] [--warmup 20] \\
    [--eta 0.0] [--eta_A 0.0] \\
    [--fixed_graph] [--nan_threshold 0.9] \\
    [--v1_path /path/to/cytocraft_v1/src] \\
    [--seed 42]

Outputs (in --out directory)
----------------------------
  S.npy            (N, M, d)  per-cell latent configurations
  theta.npy        (N,)       in-plane angles (radians)
  translation.npy  (N, d)     per-cell translations
  template.npy     (T, M, d)  consensus templates
  h_stage{t}.npy   consensus edge weights per stage
  gene_ids.txt     M gene IDs, one per line
  cell_ids.txt     N cell IDs, one per line
  diagnostics.csv  reconstruction metrics
  loss_trace.npy   objective trace
"""
import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Cytocraft 2.0 – geometry fit",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--gem", required=True, help="Path to input GEM file")
    p.add_argument("--sep", default="\t",
                   help="Column separator for --gem")
    p.add_argument("--out", required=True, help="Output directory")
    p.add_argument("--stages", default=None,
                   help="CSV with columns CellID,stage (int) for multi-stage mode")
    p.add_argument("--d", type=int, default=3,
                   help="Embedding dimension (2 or 3)")
    p.add_argument("--n_iter", type=int, default=100)
    p.add_argument("--n_starts", type=int, default=5)
    p.add_argument("--beta", type=float, default=1.0,
                   help="Template proximity weight β")
    p.add_argument("--lambda_arch", type=float, default=0.5,
                   help="Architecture consistency weight λ")
    p.add_argument("--gamma", type=float, default=2.0,
                   help="Depth regularisation weight γ")
    p.add_argument("--sigma", type=float, default=1.0,
                   help="Noise standard deviation σ")
    p.add_argument("--k_far", type=int, default=30,
                   help="Far-pair degree k_far")
    p.add_argument("--lr_S", type=float, default=0.01,
                   help="Adam learning rate for S update")
    p.add_argument("--warmup", type=int, default=20,
                   help="Lambda warm-up iterations")
    p.add_argument("--eta", type=float, default=0.0,
                   help="Dynamical template smoothness η")
    p.add_argument("--eta_A", type=float, default=0.0,
                   help="Dynamical arch smoothness η_A")
    p.add_argument("--fixed_graph", action="store_true", default=True,
                   help="Fix far-pair graph after initialisation (recommended)")
    p.add_argument("--no_fixed_graph", dest="fixed_graph", action="store_false")
    p.add_argument("--nan_threshold", type=float, default=0.9,
                   help="Maximum fraction of NaN allowed per gene")
    p.add_argument("--min_molecules", type=int, default=1,
                   help="Minimum molecules for cell–gene pair to be observed")
    p.add_argument("--v1_path", default=None,
                   help="Path to Cytocraft v1 source (added to sys.path)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cell_type_col", default=None,
                   help="If provided, obs column in adata to filter by --cell_type")
    p.add_argument("--cell_type", default=None,
                   help="Cell type to select from --cell_type_col")
    return p


def main(argv=None):
    p = build_parser()
    args = p.parse_args(argv)
    np.random.seed(args.seed)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Imports (deferred so argparse --help works without install)
    # ------------------------------------------------------------------
    from cytocraft2.config import Cytocraft2Config
    from cytocraft2.io.gem import read_gem_as_csv
    from cytocraft2.preprocess.localization import (
        build_localization_points, filter_genes_by_nan, normalise_Z,
    )
    from cytocraft2.preprocess.weights import count_based_weights
    from cytocraft2.init.v1_adapter import initialise_from_v1
    from cytocraft2.optimize.solver import fit_alternating
    from cytocraft2.diagnostics.metrics import (
        reconstruction_error, depth_distribution,
        edge_support_histogram, objective_trace_summary,
        save_diagnostics_csv,
    )
    from cytocraft2.geometry.projection import project_batch

    # ------------------------------------------------------------------
    # 2. Config
    # ------------------------------------------------------------------
    cfg = Cytocraft2Config(
        d=args.d,
        sigma=args.sigma,
        beta=args.beta,
        lambda_arch=args.lambda_arch,
        gamma=args.gamma,
        eta=args.eta,
        eta_A=args.eta_A,
        k_far=args.k_far,
        fixed_graph=args.fixed_graph,
        n_iter=args.n_iter,
        lr_S=args.lr_S,
        warmup_lambda_iters=args.warmup,
        n_starts=args.n_starts,
        nan_threshold=args.nan_threshold,
        min_molecules=args.min_molecules,
        v1_package_path=args.v1_path,
    )

    # ------------------------------------------------------------------
    # 3. Load GEM
    # ------------------------------------------------------------------
    logger.info("Reading GEM: %s", args.gem)
    gem = read_gem_as_csv(args.gem, sep=args.sep)

    # Optional cell-type filter
    if args.cell_type_col and args.cell_type:
        gem = gem[gem[args.cell_type_col].astype(str) == args.cell_type].copy()
        logger.info("Cell-type filter: %d rows remaining", len(gem))

    from cytocraft2.io.gem import get_gene_uids, get_cell_uids
    gene_ids = get_gene_uids(gem)
    cell_ids = get_cell_uids(gem)
    logger.info("Cells: %d  Genes: %d", len(cell_ids), len(gene_ids))

    # ------------------------------------------------------------------
    # 4. Stage labels
    # ------------------------------------------------------------------
    stage_labels = None
    if args.stages:
        import pandas as pd
        sl_df = pd.read_csv(args.stages)
        ci_map = {c: i for i, c in enumerate(cell_ids)}
        stage_map = dict(zip(sl_df.iloc[:, 0].astype(str),
                             sl_df.iloc[:, 1].astype(int)))
        stage_labels = np.array([stage_map.get(c, 0) for c in cell_ids])
        cfg.n_stages = int(stage_labels.max()) + 1 if len(stage_labels) else 1

    # ------------------------------------------------------------------
    # 5. Build localisation points, mask, weights
    # ------------------------------------------------------------------
    logger.info("Building localisation points …")
    Z, Omega, W, _ = build_localization_points(gem, cell_ids, gene_ids, cfg)
    Z, gene_ids, keep = filter_genes_by_nan(Z, gene_ids, cfg.nan_threshold)
    Omega = Omega[:, keep]
    W = count_based_weights(gem, cell_ids, gene_ids, cfg)

    Z = normalise_Z(Z)

    # ------------------------------------------------------------------
    # 6. Initialise
    # ------------------------------------------------------------------
    logger.info("Running initialiser (v1 or GPA fallback) …")
    init_result = initialise_from_v1(
        Z, Omega, W, gene_ids, cell_ids, stage_labels, cfg
    )
    logger.info("Init RMSD: %.4f  source: %s",
                init_result.rmsd_v1, init_result.meta.get("source"))

    # Update Z/Omega/W to match surviving genes/cells after initialiser
    Z_init = Z
    Omega_init = init_result.omega
    W_init = init_result.weights
    gene_ids_init = init_result.gene_ids
    cell_ids_init = init_result.cell_ids

    # Rebuild Z slice for surviving gene/cell order
    ci_orig = {c: i for i, c in enumerate(cell_ids)}
    gi_orig = {g: j for j, g in enumerate(gene_ids)}
    ci_sel = [ci_orig[c] for c in cell_ids_init]
    gi_sel = [gi_orig[g] for g in gene_ids_init]
    Z_2d = np.zeros((2 * len(ci_sel), len(gi_sel)))
    for new_i, old_i in enumerate(ci_sel):
        Z_2d[new_i * 2] = Z[old_i * 2, gi_sel]
        Z_2d[new_i * 2 + 1] = Z[old_i * 2 + 1, gi_sel]

    stage_labels_init = None
    if stage_labels is not None:
        stage_labels_init = stage_labels[ci_sel]

    # ------------------------------------------------------------------
    # 7. Alternating optimisation
    # ------------------------------------------------------------------
    logger.info("Starting alternating optimisation …")
    fit = fit_alternating(
        Z_2d, Omega_init, W_init,
        stage_labels_init, cfg, init_result,
    )

    # ------------------------------------------------------------------
    # 8. Save outputs
    # ------------------------------------------------------------------
    np.save(out_dir / "S.npy", fit.S)
    np.save(out_dir / "theta.npy", fit.theta)
    np.save(out_dir / "translation.npy", fit.translation)
    np.save(out_dir / "template.npy", fit.template)
    np.save(out_dir / "loss_trace.npy", np.array(fit.loss_trace))
    if stage_labels_init is None:
        stage_labels_out = np.zeros(len(fit.cell_ids), dtype=int)
    else:
        stage_labels_out = np.asarray(stage_labels_init, dtype=int)
    np.save(out_dir / "stage_labels.npy", stage_labels_out)

    for t, h_t in enumerate(fit.h_per_stage):
        np.save(out_dir / f"h_stage{t}.npy", h_t)
        pair_list = sorted(fit.pairs_per_stage[t])
        np.save(out_dir / f"pairs_stage{t}.npy",
                np.array(pair_list, dtype=int) if pair_list else np.zeros((0, 2), dtype=int))

    (out_dir / "gene_ids.txt").write_text("\n".join(fit.gene_ids))
    (out_dir / "cell_ids.txt").write_text("\n".join(fit.cell_ids))
    (out_dir / "stage_labels.csv").write_text(
        "CellID,stage\n" + "\n".join(
            f"{cid},{stage}" for cid, stage in zip(fit.cell_ids, stage_labels_out)
        )
    )

    # Diagnostics
    X_final = project_batch(fit.S, fit.theta, fit.translation, cfg.d)
    recon = reconstruction_error(X_final, Z_2d, Omega_init, W_init)
    depth = depth_distribution(fit.S)
    edge_hist = edge_support_histogram(fit.h_per_stage, fit.pairs_per_stage)
    trace_sum = objective_trace_summary(fit.loss_trace, fit.component_trace)

    diag = {**recon, **depth, **edge_hist, **trace_sum}
    # Remove array entries for flat CSV (keep scalars)
    diag_flat = {k: v for k, v in diag.items()
                 if not isinstance(v, np.ndarray) or v.ndim == 0}
    save_diagnostics_csv(diag_flat, out_dir / "diagnostics.csv")

    logger.info("Done. Outputs written to %s", out_dir)
    logger.info("  Overall WRMSE = %.4f", recon["overall_wrmse"])
    logger.info("  Final loss    = %.4f", fit.loss_trace[-1])


if __name__ == "__main__":
    main()
