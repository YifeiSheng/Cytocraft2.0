#!/usr/bin/env python3
"""
impute_grid.py – NB grid-count imputation for missing genes.

Loads a fit_geometry result, computes geometry-based allocation weights,
optionally refines them via NB likelihood, and outputs imputed subcellular
expression for all missing genes on a fixed within-cell grid.

Usage
-----
python impute_grid.py \\
    --fit_dir results/fit/ \\
    --gem data/cells.gem \\
    --mu_tilde data/imputed_totals.csv \\
    --out results/imputation/ \\
    [--grid_size 10] [--rho 1.0] \\
    [--refine_totals] [--use_lowrank] [--n_rank 5] \\
    [--n_iter_nb 200] [--lr_nb 0.01] \\
    [--seed 42]
"""
import argparse
import logging
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def build_parser():
    p = argparse.ArgumentParser(
        description="Cytocraft 2.0 – NB grid imputation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--fit_dir", required=True)
    p.add_argument("--gem", required=True, help="Input GEM (for coordinate ranges)")
    p.add_argument("--sep", default="\t",
                   help="Column separator for --gem")
    p.add_argument("--mu_tilde", required=True,
                   help="CSV (CellID × geneID) of external per-cell totals μ̃^i_j")
    p.add_argument("--out", required=True)
    p.add_argument("--grid_size", type=int, default=10,
                   help="Number of grid bins per axis (grid_size × grid_size spots)")
    p.add_argument("--rho", type=float, default=1.0,
                   help="RBF bandwidth ρ")
    p.add_argument("--refine_totals", action="store_true",
                   help="Learn per-cell correction Δ^i_j (Option 2)")
    p.add_argument("--use_lowrank", action="store_true",
                   help="Include low-rank residual (SCOIT-inspired)")
    p.add_argument("--n_rank", type=int, default=5,
                   help="Rank K for low-rank residual")
    p.add_argument("--n_iter_nb", type=int, default=200,
                   help="NB refinement iterations")
    p.add_argument("--lr_nb", type=float, default=0.01)
    p.add_argument("--alpha_tot", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv=None):
    p = build_parser()
    args = p.parse_args(argv)
    np.random.seed(args.seed)

    fit_dir = Path(args.fit_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    import pandas as pd
    from cytocraft2.config import Cytocraft2Config
    from cytocraft2.geometry.projection import project_batch
    from cytocraft2.io.grid import make_regular_grid
    from cytocraft2.imputation.allocation import allocation_all_cells, impute_mean_counts
    from cytocraft2.imputation.nb import fit_nb_imputation, predict_nb_imputation

    # ------------------------------------------------------------------
    # Load fit
    # ------------------------------------------------------------------
    S = np.load(fit_dir / "S.npy")
    theta = np.load(fit_dir / "theta.npy")
    trans = np.load(fit_dir / "translation.npy")
    gene_ids = (fit_dir / "gene_ids.txt").read_text().strip().splitlines()
    cell_ids = (fit_dir / "cell_ids.txt").read_text().strip().splitlines()
    N, M, d = S.shape
    logger.info("Loaded fit: N=%d cells, M=%d genes, d=%d", N, M, d)

    # ------------------------------------------------------------------
    # Build grid
    # ------------------------------------------------------------------
    from cytocraft2.io.gem import read_gem_as_csv
    gem = read_gem_as_csv(args.gem, sep=args.sep)
    x_range = (float(gem["x"].min()), float(gem["x"].max()))
    y_range = (float(gem["y"].min()), float(gem["y"].max()))
    G = args.grid_size
    grid_coords = make_regular_grid(G, G, x_range, y_range)   # (S, 2)
    S_spots = grid_coords.shape[0]
    logger.info("Grid: %d × %d = %d spots, range x=%s y=%s",
                G, G, S_spots, x_range, y_range)

    # ------------------------------------------------------------------
    # Predicted anchors X^i_j
    # ------------------------------------------------------------------
    X_batch = project_batch(S, theta, trans, d)   # (N, M, 2)

    # ------------------------------------------------------------------
    # Allocation weights π
    # ------------------------------------------------------------------
    logger.info("Computing RBF allocation weights …")
    pi = allocation_all_cells(X_batch, grid_coords, rho=args.rho)   # (N, M, S_spots)

    # ------------------------------------------------------------------
    # External per-cell totals μ̃
    # ------------------------------------------------------------------
    mu_tilde_df = pd.read_csv(args.mu_tilde, index_col=0)
    # Align to cell_ids × gene_ids
    mu_tilde = np.ones((N, M), dtype=float)
    for j, g in enumerate(gene_ids):
        if g in mu_tilde_df.columns:
            for i, c in enumerate(cell_ids):
                if c in mu_tilde_df.index:
                    val = float(mu_tilde_df.loc[c, g])
                    mu_tilde[i, j] = max(val, 1e-10)

    # ------------------------------------------------------------------
    # Baseline imputation (Option 1: fixed totals)
    # ------------------------------------------------------------------
    mu_hat_base = impute_mean_counts(mu_tilde, pi)   # (N, M, S_spots)
    np.save(out_dir / "mu_hat_base.npy", mu_hat_base.astype(np.float32))
    logger.info("Saved baseline imputation mu_hat_base.npy")

    # ------------------------------------------------------------------
    # Optional NB refinement
    # ------------------------------------------------------------------
    if args.refine_totals or args.use_lowrank:
        logger.info("Running NB refinement …")
        # No observed spot counts available: create dummy Y=0 and empty mask
        Y_dummy = np.zeros((N, M, S_spots), dtype=float)
        O_mask = np.zeros((N, M, S_spots), dtype=float)

        cfg = Cytocraft2Config(
            n_rank=args.n_rank,
            alpha_tot=args.alpha_tot,
        )
        nb_model = fit_nb_imputation(
            Y_dummy, O_mask, pi, mu_tilde, cfg,
            lr=args.lr_nb,
            n_iter=args.n_iter_nb,
            refine_totals=args.refine_totals,
            use_lowrank=args.use_lowrank,
        )
        mu_hat_nb = predict_nb_imputation(nb_model, pi, mu_tilde)
        np.save(out_dir / "mu_hat_nb.npy", mu_hat_nb.astype(np.float32))
        np.save(out_dir / "nb_loss_trace.npy", np.array(nb_model.loss_trace))
        logger.info("Saved NB-refined imputation mu_hat_nb.npy")

    # Save grid and gene/cell IDs
    np.save(out_dir / "grid_coords.npy", grid_coords)
    (out_dir / "gene_ids.txt").write_text("\n".join(gene_ids))
    (out_dir / "cell_ids.txt").write_text("\n".join(cell_ids))
    logger.info("Done. Outputs in %s", out_dir)


if __name__ == "__main__":
    main()
