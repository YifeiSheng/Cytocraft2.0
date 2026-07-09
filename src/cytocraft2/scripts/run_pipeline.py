#!/usr/bin/env python3
"""
run_pipeline.py – End-to-end Cytocraft 2.0 pipeline.

Orchestrates:
  1. fit_geometry      → geometry fit + architecture initialisation
  2. extract_architecture → Phase 2 consensus + rewiring tests
  3. impute_grid       → NB subcellular imputation (optional)

Usage
-----
python run_pipeline.py \\
    --gem data/cells.gem \\
    --out results/pipeline/ \\
    [--stages data/stage_labels.csv] \\
    [--mu_tilde data/imputed_totals.csv] \\
    [--run_imputation] \\
    [--skip_arch] \\
    [All fit_geometry flags are also accepted] \\
    [--seed 42]
"""
import argparse
import logging
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def build_parser():
    import argparse
    p = argparse.ArgumentParser(
        description="Cytocraft 2.0 – end-to-end pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Pipeline control
    p.add_argument("--gem", required=True)
    p.add_argument("--sep", default="\t",
                   help="Column separator for --gem")
    p.add_argument("--out", required=True, help="Root output directory")
    p.add_argument("--stages", default=None)
    p.add_argument("--mu_tilde", default=None,
                   help="Required for --run_imputation")
    p.add_argument("--run_imputation", action="store_true",
                   help="Also run the NB imputation step")
    p.add_argument("--skip_arch", action="store_true",
                   help="Skip Phase 2 architecture extraction")
    p.add_argument("--seed", type=int, default=42)

    # Geometry flags (forwarded to fit_geometry)
    p.add_argument("--d", type=int, default=3)
    p.add_argument("--n_iter", type=int, default=100)
    p.add_argument("--n_starts", type=int, default=5)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--lambda_arch", type=float, default=0.5)
    p.add_argument("--gamma", type=float, default=2.0)
    p.add_argument("--sigma", type=float, default=1.0)
    p.add_argument("--k_far", type=int, default=30)
    p.add_argument("--lr_S", type=float, default=0.01)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--eta", type=float, default=0.0)
    p.add_argument("--eta_A", type=float, default=0.0)
    p.add_argument("--fixed_graph", action="store_true", default=True)
    p.add_argument("--no_fixed_graph", dest="fixed_graph", action="store_false")
    p.add_argument("--nan_threshold", type=float, default=0.9)
    p.add_argument("--min_molecules", type=int, default=1)
    p.add_argument("--v1_path", default=None)

    # Architecture flags
    p.add_argument("--n_perm", type=int, default=1000)
    p.add_argument("--stages_for_rewiring", default="0,1")

    # Imputation flags
    p.add_argument("--grid_size", type=int, default=10)
    p.add_argument("--rho", type=float, default=1.0)
    p.add_argument("--refine_totals", action="store_true")
    p.add_argument("--use_lowrank", action="store_true")
    p.add_argument("--n_rank", type=int, default=5)
    p.add_argument("--n_iter_nb", type=int, default=200)
    return p


def main(argv=None):
    p = build_parser()
    args = p.parse_args(argv)

    out_root = Path(args.out)
    fit_dir = out_root / "fit"
    arch_dir = out_root / "architecture"
    imp_dir = out_root / "imputation"

    # ------------------------------------------------------------------
    # Step 1: fit_geometry
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 1: Geometry fit")
    logger.info("=" * 60)
    from cytocraft2.scripts.fit_geometry import main as fit_main
    fit_argv = [
        "--gem", args.gem,
        "--sep", args.sep,
        "--out", str(fit_dir),
        "--d", str(args.d),
        "--n_iter", str(args.n_iter),
        "--n_starts", str(args.n_starts),
        "--beta", str(args.beta),
        "--lambda_arch", str(args.lambda_arch),
        "--gamma", str(args.gamma),
        "--sigma", str(args.sigma),
        "--k_far", str(args.k_far),
        "--lr_S", str(args.lr_S),
        "--warmup", str(args.warmup),
        "--eta", str(args.eta),
        "--eta_A", str(args.eta_A),
        "--nan_threshold", str(args.nan_threshold),
        "--min_molecules", str(args.min_molecules),
        "--seed", str(args.seed),
    ]
    if args.stages:
        fit_argv += ["--stages", args.stages]
    if args.v1_path:
        fit_argv += ["--v1_path", args.v1_path]
    if not args.fixed_graph:
        fit_argv.append("--no_fixed_graph")
    fit_main(fit_argv)

    # ------------------------------------------------------------------
    # Step 2: extract_architecture
    # ------------------------------------------------------------------
    if not args.skip_arch:
        logger.info("=" * 60)
        logger.info("STEP 2: Architecture extraction")
        logger.info("=" * 60)
        from cytocraft2.scripts.extract_architecture import main as arch_main
        arch_argv = [
            "--fit_dir", str(fit_dir),
            "--out", str(arch_dir),
            "--n_perm", str(args.n_perm),
            "--seed", str(args.seed),
            "--stages_for_rewiring", args.stages_for_rewiring,
        ]
        arch_main(arch_argv)

    # ------------------------------------------------------------------
    # Step 3: impute_grid (optional)
    # ------------------------------------------------------------------
    if args.run_imputation:
        if args.mu_tilde is None:
            logger.error("--mu_tilde is required for --run_imputation; skipping.")
        else:
            logger.info("=" * 60)
            logger.info("STEP 3: NB grid imputation")
            logger.info("=" * 60)
            from cytocraft2.scripts.impute_grid import main as imp_main
            imp_argv = [
                "--fit_dir", str(fit_dir),
                "--gem", args.gem,
                "--sep", args.sep,
                "--mu_tilde", args.mu_tilde,
                "--out", str(imp_dir),
                "--grid_size", str(args.grid_size),
                "--rho", str(args.rho),
                "--n_rank", str(args.n_rank),
                "--n_iter_nb", str(args.n_iter_nb),
                "--seed", str(args.seed),
            ]
            if args.refine_totals:
                imp_argv.append("--refine_totals")
            if args.use_lowrank:
                imp_argv.append("--use_lowrank")
            imp_main(imp_argv)

    logger.info("=" * 60)
    logger.info("Pipeline complete. Root output: %s", out_root)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
