#!/usr/bin/env python3
"""
extract_architecture.py – Phase 2 post-hoc architecture extraction.

Loads a fit_geometry result, recomputes consensus weights h from the
fitted S without further geometry updates, runs permutation tests for
rewiring, and saves architecture outputs.

Usage
-----
python extract_architecture.py \\
    --fit_dir results/fit/ \\
    --out results/arch/ \\
    [--n_perm 1000] \\
    [--seed 42] \\
    [--delta 0.0] [--kappa 1.0] [--eps_clip 1e-4]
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
        description="Cytocraft 2.0 – architecture extraction",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--fit_dir", required=True,
                   help="Directory produced by fit_geometry.py")
    p.add_argument("--out", required=True, help="Output directory")
    p.add_argument("--n_perm", type=int, default=1000,
                   help="Number of permutations for rewiring tests")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--delta", type=float, default=0.0)
    p.add_argument("--kappa", type=float, default=1.0)
    p.add_argument("--eps_clip", type=float, default=1e-4)
    p.add_argument("--stages", default=None,
                   help="Optional CSV with columns CellID,stage; overrides fit_dir/stage_labels.npy")
    p.add_argument("--stages_for_rewiring", default="0,1",
                   help="Comma-separated stage indices to compare for rewiring")
    return p


def main(argv=None):
    p = build_parser()
    args = p.parse_args(argv)
    np.random.seed(args.seed)

    fit_dir = Path(args.fit_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    from cytocraft2.config import Cytocraft2Config
    from cytocraft2.architecture.consensus import (
        extract_consensus, rewiring_delta, permutation_test_rewiring,
        positional_conservation_test,
    )

    # ------------------------------------------------------------------
    # Load fit
    # ------------------------------------------------------------------
    S = np.load(fit_dir / "S.npy")
    gene_ids = (fit_dir / "gene_ids.txt").read_text().strip().splitlines()
    cell_ids = (fit_dir / "cell_ids.txt").read_text().strip().splitlines()
    N, M, d = S.shape

    logger.info("Loaded S: (%d, %d, %d)  genes: %d  cells: %d",
                N, M, d, M, N)

    # Stage labels
    stage_files = sorted(fit_dir.glob("pairs_stage*.npy"))
    n_stages = len(stage_files)
    if n_stages == 0:
        logger.warning("No pairs_stage*.npy files found; assuming single stage")
        n_stages = 1

    stage_labels = _load_stage_labels(args.stages, fit_dir, cell_ids)
    if stage_labels is None:
        stage_labels = np.zeros(N, dtype=int)  # default all stage 0
        logger.warning("No stage labels found; architecture tests will use a single stage")
    elif len(stage_labels) != N:
        raise ValueError(
            f"Stage label length mismatch: got {len(stage_labels)} labels for {N} cells"
        )
    n_stages = max(n_stages, int(stage_labels.max()) + 1)

    # Load pairs per stage
    pairs_per_stage = []
    for t in range(n_stages):
        arr = np.load(fit_dir / f"pairs_stage{t}.npy")
        if arr.shape[0] == 0:
            pairs_per_stage.append(frozenset())
        else:
            pairs_per_stage.append(frozenset(map(tuple, arr.tolist())))

    # ------------------------------------------------------------------
    # Build minimal config
    # ------------------------------------------------------------------
    cfg = Cytocraft2Config(
        d=d,
        delta=args.delta,
        kappa=args.kappa,
        eps_clip=args.eps_clip,
    )

    # ------------------------------------------------------------------
    # Re-extract consensus h (Phase 2 post-hoc)
    # ------------------------------------------------------------------
    logger.info("Extracting consensus weights (Phase 2) …")
    h_per_stage = extract_consensus(S, pairs_per_stage, stage_labels, cfg)

    for t, h_t in enumerate(h_per_stage):
        np.save(out_dir / f"h_stage{t}_posthoc.npy", h_t)
        logger.info("  Stage %d: %d pairs, h mean=%.3f",
                    t, len(pairs_per_stage[t]),
                    float(h_t.mean()) if len(h_t) else float("nan"))

    # ------------------------------------------------------------------
    # Rewiring analysis (compare two stages)
    # ------------------------------------------------------------------
    stage_pair = [int(x) for x in args.stages_for_rewiring.split(",")]
    if len(stage_pair) == 2 and n_stages >= 2:
        t1, t2 = stage_pair
        if t1 < n_stages and t2 < n_stages:
            delta_h = rewiring_delta(
                h_per_stage[t1], h_per_stage[t2],
                pairs_per_stage[t1], pairs_per_stage[t2],
            )
            logger.info("Rewiring: %d common pairs between stages %d and %d",
                        len(delta_h), t1, t2)

            # Permutation test
            logger.info("Running permutation test (n_perm=%d) …", args.n_perm)
            shared_pairs = pairs_per_stage[t1] & pairs_per_stage[t2]
            if shared_pairs:
                pvals, _ = permutation_test_rewiring(
                    S, stage_labels, shared_pairs, cfg,
                    n_perm=args.n_perm, seed=args.seed,
                    progress_callback=lambda done, total: logger.info(
                        "  Rewiring permutation progress: %d/%d", done, total
                    ),
                )
                # Save
                import pandas as pd
                df = pd.DataFrame({
                    "j": [p[0] for p in sorted(shared_pairs)],
                    "jp": [p[1] for p in sorted(shared_pairs)],
                    "gene_j": [gene_ids[p[0]] for p in sorted(shared_pairs)],
                    "gene_jp": [gene_ids[p[1]] for p in sorted(shared_pairs)],
                    "delta_h": [delta_h[p] for p in sorted(shared_pairs)],
                    "pvalue": [pvals[p] for p in sorted(shared_pairs)],
                })
                df.to_csv(out_dir / "rewiring.csv", index=False)
                logger.info("Saved rewiring.csv with %d pairs", len(df))

    # ------------------------------------------------------------------
    # Positional conservation test
    # ------------------------------------------------------------------
    if n_stages >= 2:
        logger.info("Positional conservation test …")
        pcons_df = positional_conservation_test(
            S, gene_ids, stage_labels,
            n_perm=args.n_perm, seed=args.seed,
            progress_callback=lambda done, total: logger.info(
                "  Positional conservation permutation progress: %d/%d", done, total
            ),
        )
        pcons_df.to_csv(out_dir / "positional_conservation.csv", index=False)
        logger.info("Saved positional_conservation.csv")

    logger.info("Architecture extraction done. Results in %s", out_dir)


def _load_stage_labels(stages_path, fit_dir: Path, cell_ids):
    if stages_path:
        import pandas as pd
        sl_df = pd.read_csv(stages_path)
        if sl_df.shape[1] < 2:
            raise ValueError("--stages must contain at least two columns: CellID,stage")
        stage_map = dict(zip(sl_df.iloc[:, 0].astype(str), sl_df.iloc[:, 1].astype(int)))
        return np.array([stage_map.get(c, 0) for c in cell_ids], dtype=int)

    npy_path = fit_dir / "stage_labels.npy"
    if npy_path.exists():
        return np.load(npy_path).astype(int)

    csv_path = fit_dir / "stage_labels.csv"
    if csv_path.exists():
        import pandas as pd
        sl_df = pd.read_csv(csv_path)
        stage_map = dict(zip(sl_df.iloc[:, 0].astype(str), sl_df.iloc[:, 1].astype(int)))
        return np.array([stage_map.get(c, 0) for c in cell_ids], dtype=int)

    return None


if __name__ == "__main__":
    main()
