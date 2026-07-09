#!/usr/bin/env python3
"""Run Cytocraft 2.0 simulation benchmarks and save metric tables."""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def build_parser():
    p = argparse.ArgumentParser(
        description="Run reproducible Cytocraft 2.0 simulation benchmarks",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--out_dir", required=True)
    p.add_argument("--n_iter", type=int, default=30)
    p.add_argument("--n_starts", type=int, default=3)
    p.add_argument("--seed_offset", type=int, default=0)
    p.add_argument("--quick", action="store_true",
                   help="Use smaller scenarios for smoke testing")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    from cytocraft2.analysis.simulation_benchmark import (
        SimulationScenario,
        default_scenarios,
        run_benchmark,
    )

    scenarios = default_scenarios()
    if args.quick:
        scenarios = [
            SimulationScenario(
                name=s.name,
                noise_sd=s.noise_sd,
                missing_rate=s.missing_rate,
                heterogeneity_sd=s.heterogeneity_sd,
                n_cells=8,
                n_genes=10,
                d=s.d,
                seed=s.seed + args.seed_offset,
            )
            for s in scenarios[:2]
        ]
    else:
        scenarios = [
            SimulationScenario(
                name=s.name,
                noise_sd=s.noise_sd,
                missing_rate=s.missing_rate,
                heterogeneity_sd=s.heterogeneity_sd,
                n_cells=s.n_cells,
                n_genes=s.n_genes,
                d=s.d,
                seed=s.seed + args.seed_offset,
            )
            for s in scenarios
        ]

    cfg_overrides = {"n_iter": args.n_iter, "n_starts": args.n_starts}
    metrics = run_benchmark(scenarios, cfg_overrides=cfg_overrides)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "simulation_benchmark_metrics.csv"
    params_path = out_dir / "simulation_benchmark_parameters.json"

    metrics.to_csv(metrics_path, index=False)
    params_path.write_text(json.dumps({
        "cfg_overrides": cfg_overrides,
        "scenarios": [asdict(s) for s in scenarios],
    }, indent=2, sort_keys=True))

    logger.info("Wrote simulation metrics: %s", metrics_path)
    logger.info("Wrote simulation parameters: %s", params_path)


if __name__ == "__main__":
    main()
