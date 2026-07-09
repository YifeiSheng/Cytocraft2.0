#!/usr/bin/env python3
"""
Run the fixed Cytocraft 2.0 NSCLC translocation workflow.

Workflow per sample:
  1. prepare epithelial-vs-tumor two-stage GEM and stage table
  2. run Cytocraft 2.0 fit/pipeline with fixed parameters
  3. score gene-level spatial translocation
  4. aggregate marker tables and report EGFR positive-control status

Use --prepare_only to materialize inputs without launching the expensive fit.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def build_parser():
    p = argparse.ArgumentParser(
        description="Run Cytocraft 2.0 NSCLC epithelial-vs-tumor translocation workflow",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--nsclc_dir", required=True,
                   help="Directory containing NSCLC cell-type split GEM files")
    p.add_argument("--out_dir", required=True,
                   help="Workflow output root")
    p.add_argument("--samples", nargs="+", default=None,
                   help="Sample prefixes; defaults to all samples with epithelial splits")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n_iter", type=int, default=100)
    p.add_argument("--n_starts", type=int, default=5)
    p.add_argument("--n_perm", type=int, default=1000)
    p.add_argument("--d", type=int, default=3)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--lambda_arch", type=float, default=0.5)
    p.add_argument("--gamma", type=float, default=2.0)
    p.add_argument("--k_far", type=int, default=30)
    p.add_argument("--lr_S", type=float, default=0.01)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--normal_cell_type", default="epithelial")
    p.add_argument("--tumor_glob", default="tumor_*")
    p.add_argument("--max_cells_per_stage", type=int, default=None,
                   help="Optional pilot-mode cap for stage 0 and stage 1 cells")
    p.add_argument("--control_gene", default="EGFR")
    p.add_argument("--qvalue_threshold", type=float, default=0.05)
    p.add_argument("--prepare_only", action="store_true",
                   help="Only create GEM/stage inputs; do not run fit/scoring")
    p.add_argument("--score_only", action="store_true",
                   help="Skip preparation and fitting; score existing fit outputs")
    p.add_argument("--resume", action="store_true",
                   help="Reuse completed preparation, fit, and scoring outputs")
    p.add_argument("--skip_existing_prepare", action="store_true",
                   help="Reuse completed prepared GEM/stage files")
    p.add_argument("--skip_existing_fit", action="store_true",
                   help="Reuse completed fit outputs")
    p.add_argument("--skip_existing_score", action="store_true",
                   help="Reuse completed per-sample marker tables")
    p.add_argument("--no_aggregate", action="store_true",
                   help="Do not aggregate marker tables after per-sample scoring")
    p.add_argument("--skip_arch", action="store_true",
                   help="Pass through to run_pipeline.py")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    nsclc_dir = Path(args.nsclc_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = args.samples or discover_nsclc_samples(nsclc_dir, args.normal_cell_type)
    if not samples:
        raise ValueError(f"No samples found in {nsclc_dir}")
    _write_run_manifest(args, samples, out_dir, status="started")

    marker_paths = []
    sample_names = []
    for sample in samples:
        sample_root = out_dir / sample
        prep_dir = sample_root / "prepared"
        pipeline_dir = sample_root / "pipeline"
        score_path = sample_root / "translocation_markers.csv"

        gem_path = prep_dir / f"{sample}.epithelial_vs_tumor.gem.tsv"
        stages_path = prep_dir / f"{sample}.epithelial_vs_tumor.stages.csv"

        if not args.score_only:
            if _skip_prepare(args) and _prepared_complete(gem_path, stages_path):
                logger.info("Skipping completed preparation for %s", sample)
            else:
                _prepare_sample(args, nsclc_dir, sample, prep_dir)
        if args.prepare_only:
            continue

        if not args.score_only:
            fit_dir = pipeline_dir / "fit"
            if _skip_fit(args) and _fit_complete(fit_dir):
                logger.info("Skipping completed fit for %s", sample)
            else:
                _run_fit(args, gem_path, stages_path, pipeline_dir)
        fit_dir = pipeline_dir / "fit"
        if not _fit_complete(fit_dir):
            raise FileNotFoundError(
                f"Fit outputs are incomplete for sample {sample}: {fit_dir}"
            )
        if _skip_score(args) and _score_complete(score_path):
            logger.info("Skipping completed scoring for %s", sample)
        else:
            _score_sample(args, fit_dir, score_path)

        if _score_complete(score_path):
            marker_paths.append(score_path)
            sample_names.append(sample)

    if marker_paths and not args.no_aggregate:
        _aggregate(args, marker_paths, sample_names, out_dir)
    _write_run_manifest(
        args,
        samples,
        out_dir,
        status=_final_status(args),
    )
    logger.info("NSCLC translocation workflow complete: %s", out_dir)


def discover_nsclc_samples(nsclc_dir: Path, normal_cell_type: str = "epithelial"):
    suffix = f".gem.txt.cell_type.{normal_cell_type}.tsv"
    return sorted(path.name[:-len(suffix)] for path in nsclc_dir.glob(f"*{suffix}"))


def _skip_prepare(args):
    return args.resume or args.skip_existing_prepare


def _skip_fit(args):
    return args.resume or args.skip_existing_fit


def _skip_score(args):
    return args.resume or args.skip_existing_score


def _final_status(args):
    if args.prepare_only:
        return "prepared"
    if args.no_aggregate:
        return "samples_complete"
    return "complete"


def _nonempty(path: Path):
    return path.exists() and path.stat().st_size > 0


def _prepared_complete(gem_path: Path, stages_path: Path):
    return _nonempty(gem_path) and _nonempty(stages_path)


def _fit_complete(fit_dir: Path):
    required = [
        "S.npy",
        "theta.npy",
        "translation.npy",
        "template.npy",
        "stage_labels.npy",
        "gene_ids.txt",
        "cell_ids.txt",
    ]
    return all(_nonempty(fit_dir / name) for name in required)


def _score_complete(score_path: Path):
    return _nonempty(score_path)


def _write_run_manifest(args, samples, out_dir: Path, status: str):
    manifest = {
        "workflow": "cytocraft2_nsclc_translocation",
        "status": status,
        "is_pilot": args.max_cells_per_stage is not None,
        "samples": list(samples),
        "inputs": {
            "nsclc_dir": str(args.nsclc_dir),
            "normal_cell_type": args.normal_cell_type,
            "tumor_glob": args.tumor_glob,
        },
        "outputs": {
            "out_dir": str(args.out_dir),
            "aggregate_markers": str(out_dir / "nsclc_translocation_markers_aggregated.csv"),
            "positive_control": str(out_dir / "egfr_positive_control_summary.json"),
        },
        "fixed_parameters": {
            "seed": args.seed,
            "n_iter": args.n_iter,
            "n_starts": args.n_starts,
            "n_perm": args.n_perm,
            "d": args.d,
            "beta": args.beta,
            "lambda_arch": args.lambda_arch,
            "gamma": args.gamma,
            "k_far": args.k_far,
            "lr_S": args.lr_S,
            "warmup": args.warmup,
            "max_cells_per_stage": args.max_cells_per_stage,
            "control_gene": args.control_gene,
            "qvalue_threshold": args.qvalue_threshold,
            "skip_arch": args.skip_arch,
        },
        "execution_flags": {
            "prepare_only": args.prepare_only,
            "score_only": args.score_only,
            "resume": args.resume,
            "skip_existing_prepare": args.skip_existing_prepare,
            "skip_existing_fit": args.skip_existing_fit,
            "skip_existing_score": args.skip_existing_score,
            "no_aggregate": args.no_aggregate,
        },
    }
    manifest_path = _run_manifest_path(args, samples, out_dir)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True)
    )


def _run_manifest_path(args, samples, out_dir: Path):
    if args.no_aggregate:
        sample_label = "_".join(str(sample) for sample in samples)
        safe_label = sample_label.replace("/", "_") or "samples"
        return out_dir / "partial_run_manifests" / f"{safe_label}.run_manifest.json"
    return out_dir / "run_manifest.json"


def _prepare_sample(args, nsclc_dir: Path, sample: str, prep_dir: Path):
    from cytocraft2.scripts.prepare_nsclc_stages import prepare_two_stage_nsclc

    prep_dir.mkdir(parents=True, exist_ok=True)
    gem, stages, sources = prepare_two_stage_nsclc(
        nsclc_dir,
        sample,
        args.normal_cell_type,
        args.tumor_glob,
        max_cells_per_stage=args.max_cells_per_stage,
        seed=args.seed,
    )
    gem.to_csv(prep_dir / f"{sample}.epithelial_vs_tumor.gem.tsv", sep="\t", index=False)
    stages.to_csv(prep_dir / f"{sample}.epithelial_vs_tumor.stages.csv", index=False)
    pd.DataFrame(sources, columns=["stage", "cell_type", "path", "rows"]).to_csv(
        prep_dir / f"{sample}.epithelial_vs_tumor.manifest.csv",
        index=False,
    )
    logger.info("Prepared sample %s: %d molecules, %d cells", sample, len(gem), len(stages))


def _run_fit(args, gem_path: Path, stages_path: Path, pipeline_dir: Path):
    from cytocraft2.scripts.run_pipeline import main as run_pipeline_main

    argv = [
        "--gem", str(gem_path),
        "--sep", "\t",
        "--stages", str(stages_path),
        "--out", str(pipeline_dir),
        "--seed", str(args.seed),
        "--d", str(args.d),
        "--n_iter", str(args.n_iter),
        "--n_starts", str(args.n_starts),
        "--beta", str(args.beta),
        "--lambda_arch", str(args.lambda_arch),
        "--gamma", str(args.gamma),
        "--k_far", str(args.k_far),
        "--lr_S", str(args.lr_S),
        "--warmup", str(args.warmup),
    ]
    if args.skip_arch:
        argv.append("--skip_arch")
    logger.info("Running Cytocraft fit: %s", " ".join(argv))
    run_pipeline_main(argv)


def _score_sample(args, fit_dir: Path, score_path: Path):
    from cytocraft2.scripts.score_translocation import main as score_main

    score_main([
        "--fit_dir", str(fit_dir),
        "--out", str(score_path),
        "--n_perm", str(args.n_perm),
        "--seed", str(args.seed),
    ])


def _aggregate(args, marker_paths, sample_names, out_dir: Path):
    from cytocraft2.scripts.aggregate_translocation import main as aggregate_main

    aggregate_main([
        "--tables", *[str(p) for p in marker_paths],
        "--sample_names", *sample_names,
        "--out_markers", str(out_dir / "nsclc_translocation_markers_aggregated.csv"),
        "--out_positive_control", str(out_dir / "egfr_positive_control_summary.json"),
        "--control_gene", args.control_gene,
        "--qvalue_threshold", str(args.qvalue_threshold),
    ])


if __name__ == "__main__":
    main()
