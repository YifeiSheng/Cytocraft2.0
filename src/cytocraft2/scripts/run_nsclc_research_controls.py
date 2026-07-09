#!/usr/bin/env python3
"""Build research-grade NSCLC control tables for Cytocraft 2.0."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from cytocraft2.analysis.translocation import (
    aggregate_marker_tables,
    is_control_probe,
    load_fit_for_translocation,
    score_gene_translocation,
    summarize_positive_control,
)


def build_parser():
    p = argparse.ArgumentParser(
        description="Generate NSCLC research controls from final Cytocraft 2.0 translocation outputs",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--run_dir", default="results/NSCLC/translocation_final")
    p.add_argument("--out_dir", default="results/NSCLC/research_controls")
    p.add_argument("--samples", nargs="+", default=None)
    p.add_argument("--control_gene", default="EGFR")
    p.add_argument("--qvalue_threshold", type=float, default=0.05)
    p.add_argument("--mode", choices=[
        "aggregate_controls",
        "negative_control_task",
        "label_null_task",
    ], default="aggregate_controls")
    p.add_argument("--sample", default=None, help="Single sample for one-sample task modes")
    p.add_argument("--n_perm", type=int, default=1000)
    p.add_argument("--null_repeats", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    run_dir = Path(args.run_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = args.samples or _discover_samples(run_dir)

    if args.mode == "negative_control_task":
        if not args.sample:
            raise SystemExit("--sample is required for negative_control_task")
        _run_negative_control_task(args, run_dir, out_dir, args.sample)
        return
    if args.mode == "label_null_task":
        if not args.sample:
            raise SystemExit("--sample is required for label_null_task")
        _run_label_null_task(args, run_dir, out_dir, args.sample)
        return

    tables = _load_sample_tables(run_dir, samples)
    aggregate = aggregate_marker_tables(tables, samples, qvalue_threshold=args.qvalue_threshold)
    aggregate.to_csv(out_dir / "final_marker_table.csv", index=False)
    summarize_positive_control(
        aggregate, gene=args.control_gene, qvalue_threshold=args.qvalue_threshold
    ).__dict__
    (out_dir / "egfr_positive_control_summary.json").write_text(
        json.dumps(
            summarize_positive_control(
                aggregate, gene=args.control_gene, qvalue_threshold=args.qvalue_threshold
            ).__dict__,
            indent=2,
            sort_keys=True,
        ) + "\n"
    )

    leave_one_out = build_leave_one_out_table(tables, samples, args.control_gene, args.qvalue_threshold)
    leave_one_out.to_csv(out_dir / "leave_one_sample_out_marker_stability.csv", index=False)
    leave_one_out.loc[leave_one_out["gene"] == args.control_gene].to_csv(
        out_dir / "leave_one_sample_out_egfr_summary.csv", index=False
    )
    build_parameter_sensitivity(tables, samples).to_csv(
        out_dir / "parameter_sensitivity_summary.csv", index=False
    )
    build_egfr_blinded_ranking(aggregate, args.control_gene).to_csv(
        out_dir / "egfr_blinded_marker_ranking.csv", index=False
    )
    build_marker_interpretation(aggregate, args.control_gene).to_csv(
        out_dir / "final_marker_interpretation_table.csv", index=False
    )
    aggregate_negative_controls(out_dir, samples).to_csv(
        out_dir / "negative_control_probe_summary.csv", index=False
    )
    aggregate_label_nulls(out_dir, samples).to_csv(
        out_dir / "label_permutation_null_summary.csv", index=False
    )
    _write_manifest(args, samples, out_dir)
    print(f"Wrote NSCLC research controls to {out_dir}")


def build_leave_one_out_table(
    tables: List[pd.DataFrame],
    samples: List[str],
    control_gene: str = "EGFR",
    qvalue_threshold: float = 0.05,
) -> pd.DataFrame:
    rows = []
    for held_out in samples:
        keep = [(t, s) for t, s in zip(tables, samples) if s != held_out]
        agg = aggregate_marker_tables(
            [t for t, _ in keep], [s for _, s in keep], qvalue_threshold=qvalue_threshold,
        )
        for _, row in agg.iterrows():
            rows.append({
                "held_out_sample": held_out,
                "gene": row["gene"],
                "significant_samples": int(row["significant_samples"]),
                "best_qvalue": float(row["best_qvalue"]),
                "median_score": float(row["median_score"]),
                "dominant_direction": row["dominant_direction"],
                "direction_consistency": float(row["direction_consistency"]),
                "is_control_gene": str(row["gene"]).upper() == control_gene.upper(),
            })
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    return result.sort_values(
        ["gene", "held_out_sample"],
        ascending=[True, True],
    ).reset_index(drop=True)


def build_parameter_sensitivity(tables: List[pd.DataFrame], samples: List[str]) -> pd.DataFrame:
    rows = []
    for q in [0.01, 0.05, 0.10]:
        agg = aggregate_marker_tables(tables, samples, qvalue_threshold=q)
        for min_samples in [1, max(1, len(samples) // 2), len(samples)]:
            passing = agg[agg["significant_samples"] >= min_samples]
            rows.append({
                "qvalue_threshold": q,
                "min_significant_samples": min_samples,
                "n_markers": int(len(passing)),
                "top_genes": ";".join(passing.head(20)["gene"].astype(str)),
            })
    return pd.DataFrame(rows)


def build_egfr_blinded_ranking(aggregate: pd.DataFrame, control_gene: str = "EGFR") -> pd.DataFrame:
    out = aggregate.loc[aggregate["gene"].str.upper() != control_gene.upper()].copy()
    out["egfr_blinded_rank"] = np.arange(1, len(out) + 1)
    return out


def build_marker_interpretation(aggregate: pd.DataFrame, control_gene: str = "EGFR", top_n: int = 100) -> pd.DataFrame:
    rows = []
    for rank, (_, row) in enumerate(aggregate.head(top_n).iterrows(), start=1):
        gene = str(row["gene"])
        rows.append({
            "rank": rank,
            "gene": gene,
            "is_pre_registered_positive_control": gene.upper() == control_gene.upper(),
            "significant_samples": int(row["significant_samples"]),
            "best_qvalue": float(row["best_qvalue"]),
            "median_effect_score": float(row["median_score"]),
            "dominant_direction": row["dominant_direction"],
            "direction_consistency": float(row["direction_consistency"]),
            "interpretation_status": (
                "pre-registered positive control"
                if gene.upper() == control_gene.upper()
                else "computational translocation hypothesis"
            ),
            "caution": "Requires external biological validation before mechanistic claims.",
        })
    return pd.DataFrame(rows)


def aggregate_negative_controls(out_dir: Path, samples: List[str]) -> pd.DataFrame:
    rows = []
    for sample in samples:
        path = out_dir / "negative_control_tasks" / f"{sample}.negative_control_probes.csv"
        if path.exists():
            table = pd.read_csv(path)
            if table.empty:
                rows.append({"sample": sample, "n_control_probes": 0, "min_qvalue": np.nan, "n_significant": 0, "status": "complete"})
            else:
                rows.append({
                    "sample": sample,
                    "n_control_probes": int(len(table)),
                    "min_qvalue": float(table["qvalue"].min()),
                    "n_significant": int((table["qvalue"] < 0.05).sum()),
                    "status": "complete",
                })
        else:
            rows.append({"sample": sample, "n_control_probes": 0, "min_qvalue": np.nan, "n_significant": 0, "status": "pending"})
    return pd.DataFrame(rows)


def aggregate_label_nulls(out_dir: Path, samples: List[str]) -> pd.DataFrame:
    rows = []
    for sample in samples:
        path = out_dir / "label_null_tasks" / f"{sample}.label_null_summary.csv"
        if path.exists():
            rows.extend(pd.read_csv(path).to_dict("records"))
        else:
            rows.append({"sample": sample, "null_repeats": 0, "mean_significant_genes": np.nan, "max_significant_genes": np.nan, "status": "pending"})
    return pd.DataFrame(rows)


def _run_negative_control_task(args, run_dir: Path, out_dir: Path, sample: str) -> None:
    fit_dir = run_dir / sample / "pipeline" / "fit"
    S, gene_ids, _, stage_labels = load_fit_for_translocation(fit_dir)
    table = score_gene_translocation(
        S, gene_ids, stage_labels, n_perm=args.n_perm, seed=args.seed,
        exclude_control_probes=False,
    )
    control = table.loc[table["gene"].map(is_control_probe)].copy()
    task_dir = out_dir / "negative_control_tasks"
    task_dir.mkdir(parents=True, exist_ok=True)
    control.to_csv(task_dir / f"{sample}.negative_control_probes.csv", index=False)
    print(f"Wrote negative-control probes for {sample}")


def _run_label_null_task(args, run_dir: Path, out_dir: Path, sample: str) -> None:
    fit_dir = run_dir / sample / "pipeline" / "fit"
    S, gene_ids, _, stage_labels = load_fit_for_translocation(fit_dir)
    rng = np.random.RandomState(args.seed)
    rows = []
    for repeat in range(args.null_repeats):
        permuted = rng.permutation(stage_labels)
        table = score_gene_translocation(
            S, gene_ids, permuted, n_perm=args.n_perm, seed=args.seed + repeat + 1,
            exclude_control_probes=True,
        )
        sig = table[table["qvalue"] < args.qvalue_threshold]
        rows.append({
            "sample": sample,
            "repeat": repeat,
            "null_repeats": args.null_repeats,
            "n_significant_genes": int(len(sig)),
            "min_qvalue": float(table["qvalue"].min()),
        })
    per_repeat = pd.DataFrame(rows)
    task_dir = out_dir / "label_null_tasks"
    task_dir.mkdir(parents=True, exist_ok=True)
    per_repeat.to_csv(task_dir / f"{sample}.label_null_per_repeat.csv", index=False)
    summary = pd.DataFrame([{
        "sample": sample,
        "null_repeats": args.null_repeats,
        "mean_significant_genes": float(per_repeat["n_significant_genes"].mean()),
        "max_significant_genes": int(per_repeat["n_significant_genes"].max()),
        "status": "complete",
    }])
    summary.to_csv(task_dir / f"{sample}.label_null_summary.csv", index=False)
    print(f"Wrote label-null controls for {sample}")


def _discover_samples(run_dir: Path) -> List[str]:
    manifest = run_dir / "run_manifest.json"
    if manifest.exists():
        data = json.loads(manifest.read_text())
        if data.get("samples"):
            return list(data["samples"])
    return sorted(
        path.name for path in run_dir.iterdir()
        if path.is_dir() and (path / "translocation_markers.csv").exists()
    )


def _load_sample_tables(run_dir: Path, samples: List[str]) -> List[pd.DataFrame]:
    tables = []
    for sample in samples:
        path = run_dir / sample / "translocation_markers.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing per-sample marker table: {path}")
        tables.append(pd.read_csv(path))
    return tables


def _write_manifest(args, samples: List[str], out_dir: Path) -> None:
    manifest = {
        "workflow": "cytocraft2_nsclc_research_controls",
        "samples": samples,
        "control_gene": args.control_gene,
        "qvalue_threshold": args.qvalue_threshold,
        "control_task_granularity": "one sample per task for negative controls and label nulls",
        "required_outputs": [
            "final_marker_table.csv",
            "egfr_positive_control_summary.json",
            "negative_control_probe_summary.csv",
            "label_permutation_null_summary.csv",
            "leave_one_sample_out_marker_stability.csv",
            "parameter_sensitivity_summary.csv",
            "egfr_blinded_marker_ranking.csv",
            "final_marker_interpretation_table.csv",
        ],
    }
    (out_dir / "nsclc_research_controls_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
