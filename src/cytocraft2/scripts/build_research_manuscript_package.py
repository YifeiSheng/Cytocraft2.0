#!/usr/bin/env python3
"""Build the research-grade Cytocraft 2.0 manuscript package."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def build_parser():
    p = argparse.ArgumentParser(
        description="Build Nature Methods-style Cytocraft 2.0 research manuscript files",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--out_dir", default="manuscript/cytocraft2_research")
    p.add_argument("--simulation_dir", default="results/simulation_benchmark_research")
    p.add_argument("--controls_dir", default="results/NSCLC/research_controls")
    p.add_argument("--method_log", default="METHOD_MODIFICATION_LOG.md")
    p.add_argument("--control_gene", default="EGFR")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = _load_context(args)
    package = {
        "main_text.md": _main_text(ctx),
        "supplementary_materials.md": _supplementary_materials(ctx),
    }
    for stale in [
        "online_methods.md",
        "supplementary_methods.md",
        "supplementary_results.md",
        "figure_legends.md",
        "artifact_index.md",
        "reproducibility.md",
    ]:
        stale_path = out_dir / stale
        if stale_path.exists():
            stale_path.unlink()
    for name, text in package.items():
        (out_dir / name).write_text(text)
    print(f"Wrote research manuscript package to {out_dir}")


def _load_context(args):
    sim_dir = Path(args.simulation_dir)
    controls_dir = Path(args.controls_dir)
    return {
        "simulation_dir": sim_dir,
        "controls_dir": controls_dir,
        "control_gene": args.control_gene,
        "sim_summary": _read_csv(sim_dir / "research_simulation_summary.csv"),
        "sim_gates": _read_json(sim_dir / "research_simulation_gate_summary.json"),
        "markers": _read_csv(controls_dir / "final_marker_table.csv"),
        "egfr": _read_json(controls_dir / "egfr_positive_control_summary.json"),
        "negative": _read_csv(controls_dir / "negative_control_probe_summary.csv"),
        "label_null": _read_csv(controls_dir / "label_permutation_null_summary.csv"),
        "loo": _read_csv(controls_dir / "leave_one_sample_out_marker_stability.csv"),
        "sensitivity": _read_csv(controls_dir / "parameter_sensitivity_summary.csv"),
        "method_log": Path(args.method_log),
    }


def _main_text(ctx):
    sim = ctx["sim_summary"]
    gates = ctx["sim_gates"] or {}
    markers = ctx["markers"]
    egfr = ctx["egfr"] or {}
    top = _top_marker_sentence(markers, ctx["control_gene"])
    return "\n\n".join([
        "# Cytocraft 2.0: intracellular spatial translocation marker discovery from subcellular spatial transcriptomics",
        "## Abstract",
        (
            "Cytocraft 2.0 is a computational method for fitting regularized intracellular "
            "gene-localization geometries from subcellular spatial transcriptomics and for "
            "testing reproducible disease-associated spatial translocation. We upgraded the "
            "method package from a prototype validation to a research-grade workflow with "
            "repeated simulation benchmarks, baseline and ablation comparisons, null controls, "
            "leave-one-sample-out robustness analysis, parameter sensitivity analysis and "
            "pre-registered EGFR positive-control criteria in NSCLC. Results are interpreted "
            "as computational hypotheses unless externally validated."
        ),
        "## Introduction",
        (
            "Subcellular spatial transcriptomics measures RNA molecule coordinates inside "
            "single cells, enabling analysis of intracellular localization changes that are "
            "not captured by expression abundance alone. A useful method must handle missing "
            "genes, cell orientation, heterogeneous localization, projection effects and "
            "cross-sample reproducibility. Cytocraft 2.0 models each cell as a latent gene "
            "configuration observed through a two-dimensional projection and learns stage-aware "
            "templates constrained by architecture regularization."
        ),
        "## Results",
        "### Repeated simulation benchmarks",
        _simulation_result_text(sim, gates),
        "### Baselines and ablations",
        (
            "The benchmark manifest evaluates full Cytocraft 2.0 against a Cytocraft "
            "1.0-style/GPA initializer baseline, a no-architecture-regularization ablation, "
            "a 2D-only mode and a reduced multi-start ablation. Each task is one independent "
            "module-condition-method-seed row to permit Slurm array execution and reproducible "
            "failure accounting."
        ),
        "### NSCLC positive-control and marker discovery",
        _egfr_text(egfr, ctx["control_gene"]),
        top,
        "### NSCLC controls",
        _control_text(ctx),
        "## Discussion",
        (
            "Cytocraft 2.0 provides an auditable pipeline for intracellular spatial "
            "translocation analysis. The upgraded workflow explicitly separates method tuning, "
            "positive-control evaluation and biological interpretation. EGFR is treated as a "
            "pre-registered positive control after parameters are fixed; non-EGFR markers are "
            "ranked by reproducibility, FDR, effect size, direction consistency, leave-one-out "
            "stability and sensitivity stability. Biological statements should remain cautious "
            "until validated with orthogonal cohorts or perturbation experiments."
        ),
        "## Online Methods Summary",
        (
            "Cytocraft 2.0 minimizes a weighted projection-fit objective with template "
            "proximity, depth and architecture terms. Translocation is scored by the stage-1 "
            "versus stage-0 centroid displacement for each gene, calibrated by label "
            "permutation and corrected with Benjamini-Hochberg FDR. Cross-sample aggregation "
            "uses significant sample count, best q-value, median effect score and radial "
            "direction consistency."
        ),
        "## Limitations",
        (
            "The NSCLC analysis is computational and does not establish molecular mechanism. "
            "Negative probes and label-null controls can identify technical inflation, but "
            "external experimental validation is required before clinical or mechanistic claims."
        ),
        "## Reproducibility",
        "All executable commands and expected artifacts are listed in `reproducibility.md` and `artifact_index.md`.",
    ]) + "\n"


def _online_methods(ctx):
    return "\n\n".join([
        "# Online Methods",
        "## Data Representation",
        (
            "For cell i and gene j, Cytocraft 2.0 uses an observed two-dimensional effective "
            "localization z_ij when available, an observation mask omega_ij and a reliability "
            "weight w_ij. The latent intracellular position is s_ij in R^d, with d=3 for the "
            "default projection model and d=2 for the ablation. Each cell has an in-plane "
            "rotation theta_i and translation a_i."
        ),
        "## Projection Model",
        (
            "The predicted observed localization x_ij is the orthographic projection of the "
            "rotated and translated latent coordinate s_ij. In 3D, the third coordinate acts "
            "as a depth slack variable constrained by depth regularization; in 2D, the model "
            "reduces to direct planar alignment."
        ),
        "## Objective Function",
        (
            "The fitted variables minimize a sum of four terms: weighted localization error "
            "over observed cell-gene pairs; template proximity linking each cell configuration "
            "to its stage-specific template; depth regularization for the unobserved axis; and "
            "architecture regularization over far-pair constraints inferred from projected "
            "template geometry. The benchmark ablation with no architecture regularization sets "
            "the architecture and depth weights to zero."
        ),
        "## Initialization and Optimization",
        (
            "Initialization uses a Cytocraft 1.0-style generalized Procrustes alignment. The "
            "full method runs multiple starts and selects the initializer with the lowest "
            "initial RMSD. The alternating optimizer updates cell alignments, projected fits, "
            "latent gene positions, stage templates and architecture affinities. The reduced "
            "multi-start ablation uses one start."
        ),
        "## Translocation Statistic",
        (
            "For each gene, the primary statistic is the Euclidean distance between fitted "
            "stage centroids. Radial direction is reported as inward or outward according to "
            "the change in distance from the within-stage global gene centroid. P-values are "
            "computed by permuting stage labels, and q-values are computed with the "
            "Benjamini-Hochberg procedure."
        ),
        "## Cross-Sample Aggregation",
        (
            "Per-sample marker tables are aggregated by gene. The ranking uses significant "
            "sample count, best q-value, median effect score, dominant radial direction, "
            "direction consistency, leave-one-sample-out stability and sensitivity stability."
        ),
        "## EGFR Criterion",
        (
            f"{ctx['control_gene']} is considered recovered only when, after parameters are "
            "fixed, it has FDR < 0.05 and same-direction translocation in a majority of "
            "evaluable NSCLC samples."
        ),
    ]) + "\n"


def _supplementary_methods(ctx):
    return "\n\n".join([
        "# Supplementary Methods",
        "## Simulation Benchmark Design",
        (
            "The research benchmark contains three modules: reconstruction robustness, scale "
            "stress testing and translocation detection. Reconstruction robustness crosses "
            "noise levels 0, 0.01, 0.03 and 0.06; missingness 0, 0.10, 0.30 and 0.50; and "
            "heterogeneity 0.02, 0.08 and 0.18 with 32 cells, 64 genes and 10 seeds. The scale "
            "grid crosses 16, 64 and 256 cells with 32, 128 and 512 genes using moderate noise, "
            "missingness and heterogeneity. The translocation grid crosses null, weak, medium "
            "and strong effects with missingness 0.10, 0.30 and 0.50 and unimodal, heterogeneous "
            "and multi-focal/distributed localization modes."
        ),
        "## Baselines and Ablations",
        (
            "The five compared methods are full Cytocraft 2.0, Cytocraft 1.0-style/GPA "
            "initializer baseline, Cytocraft 2.0 without architecture regularization, "
            "Cytocraft 2.0 2D-only mode and reduced multi-start Cytocraft 2.0."
        ),
        "## Pre-Specified Gates",
        (
            "Standard reconstruction regimes require median distance correlation >=0.95, "
            "median relative distance error <=0.15 and failure rate <=5%. Severe regimes "
            "require median distance correlation >=0.90 and median relative distance error "
            "<=0.25, with failure rate reported. Null translocation simulations require "
            "empirical false-positive rate <=0.08. Medium and strong translocation effects "
            "require sensitivity >=0.80. Weak effects are reported with confidence intervals "
            "without a pass/fail gate."
        ),
        "## NSCLC Controls",
        (
            "NSCLC controls include negative/control probe diagnostics, label-permutation null "
            "controls, leave-one-sample-out aggregation, parameter sensitivity summaries, an "
            "EGFR-blinded marker ranking and a final cautious interpretation table."
        ),
    ]) + "\n"


def _supplementary_results(ctx):
    return "\n\n".join([
        "# Supplementary Results",
        "## Simulation Gate Summary",
        _json_block(ctx["sim_gates"]),
        "## Negative-Control Probe Summary",
        _table_text(ctx["negative"]),
        "## Label-Permutation Null Summary",
        _table_text(ctx["label_null"]),
        "## Parameter Sensitivity",
        _table_text(ctx["sensitivity"]),
    ]) + "\n"


def _supplementary_materials(ctx):
    return "\n\n".join([
        _online_methods(ctx).strip(),
        _supplementary_methods(ctx).strip(),
        _supplementary_results(ctx).strip(),
        _figure_legends(ctx).strip(),
        _artifact_index(ctx).strip(),
        _reproducibility(ctx).strip(),
    ]) + "\n"


def _figure_legends(ctx):
    return "\n\n".join([
        "# Figure Legends",
        "## Figure 1. Cytocraft 2.0 model and optimization workflow.",
        (
            "Schematic of observed subcellular localization points, latent gene configurations, "
            "stage-aware templates, projection/alignment updates and architecture regularization. "
            "The panel should distinguish observed two-dimensional effective localization points "
            "from latent coordinates and should show how missing cell-gene observations enter the "
            "objective through the observation mask and reliability weights."
        ),
        "## Figure 2. Research-grade simulation benchmark.",
        (
            "Repeated reconstruction robustness, scale and translocation-detection benchmarks "
            "across seeds, methods and stress regimes. Error bars denote empirical confidence "
            "intervals across seeds. Separate facets should show standard and severe regimes, "
            "with the pre-specified reconstruction and translocation gates indicated before "
            "result interpretation."
        ),
        "## Figure 3. Baseline and ablation comparison.",
        (
            "Comparison of full Cytocraft 2.0 with GPA baseline, no-architecture, 2D-only and "
            "reduced multi-start ablations. The figure should report reconstruction metrics, "
            "failure rates and translocation sensitivity/FPR so that gains from architecture "
            "regularization and multi-start optimization are evaluated quantitatively."
        ),
        "## Figure 4. NSCLC EGFR positive-control and marker ranking.",
        (
            "Pre-registered EGFR recovery summary and EGFR-blinded ranking of non-EGFR "
            "translocation hypotheses. EGFR should be shown only after fixed-parameter ranking "
            "and control analyses, preserving its role as a positive control rather than a tuning "
            "target."
        ),
        "## Figure 5. NSCLC robustness controls.",
        (
            "Negative-probe diagnostics, label-permutation null results, leave-one-sample-out "
            "stability and parameter sensitivity. The figure should identify any pending or "
            "failed control explicitly and should label non-EGFR findings as computational "
            "hypotheses requiring independent validation."
        ),
    ]) + "\n"


def _artifact_index(ctx):
    paths = [
        ("Simulation manifest", ctx["simulation_dir"] / "task_manifest.csv"),
        ("Simulation per-run metrics", ctx["simulation_dir"] / "research_simulation_per_run_metrics.csv"),
        ("Simulation summary", ctx["simulation_dir"] / "research_simulation_summary.csv"),
        ("Simulation gates", ctx["simulation_dir"] / "research_simulation_gate_summary.json"),
        ("Final marker table", ctx["controls_dir"] / "final_marker_table.csv"),
        ("EGFR summary", ctx["controls_dir"] / "egfr_positive_control_summary.json"),
        ("Negative controls", ctx["controls_dir"] / "negative_control_probe_summary.csv"),
        ("Label null controls", ctx["controls_dir"] / "label_permutation_null_summary.csv"),
        ("Leave-one-out stability", ctx["controls_dir"] / "leave_one_sample_out_marker_stability.csv"),
        ("Parameter sensitivity", ctx["controls_dir"] / "parameter_sensitivity_summary.csv"),
        ("EGFR-blinded ranking", ctx["controls_dir"] / "egfr_blinded_marker_ranking.csv"),
        ("Marker interpretation", ctx["controls_dir"] / "final_marker_interpretation_table.csv"),
        ("Method log", ctx["method_log"]),
    ]
    lines = ["# Artifact Index", ""]
    for label, path in paths:
        lines.append(f"- {label}: `{path}` ({'present' if Path(path).exists() else 'pending'})")
    return "\n".join(lines) + "\n"


def _reproducibility(ctx):
    return "\n\n".join([
        "# Reproducibility",
        (
            "All commands assume execution from `/data1/shengyifei/cytocraft2.0` with "
            "`PYTHONPATH=src` or an installed Cytocraft 2.0 package. Cluster commands are "
            "designed so that each simulation row or NSCLC sample is an independent task."
        ),
        "## Build Simulation Manifest",
        "```bash\npython -m cytocraft2.scripts.build_research_simulation_manifest --out results/simulation_benchmark_research/task_manifest.csv --seeds 10\n```",
        "## Submit Simulation Array",
        "```bash\nbash scripts/submit_research_simulations.sh\n```",
        "## Aggregate Simulation Results",
        "```bash\npython -m cytocraft2.scripts.aggregate_research_simulations --manifest results/simulation_benchmark_research/task_manifest.csv --out_dir results/simulation_benchmark_research\n```",
        "## Run NSCLC Control Tasks",
        (
            "Run negative-control and label-null tasks as one sample per task. The Slurm helper "
            "submits separate arrays for negative-control probe diagnostics and label-permutation "
            "null controls. After the arrays finish, rerun aggregate mode to refresh the summary "
            "tables from per-sample task outputs."
        ),
        "```bash\nbash scripts/submit_nsclc_research_controls.sh\n```",
        "## Build Controls and Manuscript",
        "```bash\npython -m cytocraft2.scripts.run_nsclc_research_controls --mode aggregate_controls\npython -m cytocraft2.scripts.build_research_manuscript_package\npython -m cytocraft2.scripts.validate_research_outputs\n```",
        "## Finalization",
        (
            "The final convenience command is `bash scripts/finalize_research_grade_package.sh`. "
            "It aggregates simulations, refreshes NSCLC controls, rebuilds manuscript files and "
            "runs the strict validator. A passing validation requires zero missing simulation "
            "tasks, all control summaries complete, all manuscript files present and all "
            "pre-specified simulation gates satisfied."
        ),
    ]) + "\n"


def _simulation_result_text(sim, gates):
    if sim is None or sim.empty:
        return "Research simulation results are pending."
    return (
        f"The research benchmark currently contains {len(sim)} condition-method summaries. "
        f"Overall gate status is `{gates.get('overall_pass', 'pending')}`."
    )


def _egfr_text(egfr, control_gene):
    if not egfr:
        return f"{control_gene} summary is pending."
    return (
        f"{control_gene} was evaluated as a pre-registered positive control. "
        f"Recovered={egfr.get('recovered')}; significant samples="
        f"{egfr.get('significant_samples')}/{egfr.get('evaluable_samples')}; "
        f"consistent direction={egfr.get('consistent_direction')}."
    )


def _top_marker_sentence(markers, control_gene):
    if markers is None or markers.empty:
        return "Final marker table is pending."
    non_control = markers.loc[markers["gene"].str.upper() != control_gene.upper()].head(10)
    return "Top EGFR-blinded marker hypotheses include: " + ", ".join(non_control["gene"].astype(str)) + "."


def _control_text(ctx):
    bits = []
    for label, table in [
        ("negative-control probes", ctx["negative"]),
        ("label-permutation nulls", ctx["label_null"]),
        ("leave-one-sample-out stability", ctx["loo"]),
        ("parameter sensitivity", ctx["sensitivity"]),
    ]:
        status = "pending" if table is None or table.empty else f"{len(table)} rows"
        bits.append(f"{label}: {status}")
    return "; ".join(bits) + "."


def _table_text(table):
    if table is None or table.empty:
        return "Pending."
    return table.head(20).to_markdown(index=False)


def _json_block(data):
    if not data:
        return "Pending."
    return "```json\n" + json.dumps(data, indent=2) + "\n```"


def _read_csv(path: Path):
    return pd.read_csv(path) if path.exists() else None


def _read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


if __name__ == "__main__":
    main()
