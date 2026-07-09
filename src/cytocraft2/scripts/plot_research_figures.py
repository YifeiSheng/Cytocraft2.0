#!/usr/bin/env python3
"""Create publication-style figures for the Cytocraft 2.0 research manuscript."""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


METHOD_LABELS = {
    "cytocraft2_full": "Full",
    "gpa_initializer_baseline": "GPA init",
    "no_architecture_regularization": "No arch.",
    "cytocraft2_2d_only": "2D only",
    "reduced_multistart": "1 start",
}

PALETTE = {
    "blue": "#2F6C9E",
    "teal": "#2A9D8F",
    "green": "#5A9E4B",
    "gold": "#C99A2E",
    "red": "#B9473F",
    "purple": "#6D5BA6",
    "gray": "#6D747C",
    "light": "#EEF2F4",
    "dark": "#24313A",
    "outward": "#2A9D8F",
    "inward": "#B9473F",
}


def build_parser():
    p = argparse.ArgumentParser(
        description="Generate Cytocraft 2.0 research manuscript figures",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--simulation_dir", default="results/simulation_benchmark_research")
    p.add_argument("--controls_dir", default="results/NSCLC/research_controls")
    p.add_argument("--out_dir", default="manuscript/cytocraft2_research/figures")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = _load_context(args)
    _set_style()
    _figure_benchmark_overview(ctx, out_dir)
    _figure_translocation_benchmark(ctx, out_dir)
    _figure_nsclc_marker_landscape(ctx, out_dir)
    _figure_egfr_robustness(ctx, out_dir)
    _figure_controls_sensitivity(ctx, out_dir)
    print(f"Wrote figures to {out_dir}")


def _load_context(args):
    simulation_dir = Path(args.simulation_dir)
    controls_dir = Path(args.controls_dir)
    return {
        "summary": pd.read_csv(simulation_dir / "research_simulation_summary.csv"),
        "per_run": pd.read_csv(simulation_dir / "research_simulation_per_run_metrics.csv"),
        "gates": json.loads((simulation_dir / "research_simulation_gate_summary.json").read_text()),
        "markers": pd.read_csv(controls_dir / "final_marker_table.csv"),
        "egfr": json.loads((controls_dir / "egfr_positive_control_summary.json").read_text()),
        "blind": pd.read_csv(controls_dir / "egfr_blinded_marker_ranking.csv"),
        "loo": pd.read_csv(controls_dir / "leave_one_sample_out_marker_stability.csv"),
        "loo_egfr": pd.read_csv(controls_dir / "leave_one_sample_out_egfr_summary.csv"),
        "negative": pd.read_csv(controls_dir / "negative_control_probe_summary.csv"),
        "label_null": pd.read_csv(controls_dir / "label_permutation_null_summary.csv"),
        "sensitivity": pd.read_csv(controls_dir / "parameter_sensitivity_summary.csv"),
    }


def _set_style():
    plt.rcParams.update({
        "figure.dpi": 140,
        "savefig.dpi": 300,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#3A4248",
        "axes.linewidth": 0.8,
        "grid.color": "#D9DEE2",
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _figure_benchmark_overview(ctx, out_dir: Path):
    summary = ctx["summary"].copy()
    full = summary[summary["method"] == "cytocraft2_full"]
    recon = full[full["benchmark_module"].isin(["reconstruction_robustness", "scale_grid"])]
    recon_all = summary[summary["benchmark_module"].isin(["reconstruction_robustness", "scale_grid"])].copy()
    recon_all["method_label"] = recon_all["method"].map(METHOD_LABELS)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.8), constrained_layout=True)
    ax = axes[0, 0]
    module_counts = summary["benchmark_module"].map({
        "reconstruction_robustness": "Reconstruction",
        "scale_grid": "Scale",
        "translocation_detection": "Translocation",
    }).value_counts().reindex(["Reconstruction", "Scale", "Translocation"])
    ax.bar(module_counts.index, module_counts.values, color=[PALETTE["blue"], PALETTE["gold"], PALETTE["teal"]])
    ax.set_ylabel("Condition-method summaries")
    ax.set_title("A. Benchmark modules")
    for i, v in enumerate(module_counts.values):
        ax.text(i, v + 4, str(int(v)), ha="center", va="bottom")

    ax = axes[0, 1]
    order = ["GPA init", "2D only", "No arch.", "1 start", "Full"]
    data = [recon_all.loc[recon_all["method_label"] == m, "distance_correlation_median"].dropna() for m in order]
    bp = ax.boxplot(data, labels=order, patch_artist=True, showfliers=False)
    for patch, color in zip(bp["boxes"], [PALETTE["gray"], PALETTE["purple"], PALETTE["gold"], PALETTE["teal"], PALETTE["blue"]]):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    ax.axhline(0.95, color=PALETTE["red"], linestyle="--", linewidth=1)
    ax.set_ylim(0.994, 1.0005)
    ax.set_ylabel("Median distance correlation")
    ax.set_title("B. Reconstruction accuracy")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y")

    ax = axes[1, 0]
    sev_order = ["standard", "severe"]
    x = np.arange(len(sev_order))
    corr = [recon.loc[recon["severity"] == s, "distance_correlation_median"].median() for s in sev_order]
    err = [recon.loc[recon["severity"] == s, "relative_distance_error_median"].median() for s in sev_order]
    ax.bar(x - 0.18, corr, 0.36, label="Distance corr.", color=PALETTE["blue"])
    ax2 = ax.twinx()
    ax2.bar(x + 0.18, err, 0.36, label="Relative error", color=PALETTE["gold"])
    ax.set_xticks(x)
    ax.set_xticklabels(["Standard", "Severe"])
    ax.set_ylim(0.990, 1.001)
    ax2.set_ylim(0, max(err) * 2.4)
    ax.set_ylabel("Median distance correlation")
    ax2.set_ylabel("Median relative error")
    ax.set_title("C. Full-method regimes")
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, loc="lower left")

    ax = axes[1, 1]
    checks = [c for c in ctx["gates"]["checks"] if c["name"] not in {"all_modules_present", "all_methods_present"}]
    y = np.arange(len(checks))
    ax.barh(y, [1] * len(checks), color=PALETTE["green"])
    ax.set_yticks(y)
    ax.set_yticklabels([_short_gate(c["name"]) for c in checks])
    ax.set_xlim(0, 1.15)
    ax.set_xticks([])
    ax.set_title("D. Pre-specified gates")
    for yi, c in zip(y, checks):
        ax.text(1.02, yi, "pass" if c["passed"] else "fail", va="center", color=PALETTE["dark"])
    ax.invert_yaxis()

    _save(fig, out_dir, "figure1_benchmark_overview")


def _figure_translocation_benchmark(ctx, out_dir: Path):
    summary = ctx["summary"].copy()
    trans = summary[(summary["benchmark_module"] == "translocation_detection") & (summary["method"] == "cytocraft2_full")].copy()
    trans["missingness"] = trans["condition_id"].map(_parse_missingness)
    trans["mode_label"] = trans["localization_mode"].map({
        "unimodal": "Unimodal",
        "heterogeneous": "Heterogeneous",
        "multifocal_distributed": "Multi-focal",
    })

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for ax, effect, title in [
        (axes[0, 0], "medium", "A. Medium-effect sensitivity"),
        (axes[0, 1], "strong", "B. Strong-effect sensitivity"),
    ]:
        piv = trans[trans["translocation_effect"] == effect].pivot_table(
            index="mode_label", columns="missingness", values="sensitivity_mean"
        ).reindex(["Unimodal", "Heterogeneous", "Multi-focal"])
        _heatmap(ax, piv, vmin=0, vmax=1, cmap=_cmap_teal(), fmt="{:.2f}")
        ax.set_title(title)
        ax.set_xlabel("Missingness")
        ax.set_ylabel("")

    ax = axes[1, 0]
    null = trans[trans["condition_id"].str.contains("effectnull")].copy()
    piv = null.pivot_table(
        index="mode_label", columns="missingness", values="empirical_false_positive_rate_mean"
    ).reindex(["Unimodal", "Heterogeneous", "Multi-focal"])
    _heatmap(ax, piv, vmin=0, vmax=max(0.08, np.nanmax(piv.values)), cmap=_cmap_red(), fmt="{:.2f}")
    ax.set_title("C. Null false-positive rate")
    ax.set_xlabel("Missingness")
    ax.set_ylabel("")

    ax = axes[1, 1]
    medstrong = summary[
        (summary["benchmark_module"] == "translocation_detection")
        & (summary["translocation_effect"].isin(["medium", "strong"]))
    ].copy()
    m = medstrong.groupby("method").agg(
        sensitivity=("sensitivity_mean", "mean"),
        fpr=("empirical_false_positive_rate_mean", "mean"),
    ).reset_index()
    m["method_label"] = m["method"].map(METHOD_LABELS)
    order = ["GPA init", "2D only", "No arch.", "1 start", "Full"]
    m = m.set_index("method_label").reindex(order).reset_index()
    x = np.arange(len(m))
    ax.bar(x - 0.18, m["sensitivity"], 0.36, label="Sensitivity", color=PALETTE["teal"])
    ax.bar(x + 0.18, m["fpr"], 0.36, label="FPR in non-null sims", color=PALETTE["gold"])
    ax.axhline(0.80, color=PALETTE["red"], linestyle="--", linewidth=1, label="Sensitivity gate")
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=25)
    ax.set_ylim(0, 1.15)
    ax.set_title("D. Medium/strong method comparison")
    ax.set_ylabel("Mean value")
    ax.legend(loc="upper left")
    ax.grid(axis="y")

    _save(fig, out_dir, "figure2_translocation_benchmark")


def _figure_nsclc_marker_landscape(ctx, out_dir: Path):
    markers = ctx["markers"].copy()
    markers["neglog10_best_q"] = -np.log10(markers["best_qvalue"].clip(lower=1e-300))
    markers["direction_color"] = markers["dominant_direction"].map({
        "outward": PALETTE["outward"],
        "inward": PALETTE["inward"],
    }).fillna(PALETTE["gray"])

    fig = plt.figure(figsize=(11.5, 8.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[0.95, 1.35])
    ax = fig.add_subplot(gs[0, 0])
    counts = markers["significant_samples"].value_counts().sort_index()
    ax.bar(counts.index, counts.values, color=PALETTE["blue"])
    ax.set_xlabel("Significant samples")
    ax.set_ylabel("Genes")
    ax.set_title("A. Cross-sample recurrence")
    for x, y in zip(counts.index, counts.values):
        ax.text(x, y + 4, str(int(y)), ha="center", va="bottom", fontsize=7)

    ax = fig.add_subplot(gs[0, 1])
    top = markers.head(25).iloc[::-1]
    colors = top["dominant_direction"].map({"outward": PALETTE["outward"], "inward": PALETTE["inward"]}).fillna(PALETTE["gray"])
    ax.barh(top["gene"], top["median_score"], color=colors)
    ax.set_xlabel("Median effect score")
    ax.set_title("B. Top aggregate markers")
    ax.text(0.98, 0.05, "teal = outward\nred = inward", transform=ax.transAxes, ha="right", va="bottom", fontsize=8)

    ax = fig.add_subplot(gs[1, :])
    sizes = 20 + markers["significant_samples"] * 14
    ax.scatter(
        markers["median_score"],
        markers["neglog10_best_q"],
        s=sizes,
        c=markers["direction_color"],
        alpha=0.72,
        edgecolor="white",
        linewidth=0.35,
    )
    ax.set_xlabel("Median effect score")
    ax.set_ylabel("-log10(best q value)")
    ax.set_title("C. Marker effect and significance landscape")
    label_genes = list(markers.head(10)["gene"]) + ["EGFR"]
    for _, row in markers[markers["gene"].isin(label_genes)].iterrows():
        ax.text(row["median_score"] + 0.002, row["neglog10_best_q"] + 0.02, row["gene"], fontsize=7)
    ax.grid(True)

    _save(fig, out_dir, "figure4_nsclc_marker_landscape")


def _figure_egfr_robustness(ctx, out_dir: Path):
    markers = ctx["markers"].copy()
    loo = ctx["loo"].copy()
    loo_egfr = ctx["loo_egfr"].copy()
    egfr_row = markers[markers["gene"].str.upper() == "EGFR"].iloc[0]

    st = loo.groupby("gene").agg(
        loo_tests=("held_out_sample", "nunique"),
        min_sig=("significant_samples", "min"),
        median_sig=("significant_samples", "median"),
        max_best_q=("best_qvalue", "max"),
        min_consistency=("direction_consistency", "min"),
    ).reset_index().sort_values(["min_sig", "max_best_q"], ascending=[False, True])

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    ax = axes[0, 0]
    metrics = ["Evaluable", "Significant", "Same direction"]
    values = [ctx["egfr"]["evaluable_samples"], ctx["egfr"]["significant_samples"], ctx["egfr"]["consistent_direction_samples"]]
    ax.bar(metrics, values, color=[PALETTE["blue"], PALETTE["teal"], PALETTE["red"]])
    ax.set_ylim(0, 8.8)
    ax.set_ylabel("Samples")
    ax.set_title("A. EGFR positive-control criterion")
    for i, v in enumerate(values):
        ax.text(i, v + 0.2, f"{v}/8", ha="center")
    ax.text(0.02, 0.92, f"best q={egfr_row['best_qvalue']:.4g}\nmedian score={egfr_row['median_score']:.3f}\ndirection=inward",
            transform=ax.transAxes, va="top", fontsize=8)

    ax = axes[0, 1]
    order = list(loo_egfr["held_out_sample"])
    ax.bar(order, loo_egfr["significant_samples"], color=PALETTE["teal"])
    ax.set_ylim(0, 7.8)
    ax.set_ylabel("Significant samples after hold-out")
    ax.set_title("B. EGFR leave-one-sample-out")
    ax.tick_params(axis="x", rotation=35)
    for i, q in enumerate(loo_egfr["best_qvalue"]):
        ax.text(i, 0.25, f"q={q:.4f}", ha="center", rotation=90, fontsize=7, color=PALETTE["dark"])

    ax = axes[1, 0]
    top = st.head(20).iloc[::-1]
    ax.barh(top["gene"], top["min_sig"], color=PALETTE["blue"])
    ax.set_xlim(0, 7.5)
    ax.set_xlabel("Minimum significant samples across leave-one-out runs")
    ax.set_title("C. Top leave-one-out stable genes")

    ax = axes[1, 1]
    top_markers = markers.head(30)
    ax.scatter(
        top_markers["direction_consistency"],
        top_markers["median_score"],
        s=40 + top_markers["significant_samples"] * 12,
        c=top_markers["dominant_direction"].map({"outward": PALETTE["outward"], "inward": PALETTE["inward"]}),
        alpha=0.8,
        edgecolor="white",
    )
    for _, row in top_markers.head(12).iterrows():
        ax.text(row["direction_consistency"] + 0.01, row["median_score"], row["gene"], fontsize=7)
    ax.scatter([egfr_row["direction_consistency"]], [egfr_row["median_score"]], s=180, facecolors="none", edgecolors="black", linewidth=1.4)
    ax.text(egfr_row["direction_consistency"] + 0.01, egfr_row["median_score"] - 0.004, "EGFR", fontsize=8, fontweight="bold")
    ax.set_xlabel("Direction consistency")
    ax.set_ylabel("Median effect score")
    ax.set_title("D. Effect size versus direction consistency")
    ax.grid(True)

    _save(fig, out_dir, "figure3_egfr_robustness")


def _figure_controls_sensitivity(ctx, out_dir: Path):
    negative = ctx["negative"].copy()
    label_null = ctx["label_null"].copy()
    sens = ctx["sensitivity"].copy()
    markers = ctx["markers"].copy()

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    ax = axes[0, 0]
    ax.bar(label_null["sample"], label_null["max_significant_genes"], color=PALETTE["teal"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Max significant genes")
    ax.set_title("A. Label-permutation null controls")
    ax.tick_params(axis="x", rotation=35)
    ax.text(0.02, 0.88, "20 repeats per sample\nall max = 0", transform=ax.transAxes, va="top")

    ax = axes[0, 1]
    x = np.arange(len(negative))
    ax.bar(x - 0.18, negative["n_control_probes"], 0.36, label="Control probes", color=PALETTE["gray"])
    ax.bar(x + 0.18, negative["n_significant"], 0.36, label="Significant", color=PALETTE["red"])
    ax.set_xticks(x)
    ax.set_xticklabels(negative["sample"], rotation=35)
    ax.set_ylabel("Probe count")
    ax.set_title("B. Negative/control probe diagnostics")
    ax.legend()

    ax = axes[1, 0]
    piv = sens.pivot_table(
        index="qvalue_threshold",
        columns="min_significant_samples",
        values="n_markers",
    ).sort_index(ascending=False)
    _heatmap(ax, piv, vmin=0, vmax=np.nanmax(piv.values), cmap=_cmap_blue(), fmt="{:.0f}")
    ax.set_title("C. Marker-count sensitivity")
    ax.set_xlabel("Minimum significant samples")
    ax.set_ylabel("FDR threshold")

    ax = axes[1, 1]
    bins = [0, 0.5, 0.625, 0.75, 0.875, 1.0]
    cats = pd.cut(markers["direction_consistency"].fillna(0), bins, include_lowest=True)
    vc = cats.value_counts().sort_index()
    ax.bar([str(c) for c in vc.index], vc.values, color=PALETTE["purple"])
    ax.set_ylabel("Genes")
    ax.set_title("D. Direction-consistency distribution")
    ax.tick_params(axis="x", rotation=25)

    _save(fig, out_dir, "figure5_controls_sensitivity")


def _heatmap(ax, data: pd.DataFrame, vmin: float, vmax: float, cmap, fmt: str):
    values = data.to_numpy(dtype=float)
    im = ax.imshow(values, aspect="auto", vmin=vmin, vmax=vmax, cmap=cmap)
    ax.set_xticks(np.arange(data.shape[1]))
    ax.set_xticklabels([str(c) for c in data.columns])
    ax.set_yticks(np.arange(data.shape[0]))
    ax.set_yticklabels([str(i) for i in data.index])
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = values[i, j]
            if np.isfinite(val):
                color = "white" if val > (vmin + vmax) / 2 else PALETTE["dark"]
                ax.text(j, i, fmt.format(val), ha="center", va="center", fontsize=8, color=color)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def _save(fig, out_dir: Path, stem: str):
    png = out_dir / f"{stem}.png"
    pdf = out_dir / f"{stem}.pdf"
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)


def _parse_missingness(condition_id: str) -> float:
    m = re.search(r"missing([0-9.]+)", str(condition_id))
    return float(m.group(1)) if m else math.nan


def _short_gate(name: str) -> str:
    return {
        "at_least_10_manifest_seeds_per_condition_method": ">=10 seeds",
        "no_missing_tasks": "0 missing tasks",
        "standard_reconstruction_accuracy": "standard recon.",
        "severe_reconstruction_accuracy": "severe recon.",
        "null_translocation_false_positive_rate": "null FPR",
        "medium_strong_translocation_sensitivity": "med/strong sens.",
        "weak_effects_reported_with_ci": "weak CI",
    }.get(name, name)


def _cmap_teal():
    return LinearSegmentedColormap.from_list("cyto_teal", ["#F1F5F4", "#9FCFC8", PALETTE["teal"]])


def _cmap_red():
    return LinearSegmentedColormap.from_list("cyto_red", ["#F8F2F1", "#D99A94", PALETTE["red"]])


def _cmap_blue():
    return LinearSegmentedColormap.from_list("cyto_blue", ["#F0F3F6", "#95B8D4", PALETTE["blue"]])


if __name__ == "__main__":
    main()
