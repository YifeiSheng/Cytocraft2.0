#!/usr/bin/env python3
"""Create publication-oriented NSCLC summary tables and figures."""
from __future__ import annotations

import argparse
import html
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def build_parser():
    p = argparse.ArgumentParser(
        description="Build Cytocraft 2.0 NSCLC summary report artifacts",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--out_dir", required=True)
    p.add_argument("--manifest", default=None,
                   help="NSCLC input manifest CSV")
    p.add_argument("--markers", default=None,
                   help="Aggregated marker CSV from aggregate_translocation.py")
    p.add_argument("--egfr_summary", default=None,
                   help="EGFR positive-control JSON")
    p.add_argument("--simulation_metrics", default="results/simulation_benchmark/simulation_benchmark_metrics.csv")
    p.add_argument("--top_n", type=int, default=20)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    tables_dir = out_dir / "tables"
    figs_dir = out_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    sections = []

    if args.manifest and Path(args.manifest).exists():
        manifest = pd.read_csv(args.manifest)
        sample_table = summarize_manifest(manifest)
        sample_table.to_csv(tables_dir / "table_nsclc_input_samples.csv", index=False)
        _try_plot(plot_manifest, sample_table, figs_dir / "figure_nsclc_input_cells.png")
        sections.append(_manifest_text(sample_table))
    else:
        sections.append("NSCLC input manifest: pending.")

    if args.simulation_metrics and Path(args.simulation_metrics).exists():
        sim = pd.read_csv(args.simulation_metrics)
        sim.to_csv(tables_dir / "table_simulation_benchmark_metrics.csv", index=False)
        _try_plot(plot_simulation_metrics, sim, figs_dir / "figure_simulation_benchmark.png")
        sections.append(_simulation_text(sim))
    else:
        sections.append("Simulation benchmark metrics: pending.")

    if args.markers and Path(args.markers).exists():
        markers = pd.read_csv(args.markers)
        top = markers.head(args.top_n)
        top.to_csv(tables_dir / "table_top_translocation_markers.csv", index=False)
        _try_plot(plot_top_markers, top, figs_dir / "figure_top_translocation_markers.png")
        sections.append(_markers_text(markers, args.top_n))
    else:
        sections.append("NSCLC translocation marker table: pending full workflow execution.")

    if args.egfr_summary and Path(args.egfr_summary).exists():
        egfr = json.loads(Path(args.egfr_summary).read_text())
        pd.DataFrame([egfr]).to_csv(tables_dir / "table_egfr_positive_control.csv", index=False)
        sections.append(_egfr_text(egfr))
    else:
        sections.append("EGFR positive-control result: pending full workflow execution.")

    report_path = out_dir / "nsclc_report_summary.md"
    report_path.write_text("# Cytocraft 2.0 NSCLC Report Summary\n\n" + "\n\n".join(sections) + "\n")
    logger.info("Wrote report summary: %s", report_path)


def summarize_manifest(manifest: pd.DataFrame) -> pd.DataFrame:
    grouped = manifest.groupby("sample").agg(
        total_rows=("rows", "sum"),
        total_cells=("cells", "sum"),
        max_genes=("genes", "max"),
        control_gene_rows=("control_gene_rows", "sum"),
        control_gene_cells=("control_gene_cells", "sum"),
    ).reset_index()
    stage_counts = (
        manifest.pivot_table(index="sample", columns="stage", values="cells", aggfunc="sum", fill_value=0)
        .rename(columns={0: "stage0_cells", 1: "stage1_cells"})
        .reset_index()
    )
    out = grouped.merge(stage_counts, on="sample", how="left")
    out["evaluable"] = (out.get("stage0_cells", 0) > 0) & (out.get("stage1_cells", 0) > 0)
    out["control_gene_detected"] = out["control_gene_rows"] > 0
    return out


def plot_manifest(sample_table: pd.DataFrame, out: Path):
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(sample_table))
    ax.bar(x, sample_table.get("stage0_cells", 0), label="epithelial/stage 0", color="#4f7cac")
    ax.bar(x, sample_table.get("stage1_cells", 0), bottom=sample_table.get("stage0_cells", 0),
           label="tumor/stage 1", color="#d95f4f")
    ax.set_xticks(x)
    ax.set_xticklabels(sample_table["sample"], rotation=35, ha="right")
    ax.set_ylabel("Cells")
    ax.set_title("NSCLC epithelial-vs-tumor input cells")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_simulation_metrics(sim: pd.DataFrame, out: Path):
    plt = _pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    axes[0].bar(sim["name"], sim["distance_correlation"], color="#4f7cac")
    axes[0].set_ylim(0.95, 1.0)
    axes[0].set_ylabel("Distance correlation")
    axes[0].set_title("Template distance recovery")
    axes[0].tick_params(axis="x", rotation=25)

    axes[1].bar(sim["name"], sim["relative_distance_error"], color="#d0a33f")
    axes[1].set_ylabel("Relative distance error")
    axes[1].set_title("Reconstruction error")
    axes[1].tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_top_markers(top: pd.DataFrame, out: Path):
    if top.empty:
        return
    plt = _pyplot()
    plot_df = top.sort_values("significant_samples", ascending=True)
    fig, ax = plt.subplots(figsize=(7, max(3, 0.28 * len(plot_df))))
    ax.barh(plot_df["gene"], plot_df["significant_samples"], color="#d95f4f")
    ax.set_xlabel("Significant samples")
    ax.set_title("Top Cytocraft 2.0 NSCLC translocation markers")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def _manifest_text(sample_table: pd.DataFrame) -> str:
    n_eval = int(sample_table["evaluable"].sum())
    n_control = int(sample_table["control_gene_detected"].sum())
    return (
        "## NSCLC Input Readiness\n"
        f"- Evaluable samples with both epithelial and tumor cells: {n_eval}/{len(sample_table)}.\n"
        f"- Samples with EGFR molecules detected in the prepared inputs: {n_control}/{len(sample_table)}.\n"
        "- Table: `tables/table_nsclc_input_samples.csv`.\n"
        "- Figure: `figures/figure_nsclc_input_cells.png` or SVG fallback."
    )


def _simulation_text(sim: pd.DataFrame) -> str:
    return (
        "## Simulation Benchmark\n"
        f"- Scenarios: {', '.join(sim['name'].astype(str))}.\n"
        f"- Minimum distance correlation: {sim['distance_correlation'].min():.4f}.\n"
        f"- Maximum relative distance error: {sim['relative_distance_error'].max():.4f}.\n"
        "- Table: `tables/table_simulation_benchmark_metrics.csv`.\n"
        "- Figure: `figures/figure_simulation_benchmark.png` or SVG fallback."
    )


def _markers_text(markers: pd.DataFrame, top_n: int) -> str:
    return (
        "## NSCLC Translocation Markers\n"
        f"- Aggregated genes: {len(markers)}.\n"
        f"- Top {min(top_n, len(markers))} markers exported.\n"
        "- Table: `tables/table_top_translocation_markers.csv`.\n"
        "- Figure: `figures/figure_top_translocation_markers.png` or SVG fallback."
    )


def _egfr_text(egfr: dict) -> str:
    return (
        "## EGFR Positive-Control Result\n"
        f"- Recovered: {egfr.get('recovered')}.\n"
        f"- Evaluable samples: {egfr.get('evaluable_samples')}.\n"
        f"- Significant samples: {egfr.get('significant_samples')}.\n"
        f"- Consistent direction: {egfr.get('consistent_direction')}."
    )


def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _try_plot(plot_fn, *args):
    try:
        plot_fn(*args)
    except Exception as exc:
        logger.warning("Using SVG fallback for %s: %s", plot_fn.__name__, exc)
        if plot_fn.__name__ == "plot_manifest":
            _manifest_svg(args[0], Path(args[1]).with_suffix(".svg"))
        elif plot_fn.__name__ == "plot_simulation_metrics":
            _simulation_svg(args[0], Path(args[1]).with_suffix(".svg"))
        elif plot_fn.__name__ == "plot_top_markers":
            _top_markers_svg(args[0], Path(args[1]).with_suffix(".svg"))


def _manifest_svg(sample_table: pd.DataFrame, out: Path):
    labels = sample_table["sample"].astype(str).tolist()
    stage0 = sample_table.get("stage0_cells", pd.Series([0] * len(sample_table))).astype(float).tolist()
    stage1 = sample_table.get("stage1_cells", pd.Series([0] * len(sample_table))).astype(float).tolist()
    _stacked_bar_svg(labels, stage0, stage1, out, "NSCLC epithelial-vs-tumor input cells",
                     "Cells", "#4f7cac", "#d95f4f")


def _simulation_svg(sim: pd.DataFrame, out: Path):
    labels = sim["name"].astype(str).tolist()
    vals = sim["distance_correlation"].astype(float).tolist()
    _single_bar_svg(labels, vals, out, "Simulation template distance recovery",
                    "Distance correlation", "#4f7cac", ymin=min(0.95, min(vals)))


def _top_markers_svg(top: pd.DataFrame, out: Path):
    if top.empty:
        return
    labels = top["gene"].astype(str).tolist()
    vals = top["significant_samples"].astype(float).tolist()
    _single_bar_svg(labels, vals, out, "Top NSCLC translocation markers",
                    "Significant samples", "#d95f4f", horizontal=True)


def _single_bar_svg(labels, values, out: Path, title, ylabel, color, ymin=0.0, horizontal=False):
    width = 820
    height = max(320, 80 + 28 * len(labels)) if horizontal else 420
    margin_l, margin_r, margin_t, margin_b = 150, 30, 50, 90
    max_v = max(values) if values else 1.0
    min_v = ymin
    span = max(max_v - min_v, 1e-12)
    body = []
    if horizontal:
        plot_w = width - margin_l - margin_r
        y_step = (height - margin_t - margin_b) / max(len(labels), 1)
        for i, (lab, val) in enumerate(zip(labels, values)):
            y = margin_t + i * y_step + 3
            bar_w = (val - min_v) / span * plot_w
            body.append(f'<text x="{margin_l-8}" y="{y+14}" text-anchor="end" font-size="11">{html.escape(lab)}</text>')
            body.append(f'<rect x="{margin_l}" y="{y}" width="{bar_w:.2f}" height="{max(y_step-6, 3):.2f}" fill="{color}"/>')
            body.append(f'<text x="{margin_l+bar_w+4:.2f}" y="{y+14}" font-size="10">{val:.3g}</text>')
    else:
        plot_w = width - margin_l - margin_r
        plot_h = height - margin_t - margin_b
        x_step = plot_w / max(len(labels), 1)
        for i, (lab, val) in enumerate(zip(labels, values)):
            bar_h = (val - min_v) / span * plot_h
            x = margin_l + i * x_step + x_step * 0.15
            y = margin_t + plot_h - bar_h
            body.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{x_step*0.7:.2f}" height="{bar_h:.2f}" fill="{color}"/>')
            body.append(f'<text x="{x+x_step*0.35:.2f}" y="{height-55}" text-anchor="end" transform="rotate(-35 {x+x_step*0.35:.2f},{height-55})" font-size="11">{html.escape(lab)}</text>')
    _write_svg(out, width, height, title, ylabel, body)


def _stacked_bar_svg(labels, values0, values1, out: Path, title, ylabel, color0, color1):
    width, height = 900, 450
    margin_l, margin_r, margin_t, margin_b = 90, 30, 55, 100
    totals = [a + b for a, b in zip(values0, values1)]
    max_v = max(totals) if totals else 1.0
    plot_w = width - margin_l - margin_r
    plot_h = height - margin_t - margin_b
    x_step = plot_w / max(len(labels), 1)
    body = [
        f'<rect x="{width-245}" y="20" width="12" height="12" fill="{color0}"/>',
        f'<text x="{width-228}" y="31" font-size="11">epithelial/stage 0</text>',
        f'<rect x="{width-245}" y="38" width="12" height="12" fill="{color1}"/>',
        f'<text x="{width-228}" y="49" font-size="11">tumor/stage 1</text>',
    ]
    for i, (lab, v0, v1) in enumerate(zip(labels, values0, values1)):
        x = margin_l + i * x_step + x_step * 0.15
        w = x_step * 0.7
        h0 = v0 / max_v * plot_h
        h1 = v1 / max_v * plot_h
        y0 = margin_t + plot_h - h0
        y1 = y0 - h1
        body.append(f'<rect x="{x:.2f}" y="{y0:.2f}" width="{w:.2f}" height="{h0:.2f}" fill="{color0}"/>')
        body.append(f'<rect x="{x:.2f}" y="{y1:.2f}" width="{w:.2f}" height="{h1:.2f}" fill="{color1}"/>')
        body.append(f'<text x="{x+w/2:.2f}" y="{height-60}" text-anchor="end" transform="rotate(-35 {x+w/2:.2f},{height-60})" font-size="11">{html.escape(lab)}</text>')
    _write_svg(out, width, height, title, ylabel, body)


def _write_svg(out: Path, width: int, height: int, title: str, ylabel: str, body):
    out.parent.mkdir(parents=True, exist_ok=True)
    content = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2:.1f}" y="26" text-anchor="middle" font-size="16" font-family="Arial">{html.escape(title)}</text>',
        f'<text x="18" y="{height/2:.1f}" text-anchor="middle" transform="rotate(-90 18,{height/2:.1f})" font-size="12" font-family="Arial">{html.escape(ylabel)}</text>',
        '<line x1="90" y1="55" x2="90" y2="350" stroke="#333" stroke-width="1"/>',
        '<line x1="90" y1="350" x2="860" y2="350" stroke="#333" stroke-width="1"/>',
        *body,
        '</svg>',
    ]
    out.write_text("\n".join(content))
    logger.info("Wrote SVG fallback figure: %s", out)


if __name__ == "__main__":
    main()
