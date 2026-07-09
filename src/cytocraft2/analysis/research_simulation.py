"""Research-grade Cytocraft 2.0 simulation benchmark utilities.

This module implements a manifest-driven benchmark in which each row is one
independent `(module, condition, method, seed)` task.  The task granularity is
intended for Slurm arrays and avoids bundling many samples or conditions into a
single job.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd

from cytocraft2.analysis.simulation_benchmark import (
    SimulationScenario,
    generate_simulation,
    template_recovery_metrics,
)
from cytocraft2.analysis.translocation import score_gene_translocation
from cytocraft2.config import Cytocraft2Config
from cytocraft2.diagnostics.metrics import reconstruction_error
from cytocraft2.geometry.projection import project_batch
from cytocraft2.init.v1_adapter import fallback_gpa_init
from cytocraft2.optimize.solver import fit_alternating


RESEARCH_METHODS = [
    "cytocraft2_full",
    "gpa_initializer_baseline",
    "no_architecture_regularization",
    "cytocraft2_2d_only",
    "reduced_multistart",
]

EFFECT_SIZES = {
    "null": 0.0,
    "weak": 0.20,
    "medium": 0.45,
    "strong": 0.80,
}


@dataclass(frozen=True)
class ResearchCondition:
    benchmark_module: str
    condition_id: str
    noise_sd: float
    missing_rate: float
    heterogeneity_sd: float
    n_cells: int
    n_genes: int
    d: int
    seed_index: int
    seed: int
    severity: str = "standard"
    translocation_effect: str = "not_applicable"
    localization_mode: str = "not_applicable"


def build_research_manifest(
    seeds_per_condition: int = 10,
    methods: Sequence[str] | None = None,
    quick: bool = False,
) -> pd.DataFrame:
    """Return the full research benchmark task manifest."""
    if seeds_per_condition < 1:
        raise ValueError("seeds_per_condition must be >= 1")
    methods = list(RESEARCH_METHODS if methods is None else methods)
    unknown = set(methods) - set(RESEARCH_METHODS)
    if unknown:
        raise ValueError(f"Unknown benchmark methods: {sorted(unknown)}")

    conditions = (
        _quick_conditions(seeds_per_condition) if quick
        else _research_conditions(seeds_per_condition)
    )
    rows = []
    task_id = 0
    for condition in conditions:
        for method in methods:
            row = asdict(condition)
            row["method"] = method
            row["task_id"] = task_id
            rows.append(row)
            task_id += 1
    columns = ["task_id", "benchmark_module", "condition_id", "method"]
    rest = [c for c in rows[0].keys() if c not in columns] if rows else []
    return pd.DataFrame(rows, columns=columns + rest)


def run_manifest_task(row: pd.Series | Dict) -> Dict:
    """Run one manifest row and return a single metrics dictionary."""
    task = dict(row)
    method = str(task["method"])
    condition = ResearchCondition(
        benchmark_module=str(task["benchmark_module"]),
        condition_id=str(task["condition_id"]),
        noise_sd=float(task["noise_sd"]),
        missing_rate=float(task["missing_rate"]),
        heterogeneity_sd=float(task["heterogeneity_sd"]),
        n_cells=int(task["n_cells"]),
        n_genes=int(task["n_genes"]),
        d=int(task["d"]),
        seed_index=int(task["seed_index"]),
        seed=int(task["seed"]),
        severity=str(task.get("severity", "standard")),
        translocation_effect=str(task.get("translocation_effect", "not_applicable")),
        localization_mode=str(task.get("localization_mode", "not_applicable")),
    )
    if condition.benchmark_module == "translocation_detection":
        metrics = _run_translocation_detection(condition, method)
    else:
        metrics = _run_reconstruction(condition, method)
    metrics.update({
        "task_id": int(task["task_id"]),
        "benchmark_module": condition.benchmark_module,
        "condition_id": condition.condition_id,
        "method": method,
        "seed_index": condition.seed_index,
        "seed": condition.seed,
        "severity": condition.severity,
        "status": "complete",
    })
    return metrics


def write_task_output(metrics: Dict, out_dir: str | Path) -> Path:
    out_dir = Path(out_dir)
    task_dir = out_dir / "tasks" / f"task_{int(metrics['task_id']):06d}"
    task_dir.mkdir(parents=True, exist_ok=True)
    path = task_dir / "metrics.csv"
    pd.DataFrame([metrics]).to_csv(path, index=False)
    return path


def aggregate_task_outputs(
    manifest: pd.DataFrame,
    out_dir: str | Path,
) -> Dict[str, pd.DataFrame | Dict]:
    """Aggregate per-task metrics and compute confidence intervals/gates."""
    out_dir = Path(out_dir)
    rows = []
    missing = []
    for _, row in manifest.iterrows():
        path = out_dir / "tasks" / f"task_{int(row['task_id']):06d}" / "metrics.csv"
        if path.exists():
            rows.append(pd.read_csv(path).iloc[0].to_dict())
        else:
            missing.append(row.to_dict())
    per_run = pd.DataFrame(rows)
    missing_df = pd.DataFrame(missing)
    summary = _summarize_per_run(per_run) if not per_run.empty else pd.DataFrame()
    gate_summary = evaluate_research_gates(summary, manifest, missing_df)
    return {
        "per_run": per_run,
        "summary": summary,
        "missing": missing_df,
        "gate_summary": gate_summary,
    }


def evaluate_research_gates(
    summary: pd.DataFrame,
    manifest: pd.DataFrame,
    missing: pd.DataFrame | None = None,
) -> Dict:
    missing_count = 0 if missing is None else int(len(missing))
    checks = []
    if summary.empty:
        return {"overall_pass": False, "missing_tasks": missing_count, "checks": [
            {"name": "summary_present", "passed": False, "detail": "No completed task metrics found."}
        ]}

    full = summary[summary["method"] == "cytocraft2_full"]
    required_modules = {"reconstruction_robustness", "scale_grid", "translocation_detection"}
    required_methods = set(RESEARCH_METHODS)
    checks.append({
        "name": "all_modules_present",
        "passed": required_modules.issubset(set(summary["benchmark_module"])),
        "detail": ",".join(sorted(set(summary["benchmark_module"]))),
    })
    checks.append({
        "name": "all_methods_present",
        "passed": required_methods.issubset(set(summary["method"])),
        "detail": ",".join(sorted(set(summary["method"]))),
    })
    seed_counts = manifest.groupby(
        ["benchmark_module", "condition_id", "method"], dropna=False
    )["seed"].nunique()
    checks.append({
        "name": "at_least_10_manifest_seeds_per_condition_method",
        "passed": bool((seed_counts >= 10).all()),
        "detail": f"minimum={int(seed_counts.min()) if len(seed_counts) else 0}",
    })
    checks.append({
        "name": "no_missing_tasks",
        "passed": missing_count == 0,
        "detail": str(missing_count),
    })

    recon = full[full["benchmark_module"].isin(["reconstruction_robustness", "scale_grid"])]
    standard = recon[recon["severity"] == "standard"]
    severe = recon[recon["severity"] == "severe"]
    checks.append(_metric_gate(
        "standard_reconstruction_accuracy",
        standard,
        corr_min=0.95,
        err_max=0.15,
        fail_max=0.05,
    ))
    checks.append(_metric_gate(
        "severe_reconstruction_accuracy",
        severe,
        corr_min=0.90,
        err_max=0.25,
        fail_max=None,
    ))

    trans = full[full["benchmark_module"] == "translocation_detection"]
    null = trans[trans["translocation_effect"] == "null"]
    medium_strong = trans[trans["translocation_effect"].isin(["medium", "strong"])]
    weak = trans[trans["translocation_effect"] == "weak"]
    null_pass = null.empty or bool((null["empirical_false_positive_rate_mean"] <= 0.08).all())
    sens_pass = medium_strong.empty or bool((medium_strong["sensitivity_mean"] >= 0.80).all())
    checks.extend([
        {
            "name": "null_translocation_false_positive_rate",
            "passed": null_pass,
            "detail": "threshold<=0.08",
        },
        {
            "name": "medium_strong_translocation_sensitivity",
            "passed": sens_pass,
            "detail": "threshold>=0.80",
        },
        {
            "name": "weak_effects_reported_with_ci",
            "passed": weak.empty or {"sensitivity_ci_low", "sensitivity_ci_high"}.issubset(weak.columns),
            "detail": "weak effects are descriptive, not pass/fail",
        },
    ])
    return {
        "overall_pass": bool(all(c["passed"] for c in checks)),
        "missing_tasks": missing_count,
        "checks": checks,
    }


def _research_conditions(seeds_per_condition: int) -> List[ResearchCondition]:
    conditions: List[ResearchCondition] = []
    for noise in [0.0, 0.01, 0.03, 0.06]:
        for missing in [0.0, 0.10, 0.30, 0.50]:
            for heterogeneity in [0.02, 0.08, 0.18]:
                severity = "severe" if missing >= 0.50 or noise >= 0.06 or heterogeneity >= 0.18 else "standard"
                condition_id = f"noise{noise:g}_missing{missing:g}_hetero{heterogeneity:g}"
                conditions.extend(_seeded_conditions(
                    "reconstruction_robustness", condition_id, noise, missing,
                    heterogeneity, 32, 64, 3, seeds_per_condition, severity,
                ))
    for n_cells in [16, 64, 256]:
        for n_genes in [32, 128, 512]:
            severity = "severe" if n_cells == 256 or n_genes == 512 else "standard"
            condition_id = f"cells{n_cells}_genes{n_genes}"
            conditions.extend(_seeded_conditions(
                "scale_grid", condition_id, 0.03, 0.30, 0.08,
                n_cells, n_genes, 3, seeds_per_condition, severity,
            ))
    for effect in ["null", "weak", "medium", "strong"]:
        for missing in [0.10, 0.30, 0.50]:
            for mode in ["unimodal", "heterogeneous", "multifocal_distributed"]:
                severity = "severe" if missing >= 0.50 else "standard"
                condition_id = f"effect{effect}_missing{missing:g}_mode{mode}"
                for cond in _seeded_conditions(
                    "translocation_detection", condition_id, 0.03, missing,
                    0.08, 48, 96, 3, seeds_per_condition, severity,
                    translocation_effect=effect, localization_mode=mode,
                ):
                    conditions.append(cond)
    return conditions


def _quick_conditions(seeds_per_condition: int) -> List[ResearchCondition]:
    return (
        _seeded_conditions("reconstruction_robustness", "quick_standard", 0.01, 0.10, 0.02, 8, 10, 3, seeds_per_condition, "standard")
        + _seeded_conditions("scale_grid", "quick_scale", 0.03, 0.20, 0.05, 8, 12, 3, seeds_per_condition, "standard")
        + _seeded_conditions(
            "translocation_detection", "quick_medium", 0.03, 0.10, 0.05, 10, 14, 3,
            seeds_per_condition, "standard", translocation_effect="medium", localization_mode="unimodal",
        )
    )


def _seeded_conditions(
    module: str,
    condition_id: str,
    noise: float,
    missing: float,
    heterogeneity: float,
    n_cells: int,
    n_genes: int,
    d: int,
    seeds_per_condition: int,
    severity: str,
    translocation_effect: str = "not_applicable",
    localization_mode: str = "not_applicable",
) -> List[ResearchCondition]:
    digest = hashlib.sha256(f"{module}:{condition_id}".encode("utf-8")).hexdigest()
    base = int(digest[:8], 16) % 100000
    return [
        ResearchCondition(
            module, condition_id, noise, missing, heterogeneity, n_cells, n_genes, d,
            seed_index=i, seed=base + 1009 * i + 17, severity=severity,
            translocation_effect=translocation_effect, localization_mode=localization_mode,
        )
        for i in range(seeds_per_condition)
    ]


def _run_reconstruction(condition: ResearchCondition, method: str) -> Dict:
    scenario = SimulationScenario(
        condition.condition_id,
        noise_sd=condition.noise_sd,
        missing_rate=condition.missing_rate,
        heterogeneity_sd=condition.heterogeneity_sd,
        n_cells=condition.n_cells,
        n_genes=condition.n_genes,
        d=2 if method == "cytocraft2_2d_only" else condition.d,
        seed=condition.seed,
    )
    data = generate_simulation(scenario)
    cfg = _method_config(method, scenario)
    init = fallback_gpa_init(
        data["Z"], data["Omega"], data["W"], data["gene_ids"], data["cell_ids"],
        stage_labels=None, n_stages=1, d=cfg.d, cfg=cfg, seed=scenario.seed,
    )
    if method == "gpa_initializer_baseline":
        S = init.S
        theta = init.theta
        translation = init.translation
        template = init.template[0]
        n_iter = 0
        loss_start = np.nan
        loss_end = np.nan
    else:
        fit = fit_alternating(
            data["Z"], data["Omega"], data["W"], stage_labels=None, cfg=cfg, init_result=init,
        )
        S = fit.S
        theta = fit.theta
        translation = fit.translation
        template = fit.template[0]
        n_iter = fit.n_iter
        loss_start = float(fit.loss_trace[0])
        loss_end = float(fit.loss_trace[-1])
    X_fit = project_batch(S, theta, translation, cfg.d)
    recon = reconstruction_error(X_fit, data["Z"], data["Omega"], data["W"])
    metrics = template_recovery_metrics(data["true_template"], template, cfg.d)
    metrics.update({
        "observed_wrmse": recon["overall_wrmse"],
        "failure": int(
            np.isnan(metrics["distance_correlation"])
            or metrics["distance_correlation"] < 0.5
            or metrics["relative_distance_error"] > 1.0
        ),
        "n_iter": n_iter,
        "loss_start": loss_start,
        "loss_end": loss_end,
        "translocation_effect": condition.translocation_effect,
        "localization_mode": condition.localization_mode,
    })
    return metrics


def _run_translocation_detection(condition: ResearchCondition, method: str) -> Dict:
    scenario = SimulationScenario(
        condition.condition_id,
        noise_sd=condition.noise_sd,
        missing_rate=condition.missing_rate,
        heterogeneity_sd=condition.heterogeneity_sd,
        n_cells=condition.n_cells,
        n_genes=condition.n_genes,
        d=2 if method == "cytocraft2_2d_only" else condition.d,
        seed=condition.seed,
    )
    data = generate_simulation(scenario)
    rng = np.random.RandomState(condition.seed + 991)
    labels = np.zeros(condition.n_cells, dtype=int)
    labels[condition.n_cells // 2:] = 1
    positives = np.arange(max(1, condition.n_genes // 10))
    effect = EFFECT_SIZES[condition.translocation_effect]
    if effect > 0:
        shift = _translocation_shift(
            len(positives), scenario.d, effect, condition.localization_mode, rng
        )
        stage1_idx = np.where(labels == 1)[0]
        data["S_true"][np.ix_(stage1_idx, positives, np.arange(scenario.d))] += shift[None, :, :]
        X = project_batch(data["S_true"], data["thetas_true"], data["translations_true"], scenario.d)
        if condition.noise_sd > 0:
            X = X + rng.normal(0.0, condition.noise_sd, size=X.shape)
        for i in range(condition.n_cells):
            data["Z"][2 * i, data["Omega"][i]] = X[i, data["Omega"][i], 0]
            data["Z"][2 * i + 1, data["Omega"][i]] = X[i, data["Omega"][i], 1]

    cfg = _method_config(method, scenario)
    init = fallback_gpa_init(
        data["Z"], data["Omega"], data["W"], data["gene_ids"], data["cell_ids"],
        stage_labels=labels, n_stages=2, d=cfg.d, cfg=cfg, seed=scenario.seed,
    )
    if method == "gpa_initializer_baseline":
        S = init.S
    else:
        fit = fit_alternating(
            data["Z"], data["Omega"], data["W"], stage_labels=labels, cfg=cfg, init_result=init,
        )
        S = fit.S

    scores = score_gene_translocation(
        S, data["gene_ids"], labels, n_perm=1000, seed=condition.seed + 23,
        exclude_control_probes=True,
    )
    detected = set(scores.loc[scores["qvalue"] < 0.05, "gene"])
    positive_genes = {data["gene_ids"][i] for i in positives}
    n_detected_pos = len(detected & positive_genes)
    n_false_pos = len(detected - positive_genes)
    n_neg = max(condition.n_genes - len(positive_genes), 1)
    sensitivity = n_detected_pos / float(len(positive_genes)) if effect > 0 else np.nan
    fpr = n_false_pos / float(n_neg)
    precision = n_detected_pos / float(max(len(detected), 1))
    return {
        "translocation_effect": condition.translocation_effect,
        "localization_mode": condition.localization_mode,
        "n_positive_genes": len(positive_genes),
        "n_detected": len(detected),
        "n_detected_positive": n_detected_pos,
        "n_false_positive": n_false_pos,
        "sensitivity": sensitivity,
        "empirical_false_positive_rate": fpr,
        "precision": precision,
        "failure": 0,
    }


def _method_config(method: str, scenario: SimulationScenario) -> Cytocraft2Config:
    d = 2 if method == "cytocraft2_2d_only" else scenario.d
    values = dict(
        d=d,
        n_iter=30,
        n_starts=3,
        sigma=1.0,
        beta=0.5,
        lambda_arch=0.1,
        gamma=0.1 if d > 2 else 0.0,
        k_far=min(8, max(1, scenario.n_genes - 1)),
        fixed_graph=True,
        lr_S=0.01,
        warmup_lambda_iters=5,
    )
    if method == "no_architecture_regularization":
        values.update(lambda_arch=0.0, gamma=0.0, k_far=0, warmup_lambda_iters=0)
    elif method == "reduced_multistart":
        values.update(n_starts=1)
    elif method == "gpa_initializer_baseline":
        values.update(n_iter=0, n_starts=3)
    elif method not in RESEARCH_METHODS:
        raise ValueError(f"Unknown benchmark method: {method}")
    return Cytocraft2Config(**values)


def _translocation_shift(
    n_positive: int,
    d: int,
    effect: float,
    mode: str,
    rng: np.random.RandomState,
) -> np.ndarray:
    if mode == "unimodal":
        direction = np.zeros(d)
        direction[0] = effect
        return np.repeat(direction[None, :], n_positive, axis=0)
    if mode == "heterogeneous":
        shift = rng.normal(0.0, effect * 0.25, size=(n_positive, d))
        shift[:, 0] += effect
        return shift
    if mode == "multifocal_distributed":
        angles = np.linspace(0, 2 * np.pi, n_positive, endpoint=False)
        shift = np.zeros((n_positive, d))
        shift[:, 0] = np.cos(angles) * effect
        shift[:, 1] = np.sin(angles) * effect
        if d > 2:
            shift[:, 2] = rng.normal(0.0, effect * 0.2, size=n_positive)
        return shift
    raise ValueError(f"Unknown localization mode: {mode}")


def _summarize_per_run(per_run: pd.DataFrame) -> pd.DataFrame:
    group_cols = [
        "benchmark_module", "condition_id", "method", "severity",
        "translocation_effect", "localization_mode",
    ]
    metric_cols = [
        c for c in [
            "distance_correlation", "relative_distance_error", "template_procrustes_rmse",
            "observed_wrmse", "failure", "sensitivity", "empirical_false_positive_rate",
            "precision",
        ]
        if c in per_run.columns
    ]
    rows = []
    for keys, grp in per_run.groupby(group_cols, dropna=False):
        row = dict(zip(group_cols, keys))
        row["n_runs"] = int(len(grp))
        row["n_seeds"] = int(grp["seed"].nunique()) if "seed" in grp else int(len(grp))
        for col in metric_cols:
            values = pd.to_numeric(grp[col], errors="coerce").dropna().to_numpy()
            if len(values) == 0:
                continue
            row[f"{col}_mean"] = float(np.mean(values))
            row[f"{col}_median"] = float(np.median(values))
            low, high = _bootstrap_ci(values)
            row[f"{col}_ci_low"] = low
            row[f"{col}_ci_high"] = high
        rows.append(row)
    return pd.DataFrame(rows).sort_values(group_cols).reset_index(drop=True)


def _bootstrap_ci(values: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    if len(values) == 1:
        return float(values[0]), float(values[0])
    return (
        float(np.quantile(values, alpha / 2.0)),
        float(np.quantile(values, 1.0 - alpha / 2.0)),
    )


def _metric_gate(name: str, df: pd.DataFrame, corr_min: float, err_max: float, fail_max: float | None) -> Dict:
    if df.empty:
        return {"name": name, "passed": True, "detail": "No conditions in this severity stratum."}
    corr = df.get("distance_correlation_median", pd.Series(dtype=float))
    err = df.get("relative_distance_error_median", pd.Series(dtype=float))
    failure = df.get("failure_mean", pd.Series(np.zeros(len(df))))
    passed = bool((corr >= corr_min).all() and (err <= err_max).all())
    if fail_max is not None:
        passed = passed and bool((failure <= fail_max).all())
    return {
        "name": name,
        "passed": passed,
        "detail": f"corr>={corr_min}, relative_error<={err_max}, failure<={fail_max}",
    }
