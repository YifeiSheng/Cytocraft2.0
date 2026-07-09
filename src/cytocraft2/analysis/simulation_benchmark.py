"""
Reproducible simulation benchmarks for Cytocraft 2.0.

The benchmark mirrors the Cytocraft 1.0 validation idea: generate synthetic
subcellular localization data from a known gene configuration, run the normal
Cytocraft 2.0 initialization and alternating solver, and report reconstruction
accuracy against the known template.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd

from cytocraft2.config import Cytocraft2Config
from cytocraft2.diagnostics.metrics import reconstruction_error
from cytocraft2.geometry.projection import project_batch, project_template
from cytocraft2.init.v1_adapter import fallback_gpa_init
from cytocraft2.optimize.solver import fit_alternating


@dataclass(frozen=True)
class SimulationScenario:
    name: str
    noise_sd: float = 0.0
    missing_rate: float = 0.0
    heterogeneity_sd: float = 0.05
    n_cells: int = 16
    n_genes: int = 24
    d: int = 3
    seed: int = 0


def default_scenarios() -> List[SimulationScenario]:
    return [
        SimulationScenario("clean", noise_sd=0.0, missing_rate=0.0, heterogeneity_sd=0.02, seed=1),
        SimulationScenario("low_noise", noise_sd=0.03, missing_rate=0.1, heterogeneity_sd=0.05, seed=2),
        SimulationScenario("high_missing", noise_sd=0.03, missing_rate=0.35, heterogeneity_sd=0.05, seed=3),
        SimulationScenario("heterogeneous", noise_sd=0.03, missing_rate=0.1, heterogeneity_sd=0.18, seed=4),
    ]


def generate_simulation(scenario: SimulationScenario) -> Dict:
    rng = np.random.RandomState(scenario.seed)
    N, M, d = scenario.n_cells, scenario.n_genes, scenario.d

    true_template = _random_walk_template(M, d, rng)
    S_true = true_template[None, :, :] + rng.normal(
        0.0, scenario.heterogeneity_sd, size=(N, M, d)
    )
    thetas = rng.uniform(-np.pi, np.pi, size=N)
    translations = rng.normal(0.0, 0.2, size=(N, d))
    X = project_batch(S_true, thetas, translations, d)
    if scenario.noise_sd > 0:
        X = X + rng.normal(0.0, scenario.noise_sd, size=X.shape)

    Omega = rng.rand(N, M) >= scenario.missing_rate
    _ensure_min_observed(Omega)
    W = Omega.astype(float)

    Z = np.full((2 * N, M), np.nan)
    for i in range(N):
        Z[2 * i, Omega[i]] = X[i, Omega[i], 0]
        Z[2 * i + 1, Omega[i]] = X[i, Omega[i], 1]

    gene_ids = [f"gene{j:03d}" for j in range(M)]
    cell_ids = [f"cell{i:03d}" for i in range(N)]

    return {
        "Z": Z,
        "Omega": Omega,
        "W": W,
        "gene_ids": gene_ids,
        "cell_ids": cell_ids,
        "true_template": true_template,
        "S_true": S_true,
        "thetas_true": thetas,
        "translations_true": translations,
    }


def run_simulation_scenario(
    scenario: SimulationScenario,
    cfg_overrides: Dict | None = None,
) -> Dict:
    data = generate_simulation(scenario)
    cfg_values = dict(
        d=scenario.d,
        n_iter=30,
        n_starts=3,
        sigma=1.0,
        beta=0.5,
        lambda_arch=0.1,
        gamma=0.1,
        k_far=min(8, max(1, scenario.n_genes - 1)),
        fixed_graph=True,
        lr_S=0.01,
        warmup_lambda_iters=5,
    )
    if cfg_overrides:
        cfg_values.update(cfg_overrides)
    cfg = Cytocraft2Config(**cfg_values)

    init = fallback_gpa_init(
        data["Z"], data["Omega"], data["W"],
        data["gene_ids"], data["cell_ids"],
        stage_labels=None, n_stages=1, d=scenario.d, cfg=cfg,
        seed=scenario.seed,
    )
    fit = fit_alternating(
        data["Z"], data["Omega"], data["W"],
        stage_labels=None, cfg=cfg, init_result=init,
    )
    X_fit = project_batch(fit.S, fit.theta, fit.translation, cfg.d)
    recon = reconstruction_error(X_fit, data["Z"], data["Omega"], data["W"])
    template_metrics = template_recovery_metrics(data["true_template"], fit.template[0], cfg.d)

    return {
        **asdict(scenario),
        **template_metrics,
        "observed_wrmse": recon["overall_wrmse"],
        "loss_start": float(fit.loss_trace[0]),
        "loss_end": float(fit.loss_trace[-1]),
        "n_iter": fit.n_iter,
        "init_source": init.meta.get("source", "unknown"),
        "init_rmsd": float(init.rmsd_v1),
    }


def run_benchmark(
    scenarios: Iterable[SimulationScenario] | None = None,
    cfg_overrides: Dict | None = None,
) -> pd.DataFrame:
    scenarios = list(default_scenarios() if scenarios is None else scenarios)
    rows = [run_simulation_scenario(s, cfg_overrides=cfg_overrides) for s in scenarios]
    return pd.DataFrame(rows)


def template_recovery_metrics(true_template: np.ndarray, inferred_template: np.ndarray, d: int) -> Dict[str, float]:
    true_2d = project_template(true_template, d)
    inferred_2d = project_template(inferred_template, d)
    aligned = _procrustes_align(inferred_2d, true_2d)
    rmse = float(np.sqrt(((aligned - true_2d) ** 2).sum(axis=1).mean()))
    true_dist = _pairwise_distances(true_2d)
    inferred_dist = _pairwise_distances(inferred_2d)
    mask = np.triu(np.ones_like(true_dist, dtype=bool), k=1)
    dist_corr = _safe_corr(true_dist[mask], inferred_dist[mask])
    rel_dist_error = float(
        np.linalg.norm(inferred_dist[mask] - true_dist[mask])
        / max(np.linalg.norm(true_dist[mask]), 1e-12)
    )
    return {
        "template_procrustes_rmse": rmse,
        "distance_correlation": dist_corr,
        "relative_distance_error": rel_dist_error,
    }


def _random_walk_template(n_genes: int, d: int, rng: np.random.RandomState) -> np.ndarray:
    steps = rng.normal(0.0, 1.0, size=(n_genes, d))
    template = np.cumsum(steps, axis=0)
    template -= template.mean(axis=0, keepdims=True)
    scale = np.sqrt((template[:, :2] ** 2).sum(axis=1).mean())
    return template / max(scale, 1e-12)


def _ensure_min_observed(Omega: np.ndarray) -> None:
    # Guarantee each cell and gene has at least one observed localization.
    Omega[:, 0] = True
    Omega[0, :] = True


def _pairwise_distances(X: np.ndarray) -> np.ndarray:
    diff = X[:, None, :] - X[None, :, :]
    return np.sqrt((diff ** 2).sum(axis=-1))


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _procrustes_align(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    src = source - source.mean(axis=0, keepdims=True)
    tgt = target - target.mean(axis=0, keepdims=True)
    norm_src = np.linalg.norm(src)
    norm_tgt = np.linalg.norm(tgt)
    if norm_src == 0 or norm_tgt == 0:
        return np.zeros_like(target)
    src_scaled = src / norm_src
    tgt_scaled = tgt / norm_tgt
    U, _, Vt = np.linalg.svd(src_scaled.T @ tgt_scaled)
    R = U @ Vt
    aligned = src_scaled @ R
    return aligned * norm_tgt + target.mean(axis=0, keepdims=True)
