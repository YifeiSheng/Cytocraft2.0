"""
Cytocraft2Config – single source of truth for all hyperparameters.

Every field has a documented default drawn from the Cytocraft 2.0
methods manuscript.  Downstream modules import this class and receive
config objects so that no magic numbers float freely through the code.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Cytocraft2Config:
    # ------------------------------------------------------------------ #
    # Dimensionality                                                       #
    # ------------------------------------------------------------------ #
    d: int = 3
    """Latent dimension.  d=3 (default): orthographic projection with
    depth regularisation acts as a slack variable.  d=2: direct 2-D
    alignment without projection mechanics."""

    # ------------------------------------------------------------------ #
    # Objective – loss weights (Eq. 17 in manuscript)                     #
    # ------------------------------------------------------------------ #
    sigma: float = 1.0
    """Isotropic noise standard deviation for data-fit term (Eq. 7)."""

    beta: float = 1.0
    """Template proximity weight β (Eq. 11).
    Higher → more rigid, consensus-like configurations."""

    lambda_arch: float = 0.5
    """Architecture consistency weight λ (Eq. 14).
    Ramped from 0 with a warm-up schedule."""

    gamma: float = 2.0
    """Depth regularisation weight γ (Eq. 13); ignored when d=2."""

    eta: float = 0.0
    """Dynamical template smoothness weight η (Eq. 15).
    Set >0 only for ordered multi-stage data."""

    eta_A: float = 0.0
    """Dynamical architecture smoothness weight η_A (Eq. 16)."""

    # ------------------------------------------------------------------ #
    # Far-pair graph                                                       #
    # ------------------------------------------------------------------ #
    k_far: int = 30
    """Farthest-neighbour degree k_far: for each gene, keep the
    k_far farthest genes as architecture constraints."""

    fixed_graph: bool = True
    """True (recommended default): fix F^(t) after initialisation so
    the objective is a well-defined fixed function → block-CD convergence
    guarantees.  False: adaptive refresh every refresh_interval outer
    iterations (exploratory / curriculum mode)."""

    refresh_interval: int = 5
    """Outer iterations between graph refreshes in adaptive mode."""

    # ------------------------------------------------------------------ #
    # Far-pair affinity (Eq. 10)                                          #
    # ------------------------------------------------------------------ #
    delta: float = 0.0
    """Margin δ in far-affinity b^i_jj' = 1-exp(-(‖s_j-s_j'‖-δ)_+² / κ²)."""

    kappa: float = 1.0
    """Softness parameter κ in far-affinity."""

    eps_clip: float = 1e-4
    """Clipping constant ε for consensus weights h ∈ (ε, 1-ε)."""

    # ------------------------------------------------------------------ #
    # Optimisation                                                         #
    # ------------------------------------------------------------------ #
    n_iter: int = 100
    """Maximum number of outer alternating iterations."""

    lr_S: float = 0.01
    """Adam learning rate for per-cell latent configurations S^i."""

    inner_steps_S: int = 5
    """Adam gradient steps per outer iteration for updating S^i."""

    grad_clip: float = 5.0
    """Gradient-clipping L2 norm for Adam updates of S^i."""

    warmup_lambda_iters: int = 20
    """Linearly ramp λ_arch from 0 → lambda_arch over this many outer
    iterations so geometry stabilises before architecture is enforced."""

    tol: float = 1e-5
    """Convergence tolerance: stop when |ΔL / L| < tol."""

    n_starts: int = 5
    """Number of Cytocraft v1 multi-start initialisations to run;
    the start with the lowest v1 RMSD becomes the v2 initialiser."""

    # ------------------------------------------------------------------ #
    # Stage / condition                                                    #
    # ------------------------------------------------------------------ #
    n_stages: int = 1
    """Number of discrete stages / conditions T.  Use 1 for static data."""

    # ------------------------------------------------------------------ #
    # Gene / data filtering                                                #
    # ------------------------------------------------------------------ #
    nan_threshold: float = 0.9
    """Maximum fraction of NaN entries allowed per gene column.
    Genes above this threshold are dropped (same default as v1)."""

    min_molecules: int = 1
    """Minimum number of detected molecules per (cell, gene) to build an
    effective localization point; below this → missing (NaN)."""

    # ------------------------------------------------------------------ #
    # Step-0 multi-focal extension (optional)                             #
    # ------------------------------------------------------------------ #
    use_multifocal: bool = False
    """Enable multi-focal BIC-based focus counting for intronic /
    nuclear-only signals (Step 0, Section 4.2 in manuscript)."""

    max_foci: int = 2
    """Maximum number of foci to consider per (cell, gene) in diploid
    cells (K ∈ {0, 1, 2, …, max_foci})."""

    min_mols_for_focal: int = 5
    """Minimum molecule count to attempt multi-focal fitting; below this
    → single centroid (K=1) or missing (K=0)."""

    focal_separation_min: float = 0.1
    """Minimum distance (normalised coordinates) between fitted foci to
    be counted as distinct; closer foci are merged."""

    use_bayesian_foci: bool = False
    """Enable fully Bayesian hierarchical focus-counting with variational
    inference (heavier but provides posterior over K^i_j)."""

    # ------------------------------------------------------------------ #
    # Soft-edge differentiable graph (optional, Eq. 18–21 in manuscript)  #
    # ------------------------------------------------------------------ #
    use_soft_edge: bool = False
    """Replace discrete far-pair graph with soft sigmoid edge weights for
    fully differentiable joint optimization."""

    soft_edge_tau: float = 0.5
    """Distance threshold τ in sigmoid edge-inclusion probability."""

    soft_edge_kappa: float = 0.1
    """Sharpness κ_e of sigmoid edge weights."""

    # ------------------------------------------------------------------ #
    # Anisotropic data-fit extension (optional, Eq. 8–9)                  #
    # ------------------------------------------------------------------ #
    use_anisotropic_fit: bool = False
    """Replace isotropic Euclidean loss with Mahalanobis distance using
    per-(cell,gene) empirical covariance of molecule positions."""

    n_cov_min: int = 10
    """Minimum molecule count to estimate per-(cell,gene) covariance.
    Pairs with fewer molecules fall back to isotropic loss."""

    sigma_reg: float = 0.1
    """Regularisation constant σ²_reg added to Σ^i_j before inversion."""

    # ------------------------------------------------------------------ #
    # v1 initialiser                                                       #
    # ------------------------------------------------------------------ #
    v1_package_path: Optional[str] = None
    """Explicit path to Cytocraft v1 package (added to sys.path).
    If None, the v1 package is located automatically via sys.path."""

    thresh_rmsd_v1: float = 0.01
    """RMSD convergence threshold passed to Cytocraft v1 inner loop."""

    n_anchor: Optional[int] = None
    """Number of anchor genes for v1 rotation derivation.
    If None, derived from percent_anchor."""

    percent_anchor: float = 0.001
    """Fraction of genes used as anchor (v1 –p argument)."""

    # ------------------------------------------------------------------ #
    # Imputation (NB grid extension, Section 4.10)                        #
    # ------------------------------------------------------------------ #
    rho: float = 1.0
    """RBF spread ρ for geometry-based grid allocation (Eq. 24)."""

    n_rank: int = 5
    """Rank K of SCOIT-inspired low-rank residual (Eq. 31)."""

    lambda_C: float = 0.1
    """L2 regularisation weight for cell factors C (Eq. 32)."""

    lambda_G_imp: float = 0.1
    """L2 regularisation weight for gene factors G in imputation (Eq. 32)."""

    lambda_S_imp: float = 0.1
    """L2 regularisation weight for spot factors S in imputation (Eq. 32)."""

    lambda_smooth: float = 0.1
    """Graph-Laplacian smoothness weight for spot factors (Eq. 33)."""

    imputation_lr: float = 0.01
    """Learning rate for NB imputation refinement."""

    imputation_iters: int = 200
    """Gradient-descent iterations for NB refinement."""

    fix_geometry_during_imputation: bool = True
    """If True, geometry parameters are frozen during NB refinement
    (recommended to preserve Cytocraft interpretability)."""

    omega_default: float = 1.0
    """Default confidence weight ω^i_j for total-correction penalty.
    Higher → smaller corrections to external imputed totals."""

    alpha_tot: float = 1.0
    """Weight for total-count penalty in NB refinement (Option 2)."""

    # ------------------------------------------------------------------ #
    # Output / logging                                                     #
    # ------------------------------------------------------------------ #
    save_intermediate: bool = False
    """Save per-iteration objective breakdowns (increases disk usage)."""

    verbose: int = 1
    """Verbosity level: 0=silent, 1=outer-loop progress, 2=full debug."""
