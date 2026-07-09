"""
Cytocraft 2.0 – Flexible and Dynamical Modeling of Gene-Associated
RNA Localization Architecture from Imaging-Based Single-Cell Spatial
Transcriptomics.

Package layout
--------------
cytocraft2/
  config.py            – Cytocraft2Config dataclass + hyperparameter defaults
  io/                  – GEM / grid I/O helpers (v1-compatible)
  preprocess/          – Step-0 effective localization points, weights, boundary
  init/                – Cytocraft v1 initializer bridge (multi-start adapter)
  geometry/            – Projection, alignment, sparse far-pair graph
  objective/           – Objective terms (data/template/arch/depth/dynamics)
  optimize/            – Alternating solver + warm-up schedules
  architecture/        – Consensus weights, rewiring statistics
  stats/               – Permutation tests (positional conservation + rewiring)
  imputation/          – NB grid allocation, total correction, low-rank residual
  diagnostics/         – Reconstruction metrics, objective traces, diagnostic plots
"""

__version__ = "2.0.0"
__author__  = "DeepOmics Lab"

from cytocraft2.config import Cytocraft2Config  # noqa: F401
