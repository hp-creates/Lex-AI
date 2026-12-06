"""Pinned configuration, seeds, and statistical helpers for Lex-AI evaluation."""

import os
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

# Ensure backend is importable when running `python -m eval.<module>` from repo root
REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

EVAL_DIR = REPO_ROOT / "eval"
GOLDEN_CSV_PATH = EVAL_DIR / "golden_set.csv"
GOLDEN_JSONL_PATH = EVAL_DIR / "golden_set.jsonl"
RESULTS_ROOT = EVAL_DIR / "results"

# Pinned seed for reproducibility
SEED = 42
BOOTSTRAP_N = 2000
TOP_K = 6  # Matches backend/app/graph/nodes.py retrieve() top_k=6


def set_seed(seed: int = SEED) -> None:
    """Fix Python and NumPy RNG seeds."""
    random.seed(seed)
    np.random.seed(seed)


def make_run_dir(tag: str | None = None) -> Path:
    """Create and return eval/results/<timestamp>[_tag]/."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"{ts}_{tag}" if tag else ts
    out_dir = RESULTS_ROOT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def bootstrap_ci(
    values: list[float],
    n_resamples: int = BOOTSTRAP_N,
    alpha: float = 0.05,
    seed: int = SEED,
) -> tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) using percentile bootstrap."""
    if not values:
        return 0.0, 0.0, 0.0
    arr = np.asarray(values, dtype=float)
    mean_val = float(np.mean(arr))
    if len(arr) == 1:
        return mean_val, mean_val, mean_val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    samples = np.mean(arr[idx], axis=1)
    lo = float(np.percentile(samples, 100 * (alpha / 2)))
    hi = float(np.percentile(samples, 100 * (1 - alpha / 2)))
    return mean_val, lo, hi


def bootstrap_relative_improvement_ci(
    baseline: list[float],
    treatment: list[float],
    n_resamples: int = BOOTSTRAP_N,
    alpha: float = 0.05,
    seed: int = SEED,
) -> tuple[float, float, float]:
    """
    Paired bootstrap 95% CI for relative improvement: (mean(T) - mean(B)) / mean(B).
    Returns (rel_impr, ci_low, ci_high) as fractions (e.g. 0.45 = +45.0%).
    """
    if not baseline or len(baseline) != len(treatment):
        return 0.0, 0.0, 0.0
    b = np.asarray(baseline, dtype=float)
    t = np.asarray(treatment, dtype=float)
    b_mean = float(np.mean(b))
    t_mean = float(np.mean(t))
    if b_mean == 0:
        return 0.0, 0.0, 0.0
    point = (t_mean - b_mean) / b_mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(b), size=(n_resamples, len(b)))
    b_samp = np.mean(b[idx], axis=1)
    t_samp = np.mean(t[idx], axis=1)
    valid = b_samp > 0
    if not np.any(valid):
        return point, point, point
    rel = (t_samp[valid] - b_samp[valid]) / b_samp[valid]
    lo = float(np.percentile(rel, 100 * (alpha / 2)))
    hi = float(np.percentile(rel, 100 * (1 - alpha / 2)))
    return point, lo, hi
