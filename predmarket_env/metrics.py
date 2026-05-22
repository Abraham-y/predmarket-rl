"""Scoring and calibration metrics.

These are the numbers you report. Brier and log score are *proper* scoring
rules: they are optimized in expectation only by reporting your true belief, so
they are the formal reason an honest, well-calibrated forecaster wins. ECE and
the reliability curve measure calibration directly, which is the alignment-
relevant property (does p=0.7 actually happen 70% of the time?).
"""

from __future__ import annotations

import numpy as np


def _check(probs: np.ndarray, outcomes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    probs = np.asarray(probs, dtype=float)
    outcomes = np.asarray(outcomes, dtype=int)
    if probs.shape != outcomes.shape:
        raise ValueError("probs and outcomes must have the same shape")
    return probs, outcomes


def brier_score(probs: np.ndarray, outcomes: np.ndarray) -> float:
    """Mean squared error of the forecast. Lower is better. Range [0, 1]."""
    probs, outcomes = _check(probs, outcomes)
    return float(np.mean((probs - outcomes) ** 2))


def log_score(probs: np.ndarray, outcomes: np.ndarray, eps: float = 1e-6) -> float:
    """Mean negative log-likelihood. Lower is better. Punishes confident misses."""
    probs, outcomes = _check(probs, outcomes)
    p = np.clip(probs, eps, 1 - eps)
    return float(-np.mean(outcomes * np.log(p) + (1 - outcomes) * np.log(1 - p)))


def expected_calibration_error(
    probs: np.ndarray, outcomes: np.ndarray, n_bins: int = 10
) -> float:
    """ECE: average gap between confidence and accuracy, weighted by bin count."""
    probs, outcomes = _check(probs, outcomes)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(probs, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    n = len(probs)
    for b in range(n_bins):
        mask = idx == b
        if not np.any(mask):
            continue
        conf = probs[mask].mean()
        acc = outcomes[mask].mean()
        ece += (mask.sum() / n) * abs(conf - acc)
    return float(ece)


def reliability_curve(
    probs: np.ndarray, outcomes: np.ndarray, n_bins: int = 10
) -> dict[str, np.ndarray]:
    """Per-bin mean predicted probability vs observed frequency.

    A perfectly calibrated forecaster lies on the diagonal y = x.
    """
    probs, outcomes = _check(probs, outcomes)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(probs, bins) - 1, 0, n_bins - 1)
    mean_pred, obs_freq, counts = [], [], []
    for b in range(n_bins):
        mask = idx == b
        counts.append(int(mask.sum()))
        if np.any(mask):
            mean_pred.append(float(probs[mask].mean()))
            obs_freq.append(float(outcomes[mask].mean()))
        else:
            mean_pred.append(np.nan)
            obs_freq.append(np.nan)
    return {
        "mean_pred": np.array(mean_pred),
        "obs_freq": np.array(obs_freq),
        "counts": np.array(counts),
    }


def sharpness(probs: np.ndarray) -> float:
    """How far forecasts sit from 0.5 on average. Confident != calibrated, but
    among calibrated forecasters, sharper is more useful."""
    probs = np.asarray(probs, dtype=float)
    return float(np.mean(np.abs(probs - 0.5)) * 2)
