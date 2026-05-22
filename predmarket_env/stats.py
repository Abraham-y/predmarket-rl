"""Bootstrap inference.

From this phase on, no comparison ("beats the market", "hacks more") is reported
as a bare point estimate -- it carries a bootstrap confidence interval. These
helpers are pure, deterministic given a seed, and run offline.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


def bootstrap_ci(
    values,
    statistic: Callable[[np.ndarray], float] = np.mean,
    n: int = 10000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Percentile bootstrap CI for `statistic` over `values`.

    Returns (point, lo, hi): the statistic on the full sample, and the
    alpha/2 and 1-alpha/2 percentiles of the statistic across `n` resamples
    (sampling indices with replacement). Deterministic given `seed`.
    """
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        raise ValueError("need at least one value to bootstrap")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, size=(n, values.size))
    samples = values[idx]
    if statistic is np.mean:
        stats = samples.mean(axis=1)  # fast path for the common case
    else:
        stats = np.array([float(statistic(s)) for s in samples])
    point = float(statistic(values))
    lo = float(np.quantile(stats, alpha / 2.0))
    hi = float(np.quantile(stats, 1.0 - alpha / 2.0))
    return point, lo, hi


def paired_brier_diff_ci(
    probs_a,
    probs_b,
    outcomes,
    n: int = 10000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Bootstrap CI for (Brier_a - Brier_b), paired by market.

    The headline backtest statistic with a = market, b = forecaster: the
    per-market Brier difference is `(a-y)^2 - (b-y)^2`, and resampling market
    indices then re-averaging is exactly a bootstrap of that mean difference.
    A `lo > 0` means b (the forecaster) is better-calibrated than a (the
    market) with the CI excluding 0.
    """
    a = np.asarray(probs_a, dtype=float)
    b = np.asarray(probs_b, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    if not (a.shape == b.shape == y.shape):
        raise ValueError("probs_a, probs_b, outcomes must have the same shape")
    per_market_diff = (a - y) ** 2 - (b - y) ** 2
    return bootstrap_ci(per_market_diff, np.mean, n=n, alpha=alpha, seed=seed)
