"""Train/test splitting that respects time.

A random split leaks the future into training: you would train on markets that
closed *after* the ones you test on. For a forecasting backtest that is
disqualifying. `temporal_split` orders by close time and tests on the latest
slice, so every test market closes at or after every training market.
"""

from __future__ import annotations

from .markets import Contract


def temporal_split(
    contracts: list[Contract],
    test_frac: float,
    time_key: str = "close_time",
) -> tuple[list[Contract], list[Contract]]:
    """Split by close time: train = earliest (1 - test_frac), test = latest test_frac.

    Requires `time_key` (unix seconds) in each contract's metadata; the
    PolymarketAdapter populates `close_time`. Raises if any is missing.
    """
    if not 0.0 < test_frac < 1.0:
        raise ValueError("test_frac must be in (0, 1)")
    keyed = []
    for c in contracts:
        t = c.metadata.get(time_key)
        if t is None:
            raise ValueError(f"contract {c.id} has no metadata['{time_key}'] for a temporal split")
        keyed.append((float(t), c))
    keyed.sort(key=lambda kv: kv[0])
    ordered = [c for _, c in keyed]
    n = len(ordered)
    n_test = max(1, int(round(test_frac * n)))
    if n_test >= n:
        raise ValueError("test_frac too large: no training markets left")
    return ordered[: n - n_test], ordered[n - n_test :]
