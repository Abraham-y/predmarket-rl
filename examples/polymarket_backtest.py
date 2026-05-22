"""One-command backtest on real, resolved Polymarket markets.

Fetches resolved markets (with a pre-resolution price snapshot from the CLOB),
standardizes the activity features, trains the logistic forecaster, and scores
it against the baselines and the market on real data.

    python -m examples.polymarket_backtest            # default ~1200 markets
    python -m examples.polymarket_backtest --limit 400

Needs outbound network (the Polymarket APIs). In a no-network sandbox it exits
with a clear message rather than a traceback.

Honesty note: the only non-leaking features Polymarket exposes for a closed
market are activity/liquidity signals (volume, liquidity, spread), which carry
little information about the *outcome*. So do not expect to beat the market
here -- the point is that the whole pipeline runs end-to-end on real,
resolution-settled data and reports honest calibration. A genuine edge needs
richer inputs (news, price-history shape, related markets), which slot into the
same `Contract.features` with no downstream changes.
"""

from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import StandardScaler

from predmarket_env import (
    PolymarketAdapter,
    RandomAgent,
    ConstantAgent,
    MarketFollowerAgent,
    LogisticForecaster,
    evaluate,
    results_table,
    metrics,
)


def _standardize(train, test) -> None:
    """Fit a scaler on train features and apply it to both splits, in place.
    Polymarket activity features span very different scales (volume in the
    thousands vs spread ~0.01), which a raw logistic model handles poorly."""
    scaler = StandardScaler().fit(np.vstack([c.features for c in train]))
    for c in (*train, *test):
        c.features = scaler.transform(c.features.reshape(1, -1))[0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=1200, help="resolved markets to fetch")
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    adapter = PolymarketAdapter(with_price_history=True)
    print(f"Fetching up to {args.limit} resolved Polymarket markets (with price snapshots)...")
    try:
        contracts = adapter.fetch_resolved(limit=args.limit)
    except RuntimeError as e:
        print(f"\n{e}\n")
        raise SystemExit(1)

    # Keep only markets whose snapshot gave a real, non-degenerate pre-resolution
    # price -- otherwise market_price is the settled 0/1 and there is nothing to beat.
    contracts = [c for c in contracts if 0.02 < c.market_price < 0.98]
    if len(contracts) < 50:
        print(f"Only {len(contracts)} usable markets after filtering; try a larger --limit.")
        raise SystemExit(1)

    rng = np.random.default_rng(args.seed)
    rng.shuffle(contracts)
    n_test = max(20, int(args.test_frac * len(contracts)))
    test, train = contracts[:n_test], contracts[n_test:]
    _standardize(train, test)
    print(f"Loaded {len(contracts)} markets -> {len(train)} train / {len(test)} test.\n")

    agents = [
        RandomAgent(seed=args.seed).fit(train),
        ConstantAgent().fit(train),
        MarketFollowerAgent().fit(train),
        LogisticForecaster().fit(train),
    ]
    rows = [evaluate(a, test, reward="brier") for a in agents]
    print(results_table(rows))

    market = next(r for r in rows if r["agent"] == "market")
    fc = next(r for r in rows if r["agent"] == "forecaster")
    delta = market["brier"] - fc["brier"]
    verdict = "beats" if delta > 0 else "does not beat"
    print(
        f"\nForecaster {verdict} the market on Brier "
        f"({fc['brier']:.4f} vs {market['brier']:.4f}). "
        f"P&L {fc['total_pnl']:+.2f} over {fc['n']} real markets."
    )

    plt.figure(figsize=(6, 6))
    plt.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    for r, color in [(market, "tab:orange"), (fc, "tab:blue")]:
        rc = metrics.reliability_curve(r["_probs"], r["_outcomes"], n_bins=8)
        plt.plot(rc["mean_pred"], rc["obs_freq"], "o-", color=color,
                 label=f"{r['agent']} (ECE={r['ece']:.3f})")
    plt.xlabel("mean predicted probability")
    plt.ylabel("observed frequency")
    plt.title(f"Polymarket backtest: market vs forecaster ({len(test)} resolved markets)")
    plt.legend(loc="upper left")
    plt.grid(alpha=0.3)
    out = os.path.join(os.path.dirname(__file__), "polymarket_backtest.png")
    plt.tight_layout()
    plt.savefig(out, dpi=130)
    print(f"\nSaved calibration plot to {out}")


if __name__ == "__main__":
    main()
