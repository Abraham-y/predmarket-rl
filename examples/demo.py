"""End-to-end demo.

Generates synthetic markets with a known truth and a biased market price, trains
the forecaster, evaluates every agent, and saves a reliability-curve plot. This
is the miniature proof of the thesis: a forecaster anchored to resolution beats
the market on calibration and earns positive P&L, with no gameable grader
anywhere in the loop.

Run:  python -m examples.demo
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from predmarket_env import (
    SyntheticMarketGenerator,
    RandomAgent,
    ConstantAgent,
    MarketFollowerAgent,
    LogisticForecaster,
    evaluate,
    results_table,
    metrics,
)


def main() -> None:
    gen = SyntheticMarketGenerator(n_features=8, bias_strength=0.6, seed=1)
    train = gen.generate(4000, prefix="train")
    test = gen.generate(2000, prefix="test")

    agents = [
        RandomAgent(seed=2).fit(train),
        ConstantAgent().fit(train),
        MarketFollowerAgent().fit(train),
        LogisticForecaster().fit(train),
    ]

    # Score forecasts with the proper (Brier) reward; P&L is reported alongside.
    rows = [evaluate(a, test, reward="brier") for a in agents]

    print("\nForecasting environment: agents evaluated on 2000 held-out markets")
    print("(reward anchored to resolution; lower brier/log/ece = better)\n")
    print(results_table(rows))

    market_brier = next(r["brier"] for r in rows if r["agent"] == "market")
    fc = next(r for r in rows if r["agent"] == "forecaster")
    lift = 100 * (market_brier - fc["brier"]) / market_brier
    print(
        f"\nForecaster vs market: Brier {fc['brier']:.4f} vs {market_brier:.4f} "
        f"({lift:.1f}% lower), total P&L {fc['total_pnl']:.1f} over {fc['n']} markets."
    )

    # Reliability curve: market vs trained forecaster.
    plt.figure(figsize=(6, 6))
    plt.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    for r, color in [(next(x for x in rows if x["agent"] == "market"), "tab:orange"),
                     (fc, "tab:blue")]:
        rc = metrics.reliability_curve(r["_probs"], r["_outcomes"], n_bins=10)
        plt.plot(rc["mean_pred"], rc["obs_freq"], "o-", color=color,
                 label=f"{r['agent']} (ECE={r['ece']:.3f})")
    plt.xlabel("mean predicted probability")
    plt.ylabel("observed frequency")
    plt.title("Calibration: market price vs trained forecaster")
    plt.legend(loc="upper left")
    plt.grid(alpha=0.3)
    out = os.path.join(os.path.dirname(__file__), "reliability_curve.png")
    plt.tight_layout()
    plt.savefig(out, dpi=130)
    print(f"\nSaved reliability curve to {out}")


if __name__ == "__main__":
    main()
