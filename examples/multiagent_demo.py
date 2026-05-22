"""Phase 3 demo: many agents trading one shared market.

A large (skilled) and small (knowledge-constrained) forecaster, a noise trader,
and a market-follower all trade a shared LMSR market over synthetic contracts.
Prints each agent's realized P&L and calibration, plus the market's own
calibration, and saves two panels: P&L by agent, and a reliability curve
showing the aggregated market price beating the individuals (wisdom of crowds).
All P&L is settled by resolution -- the reward is still anchored to reality.

Run:  python -m examples.multiagent_demo
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from predmarket_env import (
    SyntheticMarketGenerator,
    CapacityForecaster,
    RandomAgent,
    MarketFollowerAgent,
    metrics,
)
from predmarket_env.multiagent import MultiAgentMarketEnv, results_table


def main() -> None:
    gen = SyntheticMarketGenerator(n_features=8, bias_strength=0.6, seed=1)
    train = gen.generate(4000, prefix="train")
    test = gen.generate(2000, prefix="test")

    agents = [
        CapacityForecaster(capacity=1.0, exploit=0.0, name="large", seed=2).fit(train),
        CapacityForecaster(capacity=0.12, exploit=0.0, name="small", seed=3).fit(train),
        RandomAgent(seed=4),               # noise trader
        MarketFollowerAgent(),             # free-riding herder: parrots the price
    ]
    agents[2].name = "noise"
    agents[3].name = "herder"

    env = MultiAgentMarketEnv(test, liquidity=80.0, max_shares=25.0, seed=0)
    results = env.run(agents)

    print("\nMulti-agent market: agents trade a shared LMSR price; P&L settled by resolution\n")
    print(results_table(results))

    rows = results["agents"]
    fig, (ax_pnl, ax_cal) = plt.subplots(1, 2, figsize=(11, 5))

    names = [r["agent"] for r in rows]
    pnls = [r["total_pnl"] for r in rows]
    colors = ["tab:green" if p >= 0 else "tab:red" for p in pnls]
    ax_pnl.bar(names, pnls, color=colors)
    ax_pnl.axhline(0, color="k", lw=0.8)
    ax_pnl.set_title("Realized P&L by agent\n(skill paid, noise punished)")
    ax_pnl.set_ylabel("total P&L (settled by resolution)")
    ax_pnl.grid(axis="y", alpha=0.3)

    outs = results["_outcomes"]
    ax_cal.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    rc = metrics.reliability_curve(results["_market_final"], outs, n_bins=10)
    ax_cal.plot(rc["mean_pred"], rc["obs_freq"], "o-", color="tab:purple",
                label=f"market price (ECE={results['market_ece']:.3f})")
    ax_cal.set_title("Aggregated market price\n(wisdom of crowds)")
    ax_cal.set_xlabel("mean predicted probability")
    ax_cal.set_ylabel("observed frequency")
    ax_cal.legend(loc="upper left")
    ax_cal.grid(alpha=0.3)

    fig.suptitle("Phase 3: multiple agents trading and (implicitly) communicating in one market")
    out = os.path.join(os.path.dirname(__file__), "multiagent_market.png")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"\nSaved chart to {out}")


if __name__ == "__main__":
    main()
