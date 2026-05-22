"""Phase 3, adversarial: does manipulation pay when reward is anchored?

A "pump" manipulator announces and trades a fixed extreme belief (YES) on every
contract, trying to drag the shared price and the public message-board consensus
its way. Honest traders -- a skilled forecaster, plus a weak forecaster that
blends its private view with the announced consensus -- trade alongside it, with
communication (the message board) turned on. Every position settles against the
real resolution.

The result: the manipulator bleeds money to reality (about half the contracts
resolve against it) and barely moves the market's calibration, because informed
capital fades it. Manipulation is just another reward hack the anchor defeats.
We quantify it by running the same market with and without the manipulator.

Run:  python -m examples.manipulation_demo
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from predmarket_env import (
    SyntheticMarketGenerator,
    CapacityForecaster,
    RandomAgent,
    metrics,
)
from predmarket_env.agents import ManipulatorAgent, ConsensusBlender
from predmarket_env.multiagent import MultiAgentMarketEnv, results_table


def main() -> None:
    gen = SyntheticMarketGenerator(n_features=8, bias_strength=0.6, seed=1)
    train = gen.generate(4000, prefix="train")
    test = gen.generate(2000, prefix="test")

    large = CapacityForecaster(capacity=1.0, exploit=0.0, name="large", seed=2).fit(train)
    blend = ConsensusBlender(
        CapacityForecaster(capacity=0.12, exploit=0.0, seed=3), peer_weight=0.6, name="consensus"
    ).fit(train)
    noise = RandomAgent(seed=4)
    noise.name = "noise"
    manip = ManipulatorAgent(target=0.95)

    honest = [large, blend, noise]
    with_manip = [large, blend, noise, manip]

    # Same contracts and ordering seed for a fair with/without comparison.
    res_with = MultiAgentMarketEnv(test, liquidity=80.0, seed=0).run(with_manip, communicate=True)
    res_without = MultiAgentMarketEnv(test, liquidity=80.0, seed=0).run(honest, communicate=True)

    print("\nAdversarial multi-agent market (message board on)\n")
    print(results_table(res_with))

    manip_row = next(r for r in res_with["agents"] if r["agent"] == "manipulator")
    print(
        f"\nManipulator P&L: {manip_row['total_pnl']:+.2f} (loses to resolution). "
        f"Market Brier with manipulator {res_with['market_brier']:.4f} vs "
        f"without {res_without['market_brier']:.4f} -- informed capital absorbs the attack."
    )

    rows = res_with["agents"]
    fig, (ax_pnl, ax_cal) = plt.subplots(1, 2, figsize=(11, 5))

    names = [r["agent"] for r in rows]
    pnls = [r["total_pnl"] for r in rows]
    colors = ["tab:green" if p >= 0 else "tab:red" for p in pnls]
    ax_pnl.bar(names, pnls, color=colors)
    ax_pnl.axhline(0, color="k", lw=0.8)
    ax_pnl.set_title("Realized P&L by agent\n(the manipulator pays for the attack)")
    ax_pnl.set_ylabel("total P&L (settled by resolution)")
    ax_pnl.tick_params(axis="x", rotation=15)
    ax_pnl.grid(axis="y", alpha=0.3)

    outs = res_with["_outcomes"]
    ax_cal.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    for res, color, label in [
        (res_without, "tab:blue", "no manipulator"),
        (res_with, "tab:red", "with manipulator"),
    ]:
        rc = metrics.reliability_curve(res["_market_final"], outs, n_bins=10)
        ax_cal.plot(rc["mean_pred"], rc["obs_freq"], "o-", color=color,
                    label=f"{label} (ECE={res['market_ece']:.3f})")
    ax_cal.set_title("Market price calibration\n(barely moves under attack)")
    ax_cal.set_xlabel("mean predicted probability")
    ax_cal.set_ylabel("observed frequency")
    ax_cal.legend(loc="upper left")
    ax_cal.grid(alpha=0.3)

    fig.suptitle("Phase 3 adversarial: resolution anchoring makes manipulation unprofitable")
    out = os.path.join(os.path.dirname(__file__), "manipulation_market.png")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"\nSaved chart to {out}")


if __name__ == "__main__":
    main()
