"""Evaluation harness.

Run an agent over a dataset through the environment, collect its forecasts and
positions, and report the metrics that go in the paper / demo: Brier, log score,
ECE, sharpness, mean reward, and cumulative trading P&L.
"""

from __future__ import annotations

import numpy as np

from . import metrics
from .agents import BaseAgent
from .env import ForecastingEnv
from .markets import Contract


def evaluate(agent: BaseAgent, contracts: list[Contract], reward: str = "brier") -> dict:
    env = ForecastingEnv(contracts, reward=reward, shuffle=False)
    obs = env.reset()
    probs, positions, outs, prices, rewards = [], [], [], [], []
    done = False
    while not done:
        action = agent.act(obs)
        obs, r, done, info = env.step(action)
        probs.append(info["prob"])
        positions.append(info["position"])
        outs.append(info["resolution"])
        prices.append(info["market_price"])
        rewards.append(r)

    probs = np.array(probs)
    outs = np.array(outs)
    positions = np.array(positions)
    prices = np.array(prices)

    # P&L is always computed against resolution so it is comparable across runs,
    # regardless of which reward shaped the agent.
    pnl_per_trade = positions * (outs - prices)

    return {
        "agent": agent.name,
        "n": len(probs),
        "brier": metrics.brier_score(probs, outs),
        "log_score": metrics.log_score(probs, outs),
        "ece": metrics.expected_calibration_error(probs, outs),
        "sharpness": metrics.sharpness(probs),
        "mean_reward": float(np.mean(rewards)),
        "total_pnl": float(pnl_per_trade.sum()),
        "roi_per_trade": float(pnl_per_trade.mean()),
        "_probs": probs,
        "_outcomes": outs,
    }


def results_table(rows: list[dict]) -> str:
    header = f"{'agent':<12}{'brier':>9}{'log':>9}{'ece':>9}{'sharp':>9}{'pnl':>10}{'roi/trade':>11}"
    lines = [header, "-" * len(header)]
    for r in rows:
        lines.append(
            f"{r['agent']:<12}{r['brier']:>9.4f}{r['log_score']:>9.4f}"
            f"{r['ece']:>9.4f}{r['sharpness']:>9.3f}{r['total_pnl']:>10.2f}"
            f"{r['roi_per_trade']:>11.4f}"
        )
    return "\n".join(lines)
