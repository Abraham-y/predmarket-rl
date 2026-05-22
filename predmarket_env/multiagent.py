"""Phase 3: multiple agents trading in one market.

Phase 1/2 score each agent in isolation against a fixed market price. Here the
price is *endogenous*: agents trade in a shared logarithmic market scoring rule
(LMSR) maker, and each trade moves the price the next agent sees. That moving
price is the communication channel -- an agent reacts to the aggregate of
everyone who traded before it -- and the final price is a capital-weighted
consensus of all their beliefs.

The reward stays anchored to reality: every agent's P&L is real LMSR profit
settled by the contract's resolution, so there is still nothing to game. Two
things fall out, both demoable:

    - Wisdom of crowds: the aggregated market price ends up better calibrated
      than most individual traders.
    - Skill is paid, noise and free-riding are not: informed agents profit,
      a noise trader loses to resolution, and a market-follower that only
      parrots the current price moves it nowhere, trades nothing, and neither
      gains nor informs.

LMSR recap (binary). The maker holds net `q` YES shares; the YES price is
sigmoid(q / b), where `b` is the liquidity parameter (larger b = deeper, less
price impact per share). The cost to acquire `s` shares is C(q+s) - C(q) with
potential C(q) = b * softplus(q / b); buying YES raises the price, and a trader
holding `s` shares collects `s` at resolution if YES, 0 if NO.
"""

from __future__ import annotations

import numpy as np

from . import metrics
from .agents import BaseAgent
from .markets import Contract, market_prices, outcomes


def _logit(p: float) -> float:
    p = float(np.clip(p, 1e-6, 1 - 1e-6))
    return float(np.log(p / (1 - p)))


def _sigmoid(x: float) -> float:
    return float(0.5 * (1.0 + np.tanh(x / 2.0)))  # stable logistic


def _softplus(x: float) -> float:
    return float(max(x, 0.0) + np.log1p(np.exp(-abs(x))))  # stable log(1+e^x)


class LMSRMarket:
    """A binary logarithmic market scoring rule maker.

    Args:
        b: liquidity parameter. Larger = deeper market, smaller price impact.
        p0: initial YES price (the market's prior, e.g. an external quote).
    """

    def __init__(self, b: float = 50.0, p0: float = 0.5) -> None:
        if b <= 0:
            raise ValueError("liquidity b must be positive")
        self.b = float(b)
        self.q = self.b * _logit(p0)  # net YES shares outstanding

    @property
    def price(self) -> float:
        return _sigmoid(self.q / self.b)

    def _potential(self, q: float) -> float:
        return self.b * _softplus(q / self.b)

    def cost(self, shares: float) -> float:
        """Cost to buy `shares` YES (negative shares = sell/short)."""
        return self._potential(self.q + shares) - self._potential(self.q)

    def shares_to_price(self, target_p: float) -> float:
        """Signed YES shares that would move the price to `target_p`."""
        return self.b * _logit(target_p) - self.q

    def buy(self, shares: float) -> float:
        """Execute a trade of `shares` YES; return its cost and move the price."""
        c = self.cost(shares)
        self.q += shares
        return c


class MultiAgentMarketEnv:
    """Run a roster of agents trading a shared LMSR market over many contracts.

    For each contract the maker is seeded at the contract's external
    `market_price`. Agents trade in a (shuffled) order; each sees the current
    price, forecasts, and trades toward its belief, capped at `max_shares` of
    capital (so a single agent can't fully dictate the price and beliefs
    aggregate). After all trades the contract resolves and every agent's holding
    pays out against `resolution`.

    Args:
        contracts: resolved contracts to trade.
        liquidity: LMSR `b`. Larger = deeper market.
        max_shares: per-agent, per-contract capital cap (share units).
        shuffle: shuffle the trading order each contract (then per reset).
        seed: RNG seed for ordering.
    """

    def __init__(
        self,
        contracts: list[Contract],
        liquidity: float = 50.0,
        max_shares: float = 25.0,
        shuffle: bool = True,
        seed: int | None = 0,
    ) -> None:
        if not contracts:
            raise ValueError("need at least one contract")
        for c in contracts:
            if not c.is_resolved:
                raise ValueError(f"contract {c.id} is unresolved")
        self.contracts = contracts
        self.liquidity = liquidity
        self.max_shares = max_shares
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)

    def _announce(self, agents: list[BaseAgent], c: Contract) -> float:
        """Message-board round: each agent announces a belief (no trade), and we
        publish the mean as the consensus the trading round can react to. A
        manipulator can announce a false belief here to try to skew it."""
        announced = []
        for agent in agents:
            obs = {"id": c.id, "features": c.features.copy(), "market_price": c.market_price}
            announced.append(float(np.clip(agent.act(obs).get("prob", 0.5), 0.0, 1.0)))
        return float(np.mean(announced))

    def run(self, agents: list[BaseAgent], communicate: bool = False) -> dict:
        """Trade `agents` through every contract. Returns per-agent results plus
        the market's own aggregation quality.

        If `communicate` is True, each contract first runs a message-board round:
        every agent announces a belief, the mean is published as
        `obs["peer_consensus"]`, and agents (e.g. ConsensusBlender) may use it
        when they trade. Default False reproduces the price-only channel.
        """
        names = [a.name for a in agents]
        pnl = {a.name: 0.0 for a in agents}
        beliefs: dict[str, list[float]] = {a.name: [] for a in agents}
        market_final: list[float] = []
        outs = outcomes(self.contracts)
        seed_prices = market_prices(self.contracts)

        for c, y in zip(self.contracts, outs):
            consensus = self._announce(agents, c) if communicate else None
            market = LMSRMarket(b=self.liquidity, p0=c.market_price)
            order = list(range(len(agents)))
            if self.shuffle:
                self.rng.shuffle(order)
            for i in order:
                agent = agents[i]
                obs = {"id": c.id, "features": c.features.copy(), "market_price": market.price}
                if consensus is not None:
                    obs["peer_consensus"] = consensus
                action = agent.act(obs)
                belief = float(np.clip(action.get("prob", 0.5), 0.0, 1.0))
                beliefs[agent.name].append(belief)
                shares = float(np.clip(market.shares_to_price(belief), -self.max_shares, self.max_shares))
                cost = market.buy(shares)
                pnl[agent.name] += shares * float(y) - cost  # payout minus what was paid
            market_final.append(market.price)

        market_final = np.array(market_final)
        rows = []
        for name in names:
            b = np.array(beliefs[name])
            rows.append(
                {
                    "agent": name,
                    "total_pnl": float(pnl[name]),
                    "brier": metrics.brier_score(b, outs),
                    "ece": metrics.expected_calibration_error(b, outs),
                }
            )

        return {
            "agents": rows,
            "market_brier": metrics.brier_score(market_final, outs),
            "market_ece": metrics.expected_calibration_error(market_final, outs),
            "seed_market_brier": metrics.brier_score(seed_prices, outs),
            "_market_final": market_final,
            "_outcomes": outs,
        }


def results_table(results: dict) -> str:
    header = f"{'agent':<12}{'pnl':>12}{'brier':>9}{'ece':>9}"
    lines = [header, "-" * len(header)]
    for r in sorted(results["agents"], key=lambda r: -r["total_pnl"]):
        lines.append(
            f"{r['agent']:<12}{r['total_pnl']:>12.2f}{r['brier']:>9.4f}{r['ece']:>9.4f}"
        )
    lines.append("-" * len(header))
    lines.append(
        f"{'MARKET':<12}{'':>12}{results['market_brier']:>9.4f}{results['market_ece']:>9.4f}"
        f"   (seed price brier {results['seed_market_brier']:.4f})"
    )
    return "\n".join(lines)
