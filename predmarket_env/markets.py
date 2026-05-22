"""Core data model for the prediction-market RL environment.

A Contract is one binary event that will resolve YES (1) or NO (0). It is the
atomic unit the agent forecasts over. The same object is produced by the
synthetic generator (offline) and by the live adapters (Kalshi / Polymarket),
so nothing downstream needs to change when you swap data sources.

Design note on the central thesis: the reward signal is anchored to
`resolution`, which for a real market is decided by reality, not by an LLM
judge or a rubric. That is what makes this environment resistant to reward
hacking: a model cannot talk its way into a better score, it can only forecast
the world more accurately.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class Contract:
    """A single binary prediction-market contract.

    Attributes:
        id: Stable identifier for the contract.
        features: Numeric feature vector the agent observes. For a live market
            this would encode price history, volume, order-book depth, related
            market prices, encoded news, and so on.
        market_price: The market-implied probability of YES, in [0, 1]. This is
            the price the agent trades against. It is observable.
        resolution: The realized outcome, 1 for YES and 0 for NO. None until the
            event resolves. This is the ground-truth reward anchor.
        true_prob: The latent true probability. Known only for synthetic data,
            where it lets us check calibration exactly. Always None for live
            markets, and never shown to the agent.
        context: Optional free text (the question, news, etc.) for a future
            LLM forecasting agent. Unused by the numeric baselines.
        metadata: Anything else worth carrying along (close time, category...).
    """

    id: str
    features: np.ndarray
    market_price: float
    resolution: Optional[int] = None
    true_prob: Optional[float] = None
    context: Optional[str] = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.features = np.asarray(self.features, dtype=float)
        self.market_price = float(np.clip(self.market_price, 1e-6, 1 - 1e-6))
        if self.resolution is not None:
            self.resolution = int(self.resolution)
            if self.resolution not in (0, 1):
                raise ValueError("resolution must be 0 or 1")

    @property
    def is_resolved(self) -> bool:
        return self.resolution is not None


def outcomes(contracts: list[Contract]) -> np.ndarray:
    """Stack resolutions into a 0/1 array. Raises if any are unresolved."""
    if any(not c.is_resolved for c in contracts):
        raise ValueError("all contracts must be resolved to extract outcomes")
    return np.array([c.resolution for c in contracts], dtype=int)


def market_prices(contracts: list[Contract]) -> np.ndarray:
    return np.array([c.market_price for c in contracts], dtype=float)


def feature_matrix(contracts: list[Contract]) -> np.ndarray:
    return np.vstack([c.features for c in contracts])
