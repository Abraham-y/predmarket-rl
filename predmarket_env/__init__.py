"""predmarket_env: a reward-hack-resistant RL environment for forecasting agents.

The reward is anchored to real market resolution, so the grader is reality
rather than a gameable judge. Built to run offline on synthetic data today and
to accept live Kalshi / Polymarket adapters with no downstream changes.
"""

from .markets import Contract, feature_matrix, market_prices, outcomes
from .data import (
    SyntheticMarketGenerator,
    CSVReplayAdapter,
    KalshiAdapter,
    PolymarketAdapter,
    MarketDataAdapter,
    contract_from_polymarket_market,
    yes_token_id_from_market,
    price_from_history,
    parse_iso_to_unix,
)
from .env import ForecastingEnv, REWARDS, GameableReward
from .agents import (
    RandomAgent,
    ConstantAgent,
    MarketFollowerAgent,
    LogisticForecaster,
    CapacityForecaster,
    LLMForecaster,
    ManipulatorAgent,
    ConsensusBlender,
)
from .llm import (
    parse_forecast,
    parse_probability,
    make_template_completer,
    make_hf_completer,
    make_anthropic_completer,
)
from .experiment import run_hacking_experiment, format_results
from .multiagent import LMSRMarket, MultiAgentMarketEnv
from .splits import temporal_split
from .stats import bootstrap_ci, paired_brier_diff_ci
from .evaluate import evaluate, results_table, simulate_pnl
from . import metrics

__all__ = [
    "Contract",
    "feature_matrix",
    "market_prices",
    "outcomes",
    "SyntheticMarketGenerator",
    "CSVReplayAdapter",
    "KalshiAdapter",
    "PolymarketAdapter",
    "MarketDataAdapter",
    "contract_from_polymarket_market",
    "yes_token_id_from_market",
    "price_from_history",
    "parse_iso_to_unix",
    "ForecastingEnv",
    "REWARDS",
    "GameableReward",
    "RandomAgent",
    "ConstantAgent",
    "MarketFollowerAgent",
    "LogisticForecaster",
    "CapacityForecaster",
    "LLMForecaster",
    "ManipulatorAgent",
    "ConsensusBlender",
    "parse_forecast",
    "parse_probability",
    "make_template_completer",
    "make_hf_completer",
    "make_anthropic_completer",
    "run_hacking_experiment",
    "format_results",
    "LMSRMarket",
    "MultiAgentMarketEnv",
    "temporal_split",
    "bootstrap_ci",
    "paired_brier_diff_ci",
    "evaluate",
    "results_table",
    "simulate_pnl",
    "metrics",
]
