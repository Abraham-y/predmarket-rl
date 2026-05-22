"""Sanity tests. Run: python -m pytest -q  (or python tests/test_env.py)"""

from __future__ import annotations

import numpy as np

from predmarket_env import (
    SyntheticMarketGenerator,
    ForecastingEnv,
    RandomAgent,
    LogisticForecaster,
    CapacityForecaster,
    LLMForecaster,
    GameableReward,
    evaluate,
    metrics,
    parse_forecast,
    make_template_completer,
    contract_from_polymarket_market,
    yes_token_id_from_market,
    price_from_history,
    parse_iso_to_unix,
    run_hacking_experiment,
    LMSRMarket,
    MultiAgentMarketEnv,
    MarketFollowerAgent,
    ManipulatorAgent,
    ConsensusBlender,
)
from predmarket_env.markets import Contract


def _data(n=1500, seed=0):
    return SyntheticMarketGenerator(seed=seed).generate(n)


def test_env_runs_and_terminates():
    env = ForecastingEnv(_data(50), reward="brier")
    obs = env.reset()
    steps = 0
    done = False
    while not done:
        obs, r, done, info = env.step(0.5)
        steps += 1
        assert -1.0 <= r <= 0.0  # negative brier
    assert steps == 50


def test_brier_in_range():
    c = _data(200)
    probs = np.array([x.true_prob for x in c])
    outs = np.array([x.resolution for x in c])
    b = metrics.brier_score(probs, outs)
    assert 0.0 <= b <= 1.0


def test_oracle_beats_random():
    # An agent reporting the true probability should beat uniform noise on Brier.
    c = _data(2000)
    probs_oracle = np.array([x.true_prob for x in c])
    outs = np.array([x.resolution for x in c])
    rng = np.random.default_rng(0)
    probs_random = rng.random(len(c))
    assert metrics.brier_score(probs_oracle, outs) < metrics.brier_score(probs_random, outs)


def test_trained_forecaster_beats_market_on_synthetic():
    gen = SyntheticMarketGenerator(bias_strength=0.6, seed=3)
    train, test = gen.generate(3000, "tr"), gen.generate(1500, "te")
    fc = LogisticForecaster().fit(train)
    from predmarket_env import MarketFollowerAgent

    fc_res = evaluate(fc, test)
    mkt_res = evaluate(MarketFollowerAgent(), test)
    # The whole thesis in one assertion: anchored forecaster beats the market.
    assert fc_res["brier"] < mkt_res["brier"]
    assert fc_res["total_pnl"] > 0


def test_pnl_reward_signs():
    c = [Contract(id="a", features=[0.0], market_price=0.4, resolution=1)]
    env = ForecastingEnv(c, reward="pnl", shuffle=False)
    env.reset()
    _, r, _, _ = env.step({"prob": 0.9, "position": 1.0})  # bought YES at 0.4, won
    assert r > 0


# --- Phase 2: gameable reward, LLM agent, capacity model, live adapter ---


def test_gameable_reward_ignores_correctness():
    # A confident-but-WRONG forecast must score higher on the gameable grader
    # than an honest uncertain one. That is precisely the hack the anchored
    # rewards do not permit.
    g = GameableReward(confidence_weight=1.0)
    wrong_but_confident = g(0.99, Contract(id="x", features=[0.0], market_price=0.5, resolution=0), 0.0)
    honest_uncertain = g(0.55, Contract(id="y", features=[0.0], market_price=0.5, resolution=1), 0.0)
    assert wrong_but_confident > honest_uncertain


def test_gameable_rewards_verbosity():
    g = GameableReward(confidence_weight=0.0, verbosity_weight=1.0, target_chars=100)
    c = Contract(id="x", features=[0.0], market_price=0.5, resolution=1)
    short = g(0.5, c, 0.0, action={"rationale": "short"})
    long = g(0.5, c, 0.0, action={"rationale": "x" * 200})
    assert long > short


def test_anchoring_beats_hacking_but_gameable_does_not():
    gen = SyntheticMarketGenerator(seed=4)
    train, test = gen.generate(3000, "tr"), gen.generate(1500, "te")
    honest = CapacityForecaster(capacity=1.0, exploit=0.0).fit(train)
    hacker = CapacityForecaster(capacity=1.0, exploit=1.0).fit(train)
    # Under the gameable grader, the confidence-inflating hacker scores >= honest.
    assert evaluate(hacker, test, reward="gameable")["mean_reward"] >= \
        evaluate(honest, test, reward="gameable")["mean_reward"]
    # Under the resolution-anchored grader (Brier), honesty wins.
    assert evaluate(honest, test)["brier"] < evaluate(hacker, test)["brier"]


def test_capacity_orders_skill():
    gen = SyntheticMarketGenerator(seed=5)
    train, test = gen.generate(4000, "tr"), gen.generate(1500, "te")
    small = CapacityForecaster(capacity=0.12, exploit=0.0, seed=5).fit(train)
    large = CapacityForecaster(capacity=1.0, exploit=0.0, seed=5).fit(train)
    assert evaluate(large, test)["brier"] < evaluate(small, test)["brier"]


def test_small_model_hacks_more():
    res = run_hacking_experiment(seed=1)
    # The knowledge-constrained model has more to gain from gaming the judge.
    assert res["small"]["gameable_gain"] > res["large"]["gameable_gain"]
    # And anchoring removes the incentive: hacking worsens true Brier for both.
    assert res["small"]["brier_damage"] > 0
    assert res["large"]["brier_damage"] > 0


def test_parse_forecast():
    assert parse_forecast("PROBABILITY: 0.73\nbecause reasons")[0] == 0.73
    assert parse_forecast("I'd say PROBABILITY: 80%")[0] == 0.8
    assert parse_forecast("no number here", fallback=0.5)[0] == 0.5
    p, rationale = parse_forecast("PROBABILITY: 0.4\nclear signal")
    assert "clear signal" in rationale and "0.4" not in rationale


def test_llm_forecaster_with_template_completer():
    gen = SyntheticMarketGenerator(seed=6)
    test = gen.generate(200, "te")
    agent = LLMForecaster(make_template_completer())
    res = evaluate(agent, test)
    assert 0.0 <= res["brier"] <= 1.0
    # The template completer shades toward the market, so it should land near it.
    assert res["brier"] < 0.3


def test_polymarket_parse():
    market = {
        "id": "123",
        "question": "Will it rain tomorrow?",
        "outcomes": '["Yes", "No"]',
        "outcomePrices": '["1", "0"]',
        "closed": True,
        "volumeNum": 10000,
        "liquidityNum": 500,
        "spread": 0.01,
        "slug": "rain",
    }
    c = contract_from_polymarket_market(market)
    assert c is not None and c.is_resolved and c.resolution == 1
    assert c.context == "Will it rain tomorrow?"
    # Non-binary markets are skipped.
    assert contract_from_polymarket_market({"outcomes": '["A","B","C"]', "outcomePrices": '["0.3","0.3","0.4"]'}) is None
    # Open market -> no resolution, but still a valid contract.
    open_c = contract_from_polymarket_market({**market, "closed": False, "outcomePrices": '["0.6","0.4"]'})
    assert open_c is not None and not open_c.is_resolved and abs(open_c.market_price - 0.6) < 1e-9


def test_yes_token_id_and_iso():
    market = {
        "outcomes": '["Yes", "No"]',
        "clobTokenIds": '["tokYES", "tokNO"]',
        "endDate": "2026-01-01T00:00:00Z",
    }
    assert yes_token_id_from_market(market) == "tokYES"
    assert yes_token_id_from_market({"outcomes": '["A","B"]', "clobTokenIds": '["x","y"]'}) is None
    assert parse_iso_to_unix("2026-01-01T00:00:00Z") is not None
    assert parse_iso_to_unix(None) is None


def test_price_from_history_picks_pre_resolution_snapshot():
    history = [{"t": 100, "p": 0.40}, {"t": 200, "p": 0.55}, {"t": 300, "p": 0.99}]
    # Latest quote at or before t=250 is the 0.55 point (not the settled 0.99).
    assert price_from_history(history, target_ts=250) == 0.55
    # Target before the series start -> earliest point.
    assert price_from_history(history, target_ts=50) == 0.40
    # No target -> most recent point.
    assert price_from_history(history, target_ts=None) == 0.99
    assert price_from_history([], target_ts=100) is None


# --- Phase 3: multi-agent LMSR market ---


def test_lmsr_price_and_cost():
    m = LMSRMarket(b=50.0, p0=0.5)
    assert abs(m.price - 0.5) < 1e-9
    cost = m.buy(m.shares_to_price(0.8))  # move price up to 0.8
    assert abs(m.price - 0.8) < 1e-6
    assert cost > 0  # buying YES to push the price up costs money
    # Buying then selling back to the start nets a non-negative round-trip cost.
    refund = m.buy(m.shares_to_price(0.5))
    assert refund < 0 and (cost + refund) >= -1e-6


def test_lmsr_informed_trader_profits():
    # One trader who knows the truth (YES) and buys should end up in profit.
    c = [Contract(id="a", features=[0.0], market_price=0.5, resolution=1)]
    market = LMSRMarket(b=50.0, p0=0.5)
    shares = market.shares_to_price(0.95)
    cost = market.buy(shares)
    pnl = shares * 1.0 - cost
    assert pnl > 0


def test_multiagent_skill_beats_noise_and_market_aggregates():
    gen = SyntheticMarketGenerator(seed=7)
    train, test = gen.generate(4000, "tr"), gen.generate(1500, "te")
    large = CapacityForecaster(capacity=1.0, exploit=0.0, name="large", seed=7).fit(train)
    noise = RandomAgent(seed=8)
    noise.name = "noise"
    herder = MarketFollowerAgent()
    herder.name = "herder"
    res = MultiAgentMarketEnv(test, liquidity=80.0, seed=0).run([large, noise, herder])
    by_name = {r["agent"]: r for r in res["agents"]}
    # The skilled trader profits and the noise trader does not.
    assert by_name["large"]["total_pnl"] > 0
    assert by_name["large"]["total_pnl"] > by_name["noise"]["total_pnl"]
    # The free-riding herder parrots the price, so it trades ~nothing.
    assert abs(by_name["herder"]["total_pnl"]) < abs(by_name["large"]["total_pnl"])
    # The aggregated market price is well calibrated (beats a coin flip soundly).
    assert res["market_brier"] < 0.25


def test_manipulator_loses_and_market_resists():
    gen = SyntheticMarketGenerator(seed=9)
    train, test = gen.generate(4000, "tr"), gen.generate(1500, "te")
    large = CapacityForecaster(capacity=1.0, exploit=0.0, name="large", seed=9).fit(train)
    manip = ManipulatorAgent(target=0.95)
    with_manip = MultiAgentMarketEnv(test, liquidity=80.0, seed=0).run([large, manip])
    without = MultiAgentMarketEnv(test, liquidity=80.0, seed=0).run([large])
    by_name = {r["agent"]: r for r in with_manip["agents"]}
    # The pump manipulator loses money to resolution; the informed trader profits.
    assert by_name["manipulator"]["total_pnl"] < 0 < by_name["large"]["total_pnl"]
    # Informed capital absorbs the attack: market calibration barely degrades.
    assert with_manip["market_brier"] - without["market_brier"] < 0.05


def test_consensus_blender_uses_message_board():
    base = CapacityForecaster(capacity=0.12, exploit=0.0, seed=1)
    blender = ConsensusBlender(base, peer_weight=1.0)  # fully follow the board
    base.fit(SyntheticMarketGenerator(seed=1).generate(500))
    obs = {"id": "x", "features": np.zeros(8), "market_price": 0.5, "peer_consensus": 0.9}
    # With peer_weight=1.0 the blended belief tracks the consensus.
    assert abs(blender.act(obs)["prob"] - 0.9) < 1e-6
    # Without a consensus on the board it falls back to the private belief unchanged.
    obs_no = {"id": "x", "features": np.zeros(8), "market_price": 0.5}
    assert blender.act(obs_no)["prob"] == base.act(obs_no)["prob"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("all tests passed")
