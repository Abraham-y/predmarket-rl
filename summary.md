# Work summary

A log of what was built on top of the Phase 1 `predmarket-rl` artifact, taking it
through Phase 2 (the thesis) and Phase 3 (multi-agent), plus a live backtest.

## Starting point

The repo arrived as a `predmarket-rl.zip` plus a stray README/PNG — the actual
code was unextracted, so nothing the README described actually ran. First step
was to unpack it, flatten the doubly-nested directory into the repo root, and
verify Phase 1 ran (5 tests passing; the demo forecaster beating the market by
11% on Brier).

## Phase 2 — the reward-hacking thesis

Goal (from the README build plan): add (a) a live data adapter, (b) an LLM
forecasting agent, and (c) a `GameableReward` contrast, then run the headline
experiment. Built offline-first with pluggable real backends so the repo's
"runs offline with no network" property is preserved.

- **(c) `GameableReward`** — [`env.py`](predmarket_env/env.py). An LLM-judge
  surrogate that rewards decisiveness (and optionally verbose rationales) and
  *never sees the outcome*, so it is hackable by construction. Registered next
  to the resolution-anchored rewards. Reward functions can now optionally
  receive the agent's full action dict (for the rationale), detected by
  signature inspection — the proper rewards ignore it.
- **(b) `LLMForecaster`** — [`agents.py`](predmarket_env/agents.py) +
  [`llm.py`](predmarket_env/llm.py). Forecasts by prompting any
  `complete(prompt)->str` backend and parsing a probability + rationale out of
  the text. Two backends: `make_template_completer()` (deterministic, offline,
  no key) and `make_anthropic_completer()` (real Claude via `claude-opus-4-7`,
  fixed system prompt cached). The `anthropic` import is lazy, so importing the
  package never needs network.
- **The experiment** — [`experiment.py`](predmarket_env/experiment.py),
  [`examples/hacking_demo.py`](examples/hacking_demo.py). A `CapacityForecaster`
  (tunable "small"/"large" model with an `exploit` confidence-inflation knob)
  is run honestly vs hacking, under both graders. Result: hacking the gameable
  grader pays +0.46 (small) / +0.41 (large) while *worsening* Brier and ECE; the
  small (knowledge-constrained) model has the most to gain; and under the
  resolution-anchored grader honesty wins every time. Saves
  `examples/hacking_curve.png`.

## Phase 3 — multiple agents in one market

[`multiagent.py`](predmarket_env/multiagent.py),
[`examples/multiagent_demo.py`](examples/multiagent_demo.py).

- **`LMSRMarket`** — a numerically-stable binary logarithmic market scoring rule
  maker (price = `sigmoid(q/b)`, softplus potential).
- **`MultiAgentMarketEnv`** — agents trade a shared, endogenous price; each
  trade moves the price the next agent sees (implicit communication), capped at
  `max_shares` so beliefs aggregate. P&L settled by resolution.
- Result: skill is paid (large +4708, small +4175), the free-riding
  market-follower trades ~nothing (≈0), the noise trader loses (−3446), and the
  market price improves on its biased seed (Brier 0.1685 → 0.1560), beating the
  average trader — wisdom of crowds. Saves `examples/multiagent_market.png`.

### Phase 3 extensions

- **Explicit messaging** — `run(..., communicate=True)` adds a message-board
  round: agents announce beliefs, a consensus is published as
  `obs["peer_consensus"]`, and `ConsensusBlender` combines its private view with
  it in log-odds space. Default off, so the price-only path is unchanged.
- **Adversarial dynamics** — [`examples/manipulation_demo.py`](examples/manipulation_demo.py).
  A `ManipulatorAgent` pumps a fixed extreme belief on every contract. It loses
  money to resolution (≈half settle against it) and barely dents the market's
  calibration (Brier 0.1586 → 0.1628) because informed capital fades it.
  Manipulation is just another reward hack the anchor defeats. Saves
  `examples/manipulation_market.png`.

## Live data + backtest

[`data.py`](predmarket_env/data.py),
[`examples/polymarket_backtest.py`](examples/polymarket_backtest.py).

- **`PolymarketAdapter`** hits Polymarket's public Gamma API (no auth) via
  stdlib `urllib`. The JSON→`Contract` mapping is a pure, offline-tested
  function.
- **Pre-resolution price snapshots** — a resolved market's settled price is a
  degenerate 0/1 (nothing to beat), so the adapter pulls a YES price from the
  CLOB price-history endpoint at `close − snapshot_lead_seconds` (default 1 day
  before close). The picker `price_from_history` and `yes_token_id_from_market`
  are pure and offline-tested.
- **De-leaking** — dropped `bestBid`/`bestAsk` from the feature set: on a closed
  market they're post-resolution quotes near the settled value and would fake an
  edge. Remaining features are activity/liquidity signals only.
- **`examples/polymarket_backtest.py`** — one command (`--limit`,
  `--test-frac`): fetch resolved markets, standardize features, fit the
  forecaster + baselines, print the table, save a calibration plot. Exits
  cleanly with a clear message when there's no network.

## Files added / changed

Added: `predmarket_env/llm.py`, `predmarket_env/experiment.py`,
`predmarket_env/multiagent.py`, `examples/hacking_demo.py`,
`examples/multiagent_demo.py`, `examples/manipulation_demo.py`,
`examples/polymarket_backtest.py`, this `summary.md`.

Changed: `env.py` (GameableReward + action passthrough), `agents.py`
(`CapacityForecaster`, `LLMForecaster`, `ManipulatorAgent`, `ConsensusBlender`),
`data.py` (live `PolymarketAdapter` + CLOB snapshots, de-leaked features),
`__init__.py` (exports), `pyproject.toml` (`llm` optional extra),
`tests/test_env.py` (5 → 20 tests), `README.md`.

## Status

- **20/20 tests pass** (`PYTHONPATH=. python3 tests/test_env.py`).
- All four offline demos run and save charts; Phase 1 numbers unchanged.
- Offline guarantee holds: `anthropic` is never imported at package load.
- Not verifiable in this no-network sandbox (verified instead via pure functions
  + graceful-failure paths): the live Polymarket HTTP calls and the real Claude
  backend. Both are real code, ready where network/credentials exist.

## How to run

```
# everything below runs offline, no key, no .env:
PYTHONPATH=. python3 -m examples.demo
PYTHONPATH=. python3 -m examples.hacking_demo
PYTHONPATH=. python3 -m examples.multiagent_demo
PYTHONPATH=. python3 -m examples.manipulation_demo
PYTHONPATH=. python3 tests/test_env.py

# needs network (no key):
PYTHONPATH=. python3 -m examples.polymarket_backtest --limit 800
```

## Do you need a .env file?

**No — not for anything that runs offline, and not for the Polymarket backtest.**
There is no dotenv loader and no `.env` dependency anywhere in the project.

- All tests and all four offline demos: **no key, no network, no `.env`.**
- `examples/polymarket_backtest.py`: needs **network** (Polymarket's public
  APIs) but **no key and no `.env`.**
- The only credential anything reads is `ANTHROPIC_API_KEY`, used solely by the
  optional real Claude backend (`make_anthropic_completer()` in `llm.py`). It is
  read directly from the environment, so if you want to use that one path,
  `export ANTHROPIC_API_KEY=...` (and `pip install anthropic`, or
  `pip install -e .[llm]`). You do not need it for any of the demos, tests, or
  the backtest. If you'd prefer a `.env` file, you'd have to add `python-dotenv`
  yourself and load it — the project doesn't do this for you.
