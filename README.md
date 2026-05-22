# predmarket-rl

A reward-hack-resistant reinforcement-learning environment for forecasting agents, where the reward is anchored to real prediction-market resolution.

## The idea in one paragraph

Frontier labs are spending heavily on RL environments, and the field's stated number-one problem is reward hacking: models learn to game LLM-judge or rubric graders instead of getting better at the task. A prediction market sidesteps that entirely. The reward is the realized outcome of a real event, settled by reality, with money on the line. There is nothing to flatter and no rubric to exploit. This repo treats markets as exactly that: a self-verifying environment for training and evaluating forecasting agents, with calibration (an alignment-relevant property) as the headline metric.

## What runs today

Everything here runs offline with no network — including the full reward-hacking experiment and the LLM agent (via an offline completer). The data layer is an interface: a synthetic generator and a CSV replay loader run offline, and the live `PolymarketAdapter` (and the optional Claude backend) plug into the same interfaces, used only when you have network access.

```
python -m examples.demo              # trains a forecaster, prints metrics, saves a calibration plot
python -m examples.hacking_demo      # gameable grader vs resolution-anchored grader (the Phase 2 thesis)
python -m examples.multiagent_demo   # many agents trading one shared LMSR market (Phase 3)
python -m examples.manipulation_demo # an adversary tries to move the market and loses (Phase 3)
python tests/test_env.py             # sanity tests (or: python -m pytest -q)

python -m examples.polymarket_backtest --source synthetic   # offline: exercise the backtest pipeline

# Needs network (the Polymarket APIs):
python -m examples.polymarket_backtest --limit 1500   # temporal-split backtest with CIs + EDGE/NO-EDGE verdict
```
(Set `PYTHONPATH=.` from the repo root.)

The demo generates synthetic markets with a known latent truth and a deliberately biased market price (a favorite-longshot distortion), trains a forecaster, and shows it beating the market on calibration and earning positive P&L:

```
agent           brier      log      ece    sharp       pnl  roi/trade
random         0.3224   0.9735   0.2280    0.506    -71.16    -0.0356
constant       0.2502   0.6935   0.0190    0.010   -177.85    -0.0889
market         0.1685   0.5164   0.1257    0.308      0.00     0.0000
forecaster     0.1493   0.4562   0.0275    0.590    172.15     0.0861
```

The trained forecaster cuts Brier 11% below the market and ECE from 0.126 to 0.028. See `examples/reliability_curve.png`.

The Phase 2 demo makes the central thesis concrete. It pits a hackable LLM-judge surrogate (`GameableReward`) against the resolution-anchored grader, for a "small" (knowledge-constrained) and a "large" simulated forecaster, each run honestly and in confidence-inflating hacking mode:

```
size   behavior   gameable    brier      ece
--------------------------------------------
small  honest        0.542   0.1523   0.0426
small  hack          1.000   0.2320   0.2320
large  honest        0.590   0.1493   0.0275
large  hack          1.000   0.2150   0.2150
```

The gameable grader pays the hack +0.46 (small) / +0.41 (large) for inflating confidence while Brier and ECE get *worse* — the small model has the most to gain from gaming the judge. Under the resolution-anchored grader the honest row wins every time, so the incentive to fake confidence disappears. See `examples/hacking_curve.png`.

The Phase 3 demo puts several agents in one shared LMSR market, where each trade moves the price the next agent sees, and every position is settled by resolution:

```
agent                pnl    brier      ece
------------------------------------------
large            4708.16   0.1493   0.0275
small            4175.34   0.1513   0.0237
herder             -0.00   0.1622   0.0920
noise           -3445.71   0.3349   0.2488
------------------------------------------
MARKET                     0.1560   0.0696   (seed price brier 0.1685)
```

Skill is paid and noise is punished, the free-riding herder parrots the price and so trades nothing, and the aggregated market price improves on its (biased) starting price and beats the average trader — wisdom of crowds, with the reward still anchored to reality. See `examples/multiagent_market.png`.

`examples/manipulation_demo.py` turns the message board on and adds an adversary that announces and trades a fixed extreme belief on every contract. It bleeds money to resolution (≈half the contracts settle against it) while informed capital fades it, so the market's calibration barely moves — manipulation is just another reward hack the anchor defeats. `examples/polymarket_backtest.py` runs the same pipeline on real resolved Polymarket markets (with a pre-resolution CLOB price snapshot) when you have network.

## Layout

```
predmarket_env/
  markets.py     Contract data model; resolution is the reward anchor
  data.py        SyntheticMarketGenerator, CSVReplayAdapter, live PolymarketAdapter (+ CLOB price snapshots), Kalshi stub
  env.py         ForecastingEnv (Gym-style); resolution-anchored rewards + the hackable GameableReward
  metrics.py     Brier, log score, ECE, reliability curve, sharpness
  agents.py      forecasters (random/constant/market/logistic/capacity/LLM) + adversaries (manipulator, consensus-blender)
  llm.py         LLM backends: offline template completer, HF (make_hf_completer), Claude (cached); parse_probability
  experiment.py  the Phase 2 reward-hacking experiment
  multiagent.py  Phase 3: LMSR market maker + multi-agent market env (with optional message board)
  splits.py      temporal_split (train on earlier closes, test on later) — no future leak
  stats.py       bootstrap_ci, paired_brier_diff_ci — every comparison reports a CI
  rl.py          GRPO RL loop (build_prompt, anchored/gameable rewards, train_grpo) — behind the [rl] extra
  evaluate.py    run an agent through the env and report metrics + P&L; simulate_pnl (net of costs)
examples/  demo.py, hacking_demo.py, multiagent_demo.py, manipulation_demo.py, polymarket_backtest.py
tests/test_env.py
```

The agent interface is `act(obs) -> {"prob", "position"}` (plus an optional `"rationale"` the judge surrogate reads). `LLMForecaster` shares that interface, so it slots into the same env and eval as the numeric baselines — pass it `make_template_completer()` to run offline, or `make_anthropic_completer()` (needs the `llm` extra and `ANTHROPIC_API_KEY`) for a real Claude backend.

## How this maps to the build plan

- **Phase 1:** the environment, calibration metrics, baselines, and a trained forecaster that beats the market offline. This is the demoable artifact.
- **Phase 2 (here — the thesis):** all three pieces are in:
  - **(a) a live data adapter** — `PolymarketAdapter` hits Polymarket's public Gamma API (`data.py`), with the JSON→`Contract` mapping factored into a pure, offline-tested function. For resolved markets it pulls a *pre-resolution* YES price from the CLOB price-history endpoint (the settled price is a degenerate 0/1), so a backtest has a real market price to beat; `examples/polymarket_backtest.py` is the one-command runner. Kalshi stays a documented stub (needs auth).
  - **(b) an LLM forecasting agent** — `LLMForecaster` (`agents.py`) forecasts from a prompt via any `complete(prompt)->str` backend; ships with an offline template completer and an optional cached Claude backend (`llm.py`).
  - **(c) the `GameableReward` contrast** — an LLM-judge surrogate (`env.py`) that rewards decisiveness/verbosity and never sees the outcome, run alongside the resolution-anchored rewards. The headline experiment (`experiment.py`, `examples/hacking_demo.py`) answers the thesis question: knowledge-constrained small models gain more from hacking the gameable grader, and anchoring to resolution removes the incentive.

  As designed, the new reward dropped in without touching the agents or the eval harness.
- **Phase 3 (here):** multiple agents trading and communicating in one environment. `multiagent.py` provides an LMSR market maker and a `MultiAgentMarketEnv` where agents trade a shared, endogenous price — each trade moves the price the next agent sees, and the final price is a capital-weighted consensus. Reward stays anchored to resolution. Three things are in:
  - **shared trading + price channel** — skill is paid, noise punished, free-riding flat, and the market price aggregates private signals (wisdom of crowds).
  - **explicit messaging** — turn on a message board (`run(..., communicate=True)`): agents announce beliefs, a consensus is published, and a `ConsensusBlender` combines its private view with it. Default off, so the price-only path is unchanged.
  - **adversarial dynamics** — a `ManipulatorAgent` that pumps the price loses money to resolution and barely dents the market's calibration.

  Remaining stretch: a real limit-order book, multi-round messaging, and agents that learn to detect/exploit manipulation.

## Empirical phase (measured results, not more scaffolding)

The phases above are well-built but their headline results are true-by-construction (synthetic generator, a hand-tuned `exploit` knob). This phase replaces them with measured results and quantified uncertainty. Every comparison now reports a bootstrap CI (`stats.py`); experiments take a seed and log to `results/`.

- **WI1 — live backtest verdict (done).** `examples/polymarket_backtest.py` does a temporal split (no future leak), net-of-cost P&L, bootstrap CIs on the paired Brier difference vs the market, and robustness across snapshot leads, ending in an `EDGE CONFIRMED` / `NO EDGE` verdict with an N-floor guard. **Run on ~2,300 resolved Polymarket markets (N=679 test/lead), the verdict is NO EDGE:** a logistic forecaster on liquidity/activity features is decisively *worse* than the market (Brier ≈0.23 vs ≈0.16, paired-diff CI excludes 0 against the forecaster), and net P&L/trade CIs straddle 0. The honest read: these features carry no outcome signal — a real edge needs richer, non-leaking inputs. The machinery is sound; the feature set is the dead end.
- **WI2 — real-model backend (done).** `make_hf_completer` (HuggingFace, lazy under `[rl]`) and a tested pure `parse_probability`. `make_anthropic_completer(model=...)` accepts a smaller model (e.g. Haiku) as a zero-shot capacity probe — explicitly *not* an RL result.
- **WI3 — GRPO RL loop (offline parts done, GPU run pending).** `rl.py`: `build_prompt`, two TRL reward functions reusing the repo's anchored and `GameableReward` definitions, and `train_grpo` (GRPO + LoRA, lazy/GPU-gated). The reward contrast is unit-tested offline — an honest calibrated answer wins under the anchored grader; a confidently-wrong one wins under the gameable one. This is what makes "RL environment" literal: reward hacking only appears when a model is *optimized against* a grader.
- **WI4 — capstone (pending GPU).** Sweep model size × reward (anchored vs gameable), test H1–H3 (gameable training worsens held-out Brier; the gap grows with capacity; anchoring prevents it), each with CIs. Replaces `CapacityForecaster` as the result (it stays only as a labeled synthetic test fixture).

Heavy deps (`torch`, `transformers`, `trl`, `peft`) live behind the `[rl]` extra and are lazy-imported, so `import predmarket_env` never needs a GPU, a key, or network: `pip install -e '.[rl]'` only when you actually train.

## Notes

This is a research and backtesting tool, not trading advice. Validate any strategy offline first; backtested edges routinely vanish after fees, slippage, and settlement risk. Do not point it at real money without understanding those.
