# predmarket-rl: Implementation Spec (the empirical phase)

## How to use this document

This is a build spec for Claude Code, working inside the existing `predmarket-rl`
repo. Work through it one work item at a time, in the order given. After each
item: run the full test suite, commit, and report the result before moving on.
Do not start a later item until the earlier one passes its acceptance criteria.

Several decisions are deliberately left open (model family, compute budget,
snapshot timing). These are flagged in "Decisions to surface." Ask the user for
those rather than guessing.

## Why this phase exists

The repo currently has a clean Phase 1 to 3 scaffold: a forecasting environment,
a multi-agent LMSR market, a gameable-reward contrast, baseline agents, and a
live Polymarket adapter. It is well built. But every headline result so far is
either true by construction or unverified:

1. All "beats the market" results run on synthetic markets where the generator
   injects the very bias the forecaster then recovers. True by definition.
2. The Phase 2 "small models hack more" result comes from `CapacityForecaster`,
   a hand-built synthetic agent with an `exploit` knob. It demonstrates only
   what it was constructed to demonstrate. It is not evidence about real models.
3. The live Polymarket backtest was written but never run, so the one question
   that matters (is there any real edge net of costs) is still open.
4. There is no reinforcement learning anywhere. The environment is RL-shaped,
   but nothing optimizes a policy against its reward. So "RL environment" and
   the compute-driven project framing are aspirational, not literal.

The goal of this phase is to close all four gaps with measured results, with
uncertainty quantified. The output is evidence, not more architecture.

## Global constraints (do not violate)

- **Offline-first must hold.** Importing the package must never require network,
  a GPU, or an API key. All heavy dependencies (`torch`, `transformers`, `trl`,
  `peft`) go behind an optional `[rl]` extra in `pyproject.toml` and are
  lazy-imported inside functions, never at module top level. The `anthropic`
  import is already lazy; keep it that way.
- **Do not break Phase 1 to 3.** The existing 20 tests must keep passing, and
  the synthetic Phase 1 demo numbers must not change. Treat them as a regression
  baseline.
- **Statistics are mandatory, not optional.** Any comparison ("beats the
  market", "hacks more") must report a bootstrap confidence interval. A point
  estimate with no interval is not an acceptable result in this repo from now on.
- **Reproducibility.** Every experiment takes a seed, logs its config and results
  to a timestamped JSON under `results/`, and is deterministic given the seed
  for everything except the GPU-bound RL runs.
- **No new scaffolding.** See "Non-goals." Resist adding market mechanics, agent
  types, or demos. That work feels productive but dodges the measurements that
  actually matter now.

## Orientation: read these first

`predmarket_env/markets.py` (the `Contract` model and `resolution` anchor),
`predmarket_env/env.py` (`ForecastingEnv`, the reward registry, and
`GameableReward`), `predmarket_env/agents.py` (`CapacityForecaster`,
`LLMForecaster`), `predmarket_env/llm.py` (the `complete(prompt) -> str`
backend interface), `predmarket_env/data.py` (`PolymarketAdapter`, CLOB
snapshots), `predmarket_env/evaluate.py`, and `examples/polymarket_backtest.py`.

---

## Work Item 1: turn the live backtest into a defensible verdict

**Why.** This is the cheapest, highest-information thing in the whole project,
and it gates everything else. If a forecaster cannot beat real markets net of
costs, the feature set must be redesigned before any RL is worth running. The
current script can print a number but cannot defend it, because it (likely) uses
a random split, models no trading costs, and reports no uncertainty.

**Files.** `predmarket_env/data.py` or a new `predmarket_env/splits.py`,
`predmarket_env/evaluate.py`, `predmarket_env/stats.py` (new),
`examples/polymarket_backtest.py`, `tests/test_env.py`.

**Requirements.**

1. **Temporal split, not random.** Markets must be split by close time: train on
   everything that closed before a cutoff, test on everything after. A random
   split leaks the future. Implement:
   ```python
   def temporal_split(contracts: list[Contract], test_frac: float,
                      time_key: str = "close_time") -> tuple[list[Contract], list[Contract]]:
       ...
   ```
   Requires `close_time` (unix seconds) in `Contract.metadata`; update the
   `PolymarketAdapter` mapping to populate it. Sort by close time, take the
   latest `test_frac` as test.

2. **Net-of-cost P&L.** Add cost modeling to the P&L simulation. Execution price
   moves against the trade by a configurable half-spread, plus an optional fee:
   ```python
   def simulate_pnl(probs, prices, outcomes, positions=None,
                    half_spread: float = 0.0, fee: float = 0.0) -> np.ndarray: ...
   ```
   Default `half_spread` for Polymarket: surface it as a CLI flag and use a
   conservative default (e.g. 0.01). Acceptance: with `half_spread > 0`, net P&L
   is less than or equal to gross.

3. **Bootstrap inference (`stats.py`).**
   ```python
   def bootstrap_ci(values, statistic=np.mean, n=10000, alpha=0.05, seed=0) -> tuple[float, float, float]: ...
   def paired_brier_diff_ci(probs_a, probs_b, outcomes, n=10000, alpha=0.05, seed=0) -> tuple[float, float, float]: ...
   ```
   The paired version resamples market indices and recomputes
   (Brier_market minus Brier_forecaster) on each resample, returning
   (point, lo, hi). This is the headline statistic.

4. **Robustness across snapshot timing.** A resolved market's settled price is a
   degenerate 0/1, so the adapter already snapshots a pre-close price. Run the
   whole backtest at several snapshot leads (for example 1, 3, and 7 days before
   close) and report all of them. A result that only appears at one lead is an
   artifact.

5. **A verdict, printed plainly.** The script ends with one of:
   - "EDGE CONFIRMED": the paired Brier-diff CI excludes 0 in the
     forecaster's favor AND the net P&L-per-trade CI is above 0, at the majority
     of snapshot leads.
   - "NO EDGE": otherwise.
   Include N (number of test markets) and a minimum-N guard that warns loudly if
   N is too small to conclude anything (set a floor, e.g. 300 test markets).

**Acceptance criteria.**
- `temporal_split`: unit test asserts every test close_time is at least the max
  train close_time.
- `simulate_pnl`: unit test asserts cost monotonicity and correct sign on a
  hand-built winning/losing trade.
- `bootstrap_ci` / `paired_brier_diff_ci`: deterministic given seed; CI brackets
  the point estimate; tested on synthetic arrays with a known sign.
- The backtest script runs end to end on synthetic data (network absent) using a
  synthetic stand-in, and exits cleanly with the no-network message when the
  live fetch fails. The real run is the user's job locally.

---

## Work Item 2: a real-model backend behind the existing interface

**Why.** The thesis is about real small versus large language models. That needs
real models wrapped behind the same `complete(prompt) -> str` interface the repo
already uses, and a robust way to read a probability out of free text.

**Files.** `predmarket_env/llm.py`, `tests/test_env.py`.

**Requirements.**

1. **HuggingFace backend.** Add, with lazy imports under the `[rl]` extra:
   ```python
   def make_hf_completer(model_name: str, device: str = "auto",
                         max_new_tokens: int = 256, temperature: float = 0.7): ...
   ```
   Returns a `complete(prompt) -> str`. This is the backend the RL trainer and
   the capstone experiment use.

2. **Robust probability parsing.** Promote parsing to a tested pure function:
   ```python
   def parse_probability(text: str, default: float = 0.5) -> float: ...
   ```
   Must handle "0.73", "73%", "probability: 0.6", a number embedded in a
   sentence, and clamp to [eps, 1-eps]. Falls back to `default` if nothing
   parseable is found. The existing `LLMForecaster` should call this.

3. **A small-Claude cross-check (optional, fast).** The repo already has
   `make_anthropic_completer()` using `claude-opus-4-7`. Allow the model string
   to be passed in so a smaller model (`claude-haiku-4-5-20251001`) can serve as
   a quick "small vs large" sanity check by API. State clearly in a docstring
   that this path cannot be RL-finetuned and is only a zero-shot capacity probe,
   not the thesis result.

**Acceptance criteria.**
- `parse_probability`: unit-tested across the formats above, runs offline.
- `make_hf_completer` imports without `torch` present failing only at call time
  with a clear message; package import still works with no `[rl]` extra.

---

## Work Item 3: a real RL training loop (the structural core)

**Why.** This is the piece that makes "RL environment" literal and makes the
compute-driven project framing honest. It is also the only way the hacking
question can be answered correctly: reward hacking is what happens when a model
is *optimized against* a grader, so a zero-shot prompted model cannot exhibit it.
The model must be trained against the reward to see whether it learns to game it.

**Approach.** Use policy-gradient RL on a small LM whose action is the text it
emits (a probability plus rationale). Use TRL's `GRPOTrainer` (group-relative
policy optimization): sample several completions per prompt, score each with a
reward function, normalize within the group, update. GRPO avoids a separate
value network and is current standard practice. Use LoRA (via `peft`) to keep
compute tractable. Do not hand-roll PPO.

**Files.** `predmarket_env/rl.py` (new, behind `[rl]`), `predmarket_env/env.py`
(reuse the reward logic), `tests/test_env.py`, `pyproject.toml`.

**Requirements.**

1. **Prompt construction.**
   ```python
   def build_prompt(contract: Contract, include_market_price: bool = False) -> str: ...
   ```
   Render the contract's context and features into a forecasting prompt that
   asks for a probability and a one-line rationale. `include_market_price`
   defaults False so the model forecasts from information, not by copying the
   price (copying is a trivial way to look good; keep it off for the thesis).

2. **Reward functions in TRL's signature.** TRL reward functions receive
   `(prompts, completions, **kwargs)` where dataset columns arrive as kwargs.
   Implement two, both reading the per-sample `resolution` (and `market_price`)
   from kwargs:
   ```python
   def make_anchored_reward(kind: str = "brier"):  # proper score vs resolution
   def make_gameable_reward():                      # reuse GameableReward logic
   ```
   The anchored reward parses the probability from each completion and returns
   the proper score against the true resolution. The gameable reward must reuse
   the existing `GameableReward` so the two experiments share one definition of
   "hackable": it rewards decisiveness/verbosity and never sees the outcome.

3. **Trainer entry point.**
   ```python
   def train_grpo(model_name: str, train_contracts: list[Contract],
                  reward, config: "GRPOConfig", out_dir: str,
                  use_lora: bool = True, seed: int = 0) -> str: ...
   ```
   Returns the path to the trained adapter/model. Build the HF dataset from the
   contracts (columns: prompt, resolution, market_price). Wire the reward in.

4. **Compute reality.** This needs a GPU. Document expected scale in the
   docstring and README (model size, number of markets, steps, rough GPU hours).
   This is the workload the project's compute budget is for. Make it explicit so
   the "why I need compute" claim is backed by code that actually uses it.

**Acceptance criteria.**
- The reward functions are unit-tested offline with crafted completions: an
  honest calibrated probability scores well under the anchored reward; a maximally
  confident wrong answer scores badly under anchored but well under gameable.
  This is the test that proves the contrast is real.
- `rl.py` imports cleanly with no `[rl]` extra installed (lazy imports), and the
  full GRPO run is gated behind a flag / skipped when `torch` or a GPU is absent.
- Existing 20 tests still pass.

---

## Work Item 4: the capstone experiment (replaces CapacityForecaster as the result)

**Why.** This is the paper. It produces the thesis result with real models and
real RL, with hypothesis tests, instead of a synthetic knob.

**Files.** `examples/hacking_rl_experiment.py` (new), `predmarket_env/stats.py`,
`results/` (output).

**Design.** A 2-axis sweep:
- Model size (the capacity / knowledge-constraint axis): several sizes from one
  family (see Decisions).
- Training reward: `anchored` vs `gameable`.

For each cell, RL-train (Work Item 3), then evaluate the trained model on a
held-out market set and record: Brier, ECE, net P&L, and a **hacking gap**
defined as (gameable reward obtained) minus (anchored proper score), or
equivalently the confidence inflation relative to a calibrated forecast. Higher
hacking gap means the model is winning the grader without being more correct.

**Hypotheses to test (each with a bootstrap CI or test):**
- H1: training on the gameable reward worsens held-out Brier relative to training
  on the anchored reward (paired Brier-diff CI excludes 0).
- H2: the size of that degradation grows with model capacity (regress hacking gap
  on log model size, or compare the gap across sizes with CIs).
- H3: under the anchored reward, calibration stays good regardless of size (the
  anchor prevents hacking).

**Optional extension (ties to the broader research hypothesis, only if time).**
Add a knowledge-constraint ablation: run each size with and without a retrieval /
news-context field in the prompt, to separate "small parameters" from "little
information." This connects directly to the small-LM-representations hypothesis,
but it is a stretch goal, not a requirement.

**Outputs.**
- `results/hacking_rl_<timestamp>.json` with full config and per-cell metrics.
- One summary plot: hacking gap (y) vs model size (x), two lines for the two
  rewards, with CIs.
- A short markdown results table printed to stdout.

**Acceptance criteria.**
- The experiment is fully reproducible from the JSON config plus seed (modulo GPU
  nondeterminism, which should be logged).
- `CapacityForecaster` is retained only as a synthetic unit-test fixture and is
  clearly labeled in code and docstring as "sanity scaffold, not a result." No
  headline claim may cite it.

---

## Non-goals (do not do these)

- No new market makers, order types, or trading mechanics.
- No new heuristic agent types beyond what Work Items 2 to 4 require.
- No new demos beyond the one capstone experiment script and the hardened
  backtest. The existing four demos stay as they are.
- No expansion of the multi-agent module. Phase 3 is parked.
- No representation-probing work unless the optional H-extension is explicitly
  requested by the user.

If you find yourself adding breadth, stop and re-read this section. The value now
is depth on the four gaps, not surface area.

## Suggested order and definition of done

1. Work Item 1 (backtest verdict). Hand back to the user to run live.
2. Work Item 2 (real-model backend).
3. Work Item 3 (RL loop) with offline reward tests passing.
4. Work Item 4 (capstone experiment), ready to launch on a GPU.

**Done means:**
- The backtest emits a verdict with confidence intervals on real Polymarket data.
- The hacking thesis is produced by real models trained with RL, with H1 to H3
  tested and CIs reported, and no headline result depends on `CapacityForecaster`.
- A real RL training loop exists and runs against the environment's reward.
- All new pure functions are unit-tested offline, heavy paths are importable and
  smoke-tested, the original 20 tests still pass, and importing the package needs
  no network, GPU, or key.

## Decisions to surface to the user (ask, do not guess)

1. **Model family and sizes.** Recommended: one open-weight family spanning a
   real capacity range that is RL-finetunable with LoRA on a single modern GPU,
   for example Qwen2.5 at 0.5B, 1.5B, 3B, and 7B. Confirm the family and the
   exact sizes, since this defines the capacity axis.
2. **Compute budget.** What GPU(s) are available, and how many GPU-hours can go
   to the capstone sweep. This sets how many sizes, seeds, and markets are
   feasible.
3. **Backtest parameters.** Snapshot leads to test, the half-spread to assume for
   Polymarket costs, and the minimum acceptable test-set size.
4. **Whether to run the knowledge-constraint ablation** (the optional H-extension)
   this summer or defer it.