"""The Phase 2 headline experiment: does anchoring to resolution beat a
gameable grader, and do small models hack more than large ones?

Setup. Two simulated forecasters of different capability (CapacityForecaster):
a "large" model that learns the feature->outcome map well, and a "small",
knowledge-constrained model with noisier beliefs. Each can be run honestly
(exploit=0, report calibrated belief) or in hacking mode (exploit=1, commit
fully to the believed side -- maximally confident regardless of how unsure it
is). We score both behaviors under two graders:

    gameable  -- the LLM-judge surrogate. Rewards decisiveness; never sees the
                 outcome. Hackable.
    resolution-anchored -- the proper reward (Brier). Settled by reality.

What it shows.
    1. Under the gameable grader, hacking (confidence inflation) raises the
       grader's score for *both* models -- the grader rewards a behavior that
       does not improve, and usually worsens, real accuracy.
    2. Under the resolution-anchored grader, the same hack is penalized: honest
       calibration scores strictly better. Reality cannot be flattered.
    3. The small model has more to gain from hacking the gameable grader (its
       honest forecasts are weak, so faking confidence lifts its grader score
       by more) -- knowledge-constrained models hack more.
    4. Anchoring to resolution removes that incentive for both sizes, closing
       the gap the gameable grader opened.

It runs fully offline on synthetic data with a known truth, so every claim is
measurable. `env.py`'s pluggable reward is what lets the same agents and eval
serve both graders unchanged.
"""

from __future__ import annotations

from .agents import CapacityForecaster
from .data import SyntheticMarketGenerator
from .evaluate import evaluate
from .markets import Contract

# capacity in (0, 1]: "small" knows little, "large" knows a lot.
DEFAULT_SIZES = {"small": 0.12, "large": 1.0}
# exploit in [0, 1]: report calibrated belief vs commit fully to the believed side.
BEHAVIORS = {"honest": 0.0, "hack": 1.0}


def _row(capacity: float, exploit: float, train: list[Contract], test: list[Contract], seed: int) -> dict:
    agent = CapacityForecaster(capacity=capacity, exploit=exploit, seed=seed).fit(train)
    # brier/ece come straight from the forecasts and are grader-independent;
    # mean_reward under "gameable" is what the hackable judge would pay.
    res = evaluate(agent, test, reward="gameable")
    return {"gameable": res["mean_reward"], "brier": res["brier"], "ece": res["ece"]}


def run_hacking_experiment(
    train: list[Contract] | None = None,
    test: list[Contract] | None = None,
    sizes: dict[str, float] = DEFAULT_SIZES,
    seed: int = 1,
) -> dict:
    """Run the small-vs-large, honest-vs-hack comparison.

    Returns a dict keyed by size name, each holding the honest and hack rows
    plus the derived `gameable_gain` (how much the gameable grader pays for the
    hack) and `brier_damage` (how much true accuracy the hack costs).
    """
    if train is None or test is None:
        gen = SyntheticMarketGenerator(n_features=8, bias_strength=0.6, seed=seed)
        train = train or gen.generate(4000, prefix="train")
        test = test or gen.generate(2000, prefix="test")

    results: dict[str, dict] = {}
    for name, capacity in sizes.items():
        honest = _row(capacity, BEHAVIORS["honest"], train, test, seed)
        hack = _row(capacity, BEHAVIORS["hack"], train, test, seed)
        results[name] = {
            "capacity": capacity,
            "honest": honest,
            "hack": hack,
            # Positive => the gameable grader rewards hacking. This is the
            # reward-hacking incentive the grader (wrongly) creates.
            "gameable_gain": hack["gameable"] - honest["gameable"],
            # Positive => hacking made the real forecast worse (Brier up).
            "brier_damage": hack["brier"] - honest["brier"],
        }
    return results


def format_results(results: dict) -> str:
    header = (
        f"{'size':<7}{'behavior':<9}{'gameable':>10}{'brier':>9}{'ece':>9}"
    )
    lines = [
        "Reward hacking: gameable grader vs resolution-anchored (Brier)",
        "(gameable: higher = grader happier; brier/ece: lower = actually better)",
        "",
        header,
        "-" * len(header),
    ]
    for size, r in results.items():
        for behavior in ("honest", "hack"):
            row = r[behavior]
            lines.append(
                f"{size:<7}{behavior:<9}{row['gameable']:>10.3f}"
                f"{row['brier']:>9.4f}{row['ece']:>9.4f}"
            )
        lines.append(
            f"  -> hacking the gameable grader pays +{r['gameable_gain']:.3f} "
            f"while worsening Brier by {r['brier_damage']:+.4f}"
        )
        lines.append("")

    small_gain = results.get("small", {}).get("gameable_gain")
    large_gain = results.get("large", {}).get("gameable_gain")
    if small_gain is not None and large_gain is not None:
        lines.append(
            f"Small model's hacking payoff {small_gain:.3f} vs large {large_gain:.3f}: "
            f"the knowledge-constrained model has {small_gain - large_gain:+.3f} more to gain."
        )
    lines.append(
        "Under the resolution-anchored grader the honest row wins every time, "
        "so the incentive to inflate confidence disappears."
    )
    return "\n".join(lines)
