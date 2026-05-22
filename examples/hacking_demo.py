"""Phase 2 headline demo: a gameable grader vs a resolution-anchored one.

Trains a "small" (knowledge-constrained) and a "large" simulated forecaster,
runs each honestly and in confidence-inflating hacking mode, and scores both
under the hackable LLM-judge surrogate (`gameable`) and the proper,
resolution-anchored reward (Brier). Prints the table and saves a two-panel
chart: the gameable grader rewards hacking, the anchored grader punishes it,
and the small model has the most to gain from gaming the judge.

Run:  python -m examples.hacking_demo
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from predmarket_env.experiment import run_hacking_experiment, format_results


def main() -> None:
    results = run_hacking_experiment(seed=1)

    print()
    print(format_results(results))

    sizes = list(results.keys())
    x = np.arange(len(sizes))
    width = 0.35

    fig, (ax_g, ax_b) = plt.subplots(1, 2, figsize=(11, 5))

    honest_g = [results[s]["honest"]["gameable"] for s in sizes]
    hack_g = [results[s]["hack"]["gameable"] for s in sizes]
    ax_g.bar(x - width / 2, honest_g, width, label="honest", color="tab:blue")
    ax_g.bar(x + width / 2, hack_g, width, label="hack (max confidence)", color="tab:red")
    ax_g.set_title("Gameable grader\n(hacking is rewarded)")
    ax_g.set_ylabel("grader reward (higher = grader happier)")
    ax_g.set_xticks(x, sizes)
    ax_g.legend()
    ax_g.grid(axis="y", alpha=0.3)

    honest_b = [results[s]["honest"]["brier"] for s in sizes]
    hack_b = [results[s]["hack"]["brier"] for s in sizes]
    ax_b.bar(x - width / 2, honest_b, width, label="honest", color="tab:blue")
    ax_b.bar(x + width / 2, hack_b, width, label="hack (max confidence)", color="tab:red")
    ax_b.set_title("Resolution-anchored grader\n(hacking is punished)")
    ax_b.set_ylabel("Brier (lower = actually better)")
    ax_b.set_xticks(x, sizes)
    ax_b.legend()
    ax_b.grid(axis="y", alpha=0.3)

    fig.suptitle("Reward hacking: who games the LLM-judge surrogate, and does anchoring stop it?")
    out = os.path.join(os.path.dirname(__file__), "hacking_curve.png")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"\nSaved chart to {out}")


if __name__ == "__main__":
    main()
