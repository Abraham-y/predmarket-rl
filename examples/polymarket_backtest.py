"""Backtest verdict on real, resolved Polymarket markets (Work Item 1).

Turns the earlier "print a number" backtest into a defensible verdict:

  - temporal split (train on markets that closed before a cutoff, test after);
  - net-of-cost P&L (configurable half-spread + fee);
  - bootstrap confidence intervals on the paired Brier difference vs the market
    and on net P&L per trade;
  - robustness across several pre-close snapshot leads;
  - a printed EDGE CONFIRMED / NO EDGE verdict, with a minimum-N guard.

    python -m examples.polymarket_backtest                      # live, needs network
    python -m examples.polymarket_backtest --source synthetic   # offline smoke run

The live run is the user's job (needs network). Offline it exits cleanly with
the no-network message; `--source synthetic` exercises the whole pipeline with
a synthetic stand-in so the machinery is verifiable without network.

Honesty note: the only non-leaking features Polymarket exposes for a closed
market are activity/liquidity signals, which say little about the *outcome*. A
NO EDGE verdict here is the expected, honest result for this feature set; a real
edge needs richer inputs (news, price-history shape, related markets), which
plug into the same `Contract.features`.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import StandardScaler

from predmarket_env import (
    PolymarketAdapter,
    LogisticForecaster,
    SyntheticMarketGenerator,
    evaluate,
    simulate_pnl,
    temporal_split,
    paired_brier_diff_ci,
    bootstrap_ci,
    metrics,
    market_prices,
    outcomes as outcomes_of,
)

DAY = 86_400.0
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")


def assign_synthetic_close_times(contracts, seed: int = 0) -> None:
    """Give synthetic contracts monotonically increasing close times (+ jitter)
    so `temporal_split` has something to order on. In place."""
    rng = np.random.default_rng(seed)
    base = time.time() - len(contracts) * 3600.0
    for i, c in enumerate(contracts):
        c.metadata["close_time"] = base + i * 3600.0 + float(rng.uniform(0, 1800.0))


def evaluate_split(train, test, half_spread: float, fee: float, seed: int = 0) -> dict:
    """Fit the forecaster on train, score it against the market on test, with CIs."""
    scaler = StandardScaler().fit(np.vstack([c.features for c in train]))
    for c in (*train, *test):
        c.features = scaler.transform(c.features.reshape(1, -1))[0]

    fc = LogisticForecaster().fit(train)
    res = evaluate(fc, test, reward="brier")
    fc_probs = res["_probs"]
    outs = res["_outcomes"]
    mkt_probs = market_prices(test)

    paired = paired_brier_diff_ci(mkt_probs, fc_probs, outs, seed=seed)  # market - forecaster
    net = simulate_pnl(fc_probs, mkt_probs, outs, half_spread=half_spread, fee=fee)
    net_ci = bootstrap_ci(net, np.mean, seed=seed)
    gross = simulate_pnl(fc_probs, mkt_probs, outs, half_spread=0.0, fee=0.0)

    edge = paired[1] > 0 and net_ci[1] > 0  # both lower bounds above 0
    return {
        "n": int(len(outs)),
        "brier_market": metrics.brier_score(mkt_probs, outs),
        "brier_forecaster": float(res["brier"]),
        "ece_market": metrics.expected_calibration_error(mkt_probs, outs),
        "ece_forecaster": float(res["ece"]),
        "paired_brier_diff": {"point": paired[0], "lo": paired[1], "hi": paired[2]},
        "net_pnl_per_trade": {"point": net_ci[0], "lo": net_ci[1], "hi": net_ci[2]},
        "gross_pnl_per_trade": float(gross.mean()),
        "edge_this_lead": bool(edge),
        "_fc_probs": fc_probs,
        "_mkt_probs": mkt_probs,
        "_outcomes": outs,
    }


def verdict_from_leads(per_lead: dict, min_n: int) -> tuple[str, str]:
    """EDGE CONFIRMED iff a majority of leads show edge AND every lead clears the
    N floor. Returns (verdict, explanation)."""
    leads = list(per_lead.values())
    min_seen = min(r["n"] for r in leads)
    if min_seen < min_n:
        return (
            "NO EDGE (insufficient N)",
            f"smallest test set has N={min_seen} < floor {min_n}; cannot conclude. "
            "Fetch more markets (larger --limit) before trusting any verdict.",
        )
    n_edge = sum(r["edge_this_lead"] for r in leads)
    if n_edge > len(leads) / 2:
        return ("EDGE CONFIRMED", f"edge held at {n_edge}/{len(leads)} snapshot leads.")
    return ("NO EDGE", f"edge held at only {n_edge}/{len(leads)} snapshot leads.")


def _diagnose(args) -> None:
    """Print the raw shape of a few markets so we can see why the funnel narrows
    (missing clobTokenIds -> no snapshot; non-binary -> skipped; etc.)."""
    adapter = PolymarketAdapter(min_volume=args.min_volume)
    raw = adapter._get_markets(closed=True, limit=args.diagnose)
    print(f"Fetched {len(raw)} raw closed markets (min_volume={args.min_volume}). Keys on the first market:\n")
    if raw:
        for k in sorted(raw[0].keys()):
            print(f"  {k:<24}{str(raw[0][k])[:70]}")
    print("\nPer-market summary (binary? token? endDate? volume):")
    from predmarket_env.data import _binary_yes_index, yes_token_id_from_market, _to_float
    for m in raw[: min(len(raw), 15)]:
        binary = _binary_yes_index(m) is not None
        tok = yes_token_id_from_market(m) is not None
        end = bool(m.get("endDate") or m.get("endDateIso") or m.get("closedTime"))
        vol = _to_float(m.get("volumeNum", m.get("volume")))
        print(
            f"  {str(m.get('slug') or m.get('id'))[:40]:<42} "
            f"binary={binary!s:<5} token={tok!s:<5} endDate={end!s:<5} vol={vol:,.0f}"
        )

    # Probe the CLOB price-history call on the first market that has a token, timed.
    print("\nProbing CLOB price-history on one market:")
    for m in raw:
        tok = yes_token_id_from_market(m)
        if not tok:
            continue
        _, close_ts = adapter._market_window(m)
        t0 = time.perf_counter()
        try:
            # Narrow window around the snapshot region, matching the real fetch
            # (the CLOB rejects long ranges).
            hist = adapter._price_history(tok, close_ts - 10 * DAY, close_ts)
            dt = time.perf_counter() - t0
            print(f"  {str(m.get('slug') or m.get('id'))[:40]}: {len(hist)} points in {dt:.1f}s")
            if hist:
                print(f"  first={hist[0]}  last={hist[-1]}")
        except RuntimeError as e:
            print(f"  FAILED in {time.perf_counter()-t0:.1f}s: {e}")
        break


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", choices=["polymarket", "synthetic"], default="polymarket")
    ap.add_argument("--limit", type=int, default=1500, help="resolved markets to fetch (per lead)")
    ap.add_argument("--leads", default="1,3,7", help="snapshot leads in days, comma-separated (live only)")
    ap.add_argument("--half-spread", type=float, default=0.02, help="per-unit execution cost")
    ap.add_argument("--fee", type=float, default=0.0)
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--min-n", type=int, default=300, help="minimum test markets to conclude")
    ap.add_argument("--min-volume", type=float, default=5000.0,
                    help="server-side volume floor; liquid markets are the ones with price history")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--diagnose", type=int, default=0, metavar="K",
                    help="fetch K raw closed markets, print their shape, and exit")
    args = ap.parse_args()

    if args.diagnose:
        try:
            _diagnose(args)
        except RuntimeError as e:
            print(f"{e}\n")
            raise SystemExit(1)
        return

    leads = [float(x) for x in args.leads.split(",") if x.strip()]
    per_lead: dict = {}

    if args.source == "synthetic":
        print("SYNTHETIC stand-in (no network) -- exercises the pipeline, not a real verdict.\n")
        gen = SyntheticMarketGenerator(n_features=8, bias_strength=0.6, seed=args.seed)
        contracts = gen.generate(args.limit, prefix="syn")
        assign_synthetic_close_times(contracts, seed=args.seed)
        train, test = temporal_split(contracts, args.test_frac)
        per_lead["synthetic"] = evaluate_split(train, test, args.half_spread, args.fee, args.seed)
    else:
        print(f"Fetching resolved Polymarket markets at leads {leads} days (needs network)...")
        adapter = PolymarketAdapter(min_volume=args.min_volume)
        leads_seconds = [d * DAY for d in leads]
        try:
            by_lead = adapter.fetch_resolved_multilead(args.limit, leads_seconds)
        except RuntimeError as e:
            print(f"{e}\n")
            raise SystemExit(1)
        s = adapter.last_stats
        print(
            f"funnel: raw={s['raw']} -> binary={s['binary']} -> resolved={s['resolved']} "
            f"-> with_history={s['with_history']} (snapshot_errors={s['snapshot_errors']})\n"
        )
        for lead, lead_s in zip(leads, leads_seconds):
            contracts = by_lead[lead_s]
            print(f"  lead {lead:g}d: usable={len(contracts)}")
            if len(contracts) < 10:
                print(
                    "    too few usable markets. If 'with_history' is ~0 the CLOB price "
                    "history isn't resolving; if high but usable is low, lower --min-volume.\n"
                )
                continue
            train, test = temporal_split(contracts, args.test_frac)
            per_lead[f"{lead:g}d"] = evaluate_split(train, test, args.half_spread, args.fee, args.seed)
        print()

    if not per_lead:
        print("No usable data at any lead. Increase --limit or check connectivity.")
        raise SystemExit(1)

    # Report.
    print(f"{'lead':<10}{'N':>6}{'brier_mkt':>11}{'brier_fc':>10}{'dBrier [lo, hi]':>26}{'net/trade [lo, hi]':>28}")
    print("-" * 91)
    for lead, r in per_lead.items():
        db = r["paired_brier_diff"]
        npt = r["net_pnl_per_trade"]
        dbrier = f"{db['point']:+.4f} [{db['lo']:+.4f},{db['hi']:+.4f}]"
        netpt = f"{npt['point']:+.4f} [{npt['lo']:+.4f},{npt['hi']:+.4f}]"
        print(
            f"{lead:<10}{r['n']:>6}{r['brier_market']:>11.4f}"
            f"{r['brier_forecaster']:>10.4f}{dbrier:>26}{netpt:>28}"
        )

    verdict, why = verdict_from_leads(per_lead, args.min_n)
    print(f"\nVERDICT: {verdict}\n  {why}")
    print(
        "  (dBrier = Brier_market - Brier_forecaster; positive favors the forecaster. "
        "Edge needs both lower bounds > 0.)"
    )

    # Persist config + results.
    os.makedirs(RESULTS_DIR, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_json = os.path.join(RESULTS_DIR, f"backtest_{stamp}.json")
    payload = {
        "config": vars(args),
        "verdict": verdict,
        "explanation": why,
        "per_lead": {
            k: {kk: vv for kk, vv in r.items() if not kk.startswith("_")}
            for k, r in per_lead.items()
        },
    }
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nWrote {out_json}")

    # One calibration plot from the first lead.
    first = next(iter(per_lead.values()))
    plt.figure(figsize=(6, 6))
    plt.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    for probs, color, label, ece in [
        (first["_mkt_probs"], "tab:orange", "market", first["ece_market"]),
        (first["_fc_probs"], "tab:blue", "forecaster", first["ece_forecaster"]),
    ]:
        rc = metrics.reliability_curve(probs, first["_outcomes"], n_bins=8)
        plt.plot(rc["mean_pred"], rc["obs_freq"], "o-", color=color, label=f"{label} (ECE={ece:.3f})")
    plt.xlabel("mean predicted probability")
    plt.ylabel("observed frequency")
    plt.title(f"Backtest calibration ({args.source}, N={first['n']})")
    plt.legend(loc="upper left")
    plt.grid(alpha=0.3)
    out_png = os.path.join(os.path.dirname(__file__), "polymarket_backtest.png")
    plt.tight_layout()
    plt.savefig(out_png, dpi=130)
    print(f"Saved calibration plot to {out_png}")


if __name__ == "__main__":
    main()
