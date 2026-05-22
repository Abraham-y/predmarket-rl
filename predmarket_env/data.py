"""Data sources for the environment.

Three ways to get Contracts:

1. SyntheticMarketGenerator  -- runs anywhere, no network. Has a known latent
   true probability per contract, so you can measure calibration exactly and
   verify the whole pipeline. It deliberately injects a *market bias* (a
   favorite-longshot style distortion) so that a good forecaster has a real,
   measurable edge over the market price. This is what proves the thesis
   offline.

2. CSVReplayAdapter  -- load your own resolved markets from a CSV (e.g. the
   Kalshi history you already have). Backtesting only, no live calls.

3. MarketDataAdapter subclasses (Kalshi / Polymarket)  -- the live interface.
   These are intentionally stubs here: filling them in needs network access to
   the exchange APIs, which you run locally. The point is that everything
   downstream consumes `list[Contract]`, so plugging these in changes nothing
   else.
"""

from __future__ import annotations

import csv
import json
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np

from .markets import Contract


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class SyntheticMarketGenerator:
    """Generate resolved synthetic contracts with a known latent truth.

    The latent true probability is a logistic function of the features. The
    market price is a biased, noisy view of that truth: we apply a
    favorite-longshot distortion (markets tend to overprice longshots and
    underprice favorites) plus observation noise. A forecaster that learns the
    features -> outcome mapping can therefore beat the market on both
    calibration and P&L, which is exactly the signal we want to demonstrate.
    """

    def __init__(
        self,
        n_features: int = 8,
        bias_strength: float = 0.6,
        price_noise: float = 0.05,
        seed: int | None = 0,
    ) -> None:
        self.n_features = n_features
        self.bias_strength = bias_strength
        self.price_noise = price_noise
        self.rng = np.random.default_rng(seed)
        # Fixed "world" weights mapping features to the true log-odds.
        self.weights = self.rng.normal(0, 1.0, size=n_features)
        self.intercept = 0.0

    def _true_prob(self, x: np.ndarray) -> np.ndarray:
        return _sigmoid(x @ self.weights + self.intercept)

    def _biased_price(self, p: np.ndarray) -> np.ndarray:
        # Favorite-longshot bias: pull prices toward 0.5 in log-odds space,
        # then add noise. Markets look less confident than the truth.
        logodds = np.log(p / (1 - p))
        distorted = logodds * (1.0 - self.bias_strength)
        distorted = distorted + self.rng.normal(0, self.price_noise, size=p.shape)
        return np.clip(_sigmoid(distorted), 1e-4, 1 - 1e-4)

    def generate(self, n: int, prefix: str = "syn") -> list[Contract]:
        X = self.rng.normal(0, 1.0, size=(n, self.n_features))
        p_true = self._true_prob(X)
        price = self._biased_price(p_true)
        res = (self.rng.random(n) < p_true).astype(int)
        return [
            Contract(
                id=f"{prefix}-{i}",
                features=X[i],
                market_price=float(price[i]),
                resolution=int(res[i]),
                true_prob=float(p_true[i]),
            )
            for i in range(n)
        ]


class MarketDataAdapter(ABC):
    """Interface for a live market data source.

    Subclass this with a real API client. Keep the return type as
    list[Contract] and the rest of the library works unchanged.
    """

    @abstractmethod
    def fetch_resolved(self, limit: int = 500) -> list[Contract]:
        """Return recently resolved contracts (for training / backtesting)."""

    @abstractmethod
    def fetch_open(self, limit: int = 100) -> list[Contract]:
        """Return currently open contracts (for live forecasting / paper trade)."""


class KalshiAdapter(MarketDataAdapter):
    """Stub. Implement locally where you have network access to Kalshi.

    Sketch:
        - auth, GET /markets (filter by status), GET /markets/{ticker}/history
        - build `features` from price history, volume, time-to-close, and the
          prices of correlated markets (your causal-graph idea lives here)
        - market_price = last yes price / 100
        - resolution from the settled result
    """

    def fetch_resolved(self, limit: int = 500) -> list[Contract]:
        raise NotImplementedError(
            "Plug in the Kalshi API client locally. This sandbox has no network "
            "access to the exchange. The rest of the pipeline is ready for it."
        )

    def fetch_open(self, limit: int = 100) -> list[Contract]:
        raise NotImplementedError("See fetch_resolved.")


def _as_list(value) -> list:
    """Polymarket encodes `outcomes`/`outcomePrices` as JSON-string fields
    (e.g. '["Yes", "No"]'). Accept either the raw list or that string."""
    if isinstance(value, list):
        return value
    if isinstance(value, str) and value:
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, list) else []
        except json.JSONDecodeError:
            return []
    return []


def _to_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _binary_yes_index(market: dict) -> Optional[int]:
    """Index of the positive ("YES") outcome for a 2-outcome market, or None if
    the market is not binary. Prefers an explicit "yes"; otherwise treats the
    first outcome as the positive class, so Over/Under, team-vs-team, and other
    two-way markets are usable binary contracts (YES = outcomes[idx]). Shared by
    the contract mapper and the token-id lookup so they always agree."""
    outcomes = [str(o).strip().lower() for o in _as_list(market.get("outcomes"))]
    if len(outcomes) != 2:
        return None
    return outcomes.index("yes") if "yes" in outcomes else 0


def yes_token_id_from_market(market: dict) -> Optional[str]:
    """The CLOB token id of the YES share, used to query price history. Pure."""
    yes_idx = _binary_yes_index(market)
    token_ids = _as_list(market.get("clobTokenIds"))
    if yes_idx is None or len(token_ids) <= yes_idx:
        return None
    return str(token_ids[yes_idx])


def parse_iso_to_unix(value) -> Optional[float]:
    """ISO-8601 timestamp (with optional trailing 'Z') -> unix seconds, or None."""
    if not value:
        return None
    try:
        from datetime import datetime

        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except (ValueError, TypeError):
        return None


def price_from_history(history: list[dict], target_ts: Optional[float]) -> Optional[float]:
    """Pick a YES price from a CLOB price-history series. Pure (offline-testable).

    Each point is `{"t": <unix seconds>, "p": <price>}`. Returns the price of
    the latest point at or before `target_ts` (the most recent quote as of that
    moment); if every point is after `target_ts`, returns the earliest point. If
    `target_ts` is None, returns the last (most recent) point. None for an empty
    series.
    """
    points = sorted(
        ({"t": _to_float(h.get("t"), default=float("nan")), "p": _to_float(h.get("p"), default=float("nan"))}
         for h in history),
        key=lambda h: h["t"],
    )
    points = [h for h in points if np.isfinite(h["t"]) and np.isfinite(h["p"])]
    if not points:
        return None
    if target_ts is None:
        return float(points[-1]["p"])
    eligible = [h for h in points if h["t"] <= target_ts]
    chosen = eligible[-1] if eligible else points[0]
    return float(chosen["p"])


def contract_from_polymarket_market(market: dict) -> Optional[Contract]:
    """Map one Polymarket Gamma `markets` record to a Contract, or None to skip.

    Pure (no network) so it can be unit-tested on captured JSON. Skips markets
    that are not binary Yes/No or whose YES side cannot be identified.

    The features are the observable, non-leaking numeric signals the API
    exposes (liquidity, volume, spread, best bid/ask). `market_price` is the
    YES price; `resolution` is set only for closed markets that have settled to
    a 0/1 YES price.

    Caveat for backtesting: a *closed* market's `outcomePrices` are the settled
    0/1 values, so `market_price` then equals `resolution`. To measure a real
    edge over the market you want a YES price snapshot from *before* resolution.
    `PolymarketAdapter(with_price_history=True)` fills that in from the CLOB
    price-history endpoint; this function falls back to `lastTradePrice` if a
    snapshot is not supplied. The feature/label plumbing here is otherwise ready
    to score.
    """
    prices = [_to_float(p, default=float("nan")) for p in _as_list(market.get("outcomePrices"))]
    yes_idx = _binary_yes_index(market)
    if yes_idx is None or len(prices) != 2:
        return None  # only binary Yes/No markets
    yes_price = prices[yes_idx]
    if not np.isfinite(yes_price):
        return None

    closed = bool(market.get("closed", False))
    resolution: Optional[int] = None
    if closed and (yes_price <= 0.02 or yes_price >= 0.98):
        resolution = int(yes_price >= 0.5)

    # Prefer a live last-trade price over a degenerate settled price when present.
    last = market.get("lastTradePrice")
    market_price = _to_float(last, default=yes_price) if last is not None else yes_price

    # Activity/liquidity signals only. We deliberately exclude bestBid/bestAsk:
    # on a closed market those are post-resolution quotes sitting at the settled
    # value, so they would leak the outcome into the features and fake an edge.
    # A real edge needs non-leaking inputs (news, price-history shape, related
    # markets) -- those plug in here without changing anything downstream.
    features = np.array(
        [
            _to_float(market.get("liquidityNum", market.get("liquidity"))),
            _to_float(market.get("volumeNum", market.get("volume"))),
            _to_float(market.get("volume24hr")),
            _to_float(market.get("spread")),
        ],
        dtype=float,
    )
    close_time = parse_iso_to_unix(
        market.get("endDate") or market.get("endDateIso") or market.get("closedTime")
    )
    return Contract(
        id=str(market.get("id") or market.get("conditionId") or market.get("slug")),
        features=features,
        market_price=market_price,
        resolution=resolution,
        context=market.get("question"),
        metadata={
            "slug": market.get("slug"),
            "closed": closed,
            "venue": "polymarket",
            "close_time": close_time,  # unix seconds; used by temporal_split
        },
    )


class PolymarketAdapter(MarketDataAdapter):
    """Live adapter for Polymarket's public APIs (no auth required).

    Market metadata comes from the Gamma API (`GET {gamma}/markets`), mapped via
    `contract_from_polymarket_market`. For *resolved* markets the settled price
    is a degenerate 0/1, so with `with_price_history=True` (the default) the
    adapter also queries the CLOB price-history endpoint for the YES token and
    overwrites `market_price` with a snapshot from `snapshot_lead_seconds`
    before close. That gives a genuine pre-resolution price for backtesting:
    something a forecaster can actually have an edge over.

    Needs outbound network, so it raises a clear error in a no-network sandbox;
    the parsing and snapshot-selection it depends on (`contract_from_polymarket_market`,
    `yes_token_id_from_market`, `price_from_history`) are pure and offline-tested.
    """

    BASE_URL = "https://gamma-api.polymarket.com"
    CLOB_URL = "https://clob.polymarket.com"
    PAGE_SIZE = 100  # Gamma caps `limit` per request at 100, so we paginate with `offset`.
    # A browser-like User-Agent: the default Python-urllib UA is Cloudflare-blocked (403).
    HEADERS = {
        "Accept": "application/json",
        "User-Agent": "Mozilla/5.0 (compatible; predmarket-rl/0.1; +https://github.com/)",
    }

    def __init__(
        self,
        base_url: str | None = None,
        clob_url: str | None = None,
        with_price_history: bool = True,
        snapshot_lead_seconds: float = 86_400.0,  # one day before close
        fidelity_minutes: int = 60,
        min_volume: float = 0.0,
        timeout: float = 20.0,
        history_timeout: float = 12.0,
    ) -> None:
        self.base_url = (base_url or self.BASE_URL).rstrip("/")
        self.clob_url = (clob_url or self.CLOB_URL).rstrip("/")
        self.with_price_history = with_price_history
        self.snapshot_lead_seconds = snapshot_lead_seconds
        self.fidelity_minutes = fidelity_minutes
        # Server-side liquidity filter. Illiquid markets have no CLOB price
        # history, so a pre-resolution snapshot is impossible -- filtering by
        # volume up front is what makes the backtest funnel actually fill.
        self.min_volume = min_volume
        self.timeout = timeout
        self.history_timeout = history_timeout  # shorter; one slow market shouldn't stall the run

    def _get_json(self, url: str, timeout: float | None = None):
        req = urllib.request.Request(url, headers=self.HEADERS)
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:  # pragma: no cover - needs network
            body = ""
            try:
                body = e.read(300).decode("utf-8", "replace")
            except Exception:
                pass
            raise RuntimeError(
                f"Polymarket returned HTTP {e.code} for {url}. The server is reachable "
                "but rejected the request (a blocked User-Agent, rate limiting, or "
                f"changed params). Body: {body!r}"
            ) from e
        except OSError as e:  # pragma: no cover - needs network
            # Covers URLError (no DNS/TLS), socket TimeoutError (read timed out),
            # and connection resets. urllib does not wrap read timeouts in URLError.
            reason = getattr(e, "reason", e)
            raise RuntimeError(
                f"Could not complete request to {url} ({reason}). Network down, timeout, "
                "or the endpoint is unreachable -- run where outbound HTTPS works."
            ) from e

    def _get_markets(self, closed: bool, limit: int) -> list[dict]:
        """Fetch up to `limit` markets, paginating with `offset` (Gamma caps a
        single request at ~PAGE_SIZE). Returns the raw market dicts."""
        results: list[dict] = []
        while len(results) < limit:
            want = min(self.PAGE_SIZE, limit - len(results))
            params = {
                "closed": str(closed).lower(),
                "limit": want,
                "offset": len(results),
                "order": "volumeNum",
                "ascending": "false",
            }
            if self.min_volume > 0:
                params["volume_num_min"] = self.min_volume
            payload = self._get_json(f"{self.base_url}/markets?" + urllib.parse.urlencode(params))
            batch = payload.get("data", payload) if isinstance(payload, dict) else payload
            if not batch:
                break  # no more pages
            results.extend(batch)
            if len(batch) < want:
                break  # last (partial) page
        return results[:limit]

    def _price_history(self, token_id: str, start_ts=None, end_ts=None) -> list[dict]:
        """YES-token price history from the CLOB. For long-closed markets the
        relative `interval=max` returns nothing, so query an explicit
        startTs/endTs window when both are known."""
        params: dict = {"market": token_id, "fidelity": self.fidelity_minutes}
        if start_ts is not None and end_ts is not None:
            params["startTs"] = int(start_ts)
            params["endTs"] = int(end_ts)
        else:
            params["interval"] = "max"
        payload = self._get_json(
            f"{self.clob_url}/prices-history?" + urllib.parse.urlencode(params),
            timeout=self.history_timeout,
        )
        if isinstance(payload, dict):
            return payload.get("history", [])
        return payload or []

    @staticmethod
    def _market_window(market: dict) -> tuple[Optional[float], Optional[float]]:
        """(start, close) unix seconds for a market; start falls back to ~400d
        before close if no start date is present."""
        close_ts = parse_iso_to_unix(
            market.get("endDate") or market.get("endDateIso") or market.get("closedTime")
        )
        start_ts = parse_iso_to_unix(
            market.get("startDate") or market.get("startDateIso") or market.get("createdAt")
        )
        if close_ts is not None and start_ts is None:
            start_ts = close_ts - 400 * 86_400.0
        return start_ts, close_ts

    def _apply_price_snapshot(self, contract: Contract, market: dict) -> bool:
        """Replace a resolved contract's degenerate settled price with a real
        pre-resolution snapshot, in place. Returns True if applied; best-effort
        (returns False, never raises) if the token id, window, or history is
        unavailable."""
        token_id = yes_token_id_from_market(market)
        _, close_ts = self._market_window(market)
        if token_id is None or close_ts is None:
            return False
        # Only the window around the snapshot target is needed -- the CLOB caps
        # how long a startTs/endTs range can be for a given fidelity.
        target = close_ts - self.snapshot_lead_seconds
        try:
            hist = self._price_history(token_id, target - 3 * 86_400.0, close_ts)
        except RuntimeError:
            return False
        snap = price_from_history(hist, target)
        if snap is None:
            return False
        contract.market_price = float(np.clip(snap, 1e-6, 1 - 1e-6))
        contract.metadata["price_is_pre_resolution_snapshot"] = True
        contract.metadata["snapshot_lead_seconds"] = self.snapshot_lead_seconds
        return True

    def fetch_resolved_multilead(self, limit: int, leads_seconds: list[float]) -> dict[float, list[Contract]]:
        """Fetch resolved markets once, fetch each YES-token price history once,
        and derive a contract set for every snapshot lead from that single
        history. Far fewer CLOB calls than fetching per lead, and the same
        markets appear at every lead. Records a funnel in `self.last_stats`.
        """
        raw = self._get_markets(closed=True, limit=limit)
        out: dict[float, list[Contract]] = {lead: [] for lead in leads_seconds}
        stats = {"raw": len(raw), "binary": 0, "resolved": 0, "with_history": 0, "snapshot_errors": 0}
        # One window covering every lead (the CLOB caps how long a range can be),
        # so a single history fetch serves all leads.
        max_lead = max(leads_seconds) if leads_seconds else 0.0
        for m in raw:
            base = contract_from_polymarket_market(m)
            if base is None:
                continue
            stats["binary"] += 1
            if not base.is_resolved:
                continue
            stats["resolved"] += 1
            token_id = yes_token_id_from_market(m)
            _, close_ts = self._market_window(m)
            if token_id is None or close_ts is None:
                continue
            try:
                hist = self._price_history(token_id, close_ts - max_lead - 3 * 86_400.0, close_ts)
            except RuntimeError:
                stats["snapshot_errors"] += 1
                continue
            if not hist:
                continue
            stats["with_history"] += 1
            for lead in leads_seconds:
                snap = price_from_history(hist, close_ts - lead)
                if snap is None:
                    continue
                out[lead].append(
                    Contract(
                        id=base.id,
                        features=base.features.copy(),
                        market_price=float(np.clip(snap, 1e-6, 1 - 1e-6)),
                        resolution=base.resolution,
                        context=base.context,
                        metadata={
                            **base.metadata,
                            "price_is_pre_resolution_snapshot": True,
                            "snapshot_lead_seconds": lead,
                        },
                    )
                )
        self.last_stats = stats
        return out

    def _fetch(self, closed: bool, limit: int, snapshot: bool) -> list[Contract]:
        markets = self._get_markets(closed=closed, limit=limit)
        # Funnel counters so a caller can see where markets are lost.
        stats = {"raw": len(markets), "binary": 0, "resolved": 0, "snapshotted": 0}
        contracts: list[Contract] = []
        for m in markets:
            c = contract_from_polymarket_market(m)
            if c is None:
                continue  # not a binary Yes/No market
            stats["binary"] += 1
            if c.is_resolved:
                stats["resolved"] += 1
            if snapshot and c.is_resolved and self._apply_price_snapshot(c, m):
                stats["snapshotted"] += 1
            contracts.append(c)
        self.last_stats = stats
        return contracts

    def fetch_resolved(self, limit: int = 500) -> list[Contract]:
        contracts = self._fetch(closed=True, limit=limit, snapshot=self.with_price_history)
        return [c for c in contracts if c.is_resolved]

    def fetch_open(self, limit: int = 100) -> list[Contract]:
        # Open markets already have a live price; no snapshot needed.
        return self._fetch(closed=False, limit=limit, snapshot=False)


class CSVReplayAdapter:
    """Load resolved contracts from a CSV for offline backtesting.

    Expected columns: id, market_price, resolution, and any number of feature
    columns named feat_0, feat_1, ... Optional: context.
    """

    def __init__(self, path: str) -> None:
        self.path = path

    def fetch_resolved(self, limit: int | None = None) -> list[Contract]:
        contracts: list[Contract] = []
        with open(self.path, newline="") as f:
            reader = csv.DictReader(f)
            feat_cols = sorted(
                [c for c in reader.fieldnames or [] if c.startswith("feat_")],
                key=lambda c: int(c.split("_")[1]),
            )
            for row in reader:
                feats = np.array([float(row[c]) for c in feat_cols])
                contracts.append(
                    Contract(
                        id=row["id"],
                        features=feats,
                        market_price=float(row["market_price"]),
                        resolution=int(row["resolution"]),
                        context=row.get("context"),
                    )
                )
                if limit is not None and len(contracts) >= limit:
                    break
        return contracts
