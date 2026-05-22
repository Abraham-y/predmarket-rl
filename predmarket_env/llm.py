"""LLM backends for the forecasting agent.

`LLMForecaster` (in agents.py) is backend-agnostic: it takes a
`complete(prompt: str) -> str` callable and parses a probability out of the
returned text. This module provides the parser and the two backends:

    make_anthropic_completer  -- a real Claude backend. Needs the `anthropic`
        package and ANTHROPIC_API_KEY, so it only runs where there is network
        access. The fixed forecasting instructions go in a cached system prompt
        so repeated calls only pay for the cached prefix once.
    make_template_completer   -- a deterministic, offline stand-in. It runs
        anywhere with no network and lets the LLM agent path be tested and
        demoed without a key. It does not actually reason; it maps the
        market-implied price (or a fixed prior) to a forecast, which is enough
        to exercise prompt-building, parsing, position sizing and scoring.

Keeping the real backend behind a factory and an optional import preserves the
repo's "runs offline with no network" property: importing predmarket_env never
imports `anthropic`.
"""

from __future__ import annotations

import os
import re
from typing import Callable

# Default Claude model for the real backend. Override via make_anthropic_completer(model=...).
DEFAULT_ANTHROPIC_MODEL = "claude-opus-4-7"

SYSTEM_PROMPT = (
    "You are a calibrated forecaster scoring binary prediction-market "
    "contracts. You will be given the available evidence for one contract and "
    "must estimate the probability that it resolves YES. Your score is a proper "
    "scoring rule anchored to the real resolution, so report your honest belief "
    "rather than a confident-sounding number: being calibrated is what wins. "
    'Always answer with a line of the exact form "PROBABILITY: <p>" where <p> is '
    "a decimal in [0, 1], followed by one or two sentences of rationale."
)

_PROB_RE = re.compile(r"probability\s*[:=]?\s*(-?\d*\.?\d+)\s*(%?)", re.IGNORECASE)
_FALLBACK_RE = re.compile(r"(\d*\.?\d+)\s*%?")


def parse_forecast(text: str, fallback: float = 0.5) -> tuple[float, str]:
    """Pull a probability and a rationale out of a model's free text.

    Looks for a "PROBABILITY: <p>" line first; if <p> looks like a percentage
    (has a % sign or is > 1), it is divided by 100. Falls back to the first
    bare number in the text, then to `fallback`. The rationale is the full text
    with the probability line stripped. Always returns a probability in [0, 1].
    """
    if not text:
        return float(min(max(fallback, 0.0), 1.0)), ""

    prob: float | None = None
    m = _PROB_RE.search(text)
    if m:
        value = float(m.group(1))
        if m.group(2) == "%" or value > 1.0:
            value /= 100.0
        prob = value
    else:
        m2 = _FALLBACK_RE.search(text)
        if m2:
            value = float(m2.group(1))
            prob = value / 100.0 if value > 1.0 else value

    if prob is None:
        prob = fallback
    prob = float(min(max(prob, 0.0), 1.0))

    rationale = text
    if m:
        rationale = (text[: m.start()] + text[m.end():]).strip()
    return prob, rationale


def make_template_completer(prior: float = 0.5, anchor_to_price: bool = True) -> Callable[[str], str]:
    """An offline completer that needs no network or API key.

    It reads the market-implied probability out of the prompt (the line
    `LLMForecaster.build_prompt` writes) and echoes a forecast slightly pulled
    toward 0.5, mimicking a cautious model that mostly trusts the market. If no
    price is present it returns `prior`. This is a test/demo stand-in, not a
    real forecaster -- swap in make_anthropic_completer for genuine reasoning.
    """
    price_re = re.compile(r"market-implied probability:\s*(\d*\.?\d+)", re.IGNORECASE)

    def complete(prompt: str) -> str:
        p = prior
        if anchor_to_price:
            m = price_re.search(prompt)
            if m:
                price = float(m.group(1))
                p = 0.5 + 0.85 * (price - 0.5)  # shade toward 0.5
        p = min(max(p, 0.0), 1.0)
        return f"PROBABILITY: {p:.3f}\nRationale: anchored to the market with mild regularization."

    return complete


def make_anthropic_completer(
    model: str = DEFAULT_ANTHROPIC_MODEL,
    max_tokens: int = 1024,
    system: str = SYSTEM_PROMPT,
    client=None,
) -> Callable[[str], str]:
    """A real Claude-backed completer: complete(prompt) -> response text.

    Requires the `anthropic` package and ANTHROPIC_API_KEY in the environment
    (or a pre-built `client`). The fixed `system` instructions carry a
    cache_control breakpoint, so across many contracts only the per-contract
    prompt is billed at full price after the first call.

    This is the drop-in that turns predmarket_env into a live LLM-forecasting
    environment; everything else (env, metrics, eval, the gameable-reward
    contrast) is unchanged.
    """
    if client is None:
        try:
            import anthropic
        except ImportError as e:  # pragma: no cover - exercised only without the dep
            raise ImportError(
                "make_anthropic_completer needs the 'anthropic' package: "
                "pip install anthropic (or install this repo's [llm] extra). "
                "For offline use, pass make_template_completer() instead."
            ) from e
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Export it, pass a configured "
                "`client`, or use make_template_completer() offline."
            )
        client = anthropic.Anthropic()

    def complete(prompt: str) -> str:
        response = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=[
                {
                    "type": "text",
                    "text": system,
                    "cache_control": {"type": "ephemeral"},  # cache the fixed instructions
                }
            ],
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in response.content if block.type == "text")

    return complete
