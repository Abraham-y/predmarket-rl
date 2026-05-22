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

_EPS = 1e-6
_PROB_RE = re.compile(r"probability\s*[:=]?\s*(-?\d*\.?\d+)\s*(%?)", re.IGNORECASE)
_NUM_RE = re.compile(r"(-?\d*\.?\d+)\s*(%?)")


def parse_probability(text: str, default: float = 0.5) -> float:
    """Pull a probability out of a model's free text. Pure and offline.

    Prefers an explicit "probability: <p>" / "PROBABILITY: <p>"; otherwise takes
    the first number in the text. A value with a "%" sign or > 1 is divided by
    100 ("73%" and "73" both -> 0.73). Falls back to `default` when nothing
    parseable is found, and always clamps to [eps, 1-eps] so downstream log
    scores stay finite.
    """
    if not text:
        return float(min(max(default, _EPS), 1 - _EPS))

    value: float | None = None
    m = _PROB_RE.search(text)
    hit = m or _NUM_RE.search(text)
    if hit:
        v = float(hit.group(1))
        if hit.group(2) == "%" or v > 1.0:
            v /= 100.0
        value = v
    if value is None:
        value = default
    return float(min(max(value, _EPS), 1 - _EPS))


def parse_forecast(text: str, fallback: float = 0.5) -> tuple[float, str]:
    """`parse_probability` plus the rationale (the text with the probability
    line stripped). Kept for the `LLMForecaster` action dict."""
    prob = parse_probability(text, default=fallback)
    rationale = text or ""
    m = _PROB_RE.search(rationale)
    if m:
        rationale = (rationale[: m.start()] + rationale[m.end():]).strip()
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


def make_hf_completer(
    model_name: str,
    device: str = "auto",
    max_new_tokens: int = 256,
    temperature: float = 0.7,
) -> Callable[[str], str]:
    """A local HuggingFace-backed completer: complete(prompt) -> generated text.

    This is the backend the GRPO trainer (predmarket_env.rl) and the WI4 capstone
    use, with one open-weight family across sizes (e.g. Qwen2.5 0.5/1.5/3/7B) as
    the capacity axis. `torch` and `transformers` are lazy-imported and live
    behind the optional `[rl]` extra, so importing predmarket_env never needs a
    GPU; this raises a clear error only when actually called without the deps.

    Args:
        model_name: HF model id (e.g. "Qwen/Qwen2.5-1.5B-Instruct").
        device: passed as device_map (e.g. "auto", "cuda", "cpu").
        max_new_tokens, temperature: generation controls (temperature<=0 => greedy).
    """
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            "make_hf_completer needs the '[rl]' extra (torch, transformers): "
            "pip install -e '.[rl]'. For offline use, make_template_completer()."
        ) from e

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map=device, torch_dtype="auto")

    def complete(prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        inputs = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        ).to(model.device)
        with torch.no_grad():
            out = model.generate(
                inputs,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=temperature if temperature > 0 else None,
                pad_token_id=tokenizer.eos_token_id,
            )
        return tokenizer.decode(out[0][inputs.shape[1]:], skip_special_tokens=True)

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

    Pass a smaller `model` (e.g. "claude-haiku-4-5-20251001") for a quick
    "small vs large" capacity probe by API. NOTE: this path is a *zero-shot*
    capacity check only -- it cannot be RL-finetuned, so it is not the thesis
    result (which requires training a model against the reward; see
    predmarket_env.rl and the WI4 capstone). Use it for a sanity read, not a claim.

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
