"""Baseline backend: an OpenAI-compatible chat server (llama.cpp, llama-swap, vLLM).

Asks for one token with `top_logprobs` and reads the probability of each option letter.
Letters missing from the top-k get a small floor so no option has zero probability.
Standard library only.

Transport is direct: environment proxies are ignored and redirects are not followed, so
requests go only to the configured URL. Each item has a total time budget across all its
order requests (`ITEM_BUDGET_S`), on top of the per-request timeout.
"""

from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

import numpy as np

from jev_eval.llm import LETTERS, ordered_average, render
from jev_eval.orders import OrderPolicy, PromptMemo
from jev_eval.metrics import Vec
from jev_eval.schema import Item


# Total seconds one item may spend across all its order requests; must match
# `ITEM_BUDGET` in serve/jev/src/llm.rs.
ITEM_BUDGET_S = 600.0


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse every redirect; urllib then raises the 3xx as an HTTPError."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


# Direct transport: no environment proxies (an empty ProxyHandler), no redirects.
_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


@dataclass(frozen=True)
class ServerConfig:
    """Server settings. `floor` is the probability given to letters outside the top-k.

    `orders`, `order_cap`, `order_seed` and `memo` work as in `LlmConfig`.
    """

    base_url: str = "http://localhost:8080/v1"
    model: str = "qwen3.6-35b-a3b"
    rotations: int = 2
    max_state_chars: int = 4000
    top_logprobs: int = 20
    floor: float = 1e-6
    timeout_s: float = 300.0
    orders: str = "rotations"
    order_cap: int = 24
    order_seed: int = 0
    memo: bool = True

    @property
    def policy(self) -> OrderPolicy:
        return OrderPolicy(self.orders, self.rotations, self.order_cap, self.order_seed)


def letter_mass(top: list[dict[str, Any]], k: int, floor: float) -> Vec:
    """Probability per option letter from a top-logprobs list; tokens may carry spaces."""
    mass = np.full(k, 0.0)
    for entry in top:
        token = str(entry.get("token", "")).strip()
        if len(token) == 1 and token in LETTERS[:k]:
            mass[LETTERS.index(token)] += math.exp(float(entry["logprob"]))
    mass = np.maximum(mass, floor)
    return mass / mass.sum()


def parse_top_logprobs(body: dict[str, Any]) -> list[dict[str, Any]]:
    """The first generated token's top-logprobs list from a chat-completions response."""
    try:
        return list(body["choices"][0]["logprobs"]["content"][0]["top_logprobs"])
    except (KeyError, IndexError, TypeError) as e:
        raise ValueError(f"response has no top_logprobs: {json.dumps(body)[:300]}") from e


class ServerLetterLogprob:
    """Predictor backed by an OpenAI-compatible chat-completions endpoint."""

    def __init__(self, cfg: ServerConfig) -> None:
        self._cfg = cfg
        self.name = f"server:{cfg.model}:{cfg.policy.tag}"
        self._score = PromptMemo(self._one_order) if cfg.memo else self._one_order
        self._deadline = math.inf  # set per item by `predict`

    def _request(self, prompt: str) -> dict[str, Any]:
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(f"item exceeded its {ITEM_BUDGET_S:.0f}s budget")
        payload = {
            "model": self._cfg.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1,
            "temperature": 0,
            "logprobs": True,
            "top_logprobs": self._cfg.top_logprobs,
            # Thinking models (Qwen3) must answer directly; ignored by servers that don't know it.
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(
            self._cfg.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with _DIRECT.open(req, timeout=min(self._cfg.timeout_s, remaining)) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"server returned {e.code}: {e.read()[:300]!r}") from e

    def _one_order(self, item: Item) -> Vec:
        body = self._request(render(item, self._cfg.max_state_chars))
        return letter_mass(parse_top_logprobs(body), len(item.options), self._cfg.floor)

    def predict(self, item: Item) -> Vec:
        self._deadline = time.monotonic() + ITEM_BUDGET_S
        try:
            return ordered_average(item, self._cfg.policy, self._score)
        finally:
            self._deadline = math.inf
