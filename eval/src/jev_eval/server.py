"""Baseline backend: an OpenAI-compatible chat server (llama.cpp, llama-swap, vLLM).

Asks for one token with `top_logprobs` and reads the probability of each option letter.
Letters missing from the top-k get a small floor so no option has zero probability.
Standard library only.

Transport is plain HTTP through `http.client`, which never consults environment proxies
and never follows redirects, so requests go only to the configured URL. Each request
has an absolute deadline covering connect, headers and the whole body, enforced by
closing the socket when it passes, and response bodies are capped at
`MAX_RESPONSE_BYTES`. Each item also has a total budget across all its order requests
(`ITEM_BUDGET_S`).
"""

from __future__ import annotations

import http.client
import json
import math
import socket
import threading
import time
import urllib.parse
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


# Largest response body read, success or error; must match `MAX_RESPONSE_BYTES` in
# serve/jev/src/llm.rs. A top-20 logprobs reply is a few KB.
MAX_RESPONSE_BYTES = 1 << 20
_CHUNK = 64 * 1024


def _abort(sock: socket.socket) -> None:
    """Deadline hit: shut the request's socket so any blocked read or write returns at once.

    Takes the socket itself, not the connection: for a closing response `HTTPConnection`
    drops its own `sock` while the response still reads from it.
    """
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:  # already closed because the request finished; nothing left to stop
        return


def _read_capped(resp: http.client.HTTPResponse, deadline: float) -> bytes:
    """The whole body, refusing more than `MAX_RESPONSE_BYTES` or finishing past `deadline`."""
    chunks: list[bytes] = []
    size = 0
    while chunk := resp.read(_CHUNK):
        size += len(chunk)
        if size > MAX_RESPONSE_BYTES:
            raise RuntimeError(f"server response is larger than {MAX_RESPONSE_BYTES} bytes")
        if time.monotonic() > deadline:
            raise TimeoutError("server response did not finish before the deadline")
        chunks.append(chunk)
    if time.monotonic() > deadline:  # EOF can arrive because the watchdog shut the socket
        raise TimeoutError("server response did not finish before the deadline")
    return b"".join(chunks)


def post_json(url: str, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    """POST `payload` to `url` directly and parse the JSON reply, all within `timeout_s`.

    The deadline covers connect, sending, response headers and the whole body: connect is
    bounded by the socket timeout, and from then on a watchdog holding the request's own
    socket shuts it when the deadline passes, whoever is reading from it.
    """
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "http" or not parts.hostname:
        raise ValueError(f"only plain http://host URLs are supported, got {url!r}")
    deadline = time.monotonic() + timeout_s
    conn = http.client.HTTPConnection(parts.hostname, parts.port or 80, timeout=timeout_s)
    resp: http.client.HTTPResponse | None = None
    watchdog: threading.Timer | None = None
    sock: socket.socket | None = None
    try:
        conn.connect()
        sock = conn.sock
        watchdog = threading.Timer(max(0.0, deadline - time.monotonic()), _abort, (sock,))
        watchdog.start()
        conn.request("POST", parts.path or "/", body=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        body = _read_capped(resp, deadline)
    except (OSError, http.client.HTTPException) as e:
        if time.monotonic() >= deadline:
            raise TimeoutError(f"{url}: no complete response within {timeout_s:.0f}s") from e
        raise
    finally:
        if watchdog is not None:
            watchdog.cancel()
        if resp is not None:
            resp.close()
        conn.close()
        if sock is not None:
            sock.close()
    if resp.status != 200:
        raise RuntimeError(f"server returned {resp.status}: {body[:300]!r}")
    return json.loads(body)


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
        self.order_cap = cfg.order_cap
        self.attempts = 0  # requests started, failed ones included
        self.failures = 0

    def _request(self, prompt: str) -> dict[str, Any]:
        self.attempts += 1
        try:
            return self._send(prompt)
        except Exception:
            self.failures += 1
            raise

    def _send(self, prompt: str) -> dict[str, Any]:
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
        url = self._cfg.base_url.rstrip("/") + "/chat/completions"
        return post_json(url, payload, min(self._cfg.timeout_s, remaining))

    def _one_order(self, item: Item) -> Vec:
        body = self._request(render(item, self._cfg.max_state_chars))
        return letter_mass(parse_top_logprobs(body), len(item.options), self._cfg.floor)

    def predict(self, item: Item) -> Vec:
        self._deadline = time.monotonic() + ITEM_BUDGET_S
        try:
            return ordered_average(item, self._cfg.policy, self._score)
        finally:
            self._deadline = math.inf
