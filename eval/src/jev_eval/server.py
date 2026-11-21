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
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

from jev_eval.llm import LETTERS, ordered_average, render
from jev_eval.orders import OrderPolicy, PromptMemo
from jev_eval.metrics import Vec, check_distribution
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


def post(url: str, payload: dict[str, Any], timeout_s: float) -> bytes:
    """POST `payload` as JSON to `url` directly and return the 200 body, all within `timeout_s`.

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
    return body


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


def letter_mass(top: list[tuple[str, float]], k: int, floor: float) -> Vec:
    """Probability per option letter from (token, logprob) pairs; tokens may carry spaces."""
    mass = np.full(k, 0.0)
    for token, logprob in top:
        i = _letter_index(token, k)
        if i is not None:
            mass[i] += math.exp(logprob)
    mass = np.maximum(mass, floor)
    return mass / mass.sum()


def has_letter(top: list[tuple[str, float]], k: int) -> bool:
    """Whether any token names one of the first `k` letters; if none does, `letter_mass` is
    the uniform floor, not scored evidence. As `has_letter` in serve/core/src/letters.rs."""
    return any(_letter_index(token, k) is not None for token, _ in top)


def _letter_index(token: str, k: int) -> int | None:
    letter = token.strip()
    return LETTERS.index(letter) if len(letter) == 1 and letter in LETTERS[:k] else None


def parse_top_logprobs(body: object) -> list[tuple[str, float]]:
    """The first generated token's top-logprobs as (token, logprob) pairs.

    Same contract as `parse_top_logprobs` in serve/jev/src/llm.rs: each entry is an
    object with a finite, non-positive numeric `logprob` and an optional string `token`
    (default ""). Anything else is a ValueError.
    """
    try:
        top = body["choices"][0]["logprobs"]["content"][0]["top_logprobs"]  # type: ignore[index]
    except (KeyError, IndexError, TypeError) as e:
        raise ValueError(f"response has no top_logprobs: {json.dumps(body)[:300]}") from e
    if not isinstance(top, list):
        raise ValueError(f"malformed top_logprobs: not a list: {json.dumps(top)[:300]}")
    return [_entry(e) for e in top]


def _entry(entry: object) -> tuple[str, float]:
    if not isinstance(entry, dict):
        raise ValueError(f"malformed top_logprobs entry: {json.dumps(entry)[:100]}")
    token, logprob = entry.get("token", ""), entry.get("logprob")
    if not isinstance(token, str) or isinstance(logprob, bool) or not isinstance(logprob, int | float):
        raise ValueError(f"malformed top_logprobs entry: {json.dumps(entry)[:100]}")
    try:
        value = float(logprob)  # a huge JSON integer overflows here
    except OverflowError as e:
        raise ValueError(f"top_logprobs logprob out of range: {str(logprob)[:40]}") from e
    if not math.isfinite(value) or value > 0.0:
        raise ValueError(f"top_logprobs logprob {value} is not a finite log probability <= 0")
    return token, value


def letter_probabilities(raw: bytes, k: int, floor: float) -> tuple[Vec, bool]:
    """A response body as `k` checked letter probabilities and whether any letter was named
    (see `has_letter`), or a ValueError for any bad body."""
    try:
        body = json.loads(raw)  # JSONDecodeError and UnicodeDecodeError are ValueErrors
    except RecursionError as e:  # deeply nested JSON
        raise ValueError("response JSON nests too deeply") from e
    top = parse_top_logprobs(body)
    p = letter_mass(top, k, floor)
    check_distribution(p, k)
    return p, has_letter(top, k)


@dataclass(frozen=True)
class Usage:
    """What a server scorer has done, counted by this adapter (not observed on the server).

    Every order it was asked to score ends in exactly one of `skipped`,
    `transport_errors`, `invalid_responses` or `ok`, and
    `sent == transport_errors + invalid_responses + ok`; `no_letter_mass` is the part of
    `ok` that is only the uniform floor. Same fields as `Usage` in
    serve/jev/src/llm.rs.
    """

    order_cap: int
    skipped: int = 0  # refused locally before dispatch: the item's budget was spent
    sent: int = 0  # dispatched to the server
    transport_errors: int = 0  # connect, timeout, non-200, oversize or unreadable body
    invalid_responses: int = 0  # whole body received but no valid letter distribution
    ok: int = 0  # orders scored
    no_letter_mass: int = 0  # of `ok`: no option letter named, so only the uniform floor


def stage_summary(stage: str, started: float, usage: Usage | None, *, failed: bool) -> str:
    """One line: a stage's wall-clock time and 35B usage, marked partial if it failed."""
    label = f"{stage} (partial: run failed)" if failed else stage
    spent = f"; 35B {asdict(usage)}" if usage is not None else ""
    return f"{label}: {time.monotonic() - started:.1f}s{spent}"


class ServerLetterLogprob:
    """Predictor backed by an OpenAI-compatible chat-completions endpoint."""

    def __init__(self, cfg: ServerConfig) -> None:
        self._cfg = cfg
        self.name = f"server:{cfg.model}:{cfg.policy.tag}"
        self._score = PromptMemo(self._one_order) if cfg.memo else self._one_order
        self._deadline = math.inf  # set per item by `predict`
        self.usage = Usage(order_cap=cfg.order_cap)

    def _count(self, field: str) -> None:
        self.usage = replace(self.usage, **{field: getattr(self.usage, field) + 1})

    def _request(self, prompt: str) -> bytes:
        """Dispatch one prompt and return the raw body, unless the item's budget is spent."""
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            self._count("skipped")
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
        self._count("sent")
        try:
            return post(url, payload, min(self._cfg.timeout_s, remaining))
        except (OSError, RuntimeError, ValueError, http.client.HTTPException):
            self._count("transport_errors")
            raise

    def _one_order(self, item: Item) -> Vec:
        raw = self._request(render(item, self._cfg.max_state_chars))
        try:
            p, lettered = letter_probabilities(raw, len(item.options), self._cfg.floor)
        except ValueError:
            self._count("invalid_responses")
            raise
        self._count("ok")  # only once valid probabilities exist
        if not lettered:
            self._count("no_letter_mass")
        return p

    def predict(self, item: Item) -> Vec:
        self._deadline = time.monotonic() + ITEM_BUDGET_S
        try:
            return ordered_average(item, self._cfg.policy, self._score)
        finally:
            self._deadline = math.inf
