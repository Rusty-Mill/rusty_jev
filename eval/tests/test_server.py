import json
import math
import socket
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from jev_eval.schema import Item, Kind
from jev_eval.metrics import check_distribution
from jev_eval.server import (
    MAX_RESPONSE_BYTES,
    ServerConfig,
    ServerLetterLogprob,
    Usage,
    letter_mass,
    letter_probabilities,
    parse_top_logprobs,
    post,
    stage_summary,
)


def top(**probs: float) -> list[dict[str, object]]:
    return [{"token": t, "logprob": math.log(p)} for t, p in probs.items()]


def test_letter_mass_merges_spaced_tokens_and_floors_missing() -> None:
    entries = [("A", math.log(0.5)), ("B", math.log(0.2)), (" A", math.log(0.1)), ("Z", 0.0)]
    p = letter_mass(entries, 3, floor=1e-6)
    assert p[0] == pytest.approx(0.6 / 0.8, rel=1e-4)
    assert p[2] > 0


def test_parse_rejects_missing_logprobs() -> None:
    with pytest.raises(ValueError):
        parse_top_logprobs({"choices": [{"message": {"content": "A"}}]})


class Handler(BaseHTTPRequestHandler):
    requests: list[dict[str, object]] = []

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Handler.requests.append(body)
        # Always favour whatever option is lettered B: a pure position bias.
        payload = {"choices": [{"logprobs": {"content": [{"top_logprobs": top(B=0.9, A=0.1)}]}}]}
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: object) -> None:
        pass


def test_server_predictor_round_trip_and_rotation() -> None:
    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        cfg = ServerConfig(base_url=f"http://127.0.0.1:{srv.server_port}/v1", model="m", rotations=2)
        item = Item("x", Kind.NOUL, "s", "q", ("yes", "no"), (1, 0))
        p = ServerLetterLogprob(cfg).predict(item)
        assert p == pytest.approx([0.5, 0.5], abs=1e-3)  # rotation cancels the B bias
        sent = Handler.requests[-1]
        assert sent["max_tokens"] == 1 and sent["logprobs"] is True and sent["model"] == "m"
    finally:
        srv.shutdown()


class Redirect(BaseHTTPRequestHandler):
    """Answers every POST with a 307 to `target`; counts the hits it gets."""

    target = ""
    hits = 0

    def do_POST(self) -> None:  # noqa: N802
        type(self).hits += 1
        self.send_response(307)
        self.send_header("Location", type(self).target)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *args: object) -> None:
        pass


class Counting(Handler):
    """The real answer, counting the hits it gets."""

    hits = 0

    def do_POST(self) -> None:  # noqa: N802
        type(self).hits += 1
        super().do_POST()


def started(handler: type[BaseHTTPRequestHandler]) -> HTTPServer:
    srv = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


ITEM = Item("x", Kind.NOUL, "s", "q", ("yes", "no"), (1, 0))


def test_redirects_are_not_followed() -> None:
    target, redirect = started(Counting), started(Redirect)
    Counting.hits = Redirect.hits = 0
    Redirect.target = f"http://127.0.0.1:{target.server_port}/v1/chat/completions"
    try:
        cfg = ServerConfig(base_url=f"http://127.0.0.1:{redirect.server_port}/v1", model="m")
        with pytest.raises(RuntimeError, match="307"):
            ServerLetterLogprob(cfg).predict(ITEM)
        assert Redirect.hits == 1
        assert Counting.hits == 0, "the redirect target was contacted"
    finally:
        target.shutdown()
        redirect.shutdown()


def test_environment_proxies_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    """A proxy named in the environment never sees the request; the server does."""
    proxy, target = started(Redirect), started(Counting)
    Redirect.hits = Counting.hits = 0
    for name in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, f"http://127.0.0.1:{proxy.server_port}")
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    try:
        cfg = ServerConfig(base_url=f"http://127.0.0.1:{target.server_port}/v1", model="m", rotations=1)
        ServerLetterLogprob(cfg).predict(ITEM)
        assert Counting.hits == 1
        assert Redirect.hits == 0, "the request went through the environment proxy"
    finally:
        proxy.shutdown()
        target.shutdown()


def test_a_spent_item_budget_stops_before_any_request(monkeypatch: pytest.MonkeyPatch) -> None:
    from jev_eval import server

    target = started(Counting)
    Counting.hits = 0
    monkeypatch.setattr(server, "ITEM_BUDGET_S", 0.0)
    try:
        cfg = ServerConfig(base_url=f"http://127.0.0.1:{target.server_port}/v1", model="m")
        with pytest.raises(RuntimeError, match="budget"):
            ServerLetterLogprob(cfg).predict(ITEM)
        assert Counting.hits == 0
    finally:
        target.shutdown()


def raw_server(respond: Callable[[socket.socket], None]) -> str:
    """Loopback server that reads one request, then hands the socket to `respond`."""
    listener = socket.create_server(("127.0.0.1", 0))

    def run() -> None:
        conn, _ = listener.accept()
        with conn:
            conn.recv(65536)
            try:
                respond(conn)
            except OSError:  # the client hung up first, which is what these tests provoke
                return

    threading.Thread(target=run, daemon=True).start()
    return f"http://127.0.0.1:{listener.getsockname()[1]}/v1/chat/completions"


def trickle(conn: socket.socket) -> None:
    conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\n")
    for _ in range(100):
        conn.sendall(b" ")
        time.sleep(0.05)


def trickle_closing(conn: socket.socket) -> None:
    """A closing response with no length: the body runs until the server hangs up."""
    conn.sendall(b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n")
    for _ in range(100):
        conn.sendall(b" ")
        time.sleep(0.05)


def slow_headers(conn: socket.socket) -> None:
    for byte in b"HTTP/1.1 200 OK\r\nX-Slow: " + b"a" * 100:
        conn.sendall(bytes([byte]))
        time.sleep(0.05)


def oversize(status: str) -> Callable[[socket.socket], None]:
    def respond(conn: socket.socket) -> None:
        size = MAX_RESPONSE_BYTES + 1
        conn.sendall(f"HTTP/1.1 {status}\r\nContent-Length: {size}\r\n\r\n".encode())
        conn.sendall(b" " * size)
        # Close only after the client hangs up (EOF), skipping any request bytes the first
        # recv missed; closing earlier races the client's read with a reset.
        while conn.recv(4096):
            pass

    return respond


@pytest.mark.parametrize(
    "respond", [trickle, trickle_closing, slow_headers], ids=["trickled-body", "trickled-closing-body", "trickled-headers"]
)
def test_the_deadline_covers_headers_and_the_whole_body(respond: Callable[[socket.socket], None]) -> None:
    """Each read arrives well inside the timeout, but the whole response does not."""
    url = raw_server(respond)
    start = time.monotonic()
    with pytest.raises(TimeoutError):
        post(url, {}, timeout_s=0.5)
    assert time.monotonic() - start < 2.0


@pytest.mark.parametrize("status", ["200 OK", "500 Internal Server Error"])
def test_oversize_bodies_are_refused_on_success_and_error(status: str) -> None:
    with pytest.raises(RuntimeError, match="larger than"):
        post(raw_server(oversize(status)), {}, timeout_s=5.0)


def test_only_plain_http_urls_are_accepted() -> None:
    with pytest.raises(ValueError, match="plain http"):
        post("https://127.0.0.1/v1", {}, timeout_s=1.0)


def test_usage_separates_skipped_transport_invalid_and_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    from jev_eval import server

    good, bad_body = started(Counting), raw_server(lambda c: c.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}"))
    try:
        cfg = ServerConfig(base_url=f"http://127.0.0.1:{good.server_port}/v1", model="m", rotations=2)
        scorer = ServerLetterLogprob(cfg)
        scorer.predict(ITEM)  # two orders scored
        monkeypatch.setattr(server, "ITEM_BUDGET_S", 0.0)
        with pytest.raises(RuntimeError, match="budget"):
            scorer.predict(Item("y", Kind.NOUL, "s", "other", ("yes", "no"), (1, 0)))
        assert scorer.usage == Usage(order_cap=24, skipped=1, sent=2, ok=2)
        monkeypatch.setattr(server, "ITEM_BUDGET_S", 600.0)

        dead = ServerLetterLogprob(ServerConfig(base_url="http://127.0.0.1:9/v1", model="m"))
        with pytest.raises(OSError):
            dead.predict(ITEM)
        assert dead.usage == Usage(order_cap=24, sent=1, transport_errors=1)

        invalid = ServerLetterLogprob(ServerConfig(base_url=bad_body.removesuffix("/chat/completions"), model="m"))
        with pytest.raises(ValueError, match="top_logprobs"):
            invalid.predict(ITEM)
        assert invalid.usage == Usage(order_cap=24, sent=1, invalid_responses=1)
    finally:
        good.shutdown()


def test_stage_summary_marks_partial_runs() -> None:
    usage = Usage(order_cap=24, sent=3, ok=2, transport_errors=1)
    done = stage_summary("fit", time.monotonic(), usage, failed=False)
    assert done.startswith("fit: ") and "'transport_errors': 1" in done
    assert stage_summary("fit", time.monotonic(), usage, failed=True).startswith("fit (partial: run failed): ")
    assert "35B" not in stage_summary("python scoring", time.monotonic(), None, failed=False)


def reply(top_logprobs: object) -> dict[str, object]:
    return {"choices": [{"logprobs": {"content": [{"top_logprobs": top_logprobs}]}}]}


@pytest.mark.parametrize(
    "top_logprobs",
    [
        "A",
        ["A"],
        [{"token": "A"}],
        [{"token": "A", "logprob": "-0.1"}],
        [{"token": "A", "logprob": True}],
        [{"token": 1, "logprob": -0.1}],
    ],
)
def test_malformed_entries_are_refused(top_logprobs: object) -> None:
    with pytest.raises(ValueError, match="malformed"):
        parse_top_logprobs(reply(top_logprobs))


def test_a_missing_token_defaults_to_empty_as_in_rust() -> None:
    assert parse_top_logprobs(reply([{"logprob": -1}])) == [("", -1.0)]


def _body(top_logprobs_json: str) -> bytes:
    return (
        '{"choices":[{"logprobs":{"content":[{"top_logprobs":%s}]}}]}' % top_logprobs_json
    ).encode()


@pytest.mark.parametrize(
    "body",
    [
        _body('[{"token": "A", "logprob": "x"}]'),
        _body('[{"token": "A", "logprob": 0.5}]'),
        _body('[{"token": "A", "logprob": 1e6}]'),
        _body('[{"token": "A", "logprob": 1' + "0" * 400 + "}]"),
        _body('[{"token": "A", "logprob": NaN}]'),
        _body('[{"token": "A", "logprob": -Infinity}]'),
        b"[" * 100_000 + b"]" * 100_000,
        b"\xff not utf-8",
    ],
    ids=["malformed", "positive", "overflowing", "huge-int", "nan", "infinite", "deep", "not-utf8"],
)
def test_bad_responses_count_as_invalid_never_ok(body: bytes) -> None:
    def respond(conn: socket.socket) -> None:
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body))
        conn.shutdown(socket.SHUT_WR)
        while conn.recv(65536):  # drain, so closing never resets the client mid-read
            pass

    url = raw_server(respond)
    scorer = ServerLetterLogprob(ServerConfig(base_url=url.removesuffix("/chat/completions"), model="m"))
    with pytest.raises(ValueError):
        scorer.predict(ITEM)
    assert scorer.usage == Usage(order_cap=24, sent=1, invalid_responses=1)


def test_letter_probabilities_checks_the_whole_distribution() -> None:
    p, lettered = letter_probabilities(_body('[{"token": " B", "logprob": 0}, {"token": "A", "logprob": -50}]'), 2, 1e-6)
    check_distribution(p, 2)
    assert lettered and p.argmax() == 1


def test_a_reply_naming_no_letter_is_ok_but_counted_as_floor_only() -> None:
    body = _body('[{"token": "Z", "logprob": -0.1}, {"token": "AB", "logprob": -0.2}]')
    url = raw_server(lambda c: c.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body)))
    scorer = ServerLetterLogprob(ServerConfig(base_url=url.removesuffix("/chat/completions"), model="m"))
    scorer._deadline = time.monotonic() + 5
    assert list(scorer._one_order(ITEM)) == pytest.approx([0.5, 0.5])
    assert scorer.usage == Usage(order_cap=24, sent=1, ok=1, no_letter_mass=1)
