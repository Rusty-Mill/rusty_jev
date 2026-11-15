import json
import math
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from jev_eval.schema import Item, Kind
from jev_eval.server import ServerConfig, ServerLetterLogprob, letter_mass, parse_top_logprobs


def top(**probs: float) -> list[dict[str, object]]:
    return [{"token": t, "logprob": math.log(p)} for t, p in probs.items()]


def test_letter_mass_merges_spaced_tokens_and_floors_missing() -> None:
    entries = top(A=0.5, B=0.2) + [{"token": " A", "logprob": math.log(0.1)}, {"token": "Z", "logprob": 0.0}]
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
