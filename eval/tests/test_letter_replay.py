"""Implementation parity for the 35B letter scorer, with no live model.

A deterministic fake server derives every logprob from the prompt it receives, so any
difference in prompt rendering, letter parsing, flooring or order averaging changes the
result. Python's output is recorded in `fixtures/letter_replay.json`, and
`replay_matches_the_python_golden_file` in serve/jev/src/llm.rs serves the same rule
to the Rust scorer and checks it against that file. Regenerate with
`JEV_REGEN_REPLAY=1 pytest tests/test_letter_replay.py` after an intended change.
"""

import hashlib
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from jev_eval.blend_file import order_table
from jev_eval.llm import LETTERS
from jev_eval.schema import Item, Kind
from jev_eval.server import ServerConfig, ServerLetterLogprob

GOLDEN = Path(__file__).parent / "fixtures" / "letter_replay.json"
MAX_STATE_CHARS = 80
ORDER_CAP, ORDER_SEED = 24, 0
ITEMS = [
    Item("noul", Kind.NOUL, "Short state.", "Ship it?", ("yes", "no"), (1, 0)),
    Item("choice3", Kind.CHOICE, "Café menu ☕ with ümlauts", "Which?", ("tea", "coffee", "water"), (0, 1, 0)),
    Item("score4", Kind.SCORE, "ß" * 120 + " long state that gets truncated", "Rate it", ("1", "2", "3", "4"), (0, 0, 1, 0)),
    Item("choice5", Kind.CHOICE, "five options use sampled orders", "Pick", ("a", "b", "c", "d", "e"), (0, 0, 0, 0, 1)),
]


def replay_top_logprobs(prompt: str) -> list[dict[str, object]]:
    """The fake server's answer: one entry per letter, derived from sha256(prompt, letter)."""
    out: list[dict[str, object]] = []
    for letter in LETTERS:
        h = hashlib.sha256(f"{prompt}\x00{letter}".encode()).digest()
        token = (" " if h[1] & 1 else "") + letter
        out.append({"token": token, "logprob": -h[0] / 32.0})
    return out


class Replay(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        top = replay_top_logprobs(body["messages"][0]["content"])
        data = json.dumps({"choices": [{"logprobs": {"content": [{"top_logprobs": top}]}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: object) -> None:
        pass


def python_replay() -> dict[str, object]:
    srv = HTTPServer(("127.0.0.1", 0), Replay)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        cfg = ServerConfig(
            base_url=f"http://127.0.0.1:{srv.server_port}/v1",
            model="m",
            max_state_chars=MAX_STATE_CHARS,
            orders="all",
            order_cap=ORDER_CAP,
            order_seed=ORDER_SEED,
        )
        scorer = ServerLetterLogprob(cfg)
        items = [
            {
                "kind": i.kind.value,
                "state": i.state,
                "question": i.question,
                "options": list(i.options),
                "probs": [float(x) for x in scorer.predict(i)],
            }
            for i in ITEMS
        ]
    finally:
        srv.shutdown()
    return {
        "max_state_chars": MAX_STATE_CHARS,
        "floor": cfg.floor,
        "order_cap": ORDER_CAP,
        "orderings": order_table(ORDER_CAP, ORDER_SEED),
        "items": items,
    }


def test_python_matches_the_golden_file() -> None:
    got = python_replay()
    if os.environ.get("JEV_REGEN_REPLAY") == "1":
        GOLDEN.write_text(json.dumps(got, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    want = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert {k: v for k, v in got.items() if k != "items"} == {k: v for k, v in want.items() if k != "items"}
    for g, w in zip(got["items"], want["items"], strict=True):
        assert g["probs"] == pytest.approx(w["probs"], abs=1e-12), g["question"]
