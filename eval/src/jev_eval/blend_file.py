"""Blend artifact (`blend.json`): the fitted readout x 35B blend, as the Rust server loads it.

`jev-fit-blend` fits the log-linear weights of an untempered readout and the all-orders
35B letter scorer on held-out items (as `jev-eval --predictor blend`) and writes:

- `weights`: `[readout, server]`, full precision.
- `readout`: its directory and artifact digest (`parity.artifact_digest`); loaders refuse
  a readout whose files changed.
- `server`: the scorer settings plus the explicit option-order table for 2..26 options,
  so the Rust side presents the same prompts in the same sequence without reimplementing
  Python's random module.
- `fitted_on`: the items file, its sha256, the item count and the fitted val NLL.

The 35B itself is named by URL and model only; its weights are not pinned. A blend sends
each item's state, question and options to it, so fitting and loading both refuse any
server other than `APPROVED_SERVER`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from jev_eval.blend import LogLinearBlend
from jev_eval.io import parse_items
from jev_eval.llm import LETTERS
from jev_eval.metrics import nll
from jev_eval.orders import orderings
from jev_eval.parity import artifact_digest, sha256_hex
from jev_eval.server import ServerConfig, ServerLetterLogprob, stage_summary

FORMAT = "jev-blend/1"
# Bounds every loader enforces; `serve/jev/src/blend_file.rs` uses the same.
MAX_TIMEOUT_S = 600.0
MAX_TOP_LOGPROBS = 20
MAX_STATE_CHARS = 100_000
MAX_FLOOR = 1e-2
# Largest order cap; with at most 26 options this bounds every item to 26 server calls.
MAX_ORDER_CAP = 24
# Largest blend.json accepted, checked before parsing (a cap-24 file is about 60 KB).
MAX_BLEND_BYTES = 1 << 20
# The only 35B server a blend may call, approved by the project owner on 2026-11-20: plain
# HTTP on the owner's LAN. Must match `APPROVED_SERVER` in serve/jev/src/blend_file.rs.
APPROVED_SERVER = ("http://192.168.10.104:8080/v1", "qwen3.6-35b-a3b")


def check_server(base_url: str, model: str) -> None:
    """Refuse any server or model other than `APPROVED_SERVER`, compared exactly."""
    url, approved_model = APPROVED_SERVER
    if base_url != url:
        raise ValueError(f"the blend would send questions to {base_url!r}; only {url!r} is approved")
    if model != approved_model:
        raise ValueError(f"the blend names model {model!r}; only {approved_model!r} is approved")


def order_table(cap: int, seed: int) -> dict[str, list[list[int]]]:
    """`orders.orderings` for every option count a letter scorer supports."""
    return {str(k): [list(p) for p in orderings(k, cap, seed)] for k in range(2, len(LETTERS) + 1)}


def server_section(cfg: ServerConfig) -> dict[str, Any]:
    """The server settings a blend artifact records; only `orders all` is supported."""
    if cfg.orders != "all":
        raise ValueError("blend artifacts use --orders all")
    return {
        "base_url": cfg.base_url,
        "model": cfg.model,
        "max_state_chars": cfg.max_state_chars,
        "top_logprobs": cfg.top_logprobs,
        "floor": cfg.floor,
        "timeout_s": cfg.timeout_s,
        "order_cap": cfg.order_cap,
        "order_seed": cfg.order_seed,
        "orderings": order_table(cfg.order_cap, cfg.order_seed),
    }


def server_config(section: dict[str, Any]) -> ServerConfig:
    """Rebuild the server settings, refusing an order table that `orderings` would not produce."""
    cfg = ServerConfig(
        base_url=str(section["base_url"]),
        model=str(section["model"]),
        max_state_chars=int(section["max_state_chars"]),
        top_logprobs=int(section["top_logprobs"]),
        floor=float(section["floor"]),
        timeout_s=float(section["timeout_s"]),
        orders="all",
        order_cap=int(section["order_cap"]),
        order_seed=int(section["order_seed"]),
    )
    check_server(cfg.base_url, cfg.model)
    if not 0 < cfg.timeout_s <= MAX_TIMEOUT_S:
        raise ValueError(f"server.timeout_s must be in (0, {MAX_TIMEOUT_S}], got {cfg.timeout_s}")
    if not 1 <= cfg.top_logprobs <= MAX_TOP_LOGPROBS:
        raise ValueError(f"server.top_logprobs must be in 1..{MAX_TOP_LOGPROBS}, got {cfg.top_logprobs}")
    if not 1 <= cfg.max_state_chars <= MAX_STATE_CHARS:
        raise ValueError(f"server.max_state_chars must be in 1..{MAX_STATE_CHARS}, got {cfg.max_state_chars}")
    if not 0 < cfg.floor <= MAX_FLOOR:
        raise ValueError(f"server.floor must be in (0, {MAX_FLOOR}], got {cfg.floor}")
    if not 1 <= cfg.order_cap <= MAX_ORDER_CAP:
        raise ValueError(f"server.order_cap must be in 1..{MAX_ORDER_CAP}, got {cfg.order_cap}")
    if section["orderings"] != order_table(cfg.order_cap, cfg.order_seed):
        raise ValueError("blend orderings do not match orders.orderings for its cap and seed")
    return cfg


def load_blend(data: bytes, base_dir: Path, threads: int = 8) -> tuple[LogLinearBlend, ServerLetterLogprob]:
    """The blend that the artifact bytes `data` describe (pass the bytes you hashed), and
    its 35B component (for usage counts).

    A relative readout dir is taken relative to `base_dir`. The readout's artifact digest
    is checked before and after loading, so the files loaded are the ones the blend pins.
    """
    if len(data) > MAX_BLEND_BYTES:
        raise ValueError(f"blend file is {len(data)} bytes; at most {MAX_BLEND_BYTES}")
    from jev_eval.readout import load_predictor  # needs the llm extra

    spec = json.loads(data.decode("utf-8"))
    if spec.get("format") != FORMAT:
        raise ValueError(f"format {spec.get('format')!r}, expected {FORMAT!r}")
    weights = [float(w) for w in spec["weights"]]
    if len(weights) != 2:
        raise ValueError(f"expected weights [readout, server], got {weights}")
    server_cfg = server_config(spec["server"])  # refuses an unapproved server before any work
    readout_dir = Path(spec["readout"]["dir"])
    if not readout_dir.is_absolute():
        readout_dir = base_dir / readout_dir
    expected = spec["readout"]["digest"]
    if (digest := artifact_digest(readout_dir)) != expected:
        raise ValueError(f"readout {readout_dir} has digest {digest}, but the blend was fitted on {expected}")
    readout = load_predictor(readout_dir, threads=threads)
    if artifact_digest(readout_dir) != expected:
        raise ValueError(f"readout {readout_dir} changed while loading")
    readout.temperature = 1.0  # the blend weights absorb the temperature
    server = ServerLetterLogprob(server_cfg)
    return LogLinearBlend([readout, server], weights), server


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fit a readout x 35B blend on held-out items and write blend.json.")
    ap.add_argument("--readout", type=Path, required=True, help="trained readout dir")
    ap.add_argument("--items", type=Path, required=True, help="held-out items to fit the weights on (val)")
    ap.add_argument("--out", type=Path, required=True, help="blend.json to write")
    ap.add_argument("--base-url", default=APPROVED_SERVER[0])
    ap.add_argument("--model", default=APPROVED_SERVER[1])
    ap.add_argument("--order-cap", type=int, default=24)
    ap.add_argument("--order-seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args(argv)
    check_server(args.base_url, args.model)  # before any item leaves this machine
    if not 1 <= args.order_cap <= MAX_ORDER_CAP:
        raise ValueError(f"--order-cap must be in 1..{MAX_ORDER_CAP}, got {args.order_cap}")

    from jev_eval.readout import load_predictor  # needs the llm extra

    readout = load_predictor(args.readout, threads=args.threads)
    readout.temperature = 1.0
    cfg = ServerConfig(base_url=args.base_url, model=args.model, orders="all", order_cap=args.order_cap, order_seed=args.order_seed)
    items_bytes = args.items.read_bytes()
    items = parse_items(items_bytes.decode("utf-8"), str(args.items))
    server = ServerLetterLogprob(cfg)
    started = time.monotonic()
    try:
        blend = LogLinearBlend.fit([readout, server], items)
        targets = [np.asarray(i.target, dtype=np.float64) for i in items]
        val_nll = nll([blend.predict(i) for i in items], targets)  # server answers are memoised
    except BaseException:  # a failed fit still reports what it spent, marked partial
        print(stage_summary("fit", started, server.usage, failed=True))
        raise
    print(stage_summary("fit", started, server.usage, failed=False))
    spec = {
        "format": FORMAT,
        "weights": blend.weights,
        "readout": {"dir": str(args.readout.resolve()), "digest": artifact_digest(args.readout)},
        "server": server_section(cfg),
        "fitted_on": {
            "items_file": str(args.items),
            "items_sha256": sha256_hex(items_bytes),
            "items": len(items),
            "nll": val_nll,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(spec, indent=1) + "\n", encoding="utf-8")
    print(f"weights readout {blend.weights[0]:.6f} server {blend.weights[1]:.6f}; fit nll {val_nll:.6f} on {len(items)} items")
    print(f"wrote {args.out} (sha256 {sha256_hex(args.out.read_bytes())})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
