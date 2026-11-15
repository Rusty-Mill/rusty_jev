"""Command line: jev-eval ITEMS.jsonl [--predictor uniform|prior|llm] [--train TRAIN.jsonl]."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from jev_eval.io import load_items
from jev_eval.predictors import Predictor, Prior, Uniform
from jev_eval.runner import evaluate


def _predictor(args: argparse.Namespace) -> Predictor:
    if args.predictor == "uniform":
        return Uniform()
    if args.predictor == "prior":
        if args.train is None:
            raise SystemExit("--predictor prior needs --train")
        return Prior(load_items(args.train))
    from jev_eval.llm import LetterLogprob, LlmConfig

    return LetterLogprob(LlmConfig(model=args.model, rotations=args.rotations))


def main(argv: list[str] | None = None) -> int:
    """Evaluate one predictor and print a markdown table; optionally write full JSON."""
    ap = argparse.ArgumentParser(prog="jev-eval")
    ap.add_argument("items", type=Path)
    ap.add_argument("--predictor", choices=["uniform", "prior", "llm"], default="uniform")
    ap.add_argument("--train", type=Path)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--rotations", type=int, default=2)
    ap.add_argument("--perm-probes", type=int, default=0)
    ap.add_argument("--json-out", type=Path)
    args = ap.parse_args(argv)

    report = evaluate(load_items(args.items), _predictor(args), perm_probes=args.perm_probes)
    print(report.to_markdown())
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(report.__dict__, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
