"""Command line: evaluate one predictor on one item file and print a markdown table."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from jev_eval.io import load_items
from jev_eval.predictors import Predictor, Prior, Uniform
from jev_eval.runner import evaluate

PREDICTORS = ("uniform", "prior", "tfidf", "llm", "server")
TRAINED = ("prior", "tfidf")


def _need_train(args: argparse.Namespace) -> Path:
    if args.train is None:
        raise SystemExit(f"--predictor {args.predictor} needs --train")
    return args.train


def _base(args: argparse.Namespace) -> Predictor:
    if args.predictor == "uniform":
        return Uniform()
    if args.predictor == "prior":
        return Prior(load_items(_need_train(args)))
    if args.predictor == "tfidf":
        from jev_eval.classic import TfidfLogreg

        return TfidfLogreg(load_items(_need_train(args)))
    if args.predictor == "server":
        from jev_eval.server import ServerConfig, ServerLetterLogprob

        return ServerLetterLogprob(ServerConfig(base_url=args.base_url, model=args.model, rotations=args.rotations))
    from jev_eval.llm import LetterLogprob, LlmConfig

    return LetterLogprob(LlmConfig(model=args.model, rotations=args.rotations))


def _predictor(args: argparse.Namespace) -> Predictor:
    base = _base(args)
    if args.calibrate is None:
        return base
    if args.predictor in TRAINED and args.train is not None and args.calibrate.resolve() == args.train.resolve():
        raise SystemExit("calibrating a trained predictor on its own training file overfits; pass a separate file")
    from jev_eval.calibrate import Calibrated

    return Calibrated(base, load_items(args.calibrate))


def main(argv: list[str] | None = None) -> int:
    """Evaluate one predictor; optionally fit a temperature first and write full JSON."""
    ap = argparse.ArgumentParser(prog="jev-eval")
    ap.add_argument("items", type=Path)
    ap.add_argument("--predictor", choices=PREDICTORS, default="uniform")
    ap.add_argument("--train", type=Path, help="training items for prior / tfidf")
    ap.add_argument("--calibrate", type=Path, help="held-out items to fit a temperature on")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct", help="HF id (llm) or server model name")
    ap.add_argument("--base-url", default="http://localhost:8080/v1", help="OpenAI-compatible server (server)")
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
