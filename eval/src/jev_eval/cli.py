"""Command line: evaluate one predictor on one item file and print a markdown table."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from jev_eval.io import load_items
from jev_eval.predictors import Predictor, Prior, Uniform
from jev_eval.progress import Progress, stderr_progress
from jev_eval.runner import evaluate

PREDICTORS = ("uniform", "prior", "tfidf", "llm", "server", "readout")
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
    if args.predictor == "readout":
        from jev_eval.readout import load_predictor

        return load_predictor(Path(args.model))
    if args.predictor == "server":
        from jev_eval.server import ServerConfig, ServerLetterLogprob

        return ServerLetterLogprob(ServerConfig(base_url=args.base_url, model=args.model, rotations=args.rotations))
    from jev_eval.llm import LetterLogprob, LlmConfig

    return LetterLogprob(LlmConfig(model=args.model, rotations=args.rotations))


def _predictor(args: argparse.Namespace, progress: Progress | None) -> Predictor:
    base = _base(args)
    if args.calibrate is None:
        return base
    if args.predictor in TRAINED and args.train is not None and args.calibrate.resolve() == args.train.resolve():
        raise SystemExit("calibrating a trained predictor on its own training file overfits; pass a separate file")
    from jev_eval.calibrate import Calibrated

    return Calibrated(base, load_items(args.calibrate), progress)


def main(argv: list[str] | None = None) -> int:
    """Evaluate one predictor; optionally fit a temperature first and write full JSON."""
    ap = argparse.ArgumentParser(prog="jev-eval")
    ap.add_argument("items", type=Path)
    ap.add_argument("--predictor", choices=PREDICTORS, default="uniform")
    ap.add_argument("--train", type=Path, help="training items for prior / tfidf")
    ap.add_argument("--calibrate", type=Path, help="held-out items to fit a temperature on")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct", help="HF id (llm), server model name, or trained readout dir (readout)")
    ap.add_argument("--base-url", default="http://localhost:8080/v1", help="OpenAI-compatible server (server)")
    ap.add_argument("--rotations", type=int, default=2)
    ap.add_argument("--perm-probes", type=int, default=0)
    ap.add_argument("--json-out", type=Path)
    ap.add_argument("--progress", action="store_true", help="print progress and ETA to stderr")
    ap.add_argument("--progress-every", type=float, default=10.0, help="seconds between progress lines")
    args = ap.parse_args(argv)

    progress = stderr_progress(args.progress_every) if args.progress else None
    predictor = _predictor(args, progress)
    report = evaluate(load_items(args.items), predictor, perm_probes=args.perm_probes, progress=progress)
    print(report.to_markdown())
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(report.__dict__, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
