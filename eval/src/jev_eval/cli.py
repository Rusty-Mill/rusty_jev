"""Command line: evaluate one predictor on one item file and print a markdown table."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from jev_eval.io import load_items
from jev_eval.orders import POLICIES
from jev_eval.predictors import Predictor, Prior, Uniform
from jev_eval.progress import Progress, stderr_progress
from jev_eval.runner import evaluate
from jev_eval.schema import Item, Kind

PREDICTORS = ("uniform", "prior", "tfidf", "llm", "server", "readout", "blend")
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
        return _server(args)
    from jev_eval.llm import LetterLogprob, LlmConfig

    return LetterLogprob(LlmConfig(model=args.model, **_order_kwargs(args)))


def _order_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "rotations": args.rotations,
        "orders": args.orders,
        "order_cap": args.order_cap,
        "order_seed": args.order_seed,
        "memo": not args.no_memo,
    }


def _server(args: argparse.Namespace) -> Predictor:
    from jev_eval.server import ServerConfig, ServerLetterLogprob

    return ServerLetterLogprob(ServerConfig(base_url=args.base_url, model=args.model, **_order_kwargs(args)))


def _blend(args: argparse.Namespace, progress: Progress | None) -> Predictor:
    """Untempered readout and server scorer, blended with weights fitted on --calibrate."""
    if args.readout is None or args.calibrate is None:
        raise SystemExit("--predictor blend needs --readout and --calibrate")
    from jev_eval.blend import LogLinearBlend
    from jev_eval.readout import load_predictor

    readout = load_predictor(args.readout)
    readout.temperature = 1.0  # the blend weights absorb the temperature
    readout.name = f"readout:{args.readout.name}"
    return LogLinearBlend.fit([readout, _server(args)], load_items(args.calibrate), progress)


def _predictor(args: argparse.Namespace, progress: Progress | None) -> Predictor:
    if args.predictor == "blend":
        return _blend(args, progress)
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
    ap.add_argument("--rotations", type=int, default=2, help="cyclic orders to average (--orders rotations)")
    ap.add_argument("--orders", choices=POLICIES, default="rotations", help="letter scorers: rotations, or all orderings")
    ap.add_argument("--order-cap", type=int, default=24, help="max orderings with --orders all (rotations always kept)")
    ap.add_argument("--order-seed", type=int, default=0, help="seed for sampling orderings above the cap")
    ap.add_argument("--no-memo", action="store_true", help="re-query repeated prompts instead of reusing the first score")
    ap.add_argument("--readout", type=Path, help="trained readout dir (blend)")
    ap.add_argument("--only-ids", type=Path, help="evaluate only the item ids listed in this file, one per line")
    ap.add_argument("--compare-to", type=Path, help="a --json-out report: paired bootstrap of the NLL difference")
    ap.add_argument("--bootstrap", type=int, default=1000, help="resamples for --compare-to")
    ap.add_argument("--perm-probes", type=int, default=0)
    ap.add_argument("--json-out", type=Path)
    ap.add_argument("--progress", action="store_true", help="print progress and ETA to stderr")
    ap.add_argument("--progress-every", type=float, default=10.0, help="seconds between progress lines")
    args = ap.parse_args(argv)

    progress = stderr_progress(args.progress_every) if args.progress else None
    items = load_items(args.items)
    if args.only_ids is not None:
        keep = set(args.only_ids.read_text(encoding="utf-8").split())
        items = [i for i in items if i.id in keep]
    predictor = _predictor(args, progress)
    report = evaluate(items, predictor, perm_probes=args.perm_probes, progress=progress)
    print(report.to_markdown())
    out: dict[str, Any] = dict(report.__dict__)
    if args.compare_to is not None:
        out["nll_diff"] = _compare(items, report.predictor, report.predictions, args.compare_to, args.bootstrap)
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


def _compare(items: list[Item], name: str, preds: dict[str, list[float]], other_path: Path, resamples: int) -> dict[str, Any]:
    """NLL(this) − NLL(other) per item, with a paired bootstrap CI, overall and per kind."""
    from jev_eval.bootstrap import item_nll, paired_bootstrap

    other = json.loads(other_path.read_text(encoding="utf-8"))
    shared = [i for i in items if i.id in other["predictions"]]
    if not shared:
        raise SystemExit(f"{other_path} has no predictions for these items")
    groups = {"all": shared, **{k.value: s for k in Kind if (s := [i for i in shared if i.kind is k])}}
    result: dict[str, Any] = {"vs": other.get("predictor", str(other_path))}
    print(f"\nNLL({name}) − NLL({result['vs']}), paired bootstrap ({resamples} resamples, 95% CI):")
    for group_name, group in groups.items():
        ci = paired_bootstrap(item_nll(group, preds), item_nll(group, other["predictions"]), resamples=resamples)
        result[group_name] = ci.__dict__
        print(f"  {group_name}: n={ci.n} mean={ci.mean:+.4f} CI=[{ci.lo:+.4f}, {ci.hi:+.4f}]")
    return result


if __name__ == "__main__":
    sys.exit(main())
