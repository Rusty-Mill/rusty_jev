"""Command line: jev-train-readout TRAIN.jsonl OUT_DIR [--val VAL.jsonl] [...]."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from jev_eval.io import load_items
from jev_eval.progress import stderr_progress


def main(argv: list[str] | None = None) -> int:
    """Fine-tune a readout on train items, fit its temperature on val items, save to OUT_DIR."""
    import torch

    from jev_eval import readout as r

    d = r.TrainConfig()
    ap = argparse.ArgumentParser(prog="jev-train-readout")
    ap.add_argument("train", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--val", type=Path, help="validation items for the temperature fit")
    ap.add_argument("--model", default=d.model, help="pretrained encoder (Hugging Face id)")
    ap.add_argument("--max-len", type=int, default=d.max_len)
    ap.add_argument("--epochs", type=int, default=d.epochs)
    ap.add_argument("--batch-items", type=int, default=d.batch_items)
    ap.add_argument("--lr-encoder", type=float, default=d.lr_encoder)
    ap.add_argument("--lr-head", type=float, default=d.lr_head)
    ap.add_argument("--brier-weight", type=float, default=d.brier_weight)
    ap.add_argument("--seed", type=int, default=d.seed)
    ap.add_argument("--threads", type=int, default=d.threads)
    ap.add_argument("--progress", action="store_true")
    ap.add_argument("--progress-every", type=float, default=10.0)
    ap.add_argument("--fresh", action="store_true", help="ignore an existing checkpoint in OUT_DIR")
    args = ap.parse_args(argv)

    cfg = r.TrainConfig(
        model=args.model,
        max_len=args.max_len,
        epochs=args.epochs,
        batch_items=args.batch_items,
        lr_encoder=args.lr_encoder,
        lr_head=args.lr_head,
        brier_weight=args.brier_weight,
        seed=args.seed,
        threads=args.threads,
    )
    torch.set_num_threads(cfg.threads)
    progress = stderr_progress(args.progress_every) if args.progress else None
    train_items = load_items(args.train)
    val_items = load_items(args.val) if args.val else []

    model = r.hf_readout(cfg.model)
    tokenize = r.hf_tokenizer(cfg.model, cfg.max_len)
    resume = None if args.fresh else r.load_checkpoint(args.out)
    if resume is not None:
        print(f"resuming from {args.out / r.CHECKPOINT_FILE} after epoch {len(resume['history'])}", file=sys.stderr)
    history = r.train(
        model,
        tokenize,
        train_items,
        cfg,
        progress,
        on_epoch=lambda state: r.save_checkpoint(state, args.out),
        resume=resume,
    )
    temperature = r.fit_readout_temperature(model, tokenize, val_items)
    r.save(model, args.out, cfg, temperature, history)
    (args.out / r.CHECKPOINT_FILE).unlink(missing_ok=True)
    print(f"saved {args.out}: loss per epoch {[round(h, 4) for h in history]}, temperature {temperature:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
