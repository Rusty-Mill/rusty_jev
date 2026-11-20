"""M1 readout: a pretrained encoder scores each (state, question + option) pair; a softmax
across the item's options gives the distribution.

Each option is scored independently of the others and of its position, so the output is
exactly permutation-equivariant and works for any arity. Trained with log loss plus
Brier (both strictly proper); a temperature is fitted on validation items after training.
Needs the `llm` extra (torch, transformers).
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from jev_eval.calibrate import apply_temperature, fit_temperature
from jev_eval.metrics import Vec, nll
from jev_eval.progress import Progress
from jev_eval.orders import in_text_order
from jev_eval.schema import Item

HEAD_FILE = "readout_head.pt"
CONFIG_FILE = "readout.json"
CHECKPOINT_FILE = "checkpoint.pt"

Tokenize = Callable[[list[str], list[str]], dict[str, torch.Tensor]]
"""(states, option_texts) -> encoder inputs for that many pairs."""


@dataclass(frozen=True)
class TrainConfig:
    """Training settings. `brier_weight` scales the Brier term added to log loss."""

    model: str = "answerdotai/ModernBERT-base"
    max_len: int = 256
    epochs: int = 2
    batch_items: int = 8
    lr_encoder: float = 2e-5
    lr_head: float = 1e-3
    brier_weight: float = 1.0
    seed: int = 0
    threads: int = 8


def option_text(item: Item, option: str) -> str:
    """Second segment of each pair: the question and one option."""
    return f"{item.question} Answer: {option}"


class Readout(nn.Module):
    """Encoder + mean pooling + linear scorer. One scalar per (state, option) pair."""

    def __init__(self, encoder: nn.Module, hidden: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(hidden, 1)

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        hidden = self.encoder(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        return self.head(pooled).squeeze(-1)


def item_logits(model: Readout, tokenize: Tokenize, items: Sequence[Item]) -> list[torch.Tensor]:
    """Scores for every option of every item, in one encoder batch, split back per item."""
    states = [i.state for i in items for _ in i.options]
    texts = [option_text(i, o) for i in items for o in i.options]
    scores = model(tokenize(states, texts))
    return list(torch.split(scores, [len(i.options) for i in items]))


def proper_loss(logits: Sequence[torch.Tensor], items: Sequence[Item], brier_weight: float) -> torch.Tensor:
    """Mean over items of cross-entropy against the (possibly soft) target plus weighted Brier."""
    losses = []
    for z, item in zip(logits, items, strict=True):
        y = torch.tensor(item.target, dtype=z.dtype)
        logp = torch.log_softmax(z, dim=-1)
        losses.append(-(y * logp).sum() + brier_weight * ((logp.exp() - y) ** 2).sum())
    return torch.stack(losses).mean()


EpochHook = Callable[[dict[str, Any]], None]
"""Receives the full training state after each completed epoch (e.g. to checkpoint it)."""


def train(
    model: Readout,
    tokenize: Tokenize,
    items: Sequence[Item],
    cfg: TrainConfig,
    progress: Progress | None = None,
    on_epoch: EpochHook | None = None,
    resume: dict[str, Any] | None = None,
) -> list[float]:
    """Fine-tune encoder and head; returns the mean loss per epoch.

    `on_epoch` gets a state dict after every epoch; passing that dict back as `resume`
    continues from there with identical shuffles, so a crash costs at most one epoch.
    """
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    opt = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": cfg.lr_encoder},
            {"params": model.head.parameters(), "lr": cfg.lr_head},
        ]
    )
    order = list(range(len(items)))
    steps = (len(order) + cfg.batch_items - 1) // cfg.batch_items
    history: list[float] = []
    if resume is not None:
        if resume["train"] != asdict(cfg):
            raise ValueError("checkpoint was written with different training settings")
        model.load_state_dict(resume["model"])
        opt.load_state_dict(resume["optimizer"])
        rng.setstate(resume["shuffle_rng"])
        torch.set_rng_state(resume["torch_rng"])
        order = list(resume["order"])
        history = list(resume["history"])
    for epoch in range(len(history), cfg.epochs):
        model.train()
        rng.shuffle(order)
        total = 0.0
        for step in range(steps):
            batch = [items[i] for i in order[step * cfg.batch_items : (step + 1) * cfg.batch_items]]
            loss = proper_loss(item_logits(model, tokenize, batch), batch, cfg.brier_weight)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach()) * len(batch)
            if progress is not None:
                progress(f"train e{epoch + 1}", step + 1, steps)
        history.append(total / len(order))
        if on_epoch is not None:
            on_epoch(
                {
                    "train": asdict(cfg),
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "shuffle_rng": rng.getstate(),
                    "torch_rng": torch.get_rng_state(),
                    "order": list(order),
                    "history": list(history),
                }
            )
    model.eval()
    return history


def save_checkpoint(state: dict[str, Any], out: Path) -> None:
    """Write a training state atomically (temp file then rename), so a crash mid-write is harmless."""
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / (CHECKPOINT_FILE + ".tmp")
    torch.save(state, tmp)
    tmp.replace(out / CHECKPOINT_FILE)


def load_checkpoint(out: Path) -> dict[str, Any] | None:
    """The last saved training state in `out`, or None when there is none."""
    path = out / CHECKPOINT_FILE
    if not path.exists():
        return None
    return torch.load(path, weights_only=False)


def fingerprint(items: Sequence[Item]) -> str:
    """Stable hash of what scoring depends on: ids, states, options and targets, in order."""
    rows = [[i.id, i.state, i.question, list(i.options), list(i.target)] for i in items]
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode("utf-8")).hexdigest()


class BestEpoch:
    """Epoch hook: checkpoint, score on val, and keep the model from the best epoch so far.

    With val items the saved model is the epoch with the lowest tempered val NLL, not the last.
    Val scores ride along in the checkpoint, so a resumed run keeps its best-so-far.
    """

    def __init__(
        self,
        model: Readout,
        tokenize: Tokenize,
        val: Sequence[Item],
        out: Path,
        cfg: TrainConfig,
        resume: dict[str, Any] | None = None,
        log: Callable[[str], None] | None = None,
    ) -> None:
        self._model, self._tokenize, self._val, self._out, self._cfg = model, tokenize, val, out, cfg
        self._log = log
        self._fingerprint = fingerprint(val)
        self.val_nll: list[float] = [] if resume is None else self._resumed_scores(resume)

    def _resumed_scores(self, resume: dict[str, Any]) -> list[float]:
        """Val scores from a checkpoint, refusing any that were not taken on this exact val set."""
        scores = list(resume.get("val_nll", []))
        if not self._val:
            return scores
        if len(scores) != len(resume["history"]):
            raise ValueError("checkpoint lacks per-epoch val scores; rerun with --fresh")
        stored = resume.get("val_fingerprint")
        if stored is not None and stored != self._fingerprint:
            raise ValueError("checkpoint was scored on a different val set; rerun with --fresh or the original --val")
        return scores

    def __call__(self, state: dict[str, Any]) -> None:
        if self._val:
            score, temperature = validate(self._model, self._tokenize, self._val)
            self.val_nll.append(score)
            if self._log is not None:
                self._log(f"epoch {len(self.val_nll)}: val nll {score:.4f} at T={temperature:.3f}")
            if score <= min(self.val_nll):
                extra = {"best_epoch": len(self.val_nll), "val_nll_history": list(self.val_nll)}
                save(self._model, self._out, self._cfg, temperature, state["history"], extra)
        save_checkpoint({**state, "val_nll": list(self.val_nll), "val_fingerprint": self._fingerprint}, self._out)

    def summary(self) -> str:
        """One line on which epoch was kept and why."""
        if not self.val_nll:
            return "no val set: kept last epoch, temperature 1.0"
        best = min(range(len(self.val_nll)), key=self.val_nll.__getitem__)
        return f"val nll per epoch {[round(v, 4) for v in self.val_nll]}, kept epoch {best + 1}"


@torch.no_grad()
def predict_raw(model: Readout, tokenize: Tokenize, item: Item) -> Vec:
    """Untempered option distribution for one item."""
    model.eval()
    (z,) = item_logits(model, tokenize, [item])
    return torch.softmax(z.double(), dim=-1).numpy()


class ReadoutPredictor:
    """Predictor for a trained readout, with its fitted temperature applied."""

    def __init__(self, model: Readout, tokenize: Tokenize, temperature: float, name: str) -> None:
        self._model = model
        self._tokenize = tokenize
        self.temperature = temperature
        self.name = f"readout:{name}+T={temperature:.2f}"

    def predict(self, item: Item) -> Vec:
        # In text order the encoder batch is the same for any shuffle of the item, so float
        # rounding cannot make the result depend on option order.
        return in_text_order(item, lambda it: apply_temperature(predict_raw(self._model, self._tokenize, it), self.temperature))


def fit_readout_temperature(model: Readout, tokenize: Tokenize, val: Sequence[Item]) -> float:
    """Temperature that minimises validation NLL; 1.0 when there is no validation set."""
    return validate(model, tokenize, val)[1]


def validate(model: Readout, tokenize: Tokenize, val: Sequence[Item]) -> tuple[float, float]:
    """(validation NLL after temperature fitting, that temperature). (nan, 1.0) without val items.

    Scoring the tempered NLL keeps model selection from penalising mere overconfidence,
    which the temperature removes anyway.
    """
    if not val:
        return float("nan"), 1.0
    preds = [predict_raw(model, tokenize, i) for i in val]
    targets = [np.asarray(i.target, dtype=np.float64) for i in val]
    t = fit_temperature(preds, targets)
    return nll([apply_temperature(p, t) for p in preds], targets), t


# ---- Hugging Face wiring: the only part that knows about transformers ----


def check_tokenizer_sides(truncation_side: str, padding_side: str) -> None:
    """The tokenizer contract the Rust server also applies: truncate and pad on the right.

    A tokenizer_config.json asking for anything else is refused, not silently overridden.
    """
    for name, side in (("truncation_side", truncation_side), ("padding_side", padding_side)):
        if side != "right":
            raise ValueError(f"tokenizer {name} is {side!r}; only 'right' is supported")


def hf_tokenizer(model_name: str, max_len: int) -> Tokenize:
    """Pair tokenizer that truncates the state first, keeping the option text whole."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    check_tokenizer_sides(tok.truncation_side, tok.padding_side)

    def tokenize(states: list[str], texts: list[str]) -> dict[str, torch.Tensor]:
        enc = tok(states, texts, truncation="only_first", max_length=max_len, padding=True, return_tensors="pt")
        return {k: v for k, v in enc.items() if k in ("input_ids", "attention_mask", "token_type_ids")}

    return tokenize


def hf_readout(model_name: str) -> Readout:
    """Fresh readout on a pretrained encoder."""
    from transformers import AutoModel

    encoder = AutoModel.from_pretrained(model_name)
    return Readout(encoder, int(encoder.config.hidden_size))


def save(
    model: Readout,
    out: Path,
    cfg: TrainConfig,
    temperature: float,
    history: list[float],
    extra: dict[str, Any] | None = None,
) -> None:
    """Encoder and tokenizer via save_pretrained, head weights, and a JSON config (plus `extra`)."""
    from transformers import AutoTokenizer

    out.mkdir(parents=True, exist_ok=True)
    model.encoder.save_pretrained(out / "encoder")
    AutoTokenizer.from_pretrained(cfg.model).save_pretrained(out / "encoder")
    torch.save(model.head.state_dict(), out / HEAD_FILE)
    meta: dict[str, Any] = {"train": asdict(cfg), "temperature": temperature, "loss_history": history, **(extra or {})}
    (out / CONFIG_FILE).write_text(json.dumps(meta, indent=1), encoding="utf-8")


def load_predictor(path: Path, threads: int = 8) -> ReadoutPredictor:
    """Rebuild a saved readout as a predictor."""
    from transformers import AutoModel

    torch.set_num_threads(threads)
    meta = json.loads((path / CONFIG_FILE).read_text(encoding="utf-8"))
    cfg = TrainConfig(**meta["train"])
    encoder = AutoModel.from_pretrained(path / "encoder")
    model = Readout(encoder, int(encoder.config.hidden_size))
    model.head.load_state_dict(torch.load(path / HEAD_FILE, weights_only=True))
    model.eval()
    tokenize = hf_tokenizer(str(path / "encoder"), cfg.max_len)
    return ReadoutPredictor(model, tokenize, float(meta["temperature"]), path.name)
