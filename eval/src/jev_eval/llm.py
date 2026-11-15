"""Baselines: an LLM scored by next-token probability of option letters.

This is what a Jev-like model has to beat. One probability per option comes from a
single next-token distribution (no generation), renormalised over the listed options
and averaged over cyclic option rotations to cancel position bias. Two backends share
the prompt and rotation logic: a local Hugging Face model and an OpenAI-compatible
server (llama.cpp / llama-swap) that returns top logprobs.
"""

from __future__ import annotations

import string
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from jev_eval.metrics import Vec
from jev_eval.schema import Item

LETTERS = string.ascii_uppercase
INSTRUCTION = "Reply with the single letter of the best option."


def render(item: Item, max_state_chars: int) -> str:
    """User-turn text for one item, with options lettered A, B, C... in the given order."""
    state = item.state if len(item.state) <= max_state_chars else item.state[:max_state_chars] + " [truncated]"
    lines = [f"{LETTERS[i]}. {opt}" for i, opt in enumerate(item.options)]
    return f"State:\n{state}\n\nQuestion: {item.question}\nOptions:\n" + "\n".join(lines) + f"\n\n{INSTRUCTION}"


def rotate_average(item: Item, rotations: int, one_order: Callable[[Item], Vec]) -> Vec:
    """Average `one_order` over cyclic rotations of the options, in the item's own order."""
    k = len(item.options)
    if k > len(LETTERS):
        raise ValueError(f"{item.id}: letter baseline supports at most {len(LETTERS)} options, got {k}")
    total = np.zeros(k)
    for r in range(min(rotations, k)):
        order = tuple((i + r) % k for i in range(k))
        total[list(order)] += one_order(item.permuted(order))
    return total / total.sum()


@dataclass(frozen=True)
class LlmConfig:
    """Local-model settings. `rotations` = how many cyclic option orders to average (1 = none)."""

    model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    rotations: int = 2
    max_state_chars: int = 4000
    threads: int = 4


class LetterLogprob:
    """Predictor backed by a local Hugging Face causal LM. Needs the `llm` extra."""

    def __init__(self, cfg: LlmConfig) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(cfg.threads)
        self._torch = torch
        self._cfg = cfg
        self._tok = AutoTokenizer.from_pretrained(cfg.model)
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self._device == "cuda" else torch.float32
        self._model = AutoModelForCausalLM.from_pretrained(cfg.model, dtype=dtype).to(self._device).eval()
        self._letter_ids = [self._ids_for(c) for c in LETTERS]
        self.name = f"llm:{cfg.model}:rot{cfg.rotations}:{self._device}"

    def _ids_for(self, letter: str) -> list[int]:
        ids = {self._tok.encode(v, add_special_tokens=False)[0] for v in (letter, " " + letter)}
        return sorted(ids)

    def _one_order(self, item: Item) -> Vec:
        msgs = [{"role": "user", "content": render(item, self._cfg.max_state_chars)}]
        text = self._tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = self._tok(text, return_tensors="pt").to(self._device)
        with self._torch.no_grad():
            logits = self._model(**enc).logits[0, -1]
        probs = self._torch.softmax(logits.double(), dim=-1).cpu()
        mass = np.array([float(probs[ids].sum()) for ids in self._letter_ids[: len(item.options)]])
        return mass / mass.sum()

    def predict(self, item: Item) -> Vec:
        return rotate_average(item, self._cfg.rotations, self._one_order)
