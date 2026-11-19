"""Adapter: turn decision and preference memories into question JSON with a local LLM.

Runs against an OpenAI-compatible chat server (llama-swap on ai), so memory text never
leaves the owner's machines. Standard library only. Raw replies are cached per record,
so a rerun after a crash or a prompt-independent change costs nothing.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jev_eval.decisions import Candidate, Source

Complete = Callable[[str], str]
"""prompt -> raw model text (expected to be one JSON object)."""

DECISION_PROMPT = """You turn one recorded decision into a fair multiple-choice question about it.
A reader will see only the situation, the question and the options, and must guess which
option was chosen. The question is fair only if guessing needs judgement, not surface cues.

Decision memory:
<<<
{text}
>>>

First decide whether the memory records a real choice: someone picked one workable approach
over others for a reason. Return {{"skip": true, "reason": "..."}} when it does not, including:
- a fact to recall: a name, number, version, path, id, listing or setting value;
- a status update, progress note, log, summary or to-do;
- a suggestion or proposal that nobody adopted, or a choice still open for someone to make;
- a limit imposed by a platform or tool rather than chosen;
- a choice between button labels, card options or numbered steps rather than approaches.

Otherwise return one JSON object:
{{"evidence": "...", "situation": "...", "question": "...", "chosen": "...", "alternatives": ["...", "..."]}}

Rules:
- evidence: a short verbatim quote (copied exactly, at most 25 words; mark skipped words with
  "...") from the memory that states the option actually taken. `chosen` must paraphrase this quote, not a rejected option.
- situation: 1-3 sentences stating only the problem or goal, as someone would have put it
  before any solution was proposed. Leave out every requirement, constraint, request, mechanism
  or reason that appears in the memory's rationale: those decided it, so stating them gives the
  answer away. Do not name, describe or hint at any option. No project names, tools or facts that
  fit one option better than the others. Use only facts the memory states; never invent context.
- question: what had to be decided, as a neutral question.
- chosen: the option actually taken, as a short neutral phrase.
- alternatives: 2-3 other options a competent engineer in this situation would seriously weigh.
  Use the alternatives the memory mentions or implies first ("instead of", "over", "rather than").
  Each must be a real, workable approach: never "do nothing", "abandon it", "keep the status quo"
  or a deliberately bad or overcomplicated plan, and never a rewording of another option.
  Options must be mutually exclusive: never two parts of one plan, or two things that are both true.
  Options must differ in approach, not only in a number, version or id.
- All options, chosen included, must match in style, length (within a few words) and level
  of detail, so that the longest or most specific option is not a giveaway.
- If no fair alternatives exist, return {{"skip": true, "reason": "..."}}.
"""

PREFERENCE_PROMPT = """You turn one recorded preference into a pair of yes/no questions.

Preference memory:
<<<
{text}
>>>

Return one JSON object:
{{"evidence": "...", "situation": "...", "question": "...", "negated": "..."}}

Rules:
- evidence: a short verbatim quote (copied exactly, at most 25 words) from the memory that
  states the preference.
- situation: 1-3 sentences describing a concrete case where this preference matters.
  It must not state the preference itself.
- question: a yes/no question about what to do in that case, which someone following the
  preference answers "yes". Ask about an action, not whether the preference exists.
- negated: the same question with opposite polarity, whose answer is "no".
- If the memory is not a usable preference (a fact, a status, a rule later reversed), return
  {{"skip": true, "reason": "..."}}.
"""


def prompt_for(candidate: Candidate, max_chars: int = 3000) -> str:
    """The extraction prompt for a decision or preference candidate."""
    text = candidate.text if len(candidate.text) <= max_chars else candidate.text[:max_chars] + " …"
    if candidate.source is Source.DECISION:
        return DECISION_PROMPT.format(text=text)
    if candidate.source is Source.PREFERENCE:
        return PREFERENCE_PROMPT.format(text=text)
    raise ValueError(f"{candidate.source.value} items need no extraction")


@dataclass(frozen=True)
class ChatConfig:
    """Extractor endpoint. Temperature 0 so reruns reproduce."""

    base_url: str = "http://localhost:8080/v1"
    model: str = "qwen3.6-35b-a3b"
    max_tokens: int = 800
    timeout_s: float = 300.0


def chat_json(cfg: ChatConfig) -> Complete:
    """A `Complete` that asks the server for one JSON object, thinking off."""

    def complete(prompt: str) -> str:
        payload: dict[str, Any] = {
            "model": cfg.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": cfg.max_tokens,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(
            cfg.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=cfg.timeout_s) as resp:
                body = json.loads(resp.read())
        except urllib.error.URLError as e:
            raise RuntimeError(f"extractor request failed: {e}") from e
        try:
            return str(body["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as e:
            raise ValueError(f"response has no message content: {json.dumps(body)[:300]}") from e

    return complete


class Cache:
    """Append-only JSONL of raw replies keyed by (source, record id, prompt version)."""

    def __init__(self, path: Path, version: str) -> None:
        self._path = path
        self._version = version
        self._replies: dict[str, str] = {}
        if path.exists():
            with path.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        self._replies[row["key"]] = row["reply"]

    def key(self, candidate: Candidate) -> str:
        return f"{self._version}:{candidate.source.value}:{candidate.record_id}"

    def get_or_call(self, candidate: Candidate, complete: Complete) -> str:
        """The cached reply, or a fresh one written to the cache before it is returned."""
        key = self.key(candidate)
        if key in self._replies:
            return self._replies[key]
        reply = complete(prompt_for(candidate))
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "reply": reply}, ensure_ascii=False) + "\n")
        self._replies[key] = reply
        return reply
