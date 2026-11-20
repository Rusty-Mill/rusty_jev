# rusty_jev

A small, calibrated System-1 decision model: typed questions (Noul, Choice, Score) in,
one probability per option out, from a single forward pass. Inspired by TypeSafe's Jev;
its architecture is not public, so this is our own design.

Plan, in order, each gated on beating the previous step on real decisions:

| Step | What | Status |
|---|---|---|
| M0 | Eval harness and LLM-logprob baseline | done ([results](docs/results-m0-m1.md)) |
| M1 | Order-free readout: pretrained encoder scores each option, trained with log loss + Brier | done: acc 0.605 vs TF-IDF 0.493 ([results](docs/results-m0-m1.md)) |
| M2 | Real decision eval set from your own memories, then readout vs calibrated LoRA | done: M2b blend of readout and all-orders 35B, acc 0.716, NLL 0.801 on 95 reviewed items ([results](docs/results-m2.md)); LoRA dropped |
| M3 | Rust serving behind a typed API | in progress: readout and readout x 35B blend served from Rust ([serve/](serve/README.md)); readout parity on the 95 passes |

## eval/

```sh
cd eval
python -m venv .venv && .venv/bin/pip install -e '.[dev,llm,classic]'
.venv/bin/pytest -q

# Build an eval set from a remind-me export (stays local; data/ is git-ignored)
.venv/bin/jev-build-remind-me ~/remind-me-export.jsonl ../data/remind-me --per-type 100

.venv/bin/jev-eval ../data/remind-me/test.jsonl --predictor uniform
.venv/bin/jev-eval ../data/remind-me/test.jsonl --predictor prior --train ../data/remind-me/train.jsonl
.venv/bin/jev-eval ../data/remind-me/test.jsonl --predictor llm --perm-probes 50 --json-out ../runs/qwen05.json

# Trained reference: TF-IDF + logistic regression on the train split
.venv/bin/jev-eval ../data/remind-me/test.jsonl --predictor tfidf --train ../data/remind-me/train.jsonl

# Any OpenAI-compatible server (llama.cpp / llama-swap) that returns top_logprobs,
# with a temperature fitted on held-out items (never on a trained model's own train file)
.venv/bin/jev-eval ../data/remind-me/test.jsonl --predictor server \
  --base-url http://localhost:8080/v1 --model qwen3.6-35b-a3b \
  --calibrate ../data/remind-me/train.jsonl --perm-probes 50 --progress
```

Items are JSONL, one question per line:

```json
{"id": "n1", "kind": "noul", "state": "Diff: ...", "question": "Is this safe to merge?",
 "options": ["yes", "no"], "label": 1, "pair_id": "p1"}
```

`label` is shorthand for a one-hot `target`; give `target` directly for soft labels.
Metrics: accuracy, NLL, Brier, adaptive ECE, AURC / E-AURC, RPS (Score),
permutation drift (max change when options are shuffled) and polarity asymmetry
(paired negated Noul questions should sum to 1).

Add `--progress` to any run for progress and ETA on stderr (`--progress-every SECONDS`, default 10).

## M1 readout

```sh
# Same 448-item test set; train grows to 300 per type, 10% of it held out for the temperature fit
.venv/bin/jev-build-remind-me ~/remind-me-export.jsonl ../data/remind-me-m1 --per-type 100 \
  --max-train-per-type 300 --val-frac 0.1
.venv/bin/jev-train-readout ../data/remind-me-m1/train.jsonl ../runs/readout-m1 \
  --val ../data/remind-me-m1/val.jsonl --epochs 6 --max-len 384 --batch-items 2 --threads 16 --progress
.venv/bin/jev-eval ../data/remind-me-m1/test.jsonl --predictor readout --model ../runs/readout-m1 --perm-probes 50
```

Each (state, question + option) pair is scored on its own, so shuffling options cannot
change the result and any number of options works.

Training writes `checkpoint.pt` after every epoch and resumes from it if rerun (`--fresh`
ignores it). With `--val`, each epoch is scored by tempered val NLL and the best epoch, not
the last, is what gets saved. On ai, run it as a memory-capped unit so an OOM kills only the job:
`systemd-run --user --unit=jev-train -p MemoryMax=20G ...`.

First result (448 test items): 4 epochs, max-len 192: acc 0.605, NLL 1.19, ECE 0.055, AURC 0.205,
order drift 0; TF-IDF 0.493 / 1.51; calibrated Qwen3.6-35B 0.379 / 1.82.

## M2 decision eval set

Built from your own decision, preference and outcome memories by a local LLM, so nothing
leaves the machine. Extraction replies are cached (`extract-cache-v1.jsonl`), so reruns are free.

```sh
.venv/bin/jev-build-decisions ~/remind-me-export.jsonl ../data/decisions \
  --base-url http://localhost:8080/v1 --model qwen3.6-35b-a3b --grader-model qwen3.6-35b-a3b --progress
.venv/bin/jev-review ../data/decisions/test.jsonl ../data/decisions/review.html   # hand-check, then download reviewed.jsonl
```

- Decision memory → Choice: the situation before the call, the path taken plus 1–4 real
  alternatives (shuffled per item). Items with a surface cue are dropped: the situation echoes the
  answer (`--max-leak`), the answer is much longer (`--max-length-ratio`), or a different model
  answers it cold with confidence over `--max-judge` (0.9; preference pairs too, outcome items never) (`--judge-model`; keep it distinct from the baselines).
- Preference memory → a Noul polarity pair (`pair_id`): a question answered yes and its negation.
- Decision with an `outcome` → Noul "did this decision hold up?" (`done` = yes, `superseded` = no).
  Off unless `--outcomes`: in the current export nearly all are yes and the state is a raw log.
- Prompt v5 (after review found ~40% of train unusable) asks for a verbatim quote of the chosen
  option. A record is dropped when the quote is not a span of the memory, when it affirms an
  alternative more than the answer or negates the answer, when a preference question reverses
  the quote's polarity, when options differ only in a number/id or open with the same 4 words,
  or when a newer record in the same project has the same situation, question and answer.
- `--grader-model qwen3.6-35b-a3b` scores each record's usability against its memory and keeps
  the best `--keep-frac` (0.5). On the hand-reviewed items it separates keep from drop with AUC
  0.77 held out (the cold judge: 0.58); keeping the top half cut drops among kept from 24% to 13%.
  It does not catch items that need a fix, or duplicates. Scores are cached (`grade-cache.jsonl`).
- Split per project by time: each project's newest records are test, so test asks about later choices.

Letter scorers (`server`, `llm`) take `--orders all` to average over every option ordering
(`--order-cap`, default 24, samples above that and always keeps the cyclic rotations), and
score each prompt once (`--no-memo` turns that off), so drift is exactly 0. `--predictor blend`
fits a log-linear blend of an untempered `--readout` and the server scorer on `--calibrate`.
`--compare-to OTHER.json` adds a paired bootstrap of the NLL difference; `--only-ids FILE`
scores a subset. Commands and results: [docs/results-m2.md](docs/results-m2.md).
