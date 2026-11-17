# M0 / M1 results

Task: classify a remind-me memory into one of 9 types (decision, action_item, preference,
fact, reference, insight, learning, blocker, work_log). Labels were written by a model, so
they are noisy. Same 448-item, type-balanced test set throughout. Data never leaves the
owner's machine; only aggregates are recorded here.

| Predictor | Acc | NLL | Brier | ECE | AURC | Order drift |
|---|---|---|---|---|---|---|
| Uniform / prior | 0.112 | 2.197 | 0.889 | – | – | – |
| Qwen2.5 0.5B, letter logprob | 0.130 | 2.657 | – | 0.208 | – | 0.53 |
| Qwen2.5 1.5B, letter logprob | 0.257 | 3.161 | – | 0.304 | – | 0.87 |
| Qwen3.6-35B-A3B, letter logprob | 0.375 | 2.781 | – | 0.354 | – | 0.65 |
| Qwen3.6-35B-A3B + temperature (T=3.37) | 0.379 | 1.817 | 0.771 | **0.042** | 0.485 | 0.22 |
| TF-IDF + logistic regression (1,728 train) | 0.493 | 1.511 | 0.656 | 0.074 | 0.309 | – |
| **M1 readout, ModernBERT-base, 4 epochs, len 192** | **0.605** | **1.190** | **0.541** | 0.055 | **0.205** | **0** |
| M1 readout, 2 epochs, len 192 | 0.460 | 1.586 | 0.691 | 0.045 | 0.356 | 0 |
| M1 readout, 6 epochs (best = 5), len 384, batch 2 | 0.549 | 1.361 | 0.611 | 0.097 | 0.275 | 0 |

Order drift: mean total-variation change in the distribution when options are permuted
(50 probes). The readout scores each option independently, so it is exactly 0.

## What we learned

- **LLM letter-logprob scoring is overconfident and order-sensitive.** Temperature
  scaling fixes calibration (ECE 0.35 → 0.04) but not accuracy or order bias.
- **Supervision beats scale on this task.** TF-IDF on 1.7k examples beats a 35B model;
  a fine-tuned 150M encoder beats both by 11+ points.
- **The readout design works:** exactly order-free, any arity, well calibrated after a
  single temperature.
- **Epochs matter more than context here.** 2 → 4 epochs: +14.5 points. The 384-token
  run halved truncation (25% → 11%) but used half the batch at the same learning rate,
  overfit (train loss 0.21, T=6.6), and lost; the effect of context length alone is untested.
- **Ops on ai (Strix Halo, 30 GB):** run long jobs as `systemd-run --user -p MemoryMax=20G`
  (an OOM once killed the tmux scope holding the Remote Control session); 16 threads ran
  stable for 5 h; checkpoints are written per epoch and the best epoch is kept by val NLL.

## Next

Memory type is a stand-in. M2 moves the eval to real decision questions drawn from the
owner's decision memories, then compares the readout against a calibrated LoRA.
