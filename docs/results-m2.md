# M2 results

Task: real decisions. Each item is a situation drawn from the owner's own decision,
preference and outcome memories, with the path actually taken and 1–3 real alternatives
(Choice), or a yes/no question (Noul). Data never leaves the owner's machine; only
aggregates are recorded here.

## Eval set

Built by `jev-build-decisions` (set v3) from 23,896 memory records; 903 items survived the
leak, length and cold-judge filters (762 decisions, 49 outcomes, 46 preference pairs).

| Split | Items | Choice | Noul | 4 options | 3 | 2 |
|---|---|---|---|---|---|---|
| train | 697 | 564 | 133 | 487 | 77 | 133 |
| val | 81 | 79 | 2 | 66 | 13 | 2 |
| test (before review) | 125 | 119 | 6 | 98 | 21 | 6 |
| **reviewed test** | **95** | **91** | **4** | 72 | 19 | 4 |

Hand review of the 125 test items (`jev-review`): 54 keep, 41 fix (edited state, question,
options or target), 30 drop. Decided by the owner: 60; accepted agent default: 51; other: 14.
"Owner's 49" below means the 26 keep + 23 fix items the owner decided personally.

## Results on the reviewed test set

Acc / NLL / ECE / AURC; lower is better except accuracy. NLL is mean −ln p(correct option).
Drift is max |Δp| on any option when the options are shuffled (50 probes, seed 0).

| Predictor | All 95 | Choice 91 | Owner's 49 | Drift |
|---|---|---|---|---|
| Uniform | 0.211 / 1.300 / 0.067 / 0.751 | 0.198 / 1.326 / 0.070 / 0.816 | 0.122 / 1.300 / 0.156 / 0.780 | – |
| M1 readout e4, zero-shot (T=2.27) | 0.168 / 1.677 / 0.310 / 0.783 | 0.165 / 1.719 / 0.314 / 0.790 | 0.224 / 1.495 / 0.246 / 0.705 | ≈0 (5e-6) |
| M2 readout (ModernBERT-base, epoch 2 of 6, T=1.37) | 0.463 / 1.064 / 0.118 / 0.339 | 0.462 / 1.078 / 0.131 / 0.338 | 0.408 / 1.203 / 0.128 / 0.437 | 1e-6 (**0** in text order) |
| Qwen3.6-35B-A3B, 2 rotations, T=2.92 | 0.600 / 1.041 / 0.170 / 0.340 | 0.582 / 1.067 / 0.191 / 0.367 | 0.714 / 0.891 / 0.232 / 0.172 | 0.301 |
| Qwen3.6-35B-A3B, all k rotations, T=2.72 | 0.621 / 0.991 / 0.160 / 0.329 | 0.604 / 1.016 / 0.150 / 0.358 | 0.694 / 0.898 / 0.229 / 0.159 | 0.126 |
| Qwen3.6-35B-A3B, all k! orders, T=2.51 | **0.674** / 0.973 / 0.205 / 0.312 | **0.659** / 0.997 / 0.198 / 0.339 | 0.714 / **0.868** / 0.204 / 0.165 | 0.005 (0 with memo) |
| **Blend: readout^0.696 · 35B-all-orders^0.331** | 0.611 / **0.865** / **0.102** / **0.218** | 0.604 / **0.880** / **0.084** / **0.224** | 0.592 / 0.895 / 0.127 / 0.252 | 0.006 (**0** with memo) |

All temperatures and blend weights are fitted on val only. The blend is
p ∝ p_readout^a · p_35B^b with both scales fitted jointly by NLL; a free (a, b) beat the
w × T grid by a hair on val (0.9564 vs 0.9570 at w = 0.7). Every k in this set is ≤ 4, so
"all k! orders" is exhaustive (no sampling).

Paired bootstrap of the per-item NLL difference (1,000 resamples over items, seed 0, 95% CI);
negative means the first model is better:

| Comparison | All 95 | Owner's 49 |
|---|---|---|
| M2 readout − 35B rot2 | +0.023 [−0.141, +0.188] | +0.312 [+0.098, +0.550] |
| 35B all rotations − 35B rot2 | −0.050 [−0.106, +0.001] | +0.007 [−0.050, +0.059] |
| 35B all orders − 35B rot2 | −0.068 [−0.124, −0.018] | −0.023 [−0.075, +0.028] |
| Blend (all rotations) − 35B rot2 | −0.157 [−0.283, −0.029] | +0.039 [−0.133, +0.211] |
| **Blend (all orders) − 35B rot2** | **−0.176 [−0.294, −0.051]** | +0.004 [−0.160, +0.169] |

## What we learned

- **M1 does not transfer.** The memory-type readout is worse than uniform on real decisions.
- **The M2 readout alone ties the calibrated 35B on NLL** with better calibration and zero
  order drift, but lower accuracy, and it loses clearly on the owner's own items. It
  overfits fast: val NLL was best at epoch 2 of 6 on 697 training items.
- **Averaging the 35B over every option order** helps accuracy and NLL a little (significant on
  all 95, not on the owner's 49). Cyclic rotations alone are not order-free for k = 4:
  a shuffle gives a different set of 4 rotations out of 24 orderings.
- **The blend is the best model on all 95** (NLL −0.18 vs the M0-style 35B, CI excludes 0;
  best ECE and AURC). On the owner's 49 it ties on NLL and is less accurate (0.59 vs 0.71):
  the readout carries most of the weight and is weakest exactly where review was strictest.
- **llama-server is not deterministic across requests.** The same prompt sent twice in a row
  returns identical logprobs, but sent after a different request it moves by up to 8e-3,
  with `cache_prompt: false` too. So drift probes that re-ask the same prompts in a new order
  saw 0.005, not 0. `PromptMemo` (on by default) scores each (item, presented order) once,
  which makes all-orders averaging exactly order-free. Two float effects remained and are
  fixed too: the readout batched options in item order (1e-6; it now scores them in text
  order), and renormalising summed in item order (1 ulp; sums are now over sorted values).
  Rerun of the blend with the landed CLI: same metrics, drift 0.0 over all 95 items as probes. The server already runs one slot
  (`-np 1`) with a q8_0 KV cache; turning off prompt-prefix reuse in its config is the
  remaining server-side lever, untested.

## Reproduce

```sh
# 35B averaged over all option orders, temperature fitted on val, 50 drift probes
.venv/bin/jev-eval ../data/decisions-v3/reviewed.jsonl --predictor server \
  --base-url http://localhost:8080/v1 --model qwen3.6-35b-a3b --orders all \
  --calibrate ../data/decisions-v3/val.jsonl --perm-probes 50 --json-out ../runs/m2-qwen35-perm.json

# Blend: untempered readout x all-orders 35B, weights fitted on val, bootstrap vs another run
.venv/bin/jev-eval ../data/decisions-v3/reviewed.jsonl --predictor blend --readout ../runs/m2-readout \
  --base-url http://localhost:8080/v1 --model qwen3.6-35b-a3b --orders all \
  --calibrate ../data/decisions-v3/val.jsonl --perm-probes 50 \
  --compare-to ../runs/m2-qwen35-cal.json --json-out ../runs/m2-blend.json
```

Add `--only-ids FILE` (one id per line) to score a subset such as the owner's 49.

## M2b: cleaned validation and retrained readout (2026-11-19)

A second hand-review batch covered all 81 val items and 69 random train items (stratified by
source). Verdicts: val 42 keep / 12 fix / 27 drop; train 32 / 7 / 30. Only 5 fixes changed the
answer, so the noise is unusable items, not wrong labels. The merged set (v4) has train 667,
val 54, and the same 95-item reviewed test set. The readout was retrained with the M2 settings;
val NLL again peaked at epoch 2 of 6 (T=1.50).

| Predictor | All 95 | Owner's 49 | Drift |
|---|---|---|---|
| M2 blend (above) | 0.611 / 0.865 / 0.102 / 0.219 | 0.592 / 0.895 / 0.127 / 0.252 | 0 |
| M2 readout, blend refitted on v4 val | 0.621 / 0.840 / 0.115 / 0.216 | 0.612 / 0.832 / 0.087 / 0.223 | 0 |
| M2b readout alone | 0.589 / 1.044 / 0.103 / 0.292 | 0.531 / 1.102 / 0.158 / 0.366 | 0 |
| **M2b blend: readout^0.675 · 35B-all-orders^0.469** | **0.716 / 0.801** / 0.125 / **0.190** | **0.735 / 0.729** / 0.143 / **0.179** | 0 |
| M2b blend, a + b = 1 (w = 0.57) | 0.716 / 0.807 / 0.133 / 0.195 | 0.735 / 0.738 / 0.184 / 0.177 | 0 |

Paired NLL bootstrap, M2b blend − M2 blend: −0.064 [−0.150, +0.027] on all 95,
**−0.166 [−0.295, −0.041]** on the owner's 49. On the owner's items the blend now beats the
35B alone on accuracy (0.735 vs 0.714).

**Calibration.** The M2b blend is *under*confident on test (mean confidence 0.660, accuracy
0.716), so softening it (a + b = 1) makes ECE worse. No temperature or weight constraint fitted
on val reaches 0.08; even a temperature fitted on test (diagnostic only, T = 0.54) stops at 0.087.
More to the point, the target is not resolvable at this size: bootstrap 95% CIs on all 95 are
M2b 0.125 [0.109, 0.247] and M2 0.102 [0.090, 0.219], difference +0.023 [−0.068, +0.118]
(adaptive-bin ECE is biased upward under resampling, so treat these as rough). A point target
of ECE < 0.08 needs a test set several times larger, or a pre-registered CI-based criterion.

## Next

The readout still peaks at epoch 2, and about 40% of sampled train items were unusable on
review, so extraction quality, not label count, is the next data lever. Before M3, decide
whether the deployable System-1 is the readout alone (one forward pass, order-free) or the
blend (adds k! 35B calls per item).
