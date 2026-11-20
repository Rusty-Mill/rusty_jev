# serve: Jev readout behind a typed API (M3)

Rust serving for the readout trained by `jev-train-readout` (eval/). It loads the
readout directory unchanged and answers typed decision questions over HTTP.

```
serve/
  core/   jev-core: Question, Kind, temperature, text-order scoring, letter prompts and
          all-orders averaging, log-linear Blend, Scorer port. No I/O.
  jev/    jev binary: candle readout adapter, 35B adapter (OpenAI-compatible server),
          blend.json loader, HTTP adapter (axum), predict CLI.
```

Status: an unaccepted serving slice. It serves either the readout alone (`--model DIR`)
or the readout x 35B blend (`--blend FILE`, see below).

The binary is standalone (no Python, no ONNX runtime) but not pure Rust: the tokenizer's
regex backend, `onig_sys`, compiles C, so a build needs a C compiler.

## Run

```sh
cargo build --release
./target/release/jev serve --model ~/projects/rusty_jev/runs/m2b-readout --addr 127.0.0.1:8090
```

```sh
curl -s localhost:8090/v1/score -H 'content-type: application/json' -d '{
  "kind": "choice",
  "state": "Memory: we pin rusqlite 0.38 in Ledger and Conflux.",
  "question": "Which SQLite binding should the new crate use?",
  "options": ["rusqlite 0.38", "sqlx", "diesel"]
}'
# {"model":"readout:m2b-readout+T=…","probs":[…],"choice":0}
```

| Endpoint | Body | Reply |
|---|---|---|
| `POST /v1/score` | `{kind, state, question, options}` | `{model, probs, choice}`; `probs` follow the request's option order |
| `GET /healthz` | – | `{model}` |

`kind` is `noul` (2 options), `choice` (2–255) or `score` (2–10, lowest to highest). A
blank question or option, a wrong option count or an unknown field is a 4xx with
`{error}`; a model failure is a 500.

Probability contract: a reply is only sent when `probs` has exactly one entry per
option, each finite and in [0, 1], summing to 1 within 1e-6; anything else is a 500.
`jev predict` and `jev-parity` enforce the same rule. Temperatures must lie in
[0.01, 100] in both languages (fits search [0.05, 20]), which keeps scaling finite.

The API has no authentication, so `serve` refuses any `--addr` that is not a loopback IP.
At most 2 questions are scored at once (each already uses every core); further requests
get 503 immediately instead of queueing.

The model is read fully into memory at start-up and identified by a digest of its
artifact files (sha256 over `path\tsha256(file)` lines for `readout.json`,
`readout_head.pt` and `encoder/{config.json, model.safetensors, tokenizer.json}`). The
first 12 hex digits are part of the model name in every reply, so editing the run
directory afterwards cannot silently change what is served.

## Blend (readout x 35B)

The M2b model is a log-linear blend `p ∝ readout^a · 35B^b` of the untempered readout and
the 35B letter scorer averaged over option orders. Fit the weights on held-out items and
write the artifact, then serve it:

```sh
jev-fit-blend --readout RUN_DIR --items data/decisions-v4/val.jsonl \
  --base-url http://LLM_HOST:8080/v1 --model qwen3.6-35b-a3b --out runs/m3-blend/blend.json
./target/release/jev serve --blend runs/m3-blend/blend.json --llm-allow LLM_HOST:8080
```

`blend.json` holds the full-precision weights, the readout directory and its artifact
digest (loading fails if the readout changed), the server settings and the explicit
option-order table for 2–26 options, so both languages send the same prompts in the same
sequence. A blend scores at most 26 options (one letter each); more is a 422.

**Data boundary.** A blend sends each question's state, question and options to its 35B
server. The binary refuses to load a blend unless `--llm-allow` names that server's
`host:port` exactly, and plaintext `http` is accepted only to a loopback or private
(RFC 1918) IP. Loaders in both languages bound the server settings (timeout ≤ 600 s,
`top_logprobs` 1–20, `floor` ≤ 0.01) and check the option-order table against the
`orders.orderings` contract; each component's distribution is checked before blending. Each
question costs up to 24 server calls (every order for up to 4 options, 24 sampled orders
above). The 35B is named by URL and model only, not pinned by content.

## Parity with the Python readout and blend

Served predictions must match the evaluated ones. `jev predict` scores an eval items
file; `jev-parity` (eval/) scores the same file in PyTorch and compares:

```sh
./target/release/jev predict --model RUN_DIR --items data/decisions-v4/reviewed.jsonl > rust.jsonl
jev-parity --model RUN_DIR --items data/decisions-v4/reviewed.jsonl --rust rust.jsonl
# blend: the same with --blend FILE on both sides
```

`jev predict` writes a receipt line first: the git commit it was built from (`-dirty`
if the tree had changes), the model kind and digest (readout artifact digest, or the
blend.json sha256), the items file's sha256 and the row count.
`jev-parity` refuses to compare unless the Rust build is a clean commit equal to its own
checkout's HEAD (also clean), both digests match the bytes it parses, and the rows are
exactly the items in file order. It then fails on any probability more than
`--tol` (default 1e-4) apart or any changed top choice. Expect differences around 1e-5
from float32 summation order.

For a blend both sides call the 35B server, so server-side nondeterminism (llama-server
logprobs can depend on the previous request) adds to the difference; against a
deterministic stand-in server the blend matches to about 1e-5.

Parity shows the two implementations agree on one model and one item file. It is not
evidence about model quality, the choice of model, or whether the item set is the right
one.

What keeps them equal: the same pair tokenisation (state truncated first to the
trained `max_len`, the option text kept whole), options scored in text order, mean
pooling over real tokens, the 1e-12 clip before the temperature, and a sorted-sum
softmax. Both `config.json` layouts (transformers 4 flat rope thetas, transformers 5
`rope_parameters`) load.
