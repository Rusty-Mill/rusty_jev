# serve: Jev readout behind a typed API (M3)

Rust serving for the readout trained by `jev-train-readout` (eval/). It loads the
readout directory unchanged and answers typed decision questions over HTTP.

```
serve/
  core/   jev-core: Question, Kind, temperature, text-order scoring, Scorer port. No I/O.
  jev/    jev binary: candle readout adapter, HTTP adapter (axum), predict CLI.
```

Status: an unaccepted serving slice. It serves the readout alone, not the M2b blend
with the 35B, and parity on the reviewed items is not yet recorded.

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

The model is read fully into memory at start-up and identified by a digest of every file
it consumes: `readout.json`, `readout_head.pt` and every file under `encoder/` (where
transformers also reads sidecars such as `tokenizer_config.json`). The digest is sha256
over `path\tsha256(file)` lines in path order; other files in the run directory, such as
`checkpoint.pt`, are not part of the model. The first 12 hex digits are part of the model
name in every reply, so editing the run directory afterwards cannot silently change what
is served.

Both languages hold the artifact to one shape before reading it: the two top-level files
must be regular files, `encoder/` a directory, and everything under it regular files or
directories, none reached through a symlink. A symlink, FIFO or other special file is
refused. The model directory is expected to be a trusted, immutable snapshot while it
loads. In particular, `readout_head.pt` is parsed from its path (candle and torch both open
`.pt` by path), and the before/after hash check catches a change but cannot prove which
bytes the parser read in between.

Tokenizer contract, shared by both languages: pairs are truncated state-first to the
trained `max_len` on the right and padded on the right. A `tokenizer_config.json` asking
for `truncation_side` or `padding_side` other than `right` is refused at load.

## Parity with the Python readout

Served predictions must match the evaluated ones. `jev predict` scores an eval items
file; `jev-parity` (eval/) scores the same file in PyTorch and compares:

```sh
./target/release/jev predict --model RUN_DIR --items data/decisions-v4/reviewed.jsonl > rust.jsonl
jev-parity --model RUN_DIR --items data/decisions-v4/reviewed.jsonl --rust rust.jsonl
```

`jev predict` writes a receipt line first: the git commit it was built from (`-dirty`
if the tree had changes), the model digest, the items file's sha256 and the row count.
`jev-parity` refuses to compare unless the Rust build is a clean commit equal to its own
clean checkout's HEAD, both digests match the bytes it reads (the readout digest is also
rechecked after loading), and the rows are exactly the items in file order. It then fails on any probability more than
`--tol` (default 1e-4) apart or any changed top choice. Expect differences around 1e-5
from float32 summation order.

Parity shows the two implementations agree on one model and one item file. It is not
evidence about model quality, the choice of model, or whether the item set is the right
one.

What keeps them equal: the same pair tokenisation (state truncated first to the
trained `max_len`, the option text kept whole), options scored in text order, mean
pooling over real tokens, the 1e-12 clip before the temperature, and a sorted-sum
softmax. Both `config.json` layouts (transformers 4 flat rope thetas, transformers 5
`rope_parameters`) load.
