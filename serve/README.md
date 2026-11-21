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

Status: serves either the readout alone (`--model DIR`) or the readout x 35B blend
(`--blend FILE`, see below).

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

## Blend (readout x 35B)

The M2b model is a log-linear blend `p ∝ readout^a · 35B^b` of the untempered readout and
the 35B letter scorer averaged over option orders. Fit the weights on held-out items and
write the artifact, then serve it:

```sh
jev-fit-blend --readout RUN_DIR --items data/decisions-v4/val.jsonl --out runs/m3-blend/blend.json
./target/release/jev serve --blend runs/m3-blend/blend.json
```

`blend.json` holds the full-precision weights, the readout directory and its artifact
digest (loading fails if the readout changed), the server settings and the explicit
option-order table for 2–26 options, so both languages send the same prompts in the same
sequence. A blend scores at most 26 options (one letter each); more is a 422.

**Data boundary.** A blend sends each item's state, question and options to its 35B
server. Exactly one destination is approved: `http://192.168.10.104:8080/v1`, model
`qwen3.6-35b-a3b`, plain HTTP on the owner's LAN (approved 2026-11-20). It is compiled in
as `APPROVED_SERVER` in both `serve/jev/src/blend_file.rs` and `jev_eval.blend_file`.
`jev-fit-blend`, `jev serve/predict --blend` and `jev-parity --blend` all refuse any other
URL or model, compared exactly, before sending anything. The build has no TLS transport,
so no `https` URL is accepted. Changing the destination is a code change for review.
Transport is direct in both languages: environment proxies (`HTTP_PROXY`, `ALL_PROXY`, …)
are ignored and redirects are refused, so a request can only reach that URL. Each request
has one absolute deadline covering connect, headers and the whole body (ureq's global
timeout; in Python a watchdog closes the socket when it passes). Response bodies, success
or error, are capped at 1 MiB.
Loaders in both languages bound the server settings (timeout ≤ 600 s, `top_logprobs`
1–20, `floor` ≤ 0.01) and check the option-order table against the `orders.orderings`
contract. Each component's distribution is checked before blending. The order cap is at
most 24 and is checked before any table is read, and a blend.json over 1 MiB is refused
before parsing. Each item therefore costs at most 26 server calls (every order for up to 4
options, `max(cap, k)` orders above), and all of an item's calls share a 600 s budget on
top of the per-request timeout. The
35B is named by URL and model only, not pinned by content.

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
blend.json sha256), the items file's sha256, the row count, the scoring wall-clock time and, for a blend, the
35B usage. Usage is counted by the adapter, not observed on the server: every order ends
in exactly one of `skipped` (refused locally, item budget spent), `transport_errors`,
`invalid_responses` or `ok`, and `sent` counts dispatched requests. `ok` needs finite
logprobs ≤ 0 and a valid letter distribution; `no_letter_mass` counts the `ok` orders
whose reply named no option letter, so they are only the uniform floor. A failed run writes no
receipt; it prints the same counts to stderr as `partial_usage`. `jev-fit-blend` and
`jev-parity` print a one-line stage summary on success and, marked partial, on failure.
`jev-parity` refuses to compare unless the Rust build is a clean commit equal to its own
clean checkout's HEAD, both digests match the bytes it reads (the readout digest is also
rechecked after loading), and the rows are exactly the items in file order. It then fails on any probability more than
`--tol` (default 1e-4) apart or any changed top choice. Expect differences around 1e-5
from float32 summation order.

The letter scorer's implementation parity needs no live model: a deterministic fake
server derives each logprob from the prompt it receives, Python records the results in
`eval/tests/fixtures/letter_replay.json`, and the Rust test suite replays the same rule against
that file to 1e-12. A live 95-item run is a separate integration check.

For a blend both sides call the 35B server, so server-side nondeterminism (llama-server
logprobs can depend on the previous request) adds to the difference; against a
deterministic stand-in server the blend matched to about 1e-5.

Parity shows the two implementations agree on one model and one item file. It is not
evidence about model quality, the choice of model, or whether the item set is the right
one.

What keeps them equal: the same pair tokenisation (state truncated first to the
trained `max_len`, the option text kept whole), options scored in text order, mean
pooling over real tokens, the 1e-12 clip before the temperature, and a sorted-sum
softmax. Both `config.json` layouts (transformers 4 flat rope thetas, transformers 5
`rope_parameters`) load.
