# serve: Jev readout behind a typed API (M3)

Rust serving for the readout trained by `jev-train-readout` (eval/). It loads the
readout directory unchanged and answers typed decision questions over HTTP.

```
serve/
  core/   jev-core: Question, Kind, temperature, text-order scoring, Scorer port. No I/O.
  jev/    jev binary: candle readout adapter, HTTP adapter (axum), predict CLI.
```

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

The server binds to localhost by default and has no authentication: put it behind
something that does before exposing it beyond the machine.

## Parity with the Python readout

Served predictions must match the evaluated ones. `jev predict` scores an eval items
file; `jev-parity` (eval/) scores the same file in PyTorch and compares:

```sh
./target/release/jev predict --model RUN_DIR --items data/decisions-v4/reviewed.jsonl > rust.jsonl
jev-parity --model RUN_DIR --items data/decisions-v4/reviewed.jsonl --rust rust.jsonl
```

It fails on any probability more than `--tol` (default 1e-4) apart or any changed top
choice. Expect differences around 1e-5 from float32 summation order.

What keeps them equal: the same pair tokenisation (state truncated first to the
trained `max_len`, the option text kept whole), options scored in text order, mean
pooling over real tokens, the 1e-12 clip before the temperature, and a sorted-sum
softmax. Both `config.json` layouts (transformers 4 flat rope thetas, transformers 5
`rope_parameters`) load.
