//! `jev`: serve a trained readout over HTTP, or score an eval JSONL file for parity checks.
//!
//! ```text
//! jev serve   --model DIR [--addr 127.0.0.1:8090]   # loopback addresses only
//! jev predict --model DIR --items FILE.jsonl     # stdout: a {"receipt"} line, then {"id", "probs"} lines
//! ```

mod http;
mod readout;

use std::io::{BufWriter, Write};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use jev_core::{Scorer, check_distribution};
use serde::{Deserialize, Serialize};

use crate::http::ScoreRequest;
use crate::readout::Readout;

const USAGE: &str = "usage:\n  jev serve --model DIR [--addr HOST:PORT]\n  jev predict --model DIR --items FILE.jsonl";
const DEFAULT_ADDR: &str = "127.0.0.1:8090";
/// Requests scored concurrently; more get 503. Each scoring already uses every core, so
/// a larger bound adds memory and latency, not throughput.
const MAX_IN_FLIGHT: usize = 2;

#[derive(Debug, PartialEq)]
enum Command {
    Serve { model: PathBuf, addr: String },
    Predict { model: PathBuf, items: PathBuf },
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match parse(&args).with_context(|| USAGE.to_string())? {
        Command::Serve { model, addr } => serve(model, &addr),
        Command::Predict { model, items } => predict(model, items),
    }
}

fn parse(args: &[String]) -> Result<Command> {
    let Some((cmd, rest)) = args.split_first() else {
        bail!("missing command");
    };
    let mut model = None;
    let mut addr = None;
    let mut items = None;
    let mut it = rest.iter();
    while let Some(flag) = it.next() {
        let slot = match flag.as_str() {
            "--model" => &mut model,
            "--addr" => &mut addr,
            "--items" => &mut items,
            other => bail!("unknown flag {other}"),
        };
        let Some(value) = it.next() else {
            bail!("{flag} needs a value");
        };
        *slot = Some(value.clone());
    }
    let model = PathBuf::from(model.context("--model is required")?);
    match cmd.as_str() {
        "serve" if items.is_none() => Ok(Command::Serve {
            model,
            addr: addr.unwrap_or_else(|| DEFAULT_ADDR.into()),
        }),
        "predict" if addr.is_none() => Ok(Command::Predict {
            model,
            items: PathBuf::from(items.context("--items is required")?),
        }),
        "serve" | "predict" => bail!("flag not valid for {cmd}"),
        other => bail!("unknown command {other}"),
    }
}

fn serve(model: PathBuf, addr: &str) -> Result<()> {
    let addr = loopback(addr)?;
    let scorer: Arc<dyn Scorer> = Arc::new(Readout::load(&model)?);
    eprintln!("loaded {}", scorer.name());
    let runtime = tokio::runtime::Runtime::new().context("starting the async runtime")?;
    runtime.block_on(async {
        let listener = tokio::net::TcpListener::bind(addr)
            .await
            .with_context(|| format!("binding {addr}"))?;
        eprintln!("listening on http://{addr} (at most {MAX_IN_FLIGHT} requests scored at once)");
        axum::serve(listener, http::router(scorer, MAX_IN_FLIGHT))
            .await
            .context("server stopped")
    })
}

/// The listen address, refused unless it is a loopback IP: the API has no authentication,
/// so this slice is local-only.
fn loopback(addr: &str) -> Result<SocketAddr> {
    let parsed: SocketAddr = addr
        .parse()
        .with_context(|| format!("--addr {addr:?} is not IP:PORT"))?;
    if !parsed.ip().is_loopback() {
        bail!("--addr {addr} is not a loopback address; the API is unauthenticated and local-only");
    }
    Ok(parsed)
}

/// One line of an eval items file; fields scoring does not use (target, pair_id) are ignored.
#[derive(Deserialize)]
struct ItemLine {
    id: String,
    kind: String,
    #[serde(default)]
    state: String,
    question: String,
    options: Vec<String>,
}

/// First line of `jev predict` output: what produced the predictions that follow.
#[derive(Serialize)]
struct Receipt<'a> {
    jev_version: &'a str,
    git_commit: &'a str,
    model_dir: String,
    model_digest: &'a str,
    items_file: String,
    items_sha256: String,
    items: usize,
}

#[derive(Serialize)]
struct Prediction<'a> {
    id: &'a str,
    probs: Vec<f64>,
}

/// Score every item, then write `{"receipt": …}` and one `{id, probs}` line per item, in
/// file order. Nothing is written unless every item scores.
fn predict(model: PathBuf, items: PathBuf) -> Result<()> {
    let scorer = Readout::load(&model)?;
    let bytes = std::fs::read(&items).with_context(|| format!("reading {}", items.display()))?;
    let text =
        std::str::from_utf8(&bytes).with_context(|| format!("{} is not UTF-8", items.display()))?;
    let mut rows = Vec::new();
    for (n, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let item: ItemLine = serde_json::from_str(line)
            .with_context(|| format!("{} line {}", items.display(), n + 1))?;
        let question = ScoreRequest {
            kind: item.kind,
            state: item.state,
            question: item.question,
            options: item.options,
        }
        .into_question()
        .with_context(|| format!("item {}", item.id))?;
        let probs = scorer
            .score(&question)
            .with_context(|| format!("item {}", item.id))?;
        check_distribution(&probs, question.options().len())
            .map_err(anyhow::Error::msg)
            .with_context(|| format!("item {}: probability contract", item.id))?;
        rows.push((item.id, probs));
    }
    let receipt = Receipt {
        jev_version: env!("CARGO_PKG_VERSION"),
        git_commit: env!("JEV_GIT_COMMIT"),
        model_dir: model.display().to_string(),
        model_digest: scorer.digest(),
        items_file: items.display().to_string(),
        items_sha256: readout::sha256_hex(&bytes),
        items: rows.len(),
    };
    let mut out = BufWriter::new(std::io::stdout().lock());
    serde_json::to_writer(&mut out, &serde_json::json!({ "receipt": receipt }))?;
    out.write_all(b"\n")?;
    for (id, probs) in rows {
        serde_json::to_writer(&mut out, &Prediction { id: &id, probs })?;
        out.write_all(b"\n")?;
    }
    out.flush().context("writing predictions")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(s: &str) -> Vec<String> {
        s.split_whitespace().map(String::from).collect()
    }

    #[test]
    fn parses_serve_with_default_addr() {
        assert_eq!(
            parse(&args("serve --model m")).expect("parses"),
            Command::Serve {
                model: "m".into(),
                addr: DEFAULT_ADDR.into()
            }
        );
    }

    #[test]
    fn parses_predict() {
        assert_eq!(
            parse(&args("predict --items t.jsonl --model m")).expect("parses"),
            Command::Predict {
                model: "m".into(),
                items: "t.jsonl".into()
            }
        );
    }

    #[test]
    fn only_loopback_addresses_are_served() {
        assert!(loopback("127.0.0.1:8090").is_ok());
        assert!(loopback("[::1]:8090").is_ok());
        assert!(loopback("0.0.0.0:8090").is_err());
        assert!(loopback("192.168.10.104:8090").is_err());
        assert!(loopback("localhost:8090").is_err());
    }

    #[test]
    fn rejects_bad_invocations() {
        for bad in [
            "",
            "serve",
            "predict --model m",
            "serve --model m --items x",
            "run --model m",
            "serve --model",
            "serve --model m --x 1",
        ] {
            assert!(parse(&args(bad)).is_err(), "accepted {bad:?}");
        }
    }
}
