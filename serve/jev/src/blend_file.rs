//! Loads a blend artifact (`blend.json`, written by `jev-fit-blend`): an untempered
//! readout and the 35B letter scorer, combined with the fitted log-linear weights.
//!
//! The artifact pins the readout by its artifact digest and is itself identified by the
//! sha256 of its bytes. The 35B is an external service named by URL and model only; its
//! weights are not pinned. The blend sends each question's state, question and options to
//! that service, so only the one approved destination is accepted ([`APPROVED_SERVER`]).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use jev_core::letters::Orderings;
use jev_core::{Blend, Scorer};
use serde::Deserialize;

use crate::llm::{ServerConfig, ServerScorer};
use crate::readout::{Readout, sha256_hex};

const FORMAT: &str = "jev-blend/1";

#[derive(Debug, Deserialize)]
struct BlendFile {
    format: String,
    /// `[readout, server]`.
    weights: [f64; 2],
    readout: ReadoutRef,
    server: ServerRef,
}

#[derive(Debug, Deserialize)]
struct ReadoutRef {
    dir: PathBuf,
    digest: String,
}

#[derive(Debug, Deserialize)]
struct ServerRef {
    base_url: String,
    model: String,
    max_state_chars: usize,
    top_logprobs: u32,
    floor: f64,
    timeout_s: f64,
    order_cap: usize,
    /// Option count (as a string key) -> orders, as `jev_eval.orders.orderings` builds them.
    orderings: BTreeMap<String, Vec<Vec<usize>>>,
}

/// A loaded blend and its digest (sha256 of the artifact file).
pub struct LoadedBlend {
    pub blend: Blend,
    pub digest: String,
    /// The blend's 35B component, kept for its usage counters.
    pub server: Arc<ServerScorer>,
}

/// Bounds every loader enforces (`jev_eval.blend_file` uses the same).
const MAX_TIMEOUT_S: f64 = 600.0;
const MAX_TOP_LOGPROBS: u32 = 20;
const MAX_STATE_CHARS: usize = 100_000;
const MAX_FLOOR: f64 = 1e-2;
/// Largest order cap; with at most 26 options this bounds every item to 26 server calls.
const MAX_ORDER_CAP: usize = 24;
/// Largest blend.json accepted, checked before parsing (a cap-24 file is about 60 KB).
const MAX_BLEND_BYTES: u64 = 1 << 20;

/// The only 35B server a blend may call: `(base_url, model)`, approved by the project owner
/// on 2026-11-20. Plain HTTP on the owner's LAN; the build has no TLS transport, so no
/// https URL is accepted either. Must match `APPROVED_SERVER` in `jev_eval.blend_file`.
pub const APPROVED_SERVER: (&str, &str) = ("http://192.168.10.104:8080/v1", "qwen3.6-35b-a3b");

/// Load `path`; a relative readout `dir` is taken relative to the artifact's directory.
pub fn load(path: &Path) -> Result<LoadedBlend> {
    let size = std::fs::metadata(path)
        .with_context(|| format!("reading {}", path.display()))?
        .len();
    ensure!(
        size <= MAX_BLEND_BYTES,
        "{} is {size} bytes; a blend file is at most {MAX_BLEND_BYTES}",
        path.display()
    );
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    ensure!(
        bytes.len() as u64 <= MAX_BLEND_BYTES,
        "{} grew past {MAX_BLEND_BYTES} bytes while reading",
        path.display()
    );
    let file: BlendFile =
        serde_json::from_slice(&bytes).with_context(|| format!("parsing {}", path.display()))?;
    ensure!(
        file.format == FORMAT,
        "{}: format {:?}, expected {FORMAT:?}",
        path.display(),
        file.format
    );
    let base = path.parent().unwrap_or(Path::new("."));
    let dir = if file.readout.dir.is_absolute() {
        file.readout.dir.clone()
    } else {
        base.join(&file.readout.dir)
    };
    let readout = Readout::load(&dir)?.untempered();
    if readout.digest() != file.readout.digest {
        bail!(
            "readout {} has digest {}, but the blend was fitted on {}",
            dir.display(),
            readout.digest(),
            file.readout.digest
        );
    }
    check_server(&file.server.base_url, &file.server.model)?;
    let server = Arc::new(ServerScorer::new(server_config(file.server)?));
    let [w_readout, w_server] = file.weights;
    let parts: Vec<(Arc<dyn Scorer>, f64)> =
        vec![(Arc::new(readout), w_readout), (server.clone(), w_server)];
    let blend = Blend::new(parts).map_err(anyhow::Error::msg)?;
    Ok(LoadedBlend {
        blend,
        digest: sha256_hex(&bytes),
        server,
    })
}

fn server_config(s: ServerRef) -> Result<ServerConfig> {
    ensure!(
        s.floor > 0.0 && s.floor <= MAX_FLOOR,
        "server.floor must be in (0, {MAX_FLOOR}], got {}",
        s.floor
    );
    ensure!(
        s.timeout_s > 0.0 && s.timeout_s <= MAX_TIMEOUT_S,
        "server.timeout_s must be in (0, {MAX_TIMEOUT_S}], got {}",
        s.timeout_s
    );
    ensure!(
        (1..=MAX_TOP_LOGPROBS).contains(&s.top_logprobs),
        "server.top_logprobs must be in 1..={MAX_TOP_LOGPROBS}, got {}",
        s.top_logprobs
    );
    ensure!(
        (1..=MAX_STATE_CHARS).contains(&s.max_state_chars),
        "server.max_state_chars must be in 1..={MAX_STATE_CHARS}, got {}",
        s.max_state_chars
    );
    ensure!(
        (1..=MAX_ORDER_CAP).contains(&s.order_cap),
        "server.order_cap must be in 1..={MAX_ORDER_CAP}, got {}",
        s.order_cap
    );
    let table = s
        .orderings
        .into_iter()
        .map(|(k, v)| {
            k.parse::<usize>()
                .map(|k| (k, v))
                .with_context(|| format!("orderings key {k:?} is not a number"))
        })
        .collect::<Result<BTreeMap<_, _>>>()?;
    let orderings = Orderings::new(table, s.order_cap)
        .map_err(anyhow::Error::msg)
        .context("server.orderings")?;
    Ok(ServerConfig {
        base_url: s.base_url,
        model: s.model,
        max_state_chars: s.max_state_chars,
        top_logprobs: s.top_logprobs,
        floor: s.floor,
        timeout: Duration::from_secs_f64(s.timeout_s),
        orderings,
        tag: format!("perm{}", s.order_cap),
    })
}

/// Refuse any server or model other than [`APPROVED_SERVER`], compared exactly.
fn check_server(base_url: &str, model: &str) -> Result<()> {
    let (url, approved_model) = APPROVED_SERVER;
    ensure!(
        base_url == url,
        "the blend would send questions to {base_url:?}; only {url:?} is approved"
    );
    ensure!(
        model == approved_model,
        "the blend names model {model:?}; only {approved_model:?} is approved"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn order_cap_is_bounded_before_any_table_is_read() {
        let (base_url, model) = APPROVED_SERVER;
        let server = ServerRef {
            base_url: base_url.into(),
            model: model.into(),
            max_state_chars: 4000,
            top_logprobs: 20,
            floor: 1e-6,
            timeout_s: 300.0,
            order_cap: MAX_ORDER_CAP + 1,
            orderings: BTreeMap::new(),
        };
        let Err(err) = server_config(server) else {
            panic!("an order cap past the bound was accepted")
        };
        let err = err.to_string();
        assert!(err.contains("order_cap"), "{err}");
    }

    #[test]
    fn oversized_blend_files_are_refused_before_parsing() {
        let path = std::env::temp_dir().join(format!("jev-big-blend-{}.json", std::process::id()));
        std::fs::write(&path, vec![b' '; MAX_BLEND_BYTES as usize + 1]).expect("write");
        let Err(err) = load(&path) else {
            panic!("an oversized blend file was accepted")
        };
        let err = err.to_string();
        std::fs::remove_file(&path).expect("cleanup");
        assert!(err.contains("at most"), "{err}");
    }

    #[test]
    fn only_the_approved_server_and_model_are_accepted() {
        let (url, model) = APPROVED_SERVER;
        assert!(check_server(url, model).is_ok());
        for bad in [
            "http://192.168.10.104:8080/v1/",
            "http://192.168.10.104:9000/v1",
            "https://192.168.10.104:8080/v1",
            "http://127.0.0.1:8080/v1",
            "http://llm.example.com/v1",
        ] {
            let err = check_server(bad, model).expect_err(bad).to_string();
            assert!(err.contains("only"), "{bad}: {err}");
        }
        assert!(check_server(url, "qwen3.6-35b-a3b-other").is_err());
    }
}
