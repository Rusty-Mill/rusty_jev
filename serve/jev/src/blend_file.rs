//! Loads a blend artifact (`blend.json`, written by `jev-fit-blend`): an untempered
//! readout and the 35B letter scorer, combined with the fitted log-linear weights.
//!
//! The artifact pins the readout by its artifact digest and is itself identified by the
//! sha256 of its bytes. The 35B is an external service named by URL and model only; its
//! weights are not pinned.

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
}

/// Load `path`; a relative readout `dir` is taken relative to the artifact's directory.
pub fn load(path: &Path) -> Result<LoadedBlend> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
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
    let server = ServerScorer::new(server_config(file.server)?);
    let [w_readout, w_server] = file.weights;
    let parts: Vec<(Arc<dyn Scorer>, f64)> =
        vec![(Arc::new(readout), w_readout), (Arc::new(server), w_server)];
    let blend = Blend::new(parts).map_err(anyhow::Error::msg)?;
    Ok(LoadedBlend {
        blend,
        digest: sha256_hex(&bytes),
    })
}

fn server_config(s: ServerRef) -> Result<ServerConfig> {
    ensure!(
        s.floor > 0.0 && s.floor < 1.0,
        "server.floor must be in (0, 1), got {}",
        s.floor
    );
    ensure!(
        s.timeout_s > 0.0 && s.timeout_s.is_finite(),
        "server.timeout_s must be positive"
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
    let orderings = Orderings::new(table)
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
