//! Loads a blend artifact (`blend.json`, written by `jev-fit-blend`): an untempered
//! readout and the 35B letter scorer, combined with the fitted log-linear weights.
//!
//! The artifact pins the readout by its artifact digest and is itself identified by the
//! sha256 of its bytes. The 35B is an external service named by URL and model only; its
//! weights are not pinned.

use std::collections::BTreeMap;
use std::net::IpAddr;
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

/// Bounds every loader enforces (`jev_eval.blend_file` uses the same).
const MAX_TIMEOUT_S: f64 = 600.0;
const MAX_TOP_LOGPROBS: u32 = 20;
const MAX_STATE_CHARS: usize = 100_000;
const MAX_FLOOR: f64 = 1e-2;

/// Load `path`; a relative readout `dir` is taken relative to the artifact's directory.
///
/// The blend sends each question's state, question and options to its 35B server, so
/// `allow` must name that server's `host:port` exactly, and a plaintext (`http`) server
/// must be on a loopback or private (RFC 1918) IP address.
pub fn load(path: &Path, allow: &str) -> Result<LoadedBlend> {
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
    check_destination(&file.server.base_url, allow)?;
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

/// Refuse a server that is not the explicitly allowed `host:port`, or that would carry
/// questions in plaintext beyond loopback or a private network.
fn check_destination(base_url: &str, allow: &str) -> Result<()> {
    let (scheme, rest) = base_url
        .split_once("://")
        .with_context(|| format!("server.base_url {base_url:?} has no scheme"))?;
    let authority = rest.split('/').next().unwrap_or_default();
    ensure!(
        authority == allow,
        "the blend sends questions to {authority}, but --llm-allow is {allow:?}; allow that host:port explicitly"
    );
    match scheme {
        "https" => Ok(()),
        "http" => {
            let host = authority.rsplit_once(':').map_or(authority, |(h, _)| h);
            let host = host.trim_start_matches('[').trim_end_matches(']');
            let private = match host.parse::<IpAddr>() {
                Ok(IpAddr::V4(ip)) => ip.is_loopback() || ip.is_private(),
                Ok(IpAddr::V6(ip)) => ip.is_loopback(),
                Err(_) => false,
            };
            ensure!(
                private,
                "plaintext http is only allowed to a loopback or private IP address, not {host}"
            );
            Ok(())
        }
        other => bail!("server.base_url scheme {other:?} is not http or https"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn destination_must_be_allowed_exactly() {
        assert!(check_destination("http://192.168.10.104:8080/v1", "192.168.10.104:8080").is_ok());
        assert!(check_destination("http://127.0.0.1:8080/v1", "127.0.0.1:8080").is_ok());
        assert!(check_destination("http://[::1]:8080/v1", "[::1]:8080").is_ok());
        let err =
            check_destination("http://192.168.10.104:8080/v1", "192.168.10.104:9000").unwrap_err();
        assert!(err.to_string().contains("--llm-allow"));
    }

    #[test]
    fn plaintext_only_to_loopback_or_private_ips() {
        for url in [
            "http://8.8.8.8:80/v1",
            "http://llm.example.com:80/v1",
            "http://localhost:8080/v1",
        ] {
            let allow = url.trim_start_matches("http://").trim_end_matches("/v1");
            assert!(check_destination(url, allow).is_err(), "{url}");
        }
        assert!(check_destination("https://llm.example.com/v1", "llm.example.com").is_ok());
        assert!(check_destination("ftp://10.0.0.1/v1", "10.0.0.1").is_err());
        assert!(check_destination("10.0.0.1/v1", "10.0.0.1").is_err());
    }
}
