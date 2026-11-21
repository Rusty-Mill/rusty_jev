//! Readout adapter: the trained `jev_eval` readout (ModernBERT encoder, mean pooling,
//! linear head, fitted temperature) run in candle.
//!
//! Loads the directory `jev-train-readout` writes, unchanged:
//! `encoder/{config.json, model.safetensors, tokenizer.json}`, `readout_head.pt` and
//! `readout.json` (training settings and the fitted temperature).

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use candle_core::{D, DType, Device, Tensor};
use candle_nn::{Linear, Module, VarBuilder};
use candle_transformers::models::modernbert::{Config, ModernBert};
use jev_core::{
    Kind, Question, ScoreError, Scorer, Temperature, apply_temperature, in_text_order, softmax,
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use tokenizers::{
    EncodeInput, PaddingDirection, PaddingParams, PaddingStrategy, Tokenizer, TruncationDirection,
    TruncationParams, TruncationStrategy,
};

/// The parts of `readout.json` scoring depends on.
#[derive(Debug, Deserialize)]
struct Meta {
    train: TrainMeta,
    temperature: f64,
}

#[derive(Debug, Deserialize)]
struct TrainMeta {
    max_len: usize,
}

/// A loaded readout. Weights are owned and immutable after loading.
pub struct Readout {
    name: String,
    digest: String,
    encoder: ModernBert,
    head: Linear,
    tokenizer: Tokenizer,
    temperature: Temperature,
    device: Device,
}

/// Artifact files that define a readout, in digest order (paths relative to its directory).
/// Top-level files a readout consumes; everything under `encoder/` is consumed too.
const TOP_FILES: [&str; 2] = ["readout.json", "readout_head.pt"];
/// Encoder files this loader parses; others under `encoder/` are hashed but not read.
const REQUIRED_ENCODER: [&str; 3] = [
    "encoder/config.json",
    "encoder/model.safetensors",
    "encoder/tokenizer.json",
];

impl Readout {
    /// Load a readout directory on the CPU.
    ///
    /// Every artifact is read into memory once, hashed, and parsed from those bytes, so the
    /// digest names exactly the weights being served and later edits to the run directory
    /// cannot change a loaded model. The head is the exception: candle reads `.pt` files by
    /// path only, so its bytes are re-read after loading and must match the hashed copy.
    pub fn load(dir: &Path) -> Result<Self> {
        let device = Device::Cpu;
        let mut files = read_artifacts(dir)?;
        let digest = artifact_digest(files.iter().map(|(k, v)| (k.as_str(), v.as_slice())));
        check_tokenizer_config(
            files
                .get("encoder/tokenizer_config.json")
                .map(Vec::as_slice),
        )?;
        let mut take = |rel: &str| {
            files
                .remove(rel)
                .with_context(|| format!("{} has no {rel}", dir.display()))
        };
        let readout_json = take("readout.json")?;
        let head_pt = take("readout_head.pt")?;
        let config_json = take("encoder/config.json")?;
        let weights = take("encoder/model.safetensors")?;
        let tokenizer_json = take("encoder/tokenizer.json")?;

        let meta: Meta = serde_json::from_slice(&readout_json).context("parsing readout.json")?;
        let temperature = Temperature::new(meta.temperature).with_context(|| {
            format!(
                "readout.json: temperature must be in [{}, {}], got {}",
                Temperature::MIN,
                Temperature::MAX,
                meta.temperature
            )
        })?;
        let config = encoder_config(
            serde_json::from_slice(&config_json).context("parsing encoder/config.json")?,
        )?;
        let vb = VarBuilder::from_buffered_safetensors(weights, DType::F32, &device)
            .context("loading encoder/model.safetensors")?;
        // `save_pretrained` on the bare encoder writes keys without the `model.` prefix
        // candle's ModernBert expects.
        let vb = vb.rename_f(|k| k.strip_prefix("model.").unwrap_or(k).to_string());
        let encoder = ModernBert::load(vb, &config).context("building the encoder")?;
        // candle parses `.pt` by path, so this relies on a trusted, immutable snapshot; the
        // re-hash below catches a change but cannot prove which bytes the parser read.
        let head_path = dir.join("readout_head.pt");
        let head = load_head(&head_path, config.hidden_size, &device)?;
        ensure!(
            sha256_hex(&read(&head_path)?) == sha256_hex(&head_pt),
            "{} changed while loading",
            head_path.display()
        );
        let tokenizer = pair_tokenizer(&tokenizer_json, meta.train.max_len, config.pad_token_id)?;
        let dir_name = dir
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let name = format!(
            "readout:{dir_name}+T={:.2}#{}",
            temperature.get(),
            &digest[..12]
        );
        Ok(Self {
            name,
            digest,
            encoder,
            head,
            tokenizer,
            temperature,
            device,
        })
    }

    /// The same readout without its fitted temperature, as a blend component: the blend
    /// weights absorb the temperature (`jev_eval.cli._blend` does the same).
    pub fn untempered(mut self) -> Self {
        self.temperature = Temperature::ONE;
        if let Some(cut) = self.name.find("+T=") {
            let digest_tag = self
                .name
                .rfind('#')
                .map(|i| self.name[i..].to_string())
                .unwrap_or_default();
            self.name = format!("{}+T=1.00{digest_tag}", &self.name[..cut]);
        }
        self
    }

    /// sha256 over the artifacts this readout was loaded from; see [`artifact_digest`].
    pub fn digest(&self) -> &str {
        &self.digest
    }

    /// Untempered distribution over the question's options, in their given order.
    fn raw(&self, q: &Question) -> Result<Vec<f64>> {
        let pairs: Vec<EncodeInput> = q
            .options()
            .iter()
            .map(|o| (q.state().to_string(), option_text(q.question(), o)).into())
            .collect();
        let enc = self
            .tokenizer
            .encode_batch(pairs, true)
            .map_err(anyhow::Error::msg)
            .context("tokenizing")?;
        let (n, len) = (enc.len(), enc.first().map_or(0, |e| e.len()));
        let ids: Vec<u32> = enc
            .iter()
            .flat_map(|e| e.get_ids().iter().copied())
            .collect();
        let mask: Vec<u32> = enc
            .iter()
            .flat_map(|e| e.get_attention_mask().iter().copied())
            .collect();
        ensure!(ids.len() == n * len, "tokenizer returned ragged batch");
        let ids = Tensor::from_vec(ids, (n, len), &self.device)?;
        let mask = Tensor::from_vec(mask, (n, len), &self.device)?;
        let hidden = self.encoder.forward(&ids, &mask)?;
        let logits = self
            .head
            .forward(&mean_pool(&hidden, &mask)?)?
            .squeeze(D::Minus1)?;
        let z: Vec<f64> = logits.to_dtype(DType::F64)?.to_vec1()?;
        Ok(softmax(&z))
    }
}

impl Scorer for Readout {
    fn name(&self) -> &str {
        &self.name
    }

    fn max_options(&self) -> usize {
        Kind::Choice.arity().1
    }

    fn score(&self, question: &Question) -> Result<Vec<f64>, ScoreError> {
        in_text_order(question, |q| {
            let p = self.raw(q).map_err(|e| ScoreError(format!("{e:#}")))?;
            Ok(apply_temperature(&p, self.temperature))
        })
    }
}

/// Second segment of each pair, as `jev_eval.readout.option_text`.
fn option_text(question: &str, option: &str) -> String {
    format!("{question} Answer: {option}")
}

/// Mean of the hidden states over real (unpadded) tokens: (n, len, h) -> (n, h).
fn mean_pool(hidden: &Tensor, mask: &Tensor) -> candle_core::Result<Tensor> {
    let mask = mask.to_dtype(hidden.dtype())?.unsqueeze(D::Minus1)?;
    let summed = hidden.broadcast_mul(&mask)?.sum(1)?;
    let counts = mask.sum(1)?.clamp(1.0, f64::INFINITY)?;
    summed.broadcast_div(&counts)
}

/// The linear head saved by `torch.save(head.state_dict())`: weight (1, h), bias (1).
fn load_head(path: &Path, hidden: usize, device: &Device) -> Result<Linear> {
    let vb = VarBuilder::from_pth(path, DType::F32, device)
        .with_context(|| format!("loading {}", path.display()))?;
    candle_nn::linear(hidden, 1, vb).with_context(|| {
        format!(
            "{}: expected weight (1, {hidden}) and bias (1)",
            path.display()
        )
    })
}

/// Pair tokenizer that truncates the state first and keeps the option text whole, as
/// `hf_tokenizer(...)` with `truncation="only_first"` and `padding=True`.
fn pair_tokenizer(json: &[u8], max_len: usize, pad_id: u32) -> Result<Tokenizer> {
    let mut tok = Tokenizer::from_bytes(json)
        .map_err(anyhow::Error::msg)
        .context("loading encoder/tokenizer.json")?;
    let Some(pad_token) = tok.id_to_token(pad_id) else {
        bail!("encoder/tokenizer.json: pad id {pad_id} is not in the vocabulary");
    };
    tok.with_truncation(Some(TruncationParams {
        max_length: max_len,
        strategy: TruncationStrategy::OnlyFirst,
        stride: 0,
        direction: TruncationDirection::Right,
    }))
    .map_err(anyhow::Error::msg)?;
    tok.with_padding(Some(PaddingParams {
        strategy: PaddingStrategy::BatchLongest,
        direction: PaddingDirection::Right,
        pad_to_multiple_of: None,
        pad_id,
        pad_type_id: 0,
        pad_token,
    }));
    Ok(tok)
}

/// ModernBERT config from `config.json`. transformers 5 moved the two rope thetas into
/// `rope_parameters.{full,sliding}_attention.rope_theta`; copy them back to the flat
/// `global_rope_theta` / `local_rope_theta` fields candle reads, so either layout loads.
fn encoder_config(mut raw: serde_json::Value) -> Result<Config> {
    let nested = [
        ("global_rope_theta", "full_attention"),
        ("local_rope_theta", "sliding_attention"),
    ];
    for (flat, kind) in nested {
        if raw.get(flat).is_some_and(|v| !v.is_null()) {
            continue;
        }
        let theta = raw
            .pointer(&format!("/rope_parameters/{kind}/rope_theta"))
            .cloned();
        let Some(theta) = theta else {
            bail!("config.json has neither {flat} nor rope_parameters.{kind}.rope_theta");
        };
        raw[flat] = theta;
    }
    serde_json::from_value(raw).context("config.json is not a ModernBERT config")
}

fn read(path: &Path) -> Result<Vec<u8>> {
    std::fs::read(path).with_context(|| format!("reading {}", path.display()))
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Every file the readout consumes, keyed by `/`-separated path relative to `dir`:
/// [`TOP_FILES`] and all files under `encoder/` (where transformers reads its sidecars).
/// Other files in the run directory (checkpoints, logs) are not part of the model.
/// Read every consumed file into memory, keyed by `/`-separated relative path.
///
/// Artifact contract (shared with `jev_eval.parity.consumed_files`): the top-level files and
/// everything under `encoder/` must be regular files or directories reached without
/// following a symlink; a symlink or special file anywhere in that set is refused.
fn read_artifacts(dir: &Path) -> Result<BTreeMap<String, Vec<u8>>> {
    let mut files = BTreeMap::new();
    for rel in TOP_FILES {
        let path = dir.join(rel);
        ensure!(
            entry_kind(&path)? == Entry::File,
            "{} is not a regular file",
            path.display()
        );
        files.insert(rel.to_string(), read(&path)?);
    }
    let encoder = dir.join("encoder");
    ensure!(
        entry_kind(&encoder)? == Entry::Dir,
        "{} is not a directory",
        encoder.display()
    );
    let mut pending = vec![encoder];
    while let Some(d) = pending.pop() {
        let entries = std::fs::read_dir(&d).with_context(|| format!("listing {}", d.display()))?;
        for entry in entries {
            let path = entry
                .with_context(|| format!("listing {}", d.display()))?
                .path();
            match entry_kind(&path)? {
                Entry::Dir => pending.push(path),
                Entry::File => {
                    files.insert(relative(dir, &path)?, read(&path)?);
                }
                Entry::Other => bail!("{} is a symlink or special file", path.display()),
            }
        }
    }
    for rel in REQUIRED_ENCODER {
        ensure!(files.contains_key(rel), "{} has no {rel}", dir.display());
    }
    Ok(files)
}

#[derive(Debug, PartialEq, Eq)]
enum Entry {
    File,
    Dir,
    Other,
}

/// What `path` itself is, without following a final symlink.
fn entry_kind(path: &Path) -> Result<Entry> {
    let ft = std::fs::symlink_metadata(path)
        .with_context(|| format!("reading {}", path.display()))?
        .file_type();
    Ok(match (ft.is_file(), ft.is_dir()) {
        (true, _) => Entry::File,
        (_, true) => Entry::Dir,
        _ => Entry::Other,
    })
}

fn relative(dir: &Path, path: &Path) -> Result<String> {
    let rel = path
        .strip_prefix(dir)
        .with_context(|| format!("{} outside {}", path.display(), dir.display()))?;
    let parts: Vec<String> = rel
        .components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect();
    Ok(parts.join("/"))
}

/// The tokenizer contract both languages apply: pairs truncate the state (first segment)
/// on the right and pad on the right. A `tokenizer_config.json` that asks for anything
/// else is refused rather than silently overridden.
fn check_tokenizer_config(json: Option<&[u8]>) -> Result<()> {
    let Some(json) = json else {
        return Ok(());
    };
    let cfg: serde_json::Value =
        serde_json::from_slice(json).context("parsing encoder/tokenizer_config.json")?;
    for key in ["truncation_side", "padding_side"] {
        match cfg.get(key) {
            None | Some(serde_json::Value::Null) => {}
            Some(v) if v == "right" => {}
            Some(v) => {
                bail!("encoder/tokenizer_config.json: {key} is {v}, only \"right\" is supported")
            }
        }
    }
    Ok(())
}

/// Digest of a readout: sha256 of the lines `"{relative path}\t{sha256 of file}\n"` over
/// the consumed files (see [`read_artifacts`]) in path order.
/// `jev_eval.parity.artifact_digest` computes the same value.
pub fn artifact_digest<'a>(files: impl Iterator<Item = (&'a str, &'a [u8])>) -> String {
    let manifest: String = files
        .map(|(rel, bytes)| format!("{rel}\t{}\n", sha256_hex(bytes)))
        .collect();
    sha256_hex(manifest.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn base() -> serde_json::Value {
        json!({
            "vocab_size": 10, "hidden_size": 8, "num_hidden_layers": 1, "num_attention_heads": 2,
            "intermediate_size": 16, "max_position_embeddings": 64, "layer_norm_eps": 1e-5,
            "pad_token_id": 0, "global_attn_every_n_layers": 3, "local_attention": 16
        })
    }

    #[test]
    fn reads_flat_rope_thetas() {
        let mut raw = base();
        raw["global_rope_theta"] = json!(160000.0);
        raw["local_rope_theta"] = json!(10000.0);
        let c = encoder_config(raw).expect("config");
        assert_eq!(
            (c.global_rope_theta, c.local_rope_theta),
            (160000.0, 10000.0)
        );
    }

    #[test]
    fn reads_nested_rope_parameters() {
        let mut raw = base();
        raw["global_rope_theta"] = serde_json::Value::Null;
        raw["rope_parameters"] = json!({
            "full_attention": {"rope_theta": 160000.0}, "sliding_attention": {"rope_theta": 10000.0}
        });
        let c = encoder_config(raw).expect("config");
        assert_eq!(
            (c.global_rope_theta, c.local_rope_theta),
            (160000.0, 10000.0)
        );
    }

    #[test]
    fn missing_rope_theta_is_an_error() {
        let err = encoder_config(base()).unwrap_err();
        assert!(err.to_string().contains("global_rope_theta"));
    }

    #[test]
    fn digest_matches_the_documented_manifest() {
        // sha256("a\t" + sha256("x") + "\n"), computed independently with sha256sum.
        let d = artifact_digest([("a", b"x".as_slice())].into_iter());
        let manifest = format!("a\t{}\n", sha256_hex(b"x"));
        assert_eq!(d, sha256_hex(manifest.as_bytes()));
        assert_eq!(
            sha256_hex(b"x"),
            "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881"
        );
    }

    #[test]
    fn tokenizer_sidecar_must_keep_right_truncation_and_padding() {
        assert!(check_tokenizer_config(None).is_ok());
        assert!(
            check_tokenizer_config(Some(
                br#"{"truncation_side": "right", "padding_side": "right"}"#
            ))
            .is_ok()
        );
        assert!(check_tokenizer_config(Some(br#"{"model_max_length": 8192}"#)).is_ok());
        let err = check_tokenizer_config(Some(br#"{"truncation_side": "left"}"#)).unwrap_err();
        assert!(err.to_string().contains("truncation_side"));
        assert!(check_tokenizer_config(Some(br#"{"padding_side": "left"}"#)).is_err());
        assert!(check_tokenizer_config(Some(b"not json")).is_err());
    }

    #[test]
    fn digest_covers_every_encoder_file_and_ignores_the_rest() {
        let dir = fixture("digest");
        let write = |rel: &str, body: &str| {
            let path = dir.join(rel);
            std::fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
            std::fs::write(path, body).expect("write");
        };
        write("checkpoint.pt", "training state");
        let digest = |dir: &Path| {
            let files = read_artifacts(dir).expect("reads");
            artifact_digest(files.iter().map(|(k, v)| (k.as_str(), v.as_slice())))
        };
        let base = digest(&dir);
        write("checkpoint.pt", "changed");
        assert_eq!(digest(&dir), base, "files outside the model must not count");
        write(
            "encoder/tokenizer_config.json",
            r#"{"truncation_side": "right"}"#,
        );
        let with_sidecar = digest(&dir);
        assert_ne!(with_sidecar, base);
        write(
            "encoder/tokenizer_config.json",
            r#"{"truncation_side": "left"}"#,
        );
        assert_ne!(digest(&dir), with_sidecar);
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    /// A fresh valid readout tree under the temp dir; `tag` keeps tests apart.
    fn fixture(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("jev-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for rel in TOP_FILES.iter().chain(REQUIRED_ENCODER.iter()) {
            let path = dir.join(rel);
            std::fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
            std::fs::write(path, rel).expect("write");
        }
        dir
    }

    #[cfg(unix)]
    #[test]
    fn symlinks_and_special_files_are_refused() {
        use std::os::unix::fs::symlink;
        type Breaker = fn(&Path);
        let cases: [(&str, Breaker); 5] = [
            ("link-file", |d| {
                symlink(d.join("readout.json"), d.join("encoder/extra.json")).expect("link")
            }),
            ("link-dir", |d| {
                symlink(d.join("encoder"), d.join("encoder/loop")).expect("link")
            }),
            ("link-root", |d| {
                std::fs::rename(d.join("encoder"), d.join("real")).expect("mv");
                symlink(d.join("real"), d.join("encoder")).expect("link")
            }),
            ("link-top", |d| {
                std::fs::rename(d.join("readout_head.pt"), d.join("head")).expect("mv");
                symlink(d.join("head"), d.join("readout_head.pt")).expect("link")
            }),
            ("fifo", |d| {
                let ok = std::process::Command::new("mkfifo")
                    .arg(d.join("encoder/pipe"))
                    .status()
                    .expect("mkfifo")
                    .success();
                assert!(ok, "mkfifo failed");
            }),
        ];
        for (tag, breaker) in cases {
            let dir = fixture(tag);
            read_artifacts(&dir).expect("the clean fixture reads");
            breaker(&dir);
            let err = read_artifacts(&dir).expect_err(tag).to_string();
            assert!(
                err.contains("symlink")
                    || err.contains("not a regular file")
                    || err.contains("not a directory"),
                "{tag}: {err}"
            );
            std::fs::remove_dir_all(&dir).expect("cleanup");
        }
    }

    #[test]
    fn digest_matches_the_python_fixture() {
        // Same fixture and digest as eval/tests/test_parity.py.
        let files = [
            ("encoder/config.json", "c"),
            ("encoder/model.safetensors", "d"),
            ("encoder/sub/x.txt", "f"),
            ("encoder/tokenizer.json", "e"),
            ("readout.json", "a"),
            ("readout_head.pt", "b"),
        ];
        let d = artifact_digest(files.iter().map(|(k, v)| (*k, v.as_bytes())));
        assert_eq!(
            d,
            "82dfc2657da6274f174e315151cdbc8c9ea24fb8c6355cc937b7f1cf52300f91"
        );
    }

    #[test]
    fn mean_pool_ignores_padding() {
        let hidden =
            Tensor::new(&[[[1f32, 2.], [3., 4.], [100., 100.]]], &Device::Cpu).expect("tensor");
        let mask = Tensor::new(&[[1u32, 1, 0]], &Device::Cpu).expect("tensor");
        let pooled: Vec<Vec<f32>> = mean_pool(&hidden, &mask)
            .expect("pool")
            .to_vec2()
            .expect("vec");
        assert_eq!(pooled, vec![vec![2., 3.]]);
    }
}
