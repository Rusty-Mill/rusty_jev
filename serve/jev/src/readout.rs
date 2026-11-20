//! Readout adapter: the trained `jev_eval` readout (ModernBERT encoder, mean pooling,
//! linear head, fitted temperature) run in candle.
//!
//! Loads the directory `jev-train-readout` writes, unchanged:
//! `encoder/{config.json, model.safetensors, tokenizer.json}`, `readout_head.pt` and
//! `readout.json` (training settings and the fitted temperature).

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
pub const ARTIFACTS: [&str; 5] = [
    "readout.json",
    "readout_head.pt",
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
        let mut files: Vec<Vec<u8>> = ARTIFACTS
            .iter()
            .map(|rel| read(&dir.join(rel)))
            .collect::<Result<_>>()?;
        let digest = artifact_digest(
            ARTIFACTS
                .iter()
                .copied()
                .zip(files.iter().map(Vec::as_slice)),
        );
        let [readout_json, head_pt, config_json, weights, tokenizer_json] =
            std::array::from_fn(|i| std::mem::take(&mut files[i]));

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
        self.temperature = Temperature::new(1.0).expect("1.0 is in the supported range");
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

/// Digest of a readout: sha256 of the lines `"{relative path}\t{sha256 of file}\n"` in
/// [`ARTIFACTS`] order. `jev_eval.parity.artifact_digest` computes the same value.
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
