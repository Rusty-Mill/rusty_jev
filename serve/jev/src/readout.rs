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
    Question, ScoreError, Scorer, Temperature, apply_temperature, in_text_order, softmax,
};
use serde::Deserialize;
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

/// A loaded readout. Cheap to share: weights are immutable after loading.
pub struct Readout {
    name: String,
    encoder: ModernBert,
    head: Linear,
    tokenizer: Tokenizer,
    temperature: Temperature,
    device: Device,
}

impl Readout {
    /// Load a readout directory on the CPU.
    pub fn load(dir: &Path) -> Result<Self> {
        let device = Device::Cpu;
        let meta: Meta = read_json(&dir.join("readout.json"))?;
        let temperature = Temperature::new(meta.temperature).with_context(|| {
            format!(
                "readout.json: temperature must be positive, got {}",
                meta.temperature
            )
        })?;
        let enc_dir = dir.join("encoder");
        let config = encoder_config(read_json(&enc_dir.join("config.json"))?)?;
        let weights = enc_dir.join("model.safetensors");
        // SAFETY: the file is mapped read-only and not modified while the model lives.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[&weights], DType::F32, &device) }
            .with_context(|| format!("loading {}", weights.display()))?;
        // `save_pretrained` on the bare encoder writes keys without the `model.` prefix
        // candle's ModernBert expects.
        let vb = vb.rename_f(|k| k.strip_prefix("model.").unwrap_or(k).to_string());
        let encoder = ModernBert::load(vb, &config).context("building the encoder")?;
        let head = load_head(&dir.join("readout_head.pt"), config.hidden_size, &device)?;
        let tokenizer = pair_tokenizer(
            &enc_dir.join("tokenizer.json"),
            meta.train.max_len,
            config.pad_token_id,
        )?;
        let dir_name = dir
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let name = format!("readout:{dir_name}+T={:.2}", temperature.get());
        Ok(Self {
            name,
            encoder,
            head,
            tokenizer,
            temperature,
            device,
        })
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
fn pair_tokenizer(path: &Path, max_len: usize, pad_id: u32) -> Result<Tokenizer> {
    let mut tok = Tokenizer::from_file(path)
        .map_err(anyhow::Error::msg)
        .with_context(|| format!("loading {}", path.display()))?;
    let Some(pad_token) = tok.id_to_token(pad_id) else {
        bail!(
            "{}: pad id {pad_id} is not in the vocabulary",
            path.display()
        );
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

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))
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
