//! 35B adapter: letter scoring against an OpenAI-compatible chat server (llama.cpp,
//! llama-swap), as `jev_eval.server.ServerLetterLogprob` with `--orders all`.
//!
//! Each prompt asks for one token with `top_logprobs`; the probability of each option
//! letter is that option's score, averaged over the configured option orders.

use std::time::Duration;

use jev_core::letters::{
    MAX_LETTER_OPTIONS, Orderings, all_orders_average, letter_mass, render_prompt,
};
use jev_core::{Question, ScoreError, Scorer};
use serde::Deserialize;
use serde_json::{Value, json};

/// Server scorer settings; field meanings as `jev_eval.server.ServerConfig`.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub base_url: String,
    pub model: String,
    pub max_state_chars: usize,
    pub top_logprobs: u32,
    pub floor: f64,
    pub timeout: Duration,
    pub orderings: Orderings,
    /// Order policy tag for the name, e.g. `perm24`.
    pub tag: String,
}

pub struct ServerScorer {
    cfg: ServerConfig,
    name: String,
    agent: ureq::Agent,
}

impl ServerScorer {
    pub fn new(cfg: ServerConfig) -> Self {
        let agent = ureq::Agent::config_builder()
            .timeout_global(Some(cfg.timeout))
            .build()
            .into();
        let name = format!("server:{}:{}", cfg.model, cfg.tag);
        Self { cfg, name, agent }
    }

    fn one_order(&self, q: &Question) -> Result<Vec<f64>, ScoreError> {
        let body = self.request(&render_prompt(q, self.cfg.max_state_chars))?;
        let top = parse_top_logprobs(&body)?;
        Ok(letter_mass(&top, q.options().len(), self.cfg.floor))
    }

    fn request(&self, prompt: &str) -> Result<Value, ScoreError> {
        let payload = json!({
            "model": self.cfg.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1,
            "temperature": 0,
            "logprobs": true,
            "top_logprobs": self.cfg.top_logprobs,
            // Thinking models (Qwen3) must answer directly; ignored by servers that don't know it.
            "chat_template_kwargs": {"enable_thinking": false},
        });
        let url = format!(
            "{}/chat/completions",
            self.cfg.base_url.trim_end_matches('/')
        );
        self.agent
            .post(&url)
            .send_json(&payload)
            .and_then(|mut r| r.body_mut().read_json::<Value>())
            .map_err(|e| ScoreError(format!("{url}: {e}")))
    }
}

impl Scorer for ServerScorer {
    fn name(&self) -> &str {
        &self.name
    }

    fn max_options(&self) -> usize {
        MAX_LETTER_OPTIONS
    }

    fn score(&self, question: &Question) -> Result<Vec<f64>, ScoreError> {
        all_orders_average(question, &self.cfg.orderings, |q| self.one_order(q))
    }
}

#[derive(Deserialize)]
struct TopLogprob {
    #[serde(default)]
    token: String,
    logprob: f64,
}

/// The first generated token's top-logprobs list from a chat-completions response.
fn parse_top_logprobs(body: &Value) -> Result<Vec<(String, f64)>, ScoreError> {
    let top = body
        .pointer("/choices/0/logprobs/content/0/top_logprobs")
        .cloned();
    let Some(top) = top else {
        let shown: String = body.to_string().chars().take(300).collect();
        return Err(ScoreError(format!("response has no top_logprobs: {shown}")));
    };
    let entries: Vec<TopLogprob> = serde_json::from_value(top)
        .map_err(|e| ScoreError(format!("malformed top_logprobs: {e}")))?;
    Ok(entries.into_iter().map(|t| (t.token, t.logprob)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_llama_server_top_logprobs() {
        let body = json!({"choices": [{"logprobs": {"content": [{"token": "A", "logprob": -0.1,
            "top_logprobs": [{"token": "A", "logprob": -0.1}, {"token": " B", "logprob": -2.5}]}]}}]});
        let top = parse_top_logprobs(&body).expect("parses");
        assert_eq!(top, vec![("A".to_string(), -0.1), (" B".to_string(), -2.5)]);
    }

    #[test]
    fn missing_logprobs_is_a_score_error() {
        let err =
            parse_top_logprobs(&json!({"choices": [{"message": {"content": "A"}}]})).unwrap_err();
        assert!(err.0.contains("no top_logprobs"));
        let err = parse_top_logprobs(
            &json!({"choices": [{"logprobs": {"content": [{"top_logprobs": [{"token": "A"}]}]}}]}),
        )
        .unwrap_err();
        assert!(err.0.contains("malformed"));
    }
}
