//! 35B adapter: letter scoring against an OpenAI-compatible chat server (llama.cpp,
//! llama-swap), as `jev_eval.server.ServerLetterLogprob` with `--orders all`.
//!
//! Each prompt asks for one token with `top_logprobs`; the probability of each option
//! letter is that option's score, averaged over the configured option orders.
//!
//! Transport is direct: environment proxies are ignored and redirects are not followed, so
//! requests go only to the configured URL. Each item has a total time budget across all of
//! its order requests ([`ITEM_BUDGET`]), on top of the per-request timeout.

use std::time::{Duration, Instant};

use jev_core::letters::{
    MAX_LETTER_OPTIONS, Orderings, all_orders_average, letter_mass, render_prompt,
};
use jev_core::{Question, ScoreError, Scorer};
use serde::Deserialize;
use serde_json::{Value, json};

/// Total time one item may spend across all its order requests
/// (`jev_eval.server.ITEM_BUDGET_S`).
pub const ITEM_BUDGET: Duration = Duration::from_secs(600);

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
            .proxy(None)
            .max_redirects(0)
            .http_status_as_error(false)
            .build()
            .into();
        let name = format!("server:{}:{}", cfg.model, cfg.tag);
        Self { cfg, name, agent }
    }

    fn one_order(&self, q: &Question, deadline: Instant) -> Result<Vec<f64>, ScoreError> {
        let body = self.request(&render_prompt(q, self.cfg.max_state_chars), deadline)?;
        let top = parse_top_logprobs(&body)?;
        Ok(letter_mass(&top, q.options().len(), self.cfg.floor))
    }

    fn request(&self, prompt: &str, deadline: Instant) -> Result<Value, ScoreError> {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(ScoreError(format!(
                "item exceeded its {}s budget",
                ITEM_BUDGET.as_secs()
            )));
        }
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
        let mut response = self
            .agent
            .post(&url)
            .config()
            .timeout_global(Some(self.cfg.timeout.min(remaining)))
            .build()
            .send_json(&payload)
            .map_err(|e| ScoreError(format!("{url}: {e}")))?;
        let status = response.status();
        if !status.is_success() {
            return Err(ScoreError(format!("{url}: server returned {status}")));
        }
        response
            .body_mut()
            .read_json::<Value>()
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
        let deadline = Instant::now() + ITEM_BUDGET;
        all_orders_average(question, &self.cfg.orderings, |q| {
            self.one_order(q, deadline)
        })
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

    use std::collections::BTreeMap;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::Arc as StdArc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use jev_core::Kind;

    /// One-connection HTTP server on loopback that answers `reply` and counts connections.
    fn serve_once(reply: &'static str) -> (String, StdArc<AtomicUsize>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let hits = StdArc::new(AtomicUsize::new(0));
        let seen = hits.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { return };
                seen.fetch_add(1, Ordering::SeqCst);
                let mut buf = [0u8; 8192];
                let _ = stream.read(&mut buf);
                let _ = stream.write_all(reply.as_bytes());
            }
        });
        (format!("http://{addr}/v1"), hits)
    }

    fn scorer(base_url: String) -> ServerScorer {
        // Cap 1: each option count gets just its k cyclic rotations.
        let table: BTreeMap<usize, Vec<Vec<usize>>> = (2..=MAX_LETTER_OPTIONS)
            .map(|k| {
                (
                    k,
                    (0..k)
                        .map(|r| (0..k).map(|i| (i + r) % k).collect())
                        .collect(),
                )
            })
            .collect();
        ServerScorer::new(ServerConfig {
            base_url,
            model: "m".into(),
            max_state_chars: 100,
            top_logprobs: 5,
            floor: 1e-6,
            timeout: Duration::from_secs(5),
            orderings: Orderings::new(table, 1).expect("table"),
            tag: "perm24".into(),
        })
    }

    fn question() -> Question {
        Question::new(
            Kind::Choice,
            "s".into(),
            "q".into(),
            vec!["a".into(), "b".into()],
        )
        .expect("q")
    }

    #[test]
    fn environment_proxies_are_ignored() {
        let s = scorer("http://127.0.0.1:9/v1".into());
        assert!(s.agent.config().proxy().is_none());
        assert_eq!(s.agent.config().max_redirects(), 0);
    }

    #[test]
    fn redirects_are_not_followed() {
        let (target, target_hits) = serve_once("HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}");
        let reply: &'static str = Box::leak(
            format!("HTTP/1.1 307 Temporary Redirect\r\nLocation: {target}/chat/completions\r\nContent-Length: 0\r\n\r\n")
                .into_boxed_str(),
        );
        let (redirecting, hits) = serve_once(reply);
        let err = scorer(redirecting).score(&question()).unwrap_err();
        assert!(err.0.contains("307"), "{}", err.0);
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        assert_eq!(
            target_hits.load(Ordering::SeqCst),
            0,
            "the redirect target was contacted"
        );
    }

    #[test]
    fn a_spent_item_budget_stops_before_any_request() {
        let (url, hits) = serve_once("HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}");
        let s = scorer(url);
        let err = s.request("p", Instant::now()).unwrap_err();
        assert!(err.0.contains("budget"), "{}", err.0);
        assert_eq!(hits.load(Ordering::SeqCst), 0);
    }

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
