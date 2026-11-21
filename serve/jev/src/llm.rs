//! 35B adapter: letter scoring against an OpenAI-compatible chat server (llama.cpp,
//! llama-swap), as `jev_eval.server.ServerLetterLogprob` with `--orders all`.
//!
//! Each prompt asks for one token with `top_logprobs`; the probability of each option
//! letter is that option's score, averaged over the configured option orders.
//!
//! Transport is direct: environment proxies are ignored and redirects are not followed, so
//! requests go only to the configured URL. Each item has a total time budget across all of
//! its order requests ([`ITEM_BUDGET`]), on top of the per-request timeout.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use jev_core::letters::{
    MAX_LETTER_OPTIONS, Orderings, all_orders_average, has_letter, letter_mass, render_prompt,
};
use jev_core::{Question, ScoreError, Scorer, check_distribution};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Total time one item may spend across all its order requests
/// (`jev_eval.server.ITEM_BUDGET_S`).
pub const ITEM_BUDGET: Duration = Duration::from_secs(600);

/// Largest response body read (`jev_eval.server.MAX_RESPONSE_BYTES`); a top-20 logprobs
/// reply is a few KB.
pub const MAX_RESPONSE_BYTES: u64 = 1 << 20;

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

/// What a server scorer has done so far, counted by this adapter (not observed on the
/// server): every order it was asked to score ends in exactly one of `skipped`,
/// `transport_errors`, `invalid_responses` or `ok`, and `sent = transport_errors +
/// invalid_responses + ok`. `no_letter_mass` is the part of `ok` that is only the
/// uniform floor.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct Usage {
    /// The orderings table's cap (orders per item for more than 4 options).
    pub order_cap: usize,
    /// Orders refused locally before dispatch because the item's budget was spent.
    pub skipped: usize,
    /// Requests dispatched to the server.
    pub sent: usize,
    /// Dispatched requests that failed in transport: connect, timeout, non-2xx status,
    /// oversize or unreadable body.
    pub transport_errors: usize,
    /// Bodies received whole but not usable: not JSON, or no top-logprobs list.
    pub invalid_responses: usize,
    /// Orders scored.
    pub ok: usize,
    /// Scored orders whose top logprobs named no option letter, so their probabilities
    /// are the uniform floor rather than evidence.
    pub no_letter_mass: usize,
}

#[derive(Default)]
struct Counters {
    skipped: AtomicUsize,
    sent: AtomicUsize,
    transport_errors: AtomicUsize,
    invalid_responses: AtomicUsize,
    ok: AtomicUsize,
    no_letter_mass: AtomicUsize,
}

fn bump(counter: &AtomicUsize) {
    counter.fetch_add(1, Ordering::Relaxed);
}

pub struct ServerScorer {
    cfg: ServerConfig,
    name: String,
    agent: ureq::Agent,
    counters: Counters,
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
        Self {
            cfg,
            name,
            agent,
            counters: Counters::default(),
        }
    }

    /// Counts so far; see [`Usage`].
    pub fn usage(&self) -> Usage {
        let c = &self.counters;
        Usage {
            order_cap: self.cfg.orderings.cap(),
            skipped: c.skipped.load(Ordering::Relaxed),
            sent: c.sent.load(Ordering::Relaxed),
            transport_errors: c.transport_errors.load(Ordering::Relaxed),
            invalid_responses: c.invalid_responses.load(Ordering::Relaxed),
            ok: c.ok.load(Ordering::Relaxed),
            no_letter_mass: c.no_letter_mass.load(Ordering::Relaxed),
        }
    }

    fn one_order(&self, q: &Question, deadline: Instant) -> Result<Vec<f64>, ScoreError> {
        let text = self.request(&render_prompt(q, self.cfg.max_state_chars), deadline)?;
        let k = q.options().len();
        let scored = serde_json::from_str::<Value>(&text)
            .map_err(|e| ScoreError(format!("response is not JSON: {e}")))
            .and_then(|body| parse_top_logprobs(&body))
            .and_then(|top| {
                Ok((
                    checked(letter_mass(&top, k, self.cfg.floor), q)?,
                    has_letter(&top, k),
                ))
            });
        match scored {
            Ok((p, lettered)) => {
                bump(&self.counters.ok); // only once valid probabilities exist
                if !lettered {
                    bump(&self.counters.no_letter_mass);
                }
                Ok(p)
            }
            Err(e) => {
                bump(&self.counters.invalid_responses);
                Err(e)
            }
        }
    }

    /// Dispatch one prompt and return the raw body, unless the item's budget is spent.
    fn request(&self, prompt: &str, deadline: Instant) -> Result<String, ScoreError> {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            bump(&self.counters.skipped);
            return Err(ScoreError(format!(
                "item exceeded its {}s budget",
                ITEM_BUDGET.as_secs()
            )));
        }
        bump(&self.counters.sent);
        self.send(prompt, self.cfg.timeout.min(remaining))
            .inspect_err(|_| bump(&self.counters.transport_errors))
    }

    fn send(&self, prompt: &str, timeout: Duration) -> Result<String, ScoreError> {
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
            .timeout_global(Some(timeout))
            .build()
            .send_json(&payload)
            .map_err(|e| ScoreError(format!("{url}: {e}")))?;
        let status = response.status();
        if !status.is_success() {
            return Err(ScoreError(format!("{url}: server returned {status}")));
        }
        response
            .body_mut()
            .with_config()
            .limit(MAX_RESPONSE_BYTES)
            .read_to_string()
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
    if let Some(bad) = entries
        .iter()
        .find(|t| !t.logprob.is_finite() || t.logprob > 0.0)
    {
        return Err(ScoreError(format!(
            "top_logprobs logprob {} is not a finite log probability <= 0",
            bad.logprob
        )));
    }
    Ok(entries.into_iter().map(|t| (t.token, t.logprob)).collect())
}

/// `p` unchanged if it is a valid distribution over `q`'s options.
fn checked(p: Vec<f64>, q: &Question) -> Result<Vec<f64>, ScoreError> {
    check_distribution(&p, q.options().len())
        .map_err(|e| ScoreError(format!("letter probabilities are invalid: {e}")))?;
    Ok(p)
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

    /// Read one whole HTTP request (headers, then `Content-Length` body bytes), so the
    /// server never closes with request bytes unread, which would reset the connection.
    fn read_request(stream: &mut std::net::TcpStream) {
        let mut head = Vec::new();
        let mut byte = [0u8; 1];
        while !head.ends_with(b"\r\n\r\n") {
            match stream.read(&mut byte) {
                Ok(1) => head.push(byte[0]),
                _ => return,
            }
        }
        let len = String::from_utf8_lossy(&head)
            .lines()
            .find_map(|l| {
                l.to_ascii_lowercase()
                    .strip_prefix("content-length:")
                    .map(|v| v.trim().to_string())
            })
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0);
        let mut body = vec![0u8; len];
        let _ = stream.read_exact(&mut body);
    }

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
                read_request(&mut stream);
                let _ = stream.write_all(reply.as_bytes());
            }
        });
        (format!("http://{addr}/v1"), hits)
    }

    /// A well-formed reply whose logprob is positive, so it is no log probability.
    const POSITIVE_REPLY: &str = concat!(
        "HTTP/1.1 200 OK\r\nContent-Length: 87\r\n\r\n",
        r#"{"choices":[{"logprobs":{"content":[{"top_logprobs":[{"token":"A","logprob":1e6}]}]}}]}"#
    );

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
    fn usage_separates_skipped_transport_invalid_and_ok() {
        // Two scored orders, then one order each skipped, failed in transport and invalid.
        let s = scorer(replay_server());
        s.score(&question()).expect("scores");
        let _ = s.one_order(&question(), Instant::now());
        let dead = scorer("http://127.0.0.1:9/v1".into());
        let _ = dead.one_order(&question(), Instant::now() + ITEM_BUDGET);
        let (url, _) = serve_once("HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}");
        let bad = scorer(url);
        let _ = bad.one_order(&question(), Instant::now() + ITEM_BUDGET);
        let (url, _) = serve_once(POSITIVE_REPLY);
        let positive = scorer(url);
        let err = positive
            .one_order(&question(), Instant::now() + ITEM_BUDGET)
            .unwrap_err();
        assert!(err.0.contains("log probability"), "{}", err.0);
        let usage = |skipped, sent, transport_errors, invalid_responses, ok| Usage {
            order_cap: 1,
            skipped,
            sent,
            transport_errors,
            invalid_responses,
            ok,
            no_letter_mass: 0,
        };
        assert_eq!(s.usage(), usage(1, 2, 0, 0, 2));
        assert_eq!(dead.usage(), usage(0, 1, 1, 0, 0));
        assert_eq!(bad.usage(), usage(0, 1, 0, 1, 0));
        assert_eq!(positive.usage(), usage(0, 1, 0, 1, 0));
    }

    #[test]
    fn a_reply_naming_no_letter_is_ok_but_counted_as_floor_only() {
        let (url, _) = serve_once(concat!(
            "HTTP/1.1 200 OK\r\nContent-Length: 88\r\n\r\n",
            r#"{"choices":[{"logprobs":{"content":[{"top_logprobs":[{"token":"Z","logprob":-0.1}]}]}}]}"#
        ));
        let s = scorer(url);
        let p = s
            .one_order(&question(), Instant::now() + ITEM_BUDGET)
            .expect("floor");
        assert!(p.iter().all(|x| (x - 0.5).abs() < 1e-12), "{p:?}");
        let u = s.usage();
        assert_eq!((u.sent, u.ok, u.no_letter_mass), (1, 1, 1));
    }

    #[test]
    fn only_finite_non_positive_logprobs_are_accepted() {
        let body = |logprob: &str| {
            format!(
                r#"{{"choices":[{{"logprobs":{{"content":[{{"top_logprobs":[{{"token":"A","logprob":{logprob}}}]}}]}}}}]}}"#
            )
        };
        let huge_int = format!("1{}", "0".repeat(400));
        for bad in ["0.5", "1e6", "1e400", huge_int.as_str(), "\"x\""] {
            let parsed = serde_json::from_str::<Value>(&body(bad))
                .map_err(|e| ScoreError(e.to_string()))
                .and_then(|v| parse_top_logprobs(&v));
            assert!(parsed.is_err(), "{bad} was accepted");
        }
        let ok = serde_json::from_str::<Value>(&body("0")).expect("json");
        assert_eq!(
            parse_top_logprobs(&ok).expect("valid"),
            vec![("A".into(), 0.0)]
        );
    }

    #[test]
    fn letter_probabilities_must_form_a_distribution() {
        let q = question();
        assert!(checked(vec![0.25, 0.75], &q).is_ok());
        assert!(checked(vec![1.0], &q).is_err());
        assert!(checked(vec![f64::NAN, 0.5], &q).is_err());
    }

    #[test]
    fn a_spent_item_budget_stops_before_any_request() {
        let (url, hits) = serve_once("HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}");
        let s = scorer(url);
        let err = s.request("p", Instant::now()).unwrap_err();
        assert!(err.0.contains("budget"), "{}", err.0);
        assert_eq!(hits.load(Ordering::SeqCst), 0);
    }

    /// Loopback server that reads one request, then hands the stream to `respond`.
    fn serve_with(respond: impl FnOnce(&mut std::net::TcpStream) + Send + 'static) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        std::thread::spawn(move || {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            read_request(&mut stream);
            respond(&mut stream);
        });
        format!("http://{addr}/v1")
    }

    #[test]
    fn the_deadline_covers_the_whole_body() {
        let url = serve_with(|s| {
            let _ = s.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\n");
            for _ in 0..100 {
                if s.write_all(b" ").is_err() {
                    return;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        });
        let mut s = scorer(url);
        s.cfg.timeout = Duration::from_millis(500);
        let start = Instant::now();
        let deadline = start + ITEM_BUDGET;
        let err = s.request("p", deadline).unwrap_err();
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "{:?}",
            start.elapsed()
        );
        assert!(
            err.0.to_lowercase().contains("timeout") || err.0.contains("timed out"),
            "{}",
            err.0
        );
    }

    #[test]
    fn oversize_bodies_are_refused() {
        let url = serve_with(|s| {
            let size = MAX_RESPONSE_BYTES + 1;
            let head = format!("HTTP/1.1 200 OK\r\nContent-Length: {size}\r\n\r\n");
            let _ = s.write_all(head.as_bytes());
            let _ = s.write_all(&vec![b' '; size as usize]);
            // Close only after the client hangs up (EOF), skipping any request bytes the
            // first read missed; closing earlier races the client's read with a reset.
            let mut sink = [0u8; 4096];
            while matches!(s.read(&mut sink), Ok(n) if n > 0) {}
        });
        let err = scorer(url)
            .request("p", Instant::now() + ITEM_BUDGET)
            .unwrap_err();
        assert!(
            err.0.to_lowercase().contains("limit") || err.0.contains("large"),
            "{}",
            err.0
        );
    }

    /// `replay_top_logprobs` from eval/tests/test_letter_replay.py: one entry per letter,
    /// derived from sha256(prompt, NUL, letter).
    fn replay_top_logprobs(prompt: &str) -> Value {
        use sha2::{Digest, Sha256};
        let entries: Vec<Value> = ('A'..='Z')
            .map(|letter| {
                let h = Sha256::digest(format!("{prompt}\u{0}{letter}").as_bytes());
                let space = if h[1] & 1 == 1 { " " } else { "" };
                json!({"token": format!("{space}{letter}"), "logprob": -f64::from(h[0]) / 32.0})
            })
            .collect();
        Value::Array(entries)
    }

    /// Loopback keep-alive server answering every chat request with the replay rule.
    fn replay_server() -> String {
        use std::io::BufRead;
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(stream) = stream else { return };
                std::thread::spawn(move || {
                    let mut reader = std::io::BufReader::new(stream.try_clone().expect("clone"));
                    let mut writer = stream;
                    loop {
                        let mut len = 0usize;
                        let mut line = String::new();
                        loop {
                            line.clear();
                            if reader.read_line(&mut line).unwrap_or(0) == 0 {
                                return;
                            }
                            let header = line.trim_end().to_ascii_lowercase();
                            if header.is_empty() {
                                break;
                            }
                            if let Some(v) = header.strip_prefix("content-length:") {
                                len = v.trim().parse().expect("length");
                            }
                        }
                        let mut body = vec![0u8; len];
                        reader.read_exact(&mut body).expect("body");
                        let req: Value = serde_json::from_slice(&body).expect("json");
                        let prompt = req["messages"][0]["content"].as_str().expect("prompt");
                        let top = replay_top_logprobs(prompt);
                        let reply = json!({"choices": [{"logprobs": {"content": [{"top_logprobs": top}]}}]})
                            .to_string();
                        let head =
                            format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", reply.len());
                        if writer.write_all(head.as_bytes()).is_err()
                            || writer.write_all(reply.as_bytes()).is_err()
                        {
                            return;
                        }
                    }
                });
            }
        });
        format!("http://{addr}/v1")
    }

    #[test]
    fn replay_matches_the_python_golden_file() {
        let golden: Value = serde_json::from_str(include_str!(
            "../../../eval/tests/fixtures/letter_replay.json"
        ))
        .expect("golden");
        let table: BTreeMap<usize, Vec<Vec<usize>>> = golden["orderings"]
            .as_object()
            .expect("orderings")
            .iter()
            .map(|(k, v)| {
                (
                    k.parse().expect("key"),
                    serde_json::from_value(v.clone()).expect("perms"),
                )
            })
            .collect();
        let cap = usize::try_from(golden["order_cap"].as_u64().expect("cap")).expect("cap fits");
        let scorer = ServerScorer::new(ServerConfig {
            base_url: replay_server(),
            model: "m".into(),
            max_state_chars: usize::try_from(golden["max_state_chars"].as_u64().expect("chars"))
                .expect("fits"),
            top_logprobs: 20,
            floor: golden["floor"].as_f64().expect("floor"),
            timeout: Duration::from_secs(10),
            orderings: Orderings::new(table, cap).expect("table"),
            tag: "replay".into(),
        });
        for item in golden["items"].as_array().expect("items") {
            let kind: Kind = item["kind"]
                .as_str()
                .expect("kind")
                .parse()
                .expect("known kind");
            let options: Vec<String> =
                serde_json::from_value(item["options"].clone()).expect("options");
            let q = Question::new(
                kind,
                item["state"].as_str().expect("state").into(),
                item["question"].as_str().expect("question").into(),
                options,
            )
            .expect("question");
            let want: Vec<f64> = serde_json::from_value(item["probs"].clone()).expect("probs");
            let got = scorer.score(&q).expect("scores");
            assert_eq!(got.len(), want.len());
            for (g, w) in got.iter().zip(&want) {
                assert!(
                    (g - w).abs() <= 1e-12,
                    "{}: rust {got:?} python {want:?}",
                    q.question()
                );
            }
        }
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
