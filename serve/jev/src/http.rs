//! HTTP adapter: a typed JSON API over any `Scorer`.
//!
//! - `POST /v1/score` takes `{kind, state, question, options}` and returns
//!   `{model, probs, choice}`; probabilities follow the request's option order.
//! - `GET /healthz` returns `{model}` once the model is loaded.
//!
//! Invalid questions get 422 with `{error}`; scorer failures get 500.

use std::sync::Arc;

use axum::Router;
use axum::extract::rejection::JsonRejection;
use axum::extract::{Json, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use jev_core::{Kind, Question, Scorer, argmax};
use serde::{Deserialize, Serialize};

/// Request body for `POST /v1/score`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScoreRequest {
    pub kind: String,
    #[serde(default)]
    pub state: String,
    pub question: String,
    pub options: Vec<String>,
}

impl ScoreRequest {
    pub fn into_question(self) -> Result<Question, jev_core::InvalidQuestion> {
        let kind: Kind = self.kind.parse()?;
        Question::new(kind, self.state, self.question, self.options)
    }
}

/// Response body for `POST /v1/score`.
#[derive(Debug, Serialize, Deserialize, PartialEq)]
pub struct ScoreResponse {
    pub model: String,
    pub probs: Vec<f64>,
    /// Index of the most probable option.
    pub choice: usize,
}

#[derive(Debug, Serialize)]
struct ErrorBody {
    error: String,
}

fn error(status: StatusCode, message: impl Into<String>) -> Response {
    (
        status,
        Json(ErrorBody {
            error: message.into(),
        }),
    )
        .into_response()
}

type Shared = Arc<dyn Scorer>;

pub fn router(scorer: Shared) -> Router {
    Router::new()
        .route("/v1/score", post(score))
        .route("/healthz", get(health))
        .with_state(scorer)
}

async fn health(State(scorer): State<Shared>) -> Response {
    Json(serde_json::json!({ "model": scorer.name() })).into_response()
}

async fn score(
    State(scorer): State<Shared>,
    body: Result<Json<ScoreRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match body {
        Ok(b) => b,
        Err(rejection) => return error(rejection.status(), rejection.body_text()),
    };
    let question = match req.into_question() {
        Ok(q) => q,
        Err(e) => return error(StatusCode::UNPROCESSABLE_ENTITY, e.0),
    };
    // Encoder inference is CPU-bound; keep it off the async workers.
    let model = scorer.name().to_string();
    let result = tokio::task::spawn_blocking(move || scorer.score(&question)).await;
    let probs = match result {
        Ok(Ok(p)) => p,
        Ok(Err(e)) => return error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        Err(join) => {
            return error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("scoring task failed: {join}"),
            );
        }
    };
    let Some(choice) = argmax(&probs) else {
        return error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "scorer returned no probabilities",
        );
    };
    Json(ScoreResponse {
        model,
        probs,
        choice,
    })
    .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request;
    use http_body_util::BodyExt;
    use jev_core::{ScoreError, softmax};
    use tower::ServiceExt;

    /// Prefers longer options; fails on a sentinel question.
    struct Fake;

    impl Scorer for Fake {
        fn name(&self) -> &str {
            "fake"
        }

        fn score(&self, q: &Question) -> Result<Vec<f64>, ScoreError> {
            if q.question() == "boom" {
                return Err(ScoreError("backend down".into()));
            }
            Ok(softmax(
                &q.options()
                    .iter()
                    .map(|o| o.len() as f64)
                    .collect::<Vec<_>>(),
            ))
        }
    }

    async fn post_json(body: &str) -> (StatusCode, serde_json::Value) {
        let req = Request::post("/v1/score")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()));
        let res = router(Arc::new(Fake))
            .oneshot(req.expect("request"))
            .await
            .expect("response");
        let status = res.status();
        let bytes = res.into_body().collect().await.expect("body").to_bytes();
        (status, serde_json::from_slice(&bytes).expect("json body"))
    }

    #[tokio::test]
    async fn scores_a_valid_question() {
        let (status, body) =
            post_json(r#"{"kind":"choice","state":"s","question":"q","options":["a","bbb"]}"#)
                .await;
        assert_eq!(status, StatusCode::OK);
        let res: ScoreResponse = serde_json::from_value(body).expect("response shape");
        assert_eq!(res.model, "fake");
        assert_eq!(res.choice, 1);
        assert!((res.probs.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[tokio::test]
    async fn invalid_question_is_422() {
        let (status, body) =
            post_json(r#"{"kind":"noul","question":"q","options":["a","b","c"]}"#).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(body["error"], "noul needs 2..=2 options, got 3");
        let (status, body) =
            post_json(r#"{"kind":"vote","question":"q","options":["a","b"]}"#).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        assert!(
            body["error"]
                .as_str()
                .expect("message")
                .contains("unknown kind")
        );
    }

    #[tokio::test]
    async fn malformed_json_is_rejected_with_a_message() {
        let (status, body) =
            post_json(r#"{"kind":"choice","question":"q","options":["a","b"],"extra":1}"#).await;
        assert!(status.is_client_error());
        assert!(body["error"].as_str().expect("message").contains("extra"));
    }

    #[tokio::test]
    async fn scorer_failure_is_500() {
        let (status, body) =
            post_json(r#"{"kind":"choice","question":"boom","options":["a","b"]}"#).await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(body["error"], "scoring failed: backend down");
    }

    #[tokio::test]
    async fn health_names_the_model() {
        let req = Request::get("/healthz")
            .body(Body::empty())
            .expect("request");
        let res = router(Arc::new(Fake)).oneshot(req).await.expect("response");
        assert_eq!(res.status(), StatusCode::OK);
    }
}
