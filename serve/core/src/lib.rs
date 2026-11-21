//! Domain core for Jev serving: typed decision questions, probability helpers and the
//! scorer port. No I/O and no framework types; adapters live in the `jev` crate.
//!
//! The numerics mirror `jev_eval` (Python) exactly so served predictions match the
//! evaluated ones: sorted-sum normalisation, the 1e-12 clip before temperature scaling,
//! and scoring in text order so the result does not depend on the order options arrive in.

mod blend;
pub mod letters;
mod prob;
mod question;

pub use blend::{Blend, log_linear};
pub use prob::{SUM_TOL, Temperature, apply_temperature, argmax, check_distribution, softmax};
pub use question::{InvalidQuestion, Kind, Question};

use std::fmt;

/// Failure inside a scorer (model error, backend unreachable). Carries a message only:
/// callers report it, they never branch on it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScoreError(pub String);

impl fmt::Display for ScoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "scoring failed: {}", self.0)
    }
}

impl std::error::Error for ScoreError {}

/// Port: anything that maps a question to a probability distribution over its options,
/// in the question's own option order.
pub trait Scorer: Send + Sync {
    /// Stable identifier reported with every prediction, e.g. `readout:m2b-readout+T=0.84`.
    fn name(&self) -> &str;

    /// Most options this scorer can handle; larger questions are a client error.
    fn max_options(&self) -> usize;

    /// One probability per option, summing to 1. Callers enforce this with
    /// [`check_distribution`] before trusting the result.
    fn score(&self, question: &Question) -> Result<Vec<f64>, ScoreError>;
}

/// Run `score` on the question with options sorted by text, then map the result back.
///
/// Everything the scorer does (batching, normalising) then happens in the same order for
/// any shuffle of the options, so the output is bit-identical under permutation.
pub fn in_text_order<F>(question: &Question, score: F) -> Result<Vec<f64>, ScoreError>
where
    F: FnOnce(&Question) -> Result<Vec<f64>, ScoreError>,
{
    let order = question.text_order();
    let p = score(&question.permuted(&order))?;
    if p.len() != order.len() {
        return Err(ScoreError(format!(
            "scorer returned {} probabilities for {} options",
            p.len(),
            order.len()
        )));
    }
    let mut out = vec![0.0; p.len()];
    for (slot, &original) in order.iter().enumerate() {
        out[original] = p[slot];
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(options: &[&str]) -> Question {
        let options = options.iter().map(|s| s.to_string()).collect();
        Question::new(Kind::Choice, "state".into(), "which?".into(), options).expect("valid")
    }

    /// Scores by option length; asymmetric so a wrong mapping shows up.
    fn by_len(q: &Question) -> Result<Vec<f64>, ScoreError> {
        let w: Vec<f64> = q.options().iter().map(|o| o.len() as f64).collect();
        Ok(softmax(&w))
    }

    #[test]
    fn text_order_result_is_permutation_equivariant() {
        let a = in_text_order(&q(&["ccc", "a", "bb"]), by_len).expect("scores");
        let b = in_text_order(&q(&["a", "bb", "ccc"]), by_len).expect("scores");
        assert_eq!(a, vec![b[2], b[0], b[1]]);
    }

    #[test]
    fn scorer_sees_options_sorted() {
        let seen = in_text_order(&q(&["b", "c", "a"]), |q| {
            assert_eq!(q.options(), ["a", "b", "c"]);
            Ok(vec![0.5, 0.3, 0.2])
        })
        .expect("scores");
        assert_eq!(seen, vec![0.3, 0.2, 0.5]);
    }

    #[test]
    fn wrong_length_is_an_error() {
        let err = in_text_order(&q(&["a", "b"]), |_| Ok(vec![1.0])).unwrap_err();
        assert!(err.0.contains("1 probabilities for 2 options"));
    }
}
