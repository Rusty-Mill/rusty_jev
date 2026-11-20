//! Typed decision questions. An invalid question cannot be constructed.

use std::fmt;
use std::str::FromStr;

/// Question primitive. Score options are ordered lowest to highest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kind {
    Noul,
    Choice,
    Score,
}

impl Kind {
    /// Allowed option count, inclusive; same table as `jev_eval.schema.ARITY`.
    pub const fn arity(self) -> (usize, usize) {
        match self {
            Kind::Noul => (2, 2),
            Kind::Choice => (2, 255),
            Kind::Score => (2, 10),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Kind::Noul => "noul",
            Kind::Choice => "choice",
            Kind::Score => "score",
        }
    }
}

impl FromStr for Kind {
    type Err = InvalidQuestion;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "noul" => Ok(Kind::Noul),
            "choice" => Ok(Kind::Choice),
            "score" => Ok(Kind::Score),
            other => Err(InvalidQuestion(format!(
                "unknown kind {other:?}; expected noul, choice or score"
            ))),
        }
    }
}

/// Why a question was rejected; the message is safe to return to a client.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InvalidQuestion(pub String);

impl fmt::Display for InvalidQuestion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for InvalidQuestion {}

/// One question about one state, with the options to choose between.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Question {
    kind: Kind,
    state: String,
    question: String,
    options: Vec<String>,
}

impl Question {
    /// Validates arity and that the question and every option have visible text.
    pub fn new(
        kind: Kind,
        state: String,
        question: String,
        options: Vec<String>,
    ) -> Result<Self, InvalidQuestion> {
        let (lo, hi) = kind.arity();
        let k = options.len();
        if !(lo..=hi).contains(&k) {
            return Err(InvalidQuestion(format!(
                "{} needs {lo}..={hi} options, got {k}",
                kind.as_str()
            )));
        }
        if question.trim().is_empty() {
            return Err(InvalidQuestion("question is empty".into()));
        }
        if let Some(i) = options.iter().position(|o| o.trim().is_empty()) {
            return Err(InvalidQuestion(format!("option {i} is empty")));
        }
        Ok(Self {
            kind,
            state,
            question,
            options,
        })
    }

    pub fn kind(&self) -> Kind {
        self.kind
    }

    pub fn state(&self) -> &str {
        &self.state
    }

    pub fn question(&self) -> &str {
        &self.question
    }

    pub fn options(&self) -> &[String] {
        &self.options
    }

    /// Option indices sorted by text (stable, code-point order, as Python's `sorted`).
    pub fn text_order(&self) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.options.len()).collect();
        order.sort_by(|&a, &b| self.options[a].cmp(&self.options[b]));
        order
    }

    /// Same question with options reordered; `order[i]` is the old index placed at `i`.
    /// Only called with orders from `text_order`, which are permutations by construction.
    pub(crate) fn permuted(&self, order: &[usize]) -> Self {
        Self {
            kind: self.kind,
            state: self.state.clone(),
            question: self.question.clone(),
            options: order.iter().map(|&i| self.options[i].clone()).collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("option {i}")).collect()
    }

    #[test]
    fn arity_is_enforced_per_kind() {
        assert!(Question::new(Kind::Noul, "s".into(), "q".into(), opts(2)).is_ok());
        assert!(Question::new(Kind::Noul, "s".into(), "q".into(), opts(3)).is_err());
        assert!(Question::new(Kind::Choice, "s".into(), "q".into(), opts(1)).is_err());
        assert!(Question::new(Kind::Choice, "s".into(), "q".into(), opts(255)).is_ok());
        assert!(Question::new(Kind::Choice, "s".into(), "q".into(), opts(256)).is_err());
        assert!(Question::new(Kind::Score, "s".into(), "q".into(), opts(11)).is_err());
    }

    #[test]
    fn blank_text_is_rejected() {
        let err = Question::new(Kind::Choice, "s".into(), " ".into(), opts(2)).unwrap_err();
        assert_eq!(err.0, "question is empty");
        let err = Question::new(
            Kind::Choice,
            "s".into(),
            "q".into(),
            vec!["a".into(), "\t".into()],
        )
        .unwrap_err();
        assert_eq!(err.0, "option 1 is empty");
    }

    #[test]
    fn empty_state_is_allowed() {
        assert!(Question::new(Kind::Choice, String::new(), "q".into(), opts(2)).is_ok());
    }

    #[test]
    fn kind_parses_lowercase_only() {
        assert_eq!("score".parse::<Kind>(), Ok(Kind::Score));
        assert!("Score".parse::<Kind>().is_err());
    }

    #[test]
    fn text_order_is_stable_and_by_code_point() {
        let q = Question::new(
            Kind::Choice,
            "s".into(),
            "q".into(),
            vec!["b".into(), "B".into(), "b".into(), "é".into()],
        )
        .expect("valid");
        assert_eq!(q.text_order(), vec![1, 0, 2, 3]);
    }
}
