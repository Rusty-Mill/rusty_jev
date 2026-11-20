//! Log-linear blend of scorers: `p ∝ exp(Σ_m w_m · log p_m)`, as `jev_eval.blend`.
//! Weights are fitted in Python (`jev-fit-blend`) and only applied here.

use std::sync::Arc;

use crate::prob::{EPS, check_distribution, softmax};
use crate::{Question, ScoreError, Scorer};

/// Blend one question's component distributions with the given weights.
/// Callers pass one weight per component and equal-length distributions.
pub fn log_linear(components: &[Vec<f64>], weights: &[f64]) -> Vec<f64> {
    let k = components.first().map_or(0, Vec::len);
    let z: Vec<f64> = (0..k)
        .map(|i| {
            components
                .iter()
                .zip(weights)
                .map(|(p, w)| p[i].clamp(EPS, 1.0).ln() * w)
                .sum()
        })
        .collect();
    softmax(&z)
}

/// A scorer that blends component scorers with fixed weights.
pub struct Blend {
    parts: Vec<(Arc<dyn Scorer>, f64)>,
    name: String,
}

impl Blend {
    /// At least one component, every weight finite.
    pub fn new(parts: Vec<(Arc<dyn Scorer>, f64)>) -> Result<Self, String> {
        if parts.is_empty() {
            return Err("a blend needs at least one component".into());
        }
        if let Some((_, w)) = parts.iter().find(|(_, w)| !w.is_finite()) {
            return Err(format!("blend weight {w} is not finite"));
        }
        let name = parts
            .iter()
            .map(|(s, w)| format!("{}^{w:.3}", s.name()))
            .collect::<Vec<_>>()
            .join("*");
        Ok(Self {
            parts,
            name: format!("blend:{name}"),
        })
    }
}

impl Scorer for Blend {
    fn name(&self) -> &str {
        &self.name
    }

    fn max_options(&self) -> usize {
        self.parts
            .iter()
            .map(|(s, _)| s.max_options())
            .min()
            .unwrap_or(0)
    }

    fn score(&self, question: &Question) -> Result<Vec<f64>, ScoreError> {
        let components = self
            .parts
            .iter()
            .map(|(s, _)| s.score(question))
            .collect::<Result<Vec<_>, _>>()?;
        let k = question.options().len();
        for ((scorer, _), p) in self.parts.iter().zip(&components) {
            check_distribution(p, k).map_err(|e| {
                ScoreError(format!(
                    "component {} broke the probability contract: {e}",
                    scorer.name()
                ))
            })?;
        }
        let weights: Vec<f64> = self.parts.iter().map(|(_, w)| *w).collect();
        Ok(log_linear(&components, &weights))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Kind;

    struct Fixed(&'static str, Vec<f64>, usize);

    impl Scorer for Fixed {
        fn name(&self) -> &str {
            self.0
        }
        fn max_options(&self) -> usize {
            self.2
        }
        fn score(&self, _: &Question) -> Result<Vec<f64>, ScoreError> {
            Ok(self.1.clone())
        }
    }

    fn q() -> Question {
        Question::new(
            Kind::Choice,
            "s".into(),
            "q".into(),
            vec!["a".into(), "b".into()],
        )
        .expect("valid")
    }

    #[test]
    fn weights_scale_log_probabilities() {
        let p = log_linear(&[vec![0.8, 0.2], vec![0.5, 0.5]], &[1.0, 3.0]);
        assert!((p[0] - 0.8).abs() < 1e-12);
        let sharp = log_linear(&[vec![0.8, 0.2]], &[2.0]);
        assert!((sharp[0] - 0.64 / 0.68).abs() < 1e-12);
    }

    #[test]
    fn zeros_are_clipped_not_infinite() {
        let p = log_linear(&[vec![1.0, 0.0], vec![0.0, 1.0]], &[1.0, 1.0]);
        assert!(p.iter().all(|x| x.is_finite()));
        assert!((p[0] - 0.5).abs() < 1e-12);
    }

    #[test]
    fn blend_combines_components_and_names_them() {
        let blend = Blend::new(vec![
            (Arc::new(Fixed("r", vec![0.8, 0.2], 255)), 0.5),
            (Arc::new(Fixed("s", vec![0.2, 0.8], 26)), 0.5),
        ])
        .expect("valid");
        assert_eq!(blend.name(), "blend:r^0.500*s^0.500");
        assert_eq!(blend.max_options(), 26);
        let p = blend.score(&q()).expect("scores");
        assert!((p[0] - 0.5).abs() < 1e-12);
    }

    #[test]
    fn invalid_blends_are_rejected() {
        assert!(Blend::new(vec![]).is_err());
        assert!(Blend::new(vec![(Arc::new(Fixed("r", vec![0.5, 0.5], 255)), f64::NAN)]).is_err());
        let short = Blend::new(vec![(Arc::new(Fixed("r", vec![1.0], 255)), 1.0)]).expect("valid");
        let err = short.score(&q()).unwrap_err().0;
        assert!(
            err.contains("component r broke the probability contract: 1 probabilities"),
            "{err}"
        );
        for bad in [vec![f64::NAN, 1.0], vec![-0.2, 1.2], vec![0.7, 0.7]] {
            let blend = Blend::new(vec![(Arc::new(Fixed("r", bad, 255)), 1.0)]).expect("valid");
            assert!(
                blend
                    .score(&q())
                    .unwrap_err()
                    .0
                    .contains("component r broke")
            );
        }
    }
}
