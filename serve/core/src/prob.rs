//! Probability helpers, numerically identical to `jev_eval.calibrate` and `jev_eval.blend`.

/// Floor applied before taking logs, as `jev_eval.metrics.EPS`.
const EPS: f64 = 1e-12;

/// A strictly positive, finite temperature.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Temperature(f64);

impl Temperature {
    pub fn new(t: f64) -> Option<Self> {
        (t.is_finite() && t > 0.0).then_some(Self(t))
    }

    pub fn get(self) -> f64 {
        self.0
    }
}

/// Normalise positive weights by a sum taken in ascending order, so the result is
/// bit-identical under any permutation of the inputs.
fn normalise(w: Vec<f64>) -> Vec<f64> {
    let mut sorted = w.clone();
    sorted.sort_by(f64::total_cmp);
    let total: f64 = sorted.iter().sum();
    w.into_iter().map(|x| x / total).collect()
}

/// Numerically stable softmax with a permutation-invariant denominator.
/// Callers pass at least one finite logit.
pub fn softmax(z: &[f64]) -> Vec<f64> {
    let max = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    normalise(z.iter().map(|x| (x - max).exp()).collect())
}

/// Rescale a distribution: `p_i ∝ p_i^(1/t)`, after clipping to `[1e-12, 1]`.
pub fn apply_temperature(p: &[f64], t: Temperature) -> Vec<f64> {
    let logits: Vec<f64> = p.iter().map(|x| x.clamp(EPS, 1.0).ln() / t.get()).collect();
    softmax(&logits)
}

/// Index of the largest probability; the first one on ties (as numpy's `argmax`).
pub fn argmax(p: &[f64]) -> Option<usize> {
    p.iter()
        .enumerate()
        .fold(None, |best: Option<(usize, f64)>, (i, &x)| match best {
            Some((_, b)) if b >= x => best,
            _ => Some((i, x)),
        })
        .map(|(i, _)| i)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &[f64], b: &[f64]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-12)
    }

    #[test]
    fn softmax_sums_to_one_and_survives_large_logits() {
        let p = softmax(&[1000.0, 1001.0]);
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(close(
            &p,
            &[1.0 / (1.0 + 1f64.exp()), 1f64.exp() / (1.0 + 1f64.exp())]
        ));
    }

    #[test]
    fn softmax_is_bit_identical_under_permutation() {
        let z = [0.1, 2.3, -1.7, 0.4, 5.0];
        let p = softmax(&z);
        let q = softmax(&[z[4], z[2], z[0], z[3], z[1]]);
        assert_eq!([p[4], p[2], p[0], p[3], p[1]], q.as_slice());
    }

    #[test]
    fn temperature_one_is_identity_and_large_t_flattens() {
        let p = [0.7, 0.2, 0.1];
        assert!(close(
            &apply_temperature(&p, Temperature::new(1.0).expect("t")),
            &p
        ));
        let flat = apply_temperature(&p, Temperature::new(1e9).expect("t"));
        assert!(flat.iter().all(|x| (x - 1.0 / 3.0).abs() < 1e-6));
    }

    #[test]
    fn temperature_clips_zeros() {
        let p = apply_temperature(&[1.0, 0.0], Temperature::new(2.0).expect("t"));
        assert!(p[1] > 0.0 && p[1] < 1e-5);
    }

    #[test]
    fn temperature_rejects_non_positive_and_non_finite() {
        assert!(Temperature::new(0.0).is_none());
        assert!(Temperature::new(-1.0).is_none());
        assert!(Temperature::new(f64::NAN).is_none());
        assert!(Temperature::new(f64::INFINITY).is_none());
    }

    #[test]
    fn argmax_takes_first_on_ties() {
        assert_eq!(argmax(&[0.2, 0.4, 0.4]), Some(1));
        assert_eq!(argmax(&[]), None);
    }
}
