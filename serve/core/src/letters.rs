//! Letter scoring: an LLM sees the options lettered A, B, C... and the probability of each
//! letter as its next token is the option's probability. Averaging over option orders
//! cancels position bias. Mirrors `jev_eval.llm`, `jev_eval.server` and `jev_eval.orders`;
//! the server call itself is an adapter in the `jev` crate.

use std::collections::BTreeMap;

use crate::{Question, ScoreError};

/// Option letters; a letter scorer handles at most this many options.
pub const LETTERS: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const INSTRUCTION: &str = "Reply with the single letter of the best option.";

/// Most options a letter scorer accepts.
pub const MAX_LETTER_OPTIONS: usize = LETTERS.len();

/// User-turn prompt for one question, options lettered in their given order
/// (as `jev_eval.llm.render`). States over `max_state_chars` characters are cut.
pub fn render_prompt(q: &Question, max_state_chars: usize) -> String {
    let state = q.state();
    let state = match state.char_indices().nth(max_state_chars) {
        Some((cut, _)) => format!("{} [truncated]", &state[..cut]),
        None => state.to_string(),
    };
    let options: Vec<String> = q
        .options()
        .iter()
        .zip(LETTERS.chars())
        .map(|(o, l)| format!("{l}. {o}"))
        .collect();
    format!(
        "State:\n{state}\n\nQuestion: {}\nOptions:\n{}\n\n{INSTRUCTION}",
        q.question(),
        options.join("\n")
    )
}

/// Probability per option letter from a top-logprobs list (`(token, logprob)` pairs);
/// tokens may carry spaces. Letters outside the list get `floor`. As `server.letter_mass`.
pub fn letter_mass(top: &[(String, f64)], k: usize, floor: f64) -> Vec<f64> {
    let mut mass = vec![0.0; k];
    for (token, logprob) in top {
        let token = token.trim();
        let mut chars = token.chars();
        let (Some(c), None) = (chars.next(), chars.next()) else {
            continue;
        };
        if let Some(i) = LETTERS.chars().take(k).position(|l| l == c) {
            mass[i] += logprob.exp();
        }
    }
    let mass: Vec<f64> = mass.into_iter().map(|m| m.max(floor)).collect();
    let total: f64 = mass.iter().sum();
    mass.into_iter().map(|m| m / total).collect()
}

/// For each option count, the option orders to average over, as positions in text order.
/// Built from the table `jev_eval.orders.orderings` produces, so both languages present
/// the same prompts in the same sequence.
#[derive(Debug, Clone, PartialEq)]
pub struct Orderings(BTreeMap<usize, Vec<Vec<usize>>>);

impl Orderings {
    /// Validates that every entry is a non-empty list of permutations of `0..k`.
    pub fn new(table: BTreeMap<usize, Vec<Vec<usize>>>) -> Result<Self, String> {
        for (&k, perms) in &table {
            if perms.is_empty() {
                return Err(format!("no orderings for {k} options"));
            }
            for perm in perms {
                let mut sorted = perm.clone();
                sorted.sort_unstable();
                if sorted != (0..k).collect::<Vec<_>>() {
                    return Err(format!("{perm:?} is not a permutation of 0..{k}"));
                }
            }
        }
        Ok(Self(table))
    }

    pub fn get(&self, k: usize) -> Option<&[Vec<usize>]> {
        self.0.get(&k).map(Vec::as_slice)
    }
}

/// Average a one-order letter scorer over the orders in `orderings` for this option count
/// (as `orders.all_orders_average`). Orders are taken over the options sorted by text, so
/// the set and sequence of prompts is the same for any shuffle of the question.
pub fn all_orders_average<F>(
    q: &Question,
    orderings: &Orderings,
    mut one_order: F,
) -> Result<Vec<f64>, ScoreError>
where
    F: FnMut(&Question) -> Result<Vec<f64>, ScoreError>,
{
    let k = q.options().len();
    let Some(perms) = orderings.get(k) else {
        return Err(ScoreError(format!(
            "no option orderings configured for {k} options"
        )));
    };
    let canon = q.text_order();
    let mut total = vec![0.0; k]; // indexed by text-order position
    for perm in perms {
        let shown: Vec<usize> = perm.iter().map(|&c| canon[c]).collect();
        let p = one_order(&q.permuted(&shown))?;
        if p.len() != k {
            return Err(ScoreError(format!(
                "one-order scorer returned {} values for {k} options",
                p.len()
            )));
        }
        for (slot, &c) in perm.iter().enumerate() {
            total[c] += p[slot];
        }
    }
    let sum: f64 = total.iter().sum();
    let mut out = vec![0.0; k];
    for (c, &original) in canon.iter().enumerate() {
        out[original] = total[c] / sum;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Kind;

    fn q(state: &str, options: &[&str]) -> Question {
        let options = options.iter().map(|s| s.to_string()).collect();
        Question::new(Kind::Choice, state.into(), "Which?".into(), options).expect("valid")
    }

    #[test]
    fn prompt_matches_the_python_render() {
        let got = render_prompt(&q("ctx", &["keep", "drop"]), 4000);
        assert_eq!(
            got,
            "State:\nctx\n\nQuestion: Which?\nOptions:\nA. keep\nB. drop\n\nReply with the single letter of the best option."
        );
    }

    #[test]
    fn long_states_are_cut_by_characters() {
        let got = render_prompt(&q("éééé", &["a", "b"]), 2);
        assert!(got.starts_with("State:\néé [truncated]\n"));
        let exact = render_prompt(&q("éé", &["a", "b"]), 2);
        assert!(exact.starts_with("State:\néé\n\n"));
    }

    #[test]
    fn letter_mass_sums_spaced_tokens_and_floors_missing_letters() {
        let top = vec![
            ("A".to_string(), 0.5f64.ln()),
            (" A".to_string(), 0.1f64.ln()),
            ("B".to_string(), 0.3f64.ln()),
            ("C".to_string(), 0.05f64.ln()), // outside k = 2
            ("AB".to_string(), 0.05f64.ln()),
        ];
        let p = letter_mass(&top, 2, 1e-6);
        assert!((p[0] - 0.6 / 0.9).abs() < 1e-12 && (p[1] - 0.3 / 0.9).abs() < 1e-12);
        let floored = letter_mass(&[], 3, 1e-6);
        assert!(floored.iter().all(|x| (x - 1.0 / 3.0).abs() < 1e-12));
    }

    fn table(k: usize, perms: Vec<Vec<usize>>) -> Orderings {
        Orderings::new(BTreeMap::from([(k, perms)])).expect("valid table")
    }

    #[test]
    fn orderings_reject_non_permutations() {
        assert!(Orderings::new(BTreeMap::from([(2, vec![vec![0, 0]])])).is_err());
        assert!(Orderings::new(BTreeMap::from([(2, vec![])])).is_err());
    }

    /// Prefers whichever option is shown first, by a lot: a pure position bias.
    fn first_wins(q: &Question) -> Result<Vec<f64>, ScoreError> {
        let mut p = vec![0.1 / (q.options().len() - 1) as f64; q.options().len()];
        p[0] = 0.9;
        Ok(p)
    }

    #[test]
    fn averaging_over_all_orders_cancels_position_bias() {
        let orders = table(3, vec![vec![0, 1, 2], vec![1, 2, 0], vec![2, 0, 1]]);
        let p = all_orders_average(&q("s", &["c", "a", "b"]), &orders, first_wins).expect("scores");
        assert!(p.iter().all(|x| (x - 1.0 / 3.0).abs() < 1e-12), "{p:?}");
    }

    #[test]
    fn prompts_follow_the_table_in_text_order_for_any_shuffle() {
        let orders = table(2, vec![vec![1, 0]]);
        for options in [["b", "a"], ["a", "b"]] {
            let mut seen = Vec::new();
            let p = all_orders_average(&q("s", &options), &orders, |shown| {
                seen.push(shown.options().to_vec());
                Ok(vec![0.8, 0.2])
            })
            .expect("scores");
            assert_eq!(seen, vec![vec!["b".to_string(), "a".to_string()]]);
            let b = options.iter().position(|o| *o == "b").expect("b present");
            assert!((p[b] - 0.8).abs() < 1e-12);
        }
    }

    #[test]
    fn missing_arity_is_an_error() {
        let orders = table(3, vec![vec![0, 1, 2]]);
        let err = all_orders_average(&q("s", &["a", "b"]), &orders, first_wins).unwrap_err();
        assert!(err.0.contains("2 options"));
    }
}
