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
        if let Some(i) = letter_index(token, k) {
            mass[i] += logprob.exp();
        }
    }
    let mass: Vec<f64> = mass.into_iter().map(|m| m.max(floor)).collect();
    let total: f64 = mass.iter().sum();
    mass.into_iter().map(|m| m / total).collect()
}

/// Whether any top-logprobs token names one of the first `k` letters. When none does,
/// [`letter_mass`] is the uniform floor, not scored evidence. As `server.has_letter`.
pub fn has_letter(top: &[(String, f64)], k: usize) -> bool {
    top.iter()
        .any(|(token, _)| letter_index(token, k).is_some())
}

/// Position of `token` (trimmed, one character) among the first `k` letters.
fn letter_index(token: &str, k: usize) -> Option<usize> {
    let mut chars = token.trim().chars();
    let (Some(c), None) = (chars.next(), chars.next()) else {
        return None;
    };
    LETTERS.chars().take(k).position(|l| l == c)
}

/// For each option count, the option orders to average over, as positions in text order.
/// Built from the table `jev_eval.orders.orderings` produces, so both languages present
/// the same prompts in the same sequence.
#[derive(Debug, Clone, PartialEq)]
pub struct Orderings {
    table: BTreeMap<usize, Vec<Vec<usize>>>,
    cap: usize,
}

impl Orderings {
    /// Validates `table` against the contract of `orders.orderings(k, cap, seed)`:
    ///
    /// - one entry for every option count 2..=26, nothing else;
    /// - when `k! <= cap`, exactly every permutation in lexicographic order;
    /// - otherwise exactly `max(cap, k)` distinct permutations, the first `k` being the
    ///   cyclic rotations in order.
    ///
    /// The seeded sample after the rotations cannot be regenerated here (it comes from
    /// Python's `random`); the blend file's digest pins it, and the Python loader checks it.
    pub fn new(table: BTreeMap<usize, Vec<Vec<usize>>>, cap: usize) -> Result<Self, String> {
        if cap == 0 {
            return Err("order cap must be positive".into());
        }
        let keys: Vec<usize> = table.keys().copied().collect();
        if keys != (2..=MAX_LETTER_OPTIONS).collect::<Vec<_>>() {
            return Err(format!(
                "orderings must cover exactly 2..={MAX_LETTER_OPTIONS} options, got {keys:?}"
            ));
        }
        for (&k, perms) in &table {
            check_orders(k, perms, cap).map_err(|e| format!("{k} options: {e}"))?;
        }
        Ok(Self { table, cap })
    }

    pub fn get(&self, k: usize) -> Option<&[Vec<usize>]> {
        self.table.get(&k).map(Vec::as_slice)
    }

    /// The cap the table was validated against.
    pub fn cap(&self) -> usize {
        self.cap
    }
}

fn check_orders(k: usize, perms: &[Vec<usize>], cap: usize) -> Result<(), String> {
    let identity: Vec<usize> = (0..k).collect();
    for perm in perms {
        let mut sorted = perm.clone();
        sorted.sort_unstable();
        if sorted != identity {
            return Err(format!("{perm:?} is not a permutation of 0..{k}"));
        }
    }
    let mut unique = perms.to_vec();
    unique.sort();
    unique.dedup();
    if unique.len() != perms.len() {
        return Err("repeated orderings".into());
    }
    if factorial_at_most(k, cap) {
        return if perms == lexicographic_permutations(k).as_slice() {
            Ok(())
        } else {
            Err("expected every permutation in lexicographic order".into())
        };
    }
    if perms.len() != cap.max(k) {
        return Err(format!(
            "expected {} orderings, got {}",
            cap.max(k),
            perms.len()
        ));
    }
    let rotations: Vec<Vec<usize>> = (0..k)
        .map(|r| (0..k).map(|i| (i + r) % k).collect())
        .collect();
    if perms[..k] != rotations[..] {
        return Err("the first orderings must be the cyclic rotations".into());
    }
    Ok(())
}

/// Whether `k! <= cap`, without overflow.
fn factorial_at_most(k: usize, cap: usize) -> bool {
    let mut f: usize = 1;
    for i in 2..=k {
        f = f.saturating_mul(i);
        if f > cap {
            return false;
        }
    }
    true
}

/// All permutations of `0..k` in lexicographic order, as `itertools.permutations(range(k))`.
fn lexicographic_permutations(k: usize) -> Vec<Vec<usize>> {
    let mut perm: Vec<usize> = (0..k).collect();
    let mut out = vec![perm.clone()];
    loop {
        let Some(i) = (1..perm.len()).rev().find(|&i| perm[i - 1] < perm[i]) else {
            return out;
        };
        let j = (i..perm.len())
            .rev()
            .find(|&j| perm[j] > perm[i - 1])
            .unwrap_or(i);
        perm.swap(i - 1, j);
        perm[i..].reverse();
        out.push(perm.clone());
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
        assert!(has_letter(&top, 2));
        assert!(
            !has_letter(&top[3..], 2),
            "C is outside k = 2 and AB is two letters"
        );
        let floored = letter_mass(&[], 3, 1e-6);
        assert!(floored.iter().all(|x| (x - 1.0 / 3.0).abs() < 1e-12));
    }

    /// A valid table for cap 6 (as `orderings(k, 6, seed)`), with the tail after the
    /// rotations filled deterministically.
    fn full_table() -> BTreeMap<usize, Vec<Vec<usize>>> {
        (2..=MAX_LETTER_OPTIONS)
            .map(|k| {
                if factorial_at_most(k, 6) {
                    return (k, lexicographic_permutations(k));
                }
                let mut perms: Vec<Vec<usize>> = (0..k)
                    .map(|r| (0..k).map(|i| (i + r) % k).collect())
                    .collect();
                let mut reversed: Vec<usize> = (0..k).rev().collect();
                while perms.len() < 6 {
                    if !perms.contains(&reversed) {
                        perms.push(reversed.clone());
                    }
                    reversed.rotate_left(1);
                }
                (k, perms)
            })
            .collect()
    }

    fn table(k: usize, perms: Vec<Vec<usize>>) -> Orderings {
        let mut t = full_table();
        t.insert(k, perms);
        Orderings::new(t, 6).expect("valid table")
    }

    #[test]
    fn lexicographic_permutations_match_itertools() {
        assert_eq!(
            lexicographic_permutations(3),
            vec![
                vec![0, 1, 2],
                vec![0, 2, 1],
                vec![1, 0, 2],
                vec![1, 2, 0],
                vec![2, 0, 1],
                vec![2, 1, 0]
            ]
        );
        assert_eq!(lexicographic_permutations(4).len(), 24);
    }

    #[test]
    fn a_complete_table_is_accepted() {
        assert!(Orderings::new(full_table(), 6).is_ok());
    }

    #[test]
    fn orderings_enforce_the_python_contract() {
        let bad = |k: usize, perms: Vec<Vec<usize>>| {
            let mut t = full_table();
            t.insert(k, perms);
            Orderings::new(t, 6).unwrap_err()
        };
        assert!(bad(2, vec![vec![0, 0], vec![1, 0]]).contains("not a permutation"));
        assert!(bad(2, vec![vec![1, 0], vec![0, 1]]).contains("lexicographic"));
        assert!(bad(2, vec![vec![0, 1]]).contains("lexicographic"));
        assert!(bad(4, vec![vec![0, 1, 2, 3]; 6]).contains("repeated"));
        let mut short = full_table()[&4].clone();
        short.pop();
        assert!(bad(4, short).contains("expected 6 orderings"));
        let mut swapped = full_table()[&4].clone();
        swapped.swap(0, 5);
        assert!(bad(4, swapped).contains("cyclic rotations"));
        let mut missing = full_table();
        missing.remove(&26);
        assert!(
            Orderings::new(missing, 6)
                .unwrap_err()
                .contains("exactly 2..=26")
        );
        let mut extra = full_table();
        extra.insert(27, vec![]);
        assert!(Orderings::new(extra, 6).is_err());
        assert!(Orderings::new(full_table(), 0).is_err());
    }

    /// Prefers whichever option is shown first, by a lot: a pure position bias.
    fn first_wins(q: &Question) -> Result<Vec<f64>, ScoreError> {
        let mut p = vec![0.1 / (q.options().len() - 1) as f64; q.options().len()];
        p[0] = 0.9;
        Ok(p)
    }

    #[test]
    fn averaging_over_all_orders_cancels_position_bias() {
        let orders = table(3, lexicographic_permutations(3));
        let p = all_orders_average(&q("s", &["c", "a", "b"]), &orders, first_wins).expect("scores");
        assert!(p.iter().all(|x| (x - 1.0 / 3.0).abs() < 1e-12), "{p:?}");
    }

    #[test]
    fn prompts_follow_the_table_in_text_order_for_any_shuffle() {
        let orders = table(2, lexicographic_permutations(2));
        for options in [["b", "a"], ["a", "b"]] {
            let mut seen = Vec::new();
            let p = all_orders_average(&q("s", &options), &orders, |shown| {
                seen.push(shown.options().to_vec());
                Ok(vec![0.8, 0.2])
            })
            .expect("scores");
            let ab = vec!["a".to_string(), "b".to_string()];
            let ba = vec!["b".to_string(), "a".to_string()];
            assert_eq!(seen, vec![ab, ba]);
            assert!(p.iter().all(|x| (x - 0.5).abs() < 1e-12), "{p:?}");
        }
    }

    #[test]
    fn missing_arity_is_an_error() {
        let orders = table(3, lexicographic_permutations(3));
        let many: Vec<String> = (0..27).map(|i| format!("o{i}")).collect();
        let many: Vec<&str> = many.iter().map(String::as_str).collect();
        let err = all_orders_average(&q("s", &many), &orders, first_wins).unwrap_err();
        assert!(err.0.contains("27 options"));
    }
}
