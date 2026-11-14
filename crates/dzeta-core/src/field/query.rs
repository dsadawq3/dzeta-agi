//! Read-only views over the oscillator table: token summaries and nearest
//! token links.
//!
//! Ports `token_field.h:1491-1566` (`token_summaries`, `nearest_token_links`).
//! Both are reader-only and serial in the reference; the token-ascending
//! tie-break makes the order a total one, so `sort_unstable_by` is
//! deterministic without extra bookkeeping.

use std::cmp::Ordering;

use super::{Field, TokenLink, TokenSummary};

/// The reference's default `limit` for `nearest_token_links`
/// (`std::size_t limit = 16`). Rust has no default arguments, so callers pass
/// the limit explicitly; this constant is what the C++ call sites use.
pub const DEFAULT_LINK_LIMIT: usize = 16;

/// Descending rank order, with `-0.0` folded into `0.0` so it ties with `0.0`
/// exactly like the reference's `==`, and token-ascending as the tie-break.
///
/// `total_cmp` (rather than `partial_cmp`) keeps a NaN rank in a consistent
/// slot instead of the unspecified one `std::sort` would produce.
fn descending_rank_then_token(
    left_rank: f64,
    right_rank: f64,
    left_token: &str,
    right_token: &str,
) -> Ordering {
    let canonical = |value: f64| if value == 0.0 { 0.0 } else { value };
    canonical(right_rank)
        .total_cmp(&canonical(left_rank))
        .then_with(|| left_token.cmp(right_token))
}

impl Field {
    /// Every oscillator as a row, ranked by `strength * ln(1 + observations)`
    /// descending, ties broken by token ascending.
    ///
    /// `limit == 0` returns all rows.
    pub fn token_summaries(&self, limit: usize) -> Vec<TokenSummary> {
        let mut summaries: Vec<TokenSummary> = self
            .oscs
            .iter()
            .map(|oscillator| TokenSummary {
                token: oscillator.token.clone(),
                observations: oscillator.observations,
                prototypes: oscillator.prototypes.len(),
                strength: oscillator.strength,
                error_ema: oscillator.error_ema,
            })
            .collect();
        summaries.sort_unstable_by(|left, right| {
            let left_rank = left.strength * (left.observations as f64).ln_1p();
            let right_rank = right.strength * (right.observations as f64).ln_1p();
            descending_rank_then_token(left_rank, right_rank, &left.token, &right.token)
        });
        if limit != 0 && summaries.len() > limit {
            summaries.truncate(limit);
        }
        summaries
    }

    /// Candidates linked to `token`, scored by the reference's association
    /// formula, association descending with token-ascending ties.
    ///
    /// The anchor itself is never a candidate, and links scoring at or below
    /// `1e-12` are dropped — with no observations anywhere the IDF term is
    /// zero, so such a field yields no links at all. `limit == 0` returns all
    /// surviving links; an unknown token returns an empty vector.
    pub fn nearest_token_links(&self, token: &str, limit: usize) -> Vec<TokenLink> {
        let Some(&anchor_index) = self.token_index.get(token) else {
            return Vec::new();
        };
        // `token_index` can only reference live oscillators (`drop_one` keeps
        // it in step), so this is a bounds check, not a guess.
        let Some(anchor) = self.oscs.get(anchor_index) else {
            return Vec::new();
        };

        let mut total_obs = 0.0;
        for oscillator in &self.oscs {
            total_obs += oscillator.observations as f64;
        }

        let mut links: Vec<TokenLink> = Vec::with_capacity(self.oscs.len());
        for (i, candidate) in self.oscs.iter().enumerate() {
            if i == anchor_index {
                continue;
            }
            let next_similarity = Self::complex_similarity(&anchor.query, &candidate.key);
            let context_similarity = Self::complex_similarity(&anchor.key, &candidate.key);
            let transition_similarity =
                Self::complex_similarity(&anchor.transition, &candidate.transition);
            let padic_similarity =
                0.5 + 0.5 * Self::cosine(&anchor.query_padic_signature, &candidate.padic_signature);
            let reliability = 0.65 + 0.35 * (candidate.strength / 4.0).clamp(0.0, 1.0);
            let idf = (1.0 + total_obs / (1.0 + candidate.observations as f64)).ln();
            let association_score = idf
                * reliability
                * (0.45 * next_similarity
                    + 0.25 * context_similarity
                    + 0.20 * transition_similarity
                    + 0.10 * padic_similarity);
            if association_score > 1.0e-12 {
                links.push(TokenLink {
                    token: candidate.token.clone(),
                    observations: candidate.observations,
                    association_score,
                    next_similarity,
                    context_similarity,
                    transition_similarity,
                    padic_similarity,
                });
            }
        }

        links.sort_unstable_by(|left, right| {
            descending_rank_then_token(
                left.association_score,
                right.association_score,
                &left.token,
                &right.token,
            )
        });
        if limit != 0 && links.len() > limit {
            links.truncate(limit);
        }
        links
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cx::Cx;
    use crate::field::ContextPrototype;

    const DIM: usize = 32;

    /// Field with the given `(token, observations, strength)` rows embedded.
    fn seeded_field(rows: &[(&str, usize, f64)]) -> Field {
        let mut field = Field::new(1024, DIM, 7);
        let names: Vec<String> = rows
            .iter()
            .map(|(token, _, _)| (*token).to_string())
            .collect();
        field.embed_tokens(&names);
        assert_eq!(field.size(), rows.len(), "test tokens were filtered out");
        for (token, observations, strength) in rows {
            let index = *field.token_index.get(*token).expect("token embedded");
            let oscillator = &mut field.oscs[index];
            oscillator.observations = *observations;
            oscillator.strength = *strength;
        }
        field
    }

    fn oscillator_index(field: &Field, token: &str) -> usize {
        *field.token_index.get(token).expect("token embedded")
    }

    fn complex_axis(index: usize) -> Vec<Cx> {
        let mut vector = vec![Cx::ZERO; DIM];
        vector[index] = Cx::ONE;
        vector
    }

    fn real_axis(index: usize) -> Vec<f64> {
        let mut vector = vec![0.0; DIM];
        vector[index] = 1.0;
        vector
    }

    /// Points every vector of one oscillator at the same complex axis, so all
    /// similarity terms are 1.0 against a peer built the same way.
    fn align_oscillator(field: &mut Field, token: &str, axis: usize) {
        let index = oscillator_index(field, token);
        let oscillator = &mut field.oscs[index];
        oscillator.key = complex_axis(axis);
        oscillator.query = complex_axis(axis);
        oscillator.transition = complex_axis(axis);
        oscillator.padic_signature = real_axis(axis);
        oscillator.query_padic_signature = real_axis(axis);
    }

    #[test]
    fn summaries_rank_by_strength_times_log_observations() {
        let field = seeded_field(&[
            ("alpha", 5, 1.0),
            ("beta", 0, 1.0),
            ("gamma", 2, 2.0),
            ("delta", 2, 2.0),
        ]);
        let summaries = field.token_summaries(0);
        let tokens: Vec<&str> = summaries.iter().map(|row| row.token.as_str()).collect();
        // gamma and delta tie on 2*ln(3); the token name breaks it.
        assert_eq!(tokens, ["delta", "gamma", "alpha", "beta"]);
        assert_eq!(summaries[0].observations, 2);
        assert_eq!(summaries[0].prototypes, 0);
        assert_eq!(summaries[0].strength, 2.0);
        assert_eq!(summaries[0].error_ema, 1.0);
        // Every summary row mirrors its oscillator.
        assert_eq!(summaries.len(), field.size());
        for row in &summaries {
            let index = oscillator_index(&field, &row.token);
            assert_eq!(row.observations, field.oscs[index].observations);
            assert_eq!(row.strength, field.oscs[index].strength);
            assert_eq!(row.error_ema, field.oscs[index].error_ema);
        }
    }

    #[test]
    fn summaries_limit_truncates_the_same_order() {
        let field = seeded_field(&[
            ("alpha", 5, 1.0),
            ("beta", 0, 1.0),
            ("gamma", 2, 2.0),
            ("delta", 2, 2.0),
        ]);
        let all = field.token_summaries(0);
        let two = field.token_summaries(2);
        assert_eq!(two.len(), 2);
        assert_eq!(two, all[..2]);
        assert_eq!(field.token_summaries(100), all);
        assert_eq!(field.token_summaries(1)[0].token, "delta");
        // Zero-observation oscillators tie at rank 0.0 and fall back to names.
        assert_eq!(all.last().map(|row| row.token.as_str()), Some("beta"));
    }

    #[test]
    fn summaries_count_prototypes() {
        let mut field = seeded_field(&[("alpha", 3, 1.0)]);
        let index = oscillator_index(&field, "alpha");
        field.oscs[index]
            .prototypes
            .push(ContextPrototype::default());
        assert_eq!(field.token_summaries(0)[0].prototypes, 1);
    }

    #[test]
    fn summaries_of_empty_field_are_empty() {
        let field = Field::new(1024, DIM, 7);
        assert!(field.token_summaries(0).is_empty());
        assert!(field.nearest_token_links("alpha", 0).is_empty());
    }

    #[test]
    fn unknown_token_has_no_links() {
        let field = seeded_field(&[("alpha", 2, 1.0), ("beta", 1, 1.0)]);
        assert!(field.nearest_token_links("omega", 0).is_empty());
        assert!(field.nearest_token_links("", 0).is_empty());
    }

    #[test]
    fn links_match_the_reference_formula() {
        let mut field = seeded_field(&[("alpha", 2, 1.0), ("beta", 1, 1.0)]);
        align_oscillator(&mut field, "alpha", 0);
        align_oscillator(&mut field, "beta", 0);

        let forward = field.nearest_token_links("alpha", 0);
        assert_eq!(forward.len(), 1);
        let link = &forward[0];
        assert_eq!(link.token, "beta");
        assert_eq!(link.observations, 1);
        assert!((link.next_similarity - 1.0).abs() < 1e-12);
        assert!((link.context_similarity - 1.0).abs() < 1e-12);
        assert!((link.transition_similarity - 1.0).abs() < 1e-12);
        assert!((link.padic_similarity - 1.0).abs() < 1e-12);
        // total_obs = 3, candidate obs = 1, strength 1 -> reliability 0.7375.
        let expected = 2.5f64.ln() * 0.7375;
        assert!(
            (link.association_score - expected).abs() < 1e-12,
            "score = {}, expected {expected}",
            link.association_score
        );

        // Reverse direction: same similarities, different IDF (obs 2 vs 3).
        let backward = field.nearest_token_links("beta", 0);
        let reverse = &backward[0];
        assert_eq!(reverse.token, "alpha");
        let expected = 2.0f64.ln() * 0.7375;
        assert!(
            (reverse.association_score - expected).abs() < 1e-12,
            "score = {}, expected {expected}",
            reverse.association_score
        );
    }

    #[test]
    fn links_are_symmetric_for_identical_oscillators() {
        let mut field = seeded_field(&[("alpha", 2, 1.0), ("beta", 2, 1.0), ("gamma", 2, 1.0)]);
        for token in ["alpha", "beta", "gamma"] {
            align_oscillator(&mut field, token, 0);
        }
        for left in ["alpha", "beta", "gamma"] {
            for right in ["alpha", "beta", "gamma"] {
                if left == right {
                    continue;
                }
                let forward = field
                    .nearest_token_links(left, 0)
                    .into_iter()
                    .find(|link| link.token == right)
                    .expect("link present");
                let backward = field
                    .nearest_token_links(right, 0)
                    .into_iter()
                    .find(|link| link.token == left)
                    .expect("link present");
                // Identical vectors and identical observation counts.
                assert!((forward.association_score - backward.association_score).abs() < 1e-12);
                assert!((forward.next_similarity - backward.next_similarity).abs() < 1e-12);
                assert!((forward.padic_similarity - backward.padic_similarity).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn links_exclude_the_anchor_and_stay_sorted() {
        let mut field = seeded_field(&[
            ("alpha", 4, 3.0),
            ("beta", 2, 1.0),
            ("gamma", 1, 2.0),
            ("delta", 0, 1.0),
        ]);
        for (token, axis) in [("alpha", 0), ("beta", 1), ("gamma", 2), ("delta", 3)] {
            align_oscillator(&mut field, token, axis);
        }
        let links = field.nearest_token_links("alpha", 0);
        assert_eq!(links.len(), field.size() - 1);
        assert!(links.iter().all(|link| link.token != "alpha"));
        let total_obs: f64 = 4.0 + 2.0 + 1.0 + 0.0;
        for window in links.windows(2) {
            let (left, right) = (&window[0], &window[1]);
            assert!(left.association_score >= right.association_score);
            if left.association_score == right.association_score {
                assert!(left.token < right.token);
            }
        }
        for link in &links {
            assert!(link.association_score > 1.0e-12);
            // Upper bound: IDF at zero observations times full reliability.
            let ceiling = (1.0 + total_obs).ln();
            assert!(
                link.association_score <= ceiling + 1e-12,
                "{} scored {} above {ceiling}",
                link.token,
                link.association_score
            );
            for term in [
                link.next_similarity,
                link.context_similarity,
                link.transition_similarity,
                link.padic_similarity,
            ] {
                assert!((0.0..=1.0).contains(&term), "term out of range: {term}");
            }
        }
    }

    #[test]
    fn links_are_deterministic_and_limit_truncates() {
        let mut field = seeded_field(&[
            ("alpha", 3, 2.0),
            ("beta", 2, 1.0),
            ("gamma", 1, 1.0),
            ("delta", 0, 3.0),
        ]);
        for (token, axis) in [("alpha", 0), ("beta", 1), ("gamma", 2), ("delta", 3)] {
            align_oscillator(&mut field, token, axis);
        }
        let first = field.nearest_token_links("alpha", 0);
        let second = field.nearest_token_links("alpha", 0);
        assert_eq!(first, second);
        assert_eq!(field.nearest_token_links("alpha", 2), first[..2]);
        assert_eq!(field.nearest_token_links("alpha", 100), first);
    }

    #[test]
    fn reliability_clamps_strength_above_four() {
        let mut field = seeded_field(&[("alpha", 1, 1.0), ("beta", 1, 100.0)]);
        align_oscillator(&mut field, "alpha", 0);
        align_oscillator(&mut field, "beta", 0);
        let link = &field.nearest_token_links("alpha", 0)[0];
        // total_obs = 2, candidate obs = 1 -> IDF ln(2); reliability clamped to 1.
        assert!((link.association_score - 2.0f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn padic_similarity_floors_at_one_half() {
        let mut field = seeded_field(&[("alpha", 1, 1.0), ("beta", 1, 1.0)]);
        align_oscillator(&mut field, "alpha", 0);
        align_oscillator(&mut field, "beta", 0);
        // Orthogonal p-adic signatures: cosine 0 -> 0.5, while the complex
        // terms stay at 1.0.
        let index = oscillator_index(&field, "beta");
        field.oscs[index].padic_signature = real_axis(1);
        let link = &field.nearest_token_links("alpha", 0)[0];
        assert!((link.padic_similarity - 0.5).abs() < 1e-12);
        let expected = 2.0f64.ln() * 0.7375 * (0.45 + 0.25 + 0.20 + 0.10 * 0.5);
        assert!(
            (link.association_score - expected).abs() < 1e-12,
            "score = {}, expected {expected}",
            link.association_score
        );
    }

    #[test]
    fn field_without_observations_has_no_links() {
        let mut field = seeded_field(&[("alpha", 0, 1.0), ("beta", 0, 1.0)]);
        align_oscillator(&mut field, "alpha", 0);
        align_oscillator(&mut field, "beta", 0);
        // total_obs == 0 makes IDF ln(1) == 0, so every score is filtered out.
        assert!(field.nearest_token_links("alpha", 0).is_empty());
    }

    #[test]
    fn equal_scores_break_ties_by_token() {
        let mut field = seeded_field(&[("alpha", 1, 1.0), ("zed", 1, 1.0), ("beta", 1, 1.0)]);
        for token in ["alpha", "zed", "beta"] {
            align_oscillator(&mut field, token, 0);
        }
        let links = field.nearest_token_links("alpha", 0);
        let tokens: Vec<&str> = links.iter().map(|link| link.token.as_str()).collect();
        assert_eq!(tokens, ["beta", "zed"]);
    }
}
