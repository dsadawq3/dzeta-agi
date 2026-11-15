//! Oscillator and prototype records, embedding, and eviction.

use crate::cx::Cx;
use crate::tokens::{is_structural_token, is_subword_continuation};
use crate::code_memory::tokenize_code;

/// One learned context of a token (multi-prototype routing).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ContextPrototype {
    pub key: Vec<Cx>,
    pub query: Vec<Cx>,
    pub transition: Vec<Cx>,
    pub padic_signature: Vec<f64>,
    pub query_padic_signature: Vec<f64>,
    pub negative_key: Vec<Cx>,
    pub negative_padic_signature: Vec<f64>,
    pub context_tail: Vec<u64>,
    pub error_ema: f64,
    pub observations: usize,
}

/// Per-token oscillator: where we are (`key`), where to go (`query`), the
/// learned phase bridge, p-adic signatures, hard-negative memory.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenOscillator {
    pub token: String,
    pub query: Vec<Cx>,
    pub key: Vec<Cx>,
    pub transition: Vec<Cx>,
    pub padic_signature: Vec<f64>,
    pub query_padic_signature: Vec<f64>,
    pub negative_key: Vec<Cx>,
    pub negative_padic_signature: Vec<f64>,
    pub strength: f64,
    pub error_ema: f64,
    pub observations: usize,
    pub prototypes: Vec<ContextPrototype>,
}

impl TokenOscillator {
    /// Fresh oscillator: zero key/query, identity transition, strength 1.
    pub fn blank(token: String, dim: usize) -> Self {
        TokenOscillator {
            token,
            query: vec![Cx::ZERO; dim],
            key: vec![Cx::ZERO; dim],
            transition: vec![Cx::ONE; dim],
            padic_signature: vec![0.0; dim],
            query_padic_signature: vec![0.0; dim],
            negative_key: vec![Cx::ZERO; dim],
            negative_padic_signature: vec![0.0; dim],
            strength: 1.0,
            error_ema: 1.0,
            observations: 0,
            prototypes: Vec::new(),
        }
    }
}

/// Row of `token_summaries`.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenSummary {
    pub token: String,
    pub observations: usize,
    pub prototypes: usize,
    pub strength: f64,
    pub error_ema: f64,
}

/// Row of `nearest_token_links`.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenLink {
    pub token: String,
    pub observations: usize,
    pub association_score: f64,
    pub next_similarity: f64,
    pub context_similarity: f64,
    pub transition_similarity: f64,
    pub padic_similarity: f64,
}

impl super::Field {
    /// Tokens never embedded: length outliers, digit soup, tool ids.
    pub fn bad_token(&self, token: &str) -> bool {
        if is_structural_token(token) {
            return false;
        }
        if token.len() > 22 {
            return true;
        }
        if token.len() <= 1 {
            return true;
        }
        if token == "\n" {
            return true;
        }
        if token.contains("toolu_") {
            return true;
        }
        let digits = token.bytes().filter(|ch| ch.is_ascii_digit()).count();
        if digits > token.len() * 2 / 3 {
            return true;
        }
        false
    }

    /// Tokens the generator may emit: real words plus structural punctuation.
    pub fn generation_candidate_token(token: &str) -> bool {
        token.len() > 1 || is_structural_token(token)
    }

    /// Tokenizes (cap 2048) and embeds.
    pub fn embed(&mut self, text: &str) {
        let limit = text.len().min(2048);
        let tokens = tokenize_code(text, limit);
        self.embed_tokens(&tokens);
    }

    /// Registers oscillators for tokens that pass the filters (no training).
    pub fn embed_tokens(&mut self, tokens: &[String]) {
        for token in tokens {
            if token.is_empty() || token == " " || token == "\t" {
                continue;
            }
            // `##` twins are never emitted nor trained in query-token space.
            if is_subword_continuation(token) {
                continue;
            }
            if self.bad_token(token) {
                continue;
            }
            if !self.token_index.contains_key(token.as_str()) {
                self.revision = self.revision.wrapping_add(1);
                if self.oscs.len() >= self.max_osc {
                    self.drop_one();
                }
                let oscillator = self.make_token_oscillator(token.clone());
                self.oscs.push(oscillator);
                let index = self.oscs.len() - 1;
                self.token_index.insert(token.clone(), index);
            }
        }
    }

    /// Builds an oscillator, optionally with random init noise.
    pub(crate) fn make_token_oscillator(&mut self, token: String) -> TokenOscillator {
        let mut oscillator = TokenOscillator::blank(token, self.dim);
        if self.random_init_scale > 0.0 {
            let scale = self.random_init_scale;
            self.add_complex_noise(&mut oscillator.key, scale);
            self.add_complex_noise(&mut oscillator.query, scale);
            self.add_complex_noise(&mut oscillator.transition, scale);
        }
        oscillator
    }

    /// Evicts the oscillator with the fewest observations (first minimal).
    pub(crate) fn drop_one(&mut self) {
        let mut worst_index = 0usize;
        let mut worst_score = f64::MAX;
        for (i, oscillator) in self.oscs.iter().enumerate() {
            let score = oscillator.observations as f64;
            if score < worst_score {
                worst_score = score;
                worst_index = i;
            }
        }
        if self.oscs.is_empty() {
            return;
        }
        let removed = self.oscs.swap_remove(worst_index);
        self.token_index.remove(&removed.token);
        if worst_index < self.oscs.len() {
            let moved = self.oscs[worst_index].token.clone();
            self.token_index.insert(moved, worst_index);
        }
    }

    /// Appends to a bounded context window (oldest dropped first).
    pub(crate) fn push_context_token(&self, context: &mut Vec<String>, token: &str) {
        context.push(token.to_string());
        if context.len() > self.max_context_tokens {
            let excess = context.len() - self.max_context_tokens;
            context.drain(..excess);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::Field;

    #[test]
    fn embed_registers_tokens_without_duplicates() {
        let mut field = Field::new(4096, 64, 7);
        field.embed("red apple red apple");
        assert_eq!(field.size(), 2);
        assert_eq!(field.size(), field.token_index.len());
    }

    #[test]
    fn bad_tokens_are_filtered() {
        let field = Field::new(4096, 64, 7);
        assert!(field.bad_token("123456"));
        assert!(field.bad_token("a"));
        assert!(!field.bad_token(":"));
        assert!(!field.bad_token("apple"));
    }

    #[test]
    fn eviction_keeps_index_consistent() {
        let mut field = Field::new(128, 32, 7);
        for i in 0..200 {
            field.embed_tokens(&[format!("word{i}")]);
        }
        assert_eq!(field.size(), 128);
        for (token, index) in &field.token_index {
            assert_eq!(field.oscs[*index].token, *token);
        }
    }
}
