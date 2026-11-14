//! Adaptive subword tokenizer (reference `src/adaptive_tokenizer.h`).

use std::collections::HashMap;

#[inline]
pub fn adaptive_is_word_char(ch: u8) -> bool {
    ch.is_ascii_alphanumeric() || ch == b'_'
}

const TWO_CHAR_OPERATORS: [&str; 12] = [
    "==", "!=", "<=", ">=", "->", ":=", "+=", "-=", "*=", "/=", "//", "**",
];

/// Vocabulary of whole atoms plus counted character n-grams.
#[derive(Clone, Debug, Default)]
pub struct AdaptiveTokenizer {
    vocabulary: HashMap<String, usize>,
    subwords: HashMap<String, usize>,
    dirty: bool,
    ranked: Vec<(String, usize)>,
}

impl AdaptiveTokenizer {
    pub fn new() -> Self {
        AdaptiveTokenizer {
            dirty: true,
            ..AdaptiveTokenizer::default()
        }
    }

    pub fn observe(&mut self, text: &str) {
        for token in scan_atoms(text) {
            *self.vocabulary.entry(token.clone()).or_insert(0) += 1;
            if is_word(&token) {
                self.learn_subwords(&token, 1);
            }
        }
        self.dirty = true;
    }

    pub fn encode(&self, text: &str) -> Vec<String> {
        let mut encoded = Vec::new();
        for atom in scan_atoms(text) {
            if !is_word(&atom) || self.frequency(&atom) != 0 {
                encoded.push(atom);
                continue;
            }
            encoded.extend(self.split_unknown_word(&atom));
        }
        encoded
    }

    pub fn frequency(&self, token: &str) -> usize {
        self.vocabulary.get(token).copied().unwrap_or(0)
    }

    pub fn vocabulary(&mut self) -> Vec<(String, usize)> {
        self.refresh_ranked();
        self.ranked.clone()
    }

    pub fn subword_count(&self) -> usize {
        self.subwords.len()
    }

    pub fn subword_frequency(&self, token: &str) -> usize {
        self.subwords.get(token).copied().unwrap_or(0)
    }

    pub fn subwords(&self) -> Vec<(String, usize)> {
        let mut ranked: Vec<(String, usize)> = self
            .subwords
            .iter()
            .map(|(token, count)| (token.clone(), *count))
            .collect();
        ranked.sort_by(|left, right| {
            right
                .1
                .cmp(&left.1)
                .then_with(|| left.0.cmp(&right.0))
        });
        ranked
    }

    pub fn replace_state(
        &mut self,
        vocabulary: &[(String, usize)],
        subwords: &[(String, usize)],
    ) {
        self.vocabulary.clear();
        self.subwords.clear();
        for (token, count) in vocabulary {
            if *count == 0 {
                continue;
            }
            *self.vocabulary.entry(token.clone()).or_insert(0) += count;
        }
        for (subword, count) in subwords {
            if *count == 0 {
                continue;
            }
            *self.subwords.entry(subword.clone()).or_insert(0) += count;
        }
        if self.subwords.is_empty() {
            let words: Vec<(String, usize)> = self
                .vocabulary
                .iter()
                .map(|(token, count)| (token.clone(), *count))
                .collect();
            for (token, count) in words {
                if is_word(&token) {
                    self.learn_subwords(&token, count);
                }
            }
        }
        self.dirty = true;
    }

    fn learn_subwords(&mut self, word: &str, weight: usize) {
        if word.len() < 4 {
            return;
        }
        let max_len = 10.min(word.len());
        let bytes = word.as_bytes();
        for len in 3..=max_len {
            for begin in 0..=(word.len() - len) {
                let gram = String::from_utf8_lossy(&bytes[begin..begin + len]).into_owned();
                *self.subwords.entry(gram).or_insert(0) += weight;
            }
        }
    }

    fn split_unknown_word(&self, word: &str) -> Vec<String> {
        let mut pieces = Vec::new();
        let bytes = word.as_bytes();
        let mut i = 0usize;
        while i < word.len() {
            let mut best: Option<String> = None;
            let mut len = 10.min(word.len() - i);
            while len >= 2 {
                let candidate = String::from_utf8_lossy(&bytes[i..i + len]).into_owned();
                if self.subwords.contains_key(&candidate) {
                    best = Some(candidate);
                    break;
                }
                len -= 1;
            }
            match best {
                Some(piece) => {
                    i += piece.len();
                    pieces.push(piece);
                }
                None => {
                    pieces.push(String::from_utf8_lossy(&[bytes[i]]).into_owned());
                    i += 1;
                }
            }
        }
        pieces
    }

    fn refresh_ranked(&mut self) {
        if !self.dirty {
            return;
        }
        self.ranked = self
            .vocabulary
            .iter()
            .map(|(token, count)| (token.clone(), *count))
            .collect();
        self.ranked.sort_by(|left, right| {
            right
                .1
                .cmp(&left.1)
                .then_with(|| left.0.cmp(&right.0))
        });
        self.dirty = false;
    }
}

fn scan_atoms(text: &str) -> Vec<String> {
    let bytes = text.as_bytes();
    let mut atoms = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let ch = bytes[i];
        if ch == b'\r' {
            i += 1;
            continue;
        }
        if ch == b'\n' {
            atoms.push("\n".to_string());
            i += 1;
            continue;
        }
        if ch.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if adaptive_is_word_char(ch) {
            let begin = i;
            i += 1;
            while i < bytes.len() && adaptive_is_word_char(bytes[i]) {
                i += 1;
            }
            atoms.push(String::from_utf8_lossy(&bytes[begin..i]).into_owned());
            continue;
        }
        if i + 1 < bytes.len() && bytes[i].is_ascii() && bytes[i + 1].is_ascii() {
            let two = String::from_utf8_lossy(&bytes[i..i + 2]).into_owned();
            if TWO_CHAR_OPERATORS.contains(&two.as_str()) {
                atoms.push(two);
                i += 2;
                continue;
            }
        }
        let scalar = text[i..].chars().next().unwrap_or('\u{FFFD}');
        atoms.push(scalar.to_string());
        i += scalar.len_utf8();
    }
    atoms
}

fn is_word(token: &str) -> bool {
    !token.is_empty() && token.bytes().all(adaptive_is_word_char)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_known_words_whole() {
        let mut tokenizer = AdaptiveTokenizer::new();
        tokenizer.observe("hello world");
        assert_eq!(tokenizer.encode("hello world"), vec!["hello", "world"]);
        assert_eq!(tokenizer.frequency("hello"), 1);
    }

    #[test]
    fn splits_unknown_words_into_known_ngrams() {
        let mut tokenizer = AdaptiveTokenizer::new();
        tokenizer.observe("oscillator");
        let pieces = tokenizer.encode("oscillate");
        assert!(!pieces.is_empty());
        assert!(pieces.iter().all(|piece| !piece.is_empty()));
    }

    #[test]
    fn operator_atoms_stay_together() {
        let mut tokenizer = AdaptiveTokenizer::new();
        tokenizer.observe("a += b");
        let encoded = tokenizer.encode("a += b");
        assert!(encoded.contains(&"+=".to_string()));
    }
}
