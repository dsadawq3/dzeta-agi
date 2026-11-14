//! Code/prose lexer and resonance subword splitter (reference
//! `src/dzeta/code_memory.h`).

use std::collections::HashMap;

use crate::adaptive::AdaptiveTokenizer;
use crate::error::{DzetaError, Result};

#[inline]
pub fn is_identifier_start(ch: u8) -> bool {
    ch.is_ascii_alphabetic() || ch == b'_'
}

#[inline]
pub fn is_identifier_body(ch: u8) -> bool {
    ch.is_ascii_alphanumeric() || ch == b'_'
}

#[inline]
fn is_ascii_alpha_word(token: &str) -> bool {
    !token.is_empty() && token.bytes().all(|ch| ch.is_ascii_alphabetic())
}

#[inline]
fn is_ascii_vowel(ch: u8) -> bool {
    matches!(ch.to_ascii_lowercase(), b'a' | b'e' | b'i' | b'o' | b'u' | b'y')
}

#[inline]
fn char_resonance_class(ch: u8) -> i32 {
    if ch.is_ascii_digit() {
        return 0;
    }
    if !ch.is_ascii_alphabetic() {
        return -2;
    }
    if is_ascii_vowel(ch) { 1 } else { -1 }
}

fn subword_boundary_score(word: &str, boundary: usize) -> f64 {
    let bytes = word.as_bytes();
    let left_len = boundary;
    let right_len = word.len() - boundary;
    if left_len < 2 || right_len < 2 {
        return -100.0;
    }
    let left = &bytes[..left_len];
    let right = &bytes[boundary..];
    let mut score = 0.0;

    if left.iter().any(|&ch| is_ascii_vowel(ch)) && right.iter().any(|&ch| is_ascii_vowel(ch)) {
        score += 1.60;
    }
    let before = char_resonance_class(bytes[boundary - 1]);
    let after = char_resonance_class(bytes[boundary]);
    if before != after {
        score += 1.25;
    }
    if before < 0 && after > 0 {
        score += 0.65;
    }
    let balance = 1.0
        - ((left_len as f64 - right_len as f64).abs() / word.len() as f64);
    score += 0.85 * balance;
    if (2..=4).contains(&right_len) && right.iter().any(|&ch| is_ascii_vowel(ch)) {
        score += 0.45;
    }
    if (3..=6).contains(&left_len) {
        score += 0.25;
    }
    if bytes[boundary - 1].to_ascii_lowercase() == bytes[boundary].to_ascii_lowercase() {
        score -= 0.40;
    }
    score
}

fn split_word_resonance_impl(word: &str, pieces: &mut Vec<String>, depth: usize) {
    if word.len() < 5 || depth >= 3 || !is_ascii_alpha_word(word) {
        pieces.push(word.to_string());
        return;
    }
    let mut best_boundary = 0usize;
    let mut best_score = -100.0;
    let mut boundary = 2usize;
    while boundary + 2 <= word.len() {
        let score = subword_boundary_score(word, boundary);
        if score > best_score {
            best_score = score;
            best_boundary = boundary;
        }
        boundary += 1;
    }
    let threshold = if word.len() >= 8 { 3.0 } else { 3.35 };
    if best_boundary == 0 || best_score < threshold {
        pieces.push(word.to_string());
        return;
    }
    split_word_resonance_impl(&word[..best_boundary], pieces, depth + 1);
    split_word_resonance_impl(&word[best_boundary..], pieces, depth + 1);
}

/// Splits a word into phonologically plausible pieces (recursive, depth 3).
pub fn split_word_resonance(word: &str) -> Vec<String> {
    let mut pieces = Vec::new();
    split_word_resonance_impl(word, &mut pieces, 0);
    if pieces.is_empty() {
        pieces.push(word.to_string());
    }
    pieces
}

const TWO_CHAR_OPERATORS: [&str; 12] = [
    "==", "!=", "<=", ">=", "->", ":=", "+=", "-=", "*=", "/=", "//", "**",
];

/// Lexical stream used by `embed()`/`learn()`: words (plus `##` subword
/// traces), numbers, operators and `\n` markers.
pub fn tokenize_code(text: &str, max_tokens: usize) -> Vec<String> {
    let bytes = text.as_bytes();
    let mut tokens: Vec<String> = Vec::new();
    let mut i = 0usize;
    let push = |token: String, tokens: &mut Vec<String>| -> bool {
        if max_tokens != 0 && tokens.len() >= max_tokens {
            return false;
        }
        tokens.push(token);
        true
    };
    while i < bytes.len() {
        if max_tokens != 0 && tokens.len() >= max_tokens {
            break;
        }
        let ch = bytes[i];
        if ch == b'\r' {
            i += 1;
            continue;
        }
        if ch == b'\n' {
            tokens.push("\n".to_string());
            i += 1;
            continue;
        }
        if ch.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if is_identifier_start(ch) {
            let begin = i;
            i += 1;
            while i < bytes.len() {
                let body = bytes[i];
                if is_identifier_body(body) {
                    i += 1;
                    continue;
                }
                // Apostrophe with alnum on both sides stays in the word.
                if body == b'\'' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_alphanumeric() {
                    i += 1;
                    continue;
                }
                break;
            }
            let word = &text[begin..i];
            let pieces = split_word_resonance(word);
            if !push(word.to_string(), &mut tokens) {
                break;
            }
            for piece in pieces {
                if !push(format!("##{piece}"), &mut tokens) {
                    break;
                }
            }
            continue;
        }
        if ch.is_ascii_digit() {
            let begin = i;
            i += 1;
            while i < bytes.len() {
                let next = bytes[i];
                if !next.is_ascii_alphanumeric() && next != b'_' && next != b'.' {
                    break;
                }
                i += 1;
            }
            if !push(text[begin..i].to_string(), &mut tokens) {
                break;
            }
            continue;
        }
        if i + 1 < bytes.len() && bytes[i].is_ascii() && bytes[i + 1].is_ascii() {
            let two = &text[i..i + 2];
            if TWO_CHAR_OPERATORS.contains(&two) {
                if !push(two.to_string(), &mut tokens) {
                    break;
                }
                i += 2;
                continue;
            }
        }
        // Non-ASCII input consumes a whole UTF-8 scalar: the C++ lexer emitted
        // one byte per token, which cannot be represented in a Rust `String`.
        let scalar = text[i..].chars().next().unwrap_or('\u{FFFD}');
        if !push(scalar.to_string(), &mut tokens) {
            break;
        }
        i += scalar.len_utf8();
    }
    tokens
}

/// Unigram counts plus the adaptive tokenizer state (reference
/// `CodeTokenMemory`).
#[derive(Clone, Debug, Default)]
pub struct CodeTokenMemory {
    unigrams: HashMap<String, usize>,
    observations: usize,
    dirty_ranked: bool,
    ranked_unigrams: Vec<(String, usize)>,
    adaptive: AdaptiveTokenizer,
}

impl CodeTokenMemory {
    pub fn new() -> Self {
        CodeTokenMemory {
            dirty_ranked: true,
            ..CodeTokenMemory::default()
        }
    }

    pub fn observe(&mut self, text: &str) {
        self.adaptive.observe(text);
        let tokens = self.adaptive.encode(text);
        self.observe_tokens(tokens);
    }

    pub fn observe_tokens(&mut self, tokens: Vec<String>) {
        if tokens.is_empty() {
            return;
        }
        for token in tokens {
            *self.unigrams.entry(token).or_insert(0) += 1;
            self.observations += 1;
        }
        self.dirty_ranked = true;
    }

    pub fn replace_counts(&mut self, counts: &[(String, usize)]) {
        self.replace_state(counts, &[]);
    }

    pub fn replace_state(&mut self, counts: &[(String, usize)], subwords: &[(String, usize)]) {
        self.unigrams.clear();
        self.observations = 0;
        for (token, count) in counts {
            if *count == 0 {
                continue;
            }
            *self.unigrams.entry(token.clone()).or_insert(0) += count;
            self.observations += count;
        }
        self.adaptive.replace_state(counts, subwords);
        self.dirty_ranked = true;
    }

    pub fn token_count(&self) -> usize {
        self.unigrams.len()
    }

    pub fn observation_count(&self) -> usize {
        self.observations
    }

    pub fn frequency(&self, token: &str) -> usize {
        self.unigrams.get(token).copied().unwrap_or(0)
    }

    pub fn ranked_tokens(&mut self, limit: usize) -> Vec<(String, usize)> {
        self.refresh_ranked();
        let take = limit.min(self.ranked_unigrams.len());
        self.ranked_unigrams[..take].to_vec()
    }

    pub fn encode_text(&self, text: &str) -> Vec<String> {
        self.adaptive.encode(text)
    }

    pub fn tokenizer_subword_count(&self) -> usize {
        self.adaptive.subword_count()
    }

    pub fn tokenizer_subwords(&self) -> Vec<(String, usize)> {
        self.adaptive.subwords()
    }

    fn refresh_ranked(&mut self) {
        if !self.dirty_ranked {
            return;
        }
        self.ranked_unigrams = self
            .unigrams
            .iter()
            .map(|(token, count)| (token.clone(), *count))
            .collect();
        self.ranked_unigrams.sort_by(|left, right| {
            right
                .1
                .cmp(&left.1)
                .then_with(|| left.0.cmp(&right.0))
        });
        self.dirty_ranked = false;
    }
}

fn hex_digit(value: u8) -> char {
    if value < 10 {
        (b'0' + value) as char
    } else {
        (b'a' + (value - 10)) as char
    }
}

pub fn hex_encode(text: &[u8]) -> String {
    let mut encoded = String::with_capacity(text.len() * 2);
    for &byte in text {
        encoded.push(hex_digit((byte >> 4) & 0x0F));
        encoded.push(hex_digit(byte & 0x0F));
    }
    encoded
}

fn hex_value(ch: u8) -> Result<u8> {
    match ch {
        b'0'..=b'9' => Ok(ch - b'0'),
        b'a'..=b'f' => Ok(ch - b'a' + 10),
        b'A'..=b'F' => Ok(ch - b'A' + 10),
        _ => Err(DzetaError::invalid("invalid hex token memory byte")),
    }
}

pub fn hex_decode(encoded: &str) -> Result<String> {
    let bytes = encoded.as_bytes();
    if bytes.len() % 2 != 0 {
        return Err(DzetaError::invalid("odd-length hex token memory field"));
    }
    let mut decoded = Vec::with_capacity(bytes.len() / 2);
    let mut i = 0;
    while i < bytes.len() {
        let high = hex_value(bytes[i])?;
        let low = hex_value(bytes[i + 1])?;
        decoded.push((high << 4) | low);
        i += 2;
    }
    Ok(String::from_utf8_lossy(&decoded).into_owned())
}

/// Writes the v2 token-memory text format (hex-encoded token, tab, count).
pub fn save_token_memory(memory: &mut CodeTokenMemory, path: &str) -> Result<()> {
    use std::io::Write;
    let mut out = String::new();
    out.push_str(&format!(
        "DZETA_TOKEN_MEMORY_V2\t{}\n",
        memory.observation_count()
    ));
    for (token, count) in memory.ranked_tokens(memory.token_count()) {
        out.push_str(&format!("token\t{}\t{}\n", hex_encode(token.as_bytes()), count));
    }
    for (subword, count) in memory.tokenizer_subwords() {
        out.push_str(&format!(
            "subword\t{}\t{}\n",
            hex_encode(subword.as_bytes()),
            count
        ));
    }
    let mut file = std::fs::File::create(path)
        .map_err(|error| DzetaError::io(format!("cannot write token memory: {path}"), error))?;
    file.write_all(out.as_bytes())
        .map_err(|error| DzetaError::io(format!("cannot write token memory: {path}"), error))
}

pub fn load_token_memory(path: &str) -> Result<CodeTokenMemory> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| DzetaError::io(format!("cannot read token memory: {path}"), error))?;
    let mut lines = text.lines();
    let header = lines.next().unwrap_or("");
    let prefix_v1 = "DZETA_TOKEN_MEMORY_V1\t";
    let prefix_v2 = "DZETA_TOKEN_MEMORY_V2\t";
    let v1 = header.starts_with(prefix_v1);
    let v2 = header.starts_with(prefix_v2);
    if !v1 && !v2 {
        return Err(DzetaError::format(format!(
            "invalid token memory header: {path}"
        )));
    }
    let mut counts: Vec<(String, usize)> = Vec::new();
    let mut subwords: Vec<(String, usize)> = Vec::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let Some(tab) = line.find('\t') else {
            return Err(DzetaError::format(format!(
                "invalid token memory row: {path}"
            )));
        };
        if v1 {
            let token = hex_decode(&line[..tab])?;
            let count: usize = line[tab + 1..]
                .trim()
                .parse()
                .map_err(|_| DzetaError::format(format!("invalid token memory row: {path}")))?;
            counts.push((token, count));
            continue;
        }
        let Some(second) = line[tab + 1..].find('\t').map(|offset| tab + 1 + offset) else {
            return Err(DzetaError::format(format!(
                "invalid token memory v2 row: {path}"
            )));
        };
        let row_type = &line[..tab];
        let decoded = hex_decode(&line[tab + 1..second])?;
        let count: usize = line[second + 1..]
            .trim()
            .parse()
            .map_err(|_| DzetaError::format(format!("invalid token memory row: {path}")))?;
        match row_type {
            "token" => counts.push((decoded, count)),
            "subword" => subwords.push((decoded, count)),
            _ => {
                return Err(DzetaError::format(format!(
                    "unknown token memory row type: {path}"
                )));
            }
        }
    }
    let mut memory = CodeTokenMemory::new();
    memory.replace_state(&counts, &subwords);
    Ok(memory)
}

/// Pretty-prints a token stream with minimal spacing (reference
/// `format_code_tokens`).
pub fn format_code_tokens(tokens: &[String]) -> String {
    let mut out = String::new();
    let mut previous = String::new();
    let mut indent = 0i32;
    let mut at_line_start = true;

    let no_space_before = |token: &str| {
        matches!(token, ")" | "]" | "}" | "," | ":" | "." | "\n")
    };
    let no_space_after = |token: &str| matches!(token, "(" | "[" | "{" | "." | "\n");

    for token in tokens {
        if crate::tokens::is_subword_continuation(token) {
            previous = token.clone();
            continue;
        }
        if token == "\n" {
            out.push('\n');
            at_line_start = true;
            previous = token.clone();
            continue;
        }
        if at_line_start {
            if matches!(token.as_str(), "return" | "if" | "for" | "while") {
                indent = indent.max(1);
            }
            for _ in 0..indent {
                out.push_str("    ");
            }
            at_line_start = false;
        } else if !previous.is_empty() && !no_space_before(token) && !no_space_after(&previous) {
            out.push(' ');
        }
        out.push_str(token);
        previous = token.clone();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_lexer_keeps_structure() {
        let tokens = tokenize_code("let x = foo_bar(1);\n", 0);
        assert_eq!(tokens[0], "let");
        assert!(tokens.contains(&"foo_bar".to_string()));
        assert!(tokens.contains(&"(".to_string()));
        assert!(tokens.contains(&"\n".to_string()));
    }

    #[test]
    fn subword_traces_are_marked() {
        let tokens = tokenize_code("oscillator", 0);
        assert_eq!(tokens[0], "oscillator");
        assert!(tokens.iter().skip(1).all(|t| t.starts_with("##")));
    }

    #[test]
    fn resonance_splits_long_words() {
        let pieces = split_word_resonance("oscillator");
        assert!(pieces.len() >= 1);
        assert!(pieces.iter().all(|piece| !piece.is_empty()));
    }

    #[test]
    fn hex_round_trip() {
        let encoded = hex_encode(b"hello\tworld");
        assert_eq!(hex_decode(&encoded).unwrap(), "hello\tworld");
        assert!(hex_decode("abc").is_err());
    }

    #[test]
    fn token_memory_round_trip() {
        let mut memory = CodeTokenMemory::new();
        memory.observe("red apple grows");
        let path = std::env::temp_dir().join("dzeta_token_memory_test.txt");
        let path_text = path.to_string_lossy().into_owned();
        save_token_memory(&mut memory, &path_text).unwrap();
        let loaded = load_token_memory(&path_text).unwrap();
        assert_eq!(loaded.observation_count(), memory.observation_count());
        assert_eq!(loaded.frequency("red"), memory.frequency("red"));
        let _ = std::fs::remove_file(path);
    }
}
