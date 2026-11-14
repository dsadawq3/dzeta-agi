//! Token surfaces shared by training and inference.
//!
//! The reference has two token spaces and is careful never to mix them:
//! * `tokenize_code` — the lexical stream of `embed()`/`learn()` (keeps case,
//!   punctuation, `##` subword twins, operators);
//! * `tokenize_query` — the lowercased alnum stream that `forward()` and the
//!   wave kernel project.
//!
//! `##` twins are marked with [`is_subword_continuation`] and never emitted.

/// Lowercased alphanumeric runs; empty input yields `["empty"]`.
pub fn tokenize_query(query: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    for byte in query.bytes() {
        // C++ `std::isalnum` under the default "C" locale is ASCII-only.
        if byte.is_ascii_alphanumeric() {
            current.push(byte.to_ascii_lowercase() as char);
        } else if !current.is_empty() {
            tokens.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    if tokens.is_empty() {
        tokens.push("empty".to_string());
    }
    tokens
}

/// `##`-prefixed subword trace (e.g. `##moss`).
#[inline]
pub fn is_subword_continuation(token: &str) -> bool {
    token.len() > 2 && token.starts_with("##")
}

/// Punctuation and short operators that carry syntax and stay trainable.
#[inline]
pub fn is_structural_token(token: &str) -> bool {
    if token.is_empty() || token.len() > 2 {
        return false;
    }
    const STRUCTURAL_CHARS: &[u8] = b"()[]{}:,.=+-*/<>%&|^!;'\"";
    token
        .bytes()
        .all(|ch| STRUCTURAL_CHARS.contains(&ch))
}

/// Surface form of a token with any `##` prefix removed.
#[inline]
pub fn subword_surface(token: &str) -> &str {
    if is_subword_continuation(token) {
        &token[2..]
    } else {
        token
    }
}

/// Pushes the lowercased alnum runs of a raw token (the query-space view of a
/// lexical token). Used for context tails and generation-time tails.
pub fn append_query_runs(token: &str, runs: &mut Vec<String>) {
    let mut current = String::new();
    for byte in token.bytes() {
        if byte.is_ascii_alphanumeric() {
            current.push(byte.to_ascii_lowercase() as char);
        } else if !current.is_empty() {
            runs.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        runs.push(current);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn query_tokenization_lowercases_and_splits() {
        assert_eq!(
            tokenize_query("Hello, WORLD_2 x"),
            vec!["hello", "world", "2", "x"]
        );
        assert_eq!(tokenize_query(""), vec!["empty"]);
        assert_eq!(tokenize_query("!!!"), vec!["empty"]);
    }

    #[test]
    fn structural_tokens() {
        assert!(is_structural_token(":"));
        assert!(is_structural_token("+="));
        assert!(is_structural_token("("));
        assert!(!is_structural_token("word"));
        assert!(!is_structural_token(""));
        assert!(!is_structural_token("??"));
    }

    #[test]
    fn subword_marking() {
        assert!(is_subword_continuation("##moss"));
        assert!(!is_subword_continuation("##"));
        assert_eq!(subword_surface("##moss"), "moss");
        assert_eq!(subword_surface("moss"), "moss");
    }

    #[test]
    fn query_runs_match_query_space() {
        let mut runs = Vec::new();
        append_query_runs("foo_bar-BAZ", &mut runs);
        assert_eq!(runs, vec!["foo", "bar", "baz"]);
    }
}
