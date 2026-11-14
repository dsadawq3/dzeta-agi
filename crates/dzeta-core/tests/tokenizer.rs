//! Port of `tests/tokenizer.cpp`: the lexical stream keeps `##` subword twins
//! and `format_code_tokens` reconstructs the input; generation never emits a
//! `##` twin.

use dzeta_core::code_memory::{format_code_tokens, tokenize_code};
use dzeta_core::tokens::is_subword_continuation;
use dzeta_core::Field;

#[test]
fn tokenizer() {
    let text = "the little robot started walking";
    let tokens = tokenize_code(text, 0);

    assert!(tokens.len() > 5, "token count = {}", tokens.len());
    assert!(
        tokens.iter().any(|token| is_subword_continuation(token)),
        "no subword continuation in {tokens:?}"
    );
    assert_eq!(format_code_tokens(&tokens), text, "round trip differs");

    let mut field = Field::new(4096, 128, 12345);
    field.set_generation_temperature(0.0);
    for _ in 0..3 {
        field.learn("the little robot started walking into a beautiful garden");
        field.learn("the little robot started looking at special treasures");
    }
    let output = field.forward("the little robot", 8);
    assert!(
        !output.contains("##"),
        "generation leaked a subword twin: {output}"
    );
}
