//! `dzeta parity-dump` — the Rust side of `tools/parity/dump.cpp`.
//!
//! The output is a byte-for-byte contract with the C++ dumper: same fixed
//! corpus, same three passes, same row order, same `%.17g` numbers, same line
//! endings (the C++ side writes through a text-mode stream, so Windows gets
//! CRLF). Anything that would make the dump machine-specific — the model path,
//! timings, addresses — never reaches stdout.

use std::io::Write;

use dzeta_core::Field;
use dzeta_core::code_memory::tokenize_code;

use crate::args::{Args, CliError};
use crate::fmt::{escape_token, g17};
use crate::output::with_newline;

const CORPUS: [&str; 6] = [
    "red apple grows sweet fruit beside a warm kitchen",
    "blue ocean waves carry a small boat home",
    "green forest moss hides a quiet path",
    "silver robot learns safe local tools",
    "dark storm clouds gather above the hills",
    "quiet river carries stones to the sea",
];

const PROMPTS: [&str; 3] = ["red apple", "silver robot", "blue ocean waves"];

const SUMMARY_ROWS: usize = 24;
const LINK_ROWS: usize = 8;
const FORWARD_TOKENS: usize = 12;
const MODEL_FILE: &str = "dzeta_parity_dump_model.bin";

/// One text line in the dumper's line-ending convention.
fn push_line(buffer: &mut String, text: &str) {
    buffer.push_str(&with_newline(text));
}

/// `join_tokens`: tokenize, escape every token, join with single spaces.
fn join_tokens(text: &str) -> String {
    let tokens = tokenize_code(text, 0);
    let mut joined = String::new();
    for (index, token) in tokens.iter().enumerate() {
        if index != 0 {
            joined.push(' ');
        }
        joined.push_str(&escape_token(token));
    }
    joined
}

pub fn run(argv: &[String]) -> Result<(), CliError> {
    let mut args = Args::new(argv);
    if let Some(argument) = args.next_arg() {
        return match argument.as_str() {
            "--help" | "-h" => {
                print_usage();
                Ok(())
            }
            other => Err(CliError::Usage(format!(
                "unknown argument: {other}\n\n{}",
                usage_text()
            ))),
        };
    }

    let mut field = Field::new(512, 192, 777);
    field.set_thread_count(1);
    field.set_parallel_min_dimensions(1);
    field.set_generation_temperature(0.30);

    let mut buffer = String::new();

    // Three learning passes over the fixed corpus, always this order.
    for pass in 1..=3 {
        for line in CORPUS {
            field.learn(line);
        }
        push_line(
            &mut buffer,
            &format!(
                "pass {pass} obs {} contrastive {} loss {}",
                field.observation_count(),
                field.contrastive_update_count(),
                g17(field.mean_loss())
            ),
        );
    }

    push_line(
        &mut buffer,
        &format!(
            "tokens {} {}",
            field.size(),
            field.observation_count()
        ),
    );

    let summaries = field.token_summaries(0);
    for summary in summaries.iter().take(SUMMARY_ROWS) {
        push_line(
            &mut buffer,
            &format!(
                "summary|{}|{}|{}|{}|{}",
                escape_token(&summary.token),
                summary.observations,
                summary.prototypes,
                g17(summary.strength),
                g17(summary.error_ema)
            ),
        );
    }

    for link in field.nearest_token_links("red", LINK_ROWS) {
        push_line(
            &mut buffer,
            &format!(
                "links|red|{}|{}|{}|{}|{}|{}",
                escape_token(&link.token),
                g17(link.association_score),
                g17(link.next_similarity),
                g17(link.context_similarity),
                g17(link.transition_similarity),
                g17(link.padic_similarity)
            ),
        );
    }

    // `forward()` carries state that it rolls back per call, but the prompts
    // must still be issued in exactly this order on both sides.
    for prompt in PROMPTS {
        let produced = field.forward(prompt, FORWARD_TOKENS);
        push_line(
            &mut buffer,
            &format!("forward|{prompt}|{}", join_tokens(&produced)),
        );
    }

    let model_path = temp_model_path();
    let saved_bytes = save_and_measure(&field, &model_path)?;
    push_line(&mut buffer, &format!("saved_bytes {saved_bytes}"));

    // The model is scratch: drop it whatever the outcome.
    if let Err(error) = std::fs::remove_file(&model_path) {
        if error.kind() != std::io::ErrorKind::NotFound {
            eprintln!(
                "dzeta: warning: could not remove {}: {error}",
                model_path.display()
            );
        }
    }

    let stdout = std::io::stdout();
    let mut handle = stdout.lock();
    handle
        .write_all(buffer.as_bytes())
        .and_then(|()| handle.flush())
        .map_err(|error| CliError::Runtime(format!("stdout write failed: {error}")))
}

/// Saves the plain v2 model to the temp dir and returns its size in bytes.
fn save_and_measure(field: &Field, path: &std::path::Path) -> Result<u64, CliError> {
    let path_text = path.to_string_lossy().into_owned();
    field
        .save_model(&path_text, false)
        .map_err(|error| CliError::Runtime(format!("cannot save parity model: {error}")))?;
    let metadata = std::fs::metadata(path).map_err(|error| {
        CliError::Runtime(format!(
            "model written but size is unreadable: {path_text}: {error}"
        ))
    })?;
    Ok(metadata.len())
}

fn temp_model_path() -> std::path::PathBuf {
    let directory = std::env::temp_dir();
    let path = directory.join(MODEL_FILE);
    let _ = std::fs::remove_file(&path);
    path
}

fn usage_text() -> &'static str {
    "usage:\n  dzeta parity-dump\n\n\
     Emits the deterministic parity dump compared against tools/parity/dump.exe.\n\
     The configuration is fixed; the command takes no flags."
}

fn print_usage() {
    println!("{}", usage_text());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn join_tokens_escapes_and_spaces() {
        // The tokenizer emits each word plus its `##` subword trace; the dump
        // joins that raw stream with single spaces.
        assert_eq!(join_tokens("red apple"), "red ##red apple ##apple");
        assert_eq!(join_tokens(""), "");
        let produced = join_tokens("a|b");
        assert!(!produced.contains('|'), "pipes must be escaped: {produced}");
        assert!(!produced.contains('\n'), "no raw newlines: {produced}");
    }

    #[test]
    fn lines_use_the_native_text_mode_ending() {
        let mut buffer = String::new();
        push_line(&mut buffer, "x");
        assert_eq!(buffer, with_newline("x"));
    }

    #[test]
    fn dump_is_deterministic() {
        let render = || {
            let mut field = Field::new(512, 192, 777);
            field.set_thread_count(1);
            field.set_parallel_min_dimensions(1);
            field.set_generation_temperature(0.30);
            for _ in 0..1 {
                for line in CORPUS {
                    field.learn(line);
                }
            }
            (
                field.observation_count(),
                field.contrastive_update_count(),
                g17(field.mean_loss()),
                field.size(),
            )
        };
        assert_eq!(render(), render());
    }
}
