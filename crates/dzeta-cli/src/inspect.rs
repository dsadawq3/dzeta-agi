//! `dzeta inspect` — mirror of `benchmarks/inspect_model.cpp`.
//!
//! Same section markers, same tab-separated headers, same row fields, the same
//! number formatting (`std::cout` default precision, i.e. `%.6g`) and the same
//! text-mode line endings, so a C++ capture and a Rust capture of the same
//! model diff byte for byte.

use std::io::Write;

use dzeta_core::Field;

use crate::args::{Args, CliError};
use crate::fmt::g;
use crate::output::write_line;

const DEFAULT_TOP: usize = 20;
const DEFAULT_TOKENS: usize = 16;

const USAGE: &str = "usage:\n  \
                     dzeta inspect --model PATH [--top N] [--token WORD ...] [--prompt TEXT ...]\n\
                     \x20               [--tokens N] [--temperature X]";

/// One decimal field with the C++ stream's default precision.
fn num(value: f64) -> String {
    g(value, 6)
}

struct Options {
    model: Option<String>,
    top: usize,
    tokens: usize,
    inspect_tokens: Vec<String>,
    prompts: Vec<String>,
    /// Negative keeps the temperature stored in the model.
    temperature: f64,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            model: None,
            top: DEFAULT_TOP,
            tokens: DEFAULT_TOKENS,
            inspect_tokens: Vec::new(),
            prompts: Vec::new(),
            temperature: -1.0,
        }
    }
}

fn parse_options(argv: &[String]) -> Result<Option<Options>, CliError> {
    let mut args = Args::new(argv);
    let mut options = Options::default();
    while let Some(argument) = args.next_arg() {
        match argument.as_str() {
            "--help" | "-h" => {
                println!("{USAGE}");
                return Ok(None);
            }
            "--model" => options.model = Some(args.value("--model")?),
            "--top" => options.top = args.size("--top")?,
            "--tokens" => options.tokens = args.size("--tokens")?,
            "--token" => options.inspect_tokens.push(args.value("--token")?),
            "--prompt" => options.prompts.push(args.value("--prompt")?),
            "--temperature" => options.temperature = args.float("--temperature")?,
            other => {
                return Err(CliError::Usage(format!(
                    "unknown argument: {other}\n\n{USAGE}"
                )));
            }
        }
    }
    if options.model.is_none() {
        return Err(CliError::Usage("--model is required".to_string()));
    }
    Ok(Some(options))
}

fn write_top_tokens(out: &mut impl Write, field: &Field, top: usize) -> std::io::Result<()> {
    write_line(out, "top_tokens_begin")?;
    write_line(
        out,
        "rank\ttoken\tobservations\tstrength\terror_ema\tprototypes",
    )?;
    for (index, summary) in field.token_summaries(top).iter().enumerate() {
        write_line(
            out,
            &format!(
                "{}\t{}\t{}\t{}\t{}\t{}",
                index + 1,
                summary.token,
                summary.observations,
                num(summary.strength),
                num(summary.error_ema),
                summary.prototypes
            ),
        )?;
    }
    write_line(out, "top_tokens_end")
}

fn write_token_links(
    out: &mut impl Write,
    field: &Field,
    token: &str,
    top: usize,
) -> std::io::Result<()> {
    write_line(out, &format!("token_links_begin token={token}"))?;
    write_line(
        out,
        "rank\ttoken\tscore\tnext_sim\tcontext_sim\ttransition_sim\tpadic_sim\tobservations",
    )?;
    let links = field.nearest_token_links(token, top);
    for (index, link) in links.iter().enumerate() {
        write_line(
            out,
            &format!(
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                index + 1,
                link.token,
                num(link.association_score),
                num(link.next_similarity),
                num(link.context_similarity),
                num(link.transition_similarity),
                num(link.padic_similarity),
                link.observations
            ),
        )?;
    }
    if links.is_empty() {
        write_line(out, "no_links")?;
    }
    write_line(out, &format!("token_links_end token={token}"))
}

pub fn run(argv: &[String]) -> Result<(), CliError> {
    let Some(options) = parse_options(argv)? else {
        return Ok(());
    };
    let model = options
        .model
        .as_deref()
        .ok_or_else(|| CliError::Usage("--model is required".to_string()))?;

    let mut field = Field::new(4096, 192, 0);
    field
        .load_model(model)
        .map_err(|error| CliError::Runtime(format!("cannot load model {model}: {error}")))?;
    if options.temperature >= 0.0 {
        field.set_generation_temperature(options.temperature);
    }

    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let writing = (|| -> std::io::Result<()> {
        write_line(&mut out, "dzeta_inspect_model_begin")?;
        write_line(&mut out, &format!("model_path={model}"))?;
        write_line(&mut out, &format!("oscillators={}", field.size()))?;
        write_line(
            &mut out,
            &format!("oscillator_limit={}", field.oscillator_limit()),
        )?;
        write_line(&mut out, &format!("dimensions={}", field.dimensions()))?;
        write_line(
            &mut out,
            &format!("observations={}", field.observation_count()),
        )?;
        write_line(
            &mut out,
            &format!("contrastive_updates={}", field.contrastive_update_count()),
        )?;
        write_line(
            &mut out,
            &format!("mean_loss={}", num(field.mean_loss())),
        )?;

        write_top_tokens(&mut out, &field, options.top)?;
        for token in &options.inspect_tokens {
            write_token_links(&mut out, &field, token, options.top)?;
        }
        for prompt in &options.prompts {
            write_line(&mut out, &format!("prompt={prompt}"))?;
            write_line(
                &mut out,
                &format!(
                    "prompt_output={}",
                    field.forward(prompt, options.tokens)
                ),
            )?;
        }
        write_line(&mut out, "dzeta_inspect_model_end")?;
        out.flush()
    })();
    writing.map_err(|error| CliError::Runtime(format!("stdout write failed: {error}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_the_reference_inspector() {
        let options = Options::default();
        assert_eq!(options.top, 20);
        assert_eq!(options.tokens, 16);
        assert!(options.temperature < 0.0, "keeps the saved temperature");
    }

    #[test]
    fn numbers_use_stream_default_precision() {
        assert_eq!(num(2.289230384679164), "2.28923");
        assert_eq!(num(0.0), "0");
    }

    #[test]
    fn repeated_flags_accumulate() {
        let argv: Vec<String> = [
            "--model",
            "m.bin",
            "--token",
            "red",
            "--token",
            "blue",
            "--prompt",
            "a",
            "--prompt",
            "b",
        ]
        .iter()
        .map(|item| (*item).to_string())
        .collect();
        let options = parse_options(&argv).expect("valid").expect("not help");
        assert_eq!(options.inspect_tokens, ["red", "blue"]);
        assert_eq!(options.prompts, ["a", "b"]);
    }
}
