//! `dzeta generate` — continue a prompt from a saved model.

use std::io::Write;

use dzeta_core::Field;

use crate::args::{Args, CliError};
use crate::output::write_line;

/// Same default the reference inspect tool uses for one prompt block.
const DEFAULT_TOKENS: usize = 16;

const USAGE: &str = "usage:\n  \
                     dzeta generate --load-model PATH --prompt TEXT [--tokens N] [--temperature X]\n\n\
                     Loads the model, optionally overrides the saved generation\n\
                     temperature, and prints the continuation on one line.";

struct Options {
    model: Option<String>,
    prompt: Option<String>,
    tokens: usize,
    temperature: Option<f64>,
}

fn parse_options(argv: &[String]) -> Result<Option<Options>, CliError> {
    let mut args = Args::new(argv);
    let mut options = Options {
        model: None,
        prompt: None,
        tokens: DEFAULT_TOKENS,
        temperature: None,
    };
    while let Some(argument) = args.next_arg() {
        match argument.as_str() {
            "--help" | "-h" => {
                println!("{USAGE}");
                return Ok(None);
            }
            "--load-model" => options.model = Some(args.value("--load-model")?),
            "--prompt" => options.prompt = Some(args.value("--prompt")?),
            "--tokens" => options.tokens = args.size("--tokens")?,
            "--temperature" => options.temperature = Some(args.float("--temperature")?),
            other => {
                return Err(CliError::Usage(format!(
                    "unknown argument: {other}\n\n{USAGE}"
                )));
            }
        }
    }
    if options.model.is_none() {
        return Err(CliError::Usage("--load-model is required".to_string()));
    }
    if options.prompt.is_none() {
        return Err(CliError::Usage("--prompt is required".to_string()));
    }
    Ok(Some(options))
}

pub fn run(argv: &[String]) -> Result<(), CliError> {
    let Some(options) = parse_options(argv)? else {
        return Ok(());
    };
    let model = options
        .model
        .as_deref()
        .ok_or_else(|| CliError::Usage("--load-model is required".to_string()))?;
    let prompt = options
        .prompt
        .as_deref()
        .ok_or_else(|| CliError::Usage("--prompt is required".to_string()))?;

    let mut field = Field::new(4096, 192, 0);
    field
        .load_model(model)
        .map_err(|error| CliError::Runtime(format!("cannot load model {model}: {error}")))?;
    if let Some(temperature) = options.temperature {
        field.set_generation_temperature(temperature);
    }

    let produced = field.forward(prompt, options.tokens);
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    write_line(&mut out, produced.trim_end())
        .and_then(|()| out.flush())
        .map_err(|error| CliError::Runtime(format!("stdout write failed: {error}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_flags_are_usage_errors() {
        let parse = |items: &[&str]| {
            let argv: Vec<String> = items.iter().map(|item| (*item).to_string()).collect();
            parse_options(&argv)
        };
        assert!(matches!(parse(&[]), Err(CliError::Usage(_))));
        assert!(matches!(
            parse(&["--load-model", "m.bin"]),
            Err(CliError::Usage(_))
        ));
        assert!(matches!(
            parse(&["--prompt", "hi"]),
            Err(CliError::Usage(_))
        ));
        assert!(matches!(
            parse(&["--load-model", "m.bin", "--prompt", "hi", "--bogus"]),
            Err(CliError::Usage(_))
        ));
        let options = parse(&["--load-model", "m.bin", "--prompt", "hi", "--tokens", "4"])
            .expect("valid")
            .expect("not help");
        assert_eq!(options.tokens, 4);
        assert_eq!(options.temperature, None);
    }
}
