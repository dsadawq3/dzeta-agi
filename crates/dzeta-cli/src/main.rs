//! `dzeta` command line: train, generate, inspect, parity-dump.
//!
//! The subcommands mirror the C++ helpers (`dzeta_train_smoke`,
//! `dzeta_inspect_model`, `tools/parity/dump.cpp`) with the same flags and the
//! same output shapes so existing scripts keep working.
//!
//! Exit codes: 0 success, 1 usage or runtime error, 2 parity forward failure.

mod args;
mod bench;
mod fmt;
mod generate;
mod inspect;
mod output;
mod parity;
mod prompts;
mod train;

use std::process::ExitCode;

use args::CliError;

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn help_text() -> String {
    format!(
        "dzeta {VERSION} — train, generate and inspect DZETA oscillator fields\n\
         \n\
         usage:\n  \
         dzeta <command> [options]\n\
         \n\
         commands:\n  \
         parity-dump   emit the deterministic dump compared against dump.exe\n  \
         train         stream a corpus into a field and save the model\n  \
         generate      continue a prompt or a prompt file from a saved model\n  \
         inspect       print model stats, top tokens, links and prompt outputs\n  \
         bench         time forward() per token on a saved model\n\
         \n\
         global:\n  \
         dzeta --version\n  \
         dzeta --help\n  \
         dzeta <command> --help\n\
         \n\
         exit codes: 0 success, 1 usage or runtime error, 2 parity forward failure"
    )
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    match dispatch(&argv) {
        Ok(code) => code,
        Err(error) => {
            eprintln!("dzeta: {error}");
            ExitCode::from(error.exit_code())
        }
    }
}

fn dispatch(argv: &[String]) -> Result<ExitCode, CliError> {
    let Some(command) = argv.first().map(String::as_str) else {
        return Err(CliError::Usage(format!("no command given\n\n{}", help_text())));
    };
    let rest = &argv[1..];
    match command {
        "parity-dump" => parity::run(rest).map(|()| ExitCode::SUCCESS),
        "train" => train::run(rest).map(|()| ExitCode::SUCCESS),
        "generate" => generate::run(rest).map(|()| ExitCode::SUCCESS),
        "inspect" => inspect::run(rest).map(|()| ExitCode::SUCCESS),
        "bench" => bench::run(rest).map(|()| ExitCode::SUCCESS),
        "--version" | "-V" => {
            println!("dzeta {VERSION}");
            Ok(ExitCode::SUCCESS)
        }
        "--help" | "-h" | "help" => {
            println!("{}", help_text());
            Ok(ExitCode::SUCCESS)
        }
        other => Err(CliError::Usage(format!(
            "unknown command: {other}\n\n{}",
            help_text()
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn help_and_version_succeed() {
        for command in ["--help", "-h", "help"] {
            let argv = vec![command.to_string()];
            assert!(matches!(dispatch(&argv), Ok(ExitCode::SUCCESS)));
        }
        let argv = vec!["--version".to_string()];
        assert!(matches!(dispatch(&argv), Ok(ExitCode::SUCCESS)));
    }

    #[test]
    fn unknown_or_missing_command_is_a_usage_error() {
        let argv = vec!["nope".to_string()];
        match dispatch(&argv) {
            Err(CliError::Usage(message)) => assert!(message.starts_with("unknown command: nope")),
            other => panic!("unexpected: {:?}", other.map(|_| ())),
        }
        match dispatch(&[]) {
            Err(CliError::Usage(message)) => assert!(message.starts_with("no command given")),
            other => panic!("unexpected: {:?}", other.map(|_| ())),
        }
    }
}
