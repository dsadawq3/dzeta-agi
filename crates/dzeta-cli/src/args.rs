//! Tiny hand-rolled argument parser shared by every subcommand.
//!
//! No clap: the flag surface mirrors the C++ helpers (`dzeta_train_smoke`,
//! `dzeta_inspect_model`) one-for-one, so a cursor over the raw `argv` is
//! enough and keeps every message under our control.

use std::fmt;

/// Everything the CLI can fail with, mapped to the exit codes the harness
/// expects: 1 for usage/runtime problems, 2 for a parity-dump forward failure.
#[derive(Debug)]
pub enum CliError {
    Usage(String),
    Runtime(String),
    /// The reference dumper exits 2 when `forward()` throws; the Rust core's
    /// `forward` is infallible, so this stays reserved for that contract.
    #[allow(dead_code)]
    Forward(String),
}

impl CliError {
    pub fn exit_code(&self) -> u8 {
        match self {
            CliError::Usage(_) | CliError::Runtime(_) => 1,
            CliError::Forward(_) => 2,
        }
    }
}

impl fmt::Display for CliError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CliError::Usage(message)
            | CliError::Runtime(message)
            | CliError::Forward(message) => formatter.write_str(message),
        }
    }
}

/// Cursor over the arguments that follow the subcommand name.
pub struct Args {
    argv: Vec<String>,
    index: usize,
}

impl Args {
    pub fn new(argv: &[String]) -> Self {
        Args {
            argv: argv.to_vec(),
            index: 0,
        }
    }

    /// Next raw argument, advancing the cursor.
    pub fn next_arg(&mut self) -> Option<String> {
        let value = self.argv.get(self.index)?.clone();
        self.index += 1;
        Some(value)
    }

    /// Value that must follow `name`.
    pub fn value(&mut self, name: &str) -> Result<String, CliError> {
        match self.next_arg() {
            Some(value) => Ok(value),
            None => Err(CliError::Usage(format!("missing value for {name}"))),
        }
    }

    /// `--name VALUE` parsed as `usize`.
    pub fn size(&mut self, name: &str) -> Result<usize, CliError> {
        let raw = self.value(name)?;
        parse_size(name, &raw)
    }

    /// `--name VALUE` parsed as `u64`.
    pub fn u64(&mut self, name: &str) -> Result<u64, CliError> {
        let raw = self.value(name)?;
        parse_u64(name, &raw)
    }

    /// `--name VALUE` parsed as `f64`.
    pub fn float(&mut self, name: &str) -> Result<f64, CliError> {
        let raw = self.value(name)?;
        parse_float(name, &raw)
    }
}

pub fn parse_size(name: &str, raw: &str) -> Result<usize, CliError> {
    raw.parse::<usize>()
        .map_err(|_| CliError::Usage(format!("invalid value for {name}: {raw}")))
}

pub fn parse_u64(name: &str, raw: &str) -> Result<u64, CliError> {
    raw.parse::<u64>()
        .map_err(|_| CliError::Usage(format!("invalid value for {name}: {raw}")))
}

pub fn parse_float(name: &str, raw: &str) -> Result<f64, CliError> {
    let value: f64 = raw
        .parse()
        .map_err(|_| CliError::Usage(format!("invalid value for {name}: {raw}")))?;
    if value.is_nan() {
        return Err(CliError::Usage(format!("invalid value for {name}: {raw}")));
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn argv(items: &[&str]) -> Vec<String> {
        items.iter().map(|item| (*item).to_string()).collect()
    }

    #[test]
    fn values_advance_the_cursor() {
        let mut args = Args::new(&argv(&["--corpus", "a.txt", "--seconds", "3"]));
        assert_eq!(args.next_arg().as_deref(), Some("--corpus"));
        assert_eq!(args.value("--corpus").expect("value"), "a.txt");
        assert_eq!(args.next_arg().as_deref(), Some("--seconds"));
        assert_eq!(args.size("--seconds").expect("size"), 3);
        assert_eq!(args.next_arg(), None);
    }

    #[test]
    fn missing_value_is_a_usage_error() {
        let mut args = Args::new(&argv(&["--corpus"]));
        assert_eq!(args.next_arg().as_deref(), Some("--corpus"));
        match args.value("--corpus") {
            Err(CliError::Usage(message)) => assert_eq!(message, "missing value for --corpus"),
            other => panic!("unexpected result: {other:?}"),
        }
    }

    #[test]
    fn malformed_numbers_are_usage_errors() {
        assert!(parse_size("--tokens", "8x").is_err());
        assert!(parse_size("--tokens", "-1").is_err());
        assert!(parse_float("--temperature", "warm").is_err());
        assert!(parse_float("--temperature", "nan").is_err());
        assert_eq!(parse_float("--temperature", "0.5").expect("float"), 0.5);
        assert_eq!(parse_u64("--seed", "18446744073709551615").expect("u64"), u64::MAX);
    }

    #[test]
    fn exit_codes_follow_the_contract() {
        assert_eq!(CliError::Usage(String::new()).exit_code(), 1);
        assert_eq!(CliError::Runtime(String::new()).exit_code(), 1);
        assert_eq!(CliError::Forward(String::new()).exit_code(), 2);
    }
}
