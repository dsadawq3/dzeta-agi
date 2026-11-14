//! Errors. The reference throws `std::runtime_error` with a message string;
//! the port keeps the same shape so `load_model` diagnostics stay familiar.

use std::fmt;

#[derive(Debug)]
pub enum DzetaError {
    /// Filesystem / stream failure, message mirrors the C++ text.
    Io(String),
    /// Malformed model or token memory payload.
    Format(String),
    /// Well-formed but unusable (dimension mismatch, duplicate token, ...).
    Invalid(String),
}

pub type Result<T> = std::result::Result<T, DzetaError>;

impl fmt::Display for DzetaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DzetaError::Io(message) => write!(f, "{message}"),
            DzetaError::Format(message) => write!(f, "{message}"),
            DzetaError::Invalid(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for DzetaError {}

impl DzetaError {
    pub fn io(context: impl Into<String>, error: std::io::Error) -> Self {
        DzetaError::Io(format!("{}: {}", context.into(), error))
    }

    pub fn format(message: impl Into<String>) -> Self {
        DzetaError::Format(message.into())
    }

    pub fn invalid(message: impl Into<String>) -> Self {
        DzetaError::Invalid(message.into())
    }
}
