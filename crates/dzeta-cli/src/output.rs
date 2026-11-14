//! Platform line endings for stdout.
//!
//! The C++ tools write through a text-mode stream, so Windows gets CRLF. The
//! port follows the same convention: that way a `dump.exe` capture and a
//! `dzeta inspect` capture of the same model diff byte for byte, not just line
//! by line.

use std::io::{self, Write};

#[cfg(windows)]
pub const NEWLINE: &str = "\r\n";
#[cfg(not(windows))]
pub const NEWLINE: &str = "\n";

/// `text` followed by the platform newline.
pub fn with_newline(text: &str) -> String {
    let mut line = String::with_capacity(text.len() + NEWLINE.len());
    line.push_str(text);
    line.push_str(NEWLINE);
    line
}

/// Writes one line in the platform convention.
pub fn write_line(out: &mut impl Write, text: &str) -> io::Result<()> {
    out.write_all(text.as_bytes())?;
    out.write_all(NEWLINE.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn newline_matches_the_cpp_text_mode() {
        assert_eq!(NEWLINE.len(), if cfg!(windows) { 2 } else { 1 });
        assert_eq!(with_newline("x"), format!("x{NEWLINE}"));
    }

    #[test]
    fn write_line_appends_exactly_one_terminator() {
        let mut buffer: Vec<u8> = Vec::new();
        write_line(&mut buffer, "rank\ttoken").expect("write");
        assert_eq!(String::from_utf8(buffer).expect("utf8"), format!("rank\ttoken{NEWLINE}"));
    }
}
