//! Prompt files shared by `generate --prompts` and `bench --prompts`.
//!
//! One prompt per line, UTF-8. Blank lines and lines whose first non-space
//! character is `#` are skipped, so a file can carry comments and still be
//! diffed against a plain list.

use std::fs;

use crate::args::CliError;

/// Reads `path` into the ordered prompt list, rejecting an empty result.
pub fn read(path: &str) -> Result<Vec<String>, CliError> {
    let text = fs::read_to_string(path)
        .map_err(|error| CliError::Runtime(format!("cannot read prompts file {path}: {error}")))?;
    // A UTF-8 BOM would otherwise glue itself to the first prompt.
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);

    let mut prompts = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() || line.trim_start().starts_with('#') {
            continue;
        }
        prompts.push(line.trim_end().to_string());
    }
    if prompts.is_empty() {
        return Err(CliError::Usage(format!(
            "prompts file has no prompts: {path}"
        )));
    }
    Ok(prompts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_temp(name: &str, body: &[u8]) -> String {
        let path = std::env::temp_dir().join(name);
        let mut file = fs::File::create(&path).expect("create");
        file.write_all(body).expect("write");
        path.to_string_lossy().into_owned()
    }

    #[test]
    fn skips_blanks_and_comments_and_keeps_order() {
        let path = write_temp(
            "dzeta_prompts_ok.txt",
            b"# header\r\nred apple\r\n\r\n  # indented comment\r\nblue moon  \r\n",
        );
        let prompts = read(&path).expect("prompts");
        assert_eq!(prompts, ["red apple", "blue moon"]);
        let _ = fs::remove_file(path);
    }

    #[test]
    fn strips_a_utf8_bom() {
        let path = write_temp("dzeta_prompts_bom.txt", b"\xef\xbb\xbfred apple\n");
        assert_eq!(read(&path).expect("prompts"), ["red apple"]);
        let _ = fs::remove_file(path);
    }

    #[test]
    fn empty_or_missing_files_are_errors() {
        let path = write_temp("dzeta_prompts_empty.txt", b"# only comments\n\n");
        assert!(matches!(read(&path), Err(CliError::Usage(_))));
        let _ = fs::remove_file(path);
        assert!(matches!(
            read("dzeta_prompts_does_not_exist_9f3a.txt"),
            Err(CliError::Runtime(_))
        ));
    }
}
