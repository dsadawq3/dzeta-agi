//! `dzeta generate` — continue one prompt or a whole file of them from a
//! saved model, loading the model once.
//!
//! Single-prompt output is the historical one-liner; `--prompts FILE` keeps
//! the field hot and streams one line per prompt, `--json` switches both modes
//! to one JSON object per line. `--list-models DIR` reads only the header of
//! every `*.dzeta.bin` in a directory.

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use dzeta_core::Field;

use crate::args::{Args, CliError};
use crate::output::write_line;
use crate::prompts;

/// Same default the reference inspect tool uses for one prompt block.
const DEFAULT_TOKENS: usize = 16;

/// The format marker in front of every saved model, mirrored from the core.
const MODEL_MAGIC: &str = "DZETA_OSC_FIELD";
const MODEL_VERSION_COMPACT: u32 = 3;
/// Enough for the header plus the MT19937-64 state string (~6.5 KB).
const HEADER_PROBE_BYTES: usize = 64 * 1024;

const USAGE: &str = "usage:\n  \
                     dzeta generate --load-model PATH --prompt TEXT [--tokens N] [--temperature X]\n\
                     \x20               [--threads N] [--json]\n  \
                     dzeta generate --load-model PATH --prompts FILE [--tokens N] [--temperature X]\n\
                     \x20               [--threads N] [--json]\n  \
                     dzeta generate --list-models DIR\n\n\
                     --prompts reads one prompt per line (UTF-8; blank lines and lines\n\
                     starting with # are skipped), loads the model once and prints one\n\
                     result per prompt as <index>\\t<prompt>\\t<continuation>.\n\
                     --json prints one JSON object per line instead.\n\
                     --list-models prints path, size, oscillator count and dimensions\n\
                     for every *.dzeta.bin in DIR, reading only the header.";

struct Options {
    model: Option<String>,
    prompt: Option<String>,
    prompt_file: Option<String>,
    tokens: usize,
    temperature: Option<f64>,
    threads: Option<usize>,
    json: bool,
    list_models: Option<String>,
}

fn parse_options(argv: &[String]) -> Result<Option<Options>, CliError> {
    let mut args = Args::new(argv);
    let mut options = Options {
        model: None,
        prompt: None,
        prompt_file: None,
        tokens: DEFAULT_TOKENS,
        temperature: None,
        threads: None,
        json: false,
        list_models: None,
    };
    while let Some(argument) = args.next_arg() {
        match argument.as_str() {
            "--help" | "-h" => {
                println!("{USAGE}");
                return Ok(None);
            }
            "--load-model" => options.model = Some(args.value("--load-model")?),
            "--prompt" => options.prompt = Some(args.value("--prompt")?),
            "--prompts" => options.prompt_file = Some(args.value("--prompts")?),
            "--tokens" => options.tokens = args.size("--tokens")?,
            "--temperature" => options.temperature = Some(args.float("--temperature")?),
            "--threads" => options.threads = Some(args.size("--threads")?),
            "--json" => options.json = true,
            "--list-models" => options.list_models = Some(args.value("--list-models")?),
            other => {
                return Err(CliError::Usage(format!(
                    "unknown argument: {other}\n\n{USAGE}"
                )));
            }
        }
    }

    if options.list_models.is_some() {
        if options.model.is_some()
            || options.prompt.is_some()
            || options.prompt_file.is_some()
            || options.temperature.is_some()
            || options.threads.is_some()
        {
            return Err(CliError::Usage(
                "--list-models cannot be combined with generation flags".to_string(),
            ));
        }
        return Ok(Some(options));
    }
    if options.model.is_none() {
        return Err(CliError::Usage("--load-model is required".to_string()));
    }
    match (&options.prompt, &options.prompt_file) {
        (Some(_), Some(_)) => Err(CliError::Usage(
            "use either --prompt or --prompts, not both".to_string(),
        )),
        (None, None) => Err(CliError::Usage(
            "--prompt or --prompts is required".to_string(),
        )),
        _ => Ok(Some(options)),
    }
}

pub fn run(argv: &[String]) -> Result<(), CliError> {
    let Some(options) = parse_options(argv)? else {
        return Ok(());
    };
    if let Some(directory) = options.list_models.as_deref() {
        return list_models(directory);
    }
    let model = options
        .model
        .as_deref()
        .ok_or_else(|| CliError::Usage("--load-model is required".to_string()))?;

    let total_start = Instant::now();
    let mut field = Field::new(4096, 192, 0);
    let load_start = Instant::now();
    field
        .load_model(model)
        .map_err(|error| CliError::Runtime(format!("cannot load model {model}: {error}")))?;
    let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;
    if let Some(temperature) = options.temperature {
        field.set_generation_temperature(temperature);
    }
    if let Some(threads) = options.threads {
        field.set_thread_count(threads);
    }

    if let Some(prompt) = options.prompt.as_deref() {
        return generate_one(&mut field, prompt, &options);
    }
    let path = options
        .prompt_file
        .as_deref()
        .ok_or_else(|| CliError::Usage("--prompt or --prompts is required".to_string()))?;
    generate_batch(&mut field, path, &options, total_start, load_ms)
}

fn generate_one(field: &mut Field, prompt: &str, options: &Options) -> Result<(), CliError> {
    let start = Instant::now();
    let produced = field.forward(prompt, options.tokens);
    let ms = start.elapsed().as_secs_f64() * 1000.0;

    let line = if options.json {
        json_object(0, prompt, produced.trim_end(), ms)
    } else {
        produced.trim_end().to_string()
    };
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    write_line(&mut out, &line)
        .and_then(|()| out.flush())
        .map_err(|error| CliError::Runtime(format!("stdout write failed: {error}")))
}

fn generate_batch(
    field: &mut Field,
    path: &str,
    options: &Options,
    total_start: Instant,
    load_ms: f64,
) -> Result<(), CliError> {
    let prompt_list = prompts::read(path)?;
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let mut timings = Vec::with_capacity(prompt_list.len());

    for (index, prompt) in prompt_list.iter().enumerate() {
        let start = Instant::now();
        let produced = field.forward(prompt, options.tokens);
        let ms = start.elapsed().as_secs_f64() * 1000.0;
        timings.push(ms);

        let line = if options.json {
            json_object(index, prompt, produced.trim_end(), ms)
        } else {
            format!(
                "{}\t{}\t{}",
                index,
                prompt,
                one_line(produced.trim_end())
            )
        };
        write_line(&mut out, &line)
            .map_err(|error| CliError::Runtime(format!("stdout write failed: {error}")))?;
    }
    out.flush()
        .map_err(|error| CliError::Runtime(format!("stdout write failed: {error}")))?;
    drop(out);

    if !options.json {
        let total_ms = total_start.elapsed().as_secs_f64() * 1000.0;
        let stderr = std::io::stderr();
        let mut err = stderr.lock();
        for (index, ms) in timings.iter().enumerate() {
            let _ = write_line(&mut err, &format!("batch: prompt={index} ms={ms:.3}"));
        }
        let _ = write_line(
            &mut err,
            &format!(
                "batch: prompts={} total_ms={total_ms:.3} load_ms={load_ms:.3}",
                prompt_list.len()
            ),
        );
        let _ = err.flush();
    }
    Ok(())
}

// ---- JSON --------------------------------------------------------------

fn json_object(index: usize, prompt: &str, output: &str, ms: f64) -> String {
    format!(
        "{{\"index\":{index},\"prompt\":\"{}\",\"output\":\"{}\",\"ms\":{ms:.3}}}",
        json_escape(prompt),
        json_escape(output)
    )
}

fn json_escape(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for character in value.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            control if (control as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", control as u32));
            }
            other => out.push(other),
        }
    }
    out
}

/// Flattens line breaks so one prompt stays on one tab-separated line.
fn one_line(value: &str) -> String {
    value.replace('\r', " ").replace('\n', " ")
}

// ---- model listing -----------------------------------------------------

fn list_models(directory: &str) -> Result<(), CliError> {
    let entries = fs::read_dir(directory).map_err(|error| {
        CliError::Runtime(format!("cannot read directory {directory}: {error}"))
    })?;
    let mut models: Vec<PathBuf> = Vec::new();
    for entry in entries {
        let path = entry
            .map_err(|error| {
                CliError::Runtime(format!("cannot read directory {directory}: {error}"))
            })?
            .path();
        let is_model = path
            .file_name()
            .and_then(|name| name.to_str())
            .map_or(false, |name| name.ends_with(".dzeta.bin"));
        if is_model && path.is_file() {
            models.push(path);
        }
    }
    models.sort();

    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    for path in &models {
        match model_summary(path) {
            Ok((size, oscillators, dimensions)) => {
                write_line(
                    &mut out,
                    &format!(
                        "{}\t{}\t{}\t{}",
                        path.display(),
                        size,
                        oscillators,
                        dimensions
                    ),
                )
                .map_err(|error| CliError::Runtime(format!("stdout write failed: {error}")))?;
            }
            Err(message) => eprintln!("dzeta: {message}"),
        }
    }
    out.flush()
        .map_err(|error| CliError::Runtime(format!("stdout write failed: {error}")))
}

fn model_summary(path: &Path) -> Result<(u64, u64, u64), String> {
    let size = fs::metadata(path)
        .map_err(|error| format!("cannot stat {}: {error}", path.display()))?
        .len();
    let mut file =
        fs::File::open(path).map_err(|error| format!("cannot open {}: {error}", path.display()))?;
    let mut probe = vec![0u8; HEADER_PROBE_BYTES];
    let read = file
        .read(&mut probe)
        .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    probe.truncate(read);
    let (oscillators, dimensions) = parse_header(&probe)
        .map_err(|error| format!("cannot read header of {}: {error}", path.display()))?;
    Ok((size, oscillators as u64, dimensions as u64))
}

/// Reads the fixed header prefix: magic, version, four counts, nine reals,
/// seven counts, one real, the RNG state string and the oscillator count.
fn parse_header(bytes: &[u8]) -> Result<(usize, usize), String> {
    let mut offset = 0usize;
    let magic_len = pod_u64(bytes, offset).ok_or("truncated model header")? as usize;
    offset += 8;
    let magic = bytes
        .get(offset..offset + magic_len)
        .ok_or("truncated model header")?;
    if magic != MODEL_MAGIC.as_bytes() {
        return Err("not a dzeta oscillator model".to_string());
    }
    offset += magic_len;
    let version = pod_u32(bytes, offset).ok_or("truncated model header")?;
    offset += 4;
    if version == 0 || version > MODEL_VERSION_COMPACT {
        return Err(format!("unsupported model version {version}"));
    }
    if version == MODEL_VERSION_COMPACT {
        match bytes.get(offset) {
            Some(1) => offset += 1,
            _ => return Err("unsupported quantization scheme".to_string()),
        }
    }
    let _max_oscillators = pod_u64(bytes, offset).ok_or("truncated model header")?;
    let dimensions = pod_u64(bytes, offset + 8).ok_or("truncated model header")?;
    offset += 4 * 8; // max_osc, dim, thread_count, parallel_min_dimensions

    let real_width = detect_real_width(bytes, offset);
    offset += 9 * real_width + 7 * 8 + real_width; // knobs, counts, loss_ema
    let rng_len = pod_u64(bytes, offset).ok_or("truncated model header")? as usize;
    offset += 8 + rng_len;
    let oscillators = pod_u64(bytes, offset).ok_or("truncated model header")?;
    Ok((oscillators as usize, dimensions as usize))
}

/// Header probe copied from the core: an 8-byte decode of a 16-byte payload
/// lands outside every knob range, and the trailing counts stop being sane.
fn detect_real_width(bytes: &[u8], offset: usize) -> usize {
    const KNOBS: usize = 9;
    const COUNTS: usize = 4;
    if offset + (KNOBS + COUNTS) * 8 > bytes.len() {
        return 16;
    }
    let mut knobs = [0.0f64; KNOBS];
    for (index, slot) in knobs.iter_mut().enumerate() {
        let start = offset + index * 8;
        *slot = f64::from_le_bytes(bytes[start..start + 8].try_into().expect("8 bytes"));
    }
    let counts_start = offset + KNOBS * 8;
    let counts_sane = (0..COUNTS).all(|index| {
        let start = counts_start + index * 8;
        let value =
            u64::from_le_bytes(bytes[start..start + 8].try_into().expect("8 bytes"));
        (1..=10_000_000).contains(&value)
    });
    let knobs_sane = knobs.iter().all(|value| value.is_finite())
        && (1.0e-4..=1.0).contains(&knobs[0])
        && (0.0..=2.0).contains(&knobs[1])
        && (0.0..=1.0).contains(&knobs[5]);
    if counts_sane && knobs_sane {
        8
    } else {
        16
    }
}

fn pod_u64(bytes: &[u8], offset: usize) -> Option<u64> {
    let end = offset.checked_add(8)?;
    let slice = bytes.get(offset..end)?;
    Some(u64::from_le_bytes(slice.try_into().ok()?))
}

fn pod_u32(bytes: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let slice = bytes.get(offset..end)?;
    Some(u32::from_le_bytes(slice.try_into().ok()?))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(items: &[&str]) -> Result<Option<Options>, CliError> {
        let argv: Vec<String> = items.iter().map(|item| (*item).to_string()).collect();
        parse_options(&argv)
    }

    #[test]
    fn missing_flags_are_usage_errors() {
        assert!(matches!(parse(&[]), Err(CliError::Usage(_))));
        assert!(matches!(
            parse(&["--load-model", "m.bin"]),
            Err(CliError::Usage(_))
        ));
        assert!(matches!(parse(&["--prompt", "hi"]), Err(CliError::Usage(_))));
        assert!(matches!(
            parse(&["--load-model", "m.bin", "--prompt", "hi", "--bogus"]),
            Err(CliError::Usage(_))
        ));
        assert!(matches!(
            parse(&["--load-model", "m.bin", "--prompt", "a", "--prompts", "p.txt"]),
            Err(CliError::Usage(_))
        ));
        assert!(matches!(
            parse(&["--list-models", "models", "--load-model", "m.bin"]),
            Err(CliError::Usage(_))
        ));
    }

    #[test]
    fn batch_flags_parse() {
        let options = parse(&[
            "--load-model",
            "m.bin",
            "--prompts",
            "p.txt",
            "--tokens",
            "4",
            "--temperature",
            "0.3",
            "--threads",
            "8",
            "--json",
        ])
        .expect("valid")
        .expect("not help");
        assert_eq!(options.tokens, 4);
        assert_eq!(options.temperature, Some(0.3));
        assert_eq!(options.threads, Some(8));
        assert!(options.json);
        assert_eq!(options.prompt_file.as_deref(), Some("p.txt"));
    }

    #[test]
    fn json_escapes_quotes_controls_and_backslashes() {
        assert_eq!(json_escape("a\"b\\c\nd\te"), "a\\\"b\\\\c\\nd\\te");
        assert_eq!(json_escape("\u{1}"), "\\u0001");
        assert_eq!(
            json_object(3, "red", "apple pie", 12.3456),
            "{\"index\":3,\"prompt\":\"red\",\"output\":\"apple pie\",\"ms\":12.346}"
        );
    }

    #[test]
    fn batch_lines_stay_on_one_line() {
        assert_eq!(one_line("a\r\nb\nc"), "a  b c");
    }

    #[test]
    fn header_parser_reads_counts_from_both_real_widths() {
        for real_width in [8usize, 16] {
            let mut bytes = Vec::new();
            bytes.extend_from_slice(&(MODEL_MAGIC.len() as u64).to_le_bytes());
            bytes.extend_from_slice(MODEL_MAGIC.as_bytes());
            bytes.extend_from_slice(&3u32.to_le_bytes());
            bytes.push(1);
            for count in [4096u64, 192, 20, 2048] {
                bytes.extend_from_slice(&count.to_le_bytes());
            }
            for knob in [0.01f64, 0.3, 0.5, 0.2, 0.5, 0.0, 0.0, 0.05, 0.0] {
                let mut slot = vec![0u8; real_width];
                slot[..8].copy_from_slice(&knob.to_le_bytes());
                bytes.extend_from_slice(&slot);
            }
            for count in [4u64, 4, 8, 512, 1000, 10, 10] {
                bytes.extend_from_slice(&count.to_le_bytes());
            }
            bytes.extend_from_slice(&vec![0u8; real_width]); // loss_ema
            let rng = b"1 2 3";
            bytes.extend_from_slice(&(rng.len() as u64).to_le_bytes());
            bytes.extend_from_slice(rng);
            bytes.extend_from_slice(&4305u64.to_le_bytes());

            assert_eq!(parse_header(&bytes).expect("header"), (4305, 192));
        }
    }
}
