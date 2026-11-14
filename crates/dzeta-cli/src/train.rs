//! `dzeta train` — stream a corpus into a field and persist the model.
//!
//! Flags and their defaults mirror `benchmarks/train_smoke.cpp` so existing
//! scripts translate by dropping the extra `_smoke`. The corpus is read once
//! (the reference does the same: `--shuffle-lines` needs the whole set), then
//! consumed line by line under a wall-clock or line budget.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use dzeta_core::Mt19937_64;
use dzeta_core::Field;
use dzeta_core::code_memory::tokenize_code;
use dzeta_core::rng::entropy_seed;

use crate::args::{Args, CliError};
use crate::fmt::g;
use crate::output::{with_newline, write_line};

/// Shortest corpus line the reference accepts.
const MIN_LINE_CHARS: usize = 24;

struct Options {
    corpus: Option<String>,
    oscillators: usize,
    dimensions: usize,
    seconds: usize,
    max_lines: usize,
    target_lines: usize,
    max_line_chars: usize,
    progress_seconds: usize,
    autosave_seconds: usize,
    tokens: usize,
    seed: u64,
    temperature: f64,
    learning_rate: f64,
    update_probability: f64,
    update_noise: f64,
    random_init_scale: f64,
    dimension_interference: f64,
    dimension_interference_set: bool,
    threads: usize,
    parallel_min_dimensions: usize,
    shuffle_lines: bool,
    save_compact: bool,
    save_model: Option<String>,
    load_model: Option<String>,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            corpus: None,
            oscillators: 65_536,
            dimensions: 192,
            seconds: 60,
            max_lines: 0,
            target_lines: 0,
            max_line_chars: 512,
            progress_seconds: 30,
            autosave_seconds: 0,
            tokens: 12,
            seed: 0,
            temperature: 0.08,
            learning_rate: 0.32,
            update_probability: 1.0,
            update_noise: 0.0,
            random_init_scale: 0.0,
            dimension_interference: 0.0,
            dimension_interference_set: false,
            threads: 0,
            parallel_min_dimensions: 2048,
            shuffle_lines: false,
            save_compact: false,
            save_model: None,
            load_model: None,
        }
    }
}

fn usage_text() -> &'static str {
    "usage:\n  \
     dzeta train --corpus PATH [--seconds N] [--oscillators N] [--dimensions N]\n\
     \x20             [--max-lines N] [--target-lines N] [--max-line-chars N]\n\
     \x20             [--progress-seconds N] [--tokens N] [--seed N]\n\
     \x20             [--temperature X] [--learning-rate X]\n\
     \x20             [--update-probability X] [--update-noise X]\n\
     \x20             [--random-init-scale X] [--dim-interference X]\n\
     \x20             [--threads N] [--parallel-min-dim N] [--shuffle-lines]\n\
     \x20             [--save-model PATH] [--load-model PATH]\n\
     \x20             [--autosave-seconds N] [--save-compact] [--help]\n\n\
     Stops on the --seconds budget or after --target-lines lines, whichever\n\
     comes first; --tokens is the generation length used by --save sessions and\n\
     is recorded here only for parity with the reference tool."
}

fn parse_options(argv: &[String]) -> Result<Option<Options>, CliError> {
    let mut args = Args::new(argv);
    let mut options = Options::default();
    while let Some(argument) = args.next_arg() {
        match argument.as_str() {
            "--help" | "-h" => {
                println!("{}", usage_text());
                return Ok(None);
            }
            "--corpus" => options.corpus = Some(args.value("--corpus")?),
            "--seconds" => options.seconds = args.size("--seconds")?,
            "--oscillators" => options.oscillators = args.size("--oscillators")?,
            "--dimensions" => options.dimensions = args.size("--dimensions")?,
            "--max-lines" => options.max_lines = args.size("--max-lines")?,
            "--target-lines" => options.target_lines = args.size("--target-lines")?,
            "--max-line-chars" => options.max_line_chars = args.size("--max-line-chars")?,
            "--progress-seconds" => options.progress_seconds = args.size("--progress-seconds")?,
            "--autosave-seconds" => options.autosave_seconds = args.size("--autosave-seconds")?,
            "--tokens" => options.tokens = args.size("--tokens")?,
            "--seed" => options.seed = args.u64("--seed")?,
            "--temperature" => options.temperature = args.float("--temperature")?,
            "--learning-rate" => options.learning_rate = args.float("--learning-rate")?,
            "--update-probability" => {
                options.update_probability = args.float("--update-probability")?
            }
            "--update-noise" => options.update_noise = args.float("--update-noise")?,
            "--random-init-scale" => {
                options.random_init_scale = args.float("--random-init-scale")?
            }
            "--dim-interference" => {
                options.dimension_interference = args.float("--dim-interference")?;
                options.dimension_interference_set = true;
            }
            "--threads" => options.threads = args.size("--threads")?,
            "--parallel-min-dim" => {
                options.parallel_min_dimensions = args.size("--parallel-min-dim")?
            }
            "--shuffle-lines" => options.shuffle_lines = true,
            "--save-compact" => options.save_compact = true,
            "--save-model" => options.save_model = Some(args.value("--save-model")?),
            "--load-model" => options.load_model = Some(args.value("--load-model")?),
            other => {
                return Err(CliError::Usage(format!(
                    "unknown argument: {other}\n\n{}",
                    usage_text()
                )));
            }
        }
    }

    if options.corpus.is_none() {
        return Err(CliError::Usage("--corpus is required".to_string()));
    }
    if options.seconds == 0 && options.target_lines == 0 {
        return Err(CliError::Usage(
            "--seconds 0 requires --target-lines N".to_string(),
        ));
    }
    Ok(Some(options))
}

/// Reads the corpus the way the reference does: byte-oriented lines, `\r`
/// stripped, short lines dropped, long lines cut at `max_line_chars`.
fn read_corpus(path: &str, options: &Options) -> Result<Vec<String>, CliError> {
    let bytes = fs::read(path)
        .map_err(|error| CliError::Runtime(format!("cannot read corpus: {path}: {error}")))?;
    let text = String::from_utf8_lossy(&bytes).into_owned();

    let mut lines: Vec<String> = Vec::new();
    for raw in text.split('\n') {
        if options.max_lines != 0 && lines.len() >= options.max_lines {
            break;
        }
        let line = raw.strip_suffix('\r').unwrap_or(raw);
        if line.len() < MIN_LINE_CHARS {
            continue;
        }
        lines.push(truncate_chars(line, options.max_line_chars));
    }

    if lines.is_empty() {
        return Err(CliError::Runtime(
            "corpus did not contain usable lines".to_string(),
        ));
    }
    Ok(lines)
}

/// Byte-length cut that never splits a UTF-8 code point (the reference cuts
/// raw bytes; ASCII corpora behave identically).
fn truncate_chars(line: &str, max_chars: usize) -> String {
    if max_chars == 0 || line.len() <= max_chars {
        return line.to_string();
    }
    let mut end = max_chars;
    while end > 0 && !line.is_char_boundary(end) {
        end -= 1;
    }
    line[..end].to_string()
}

/// Saves through a `.tmp` sibling then renames, so an interrupted autosave
/// never leaves a half-written model behind.
fn save_atomically(field: &Field, path: &str, compact: bool) -> Result<(), CliError> {
    let target = Path::new(path);
    if let Some(parent) = target.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|error| {
                CliError::Runtime(format!(
                    "cannot create model directory {}: {error}",
                    parent.display()
                ))
            })?;
        }
    }
    let mut temporary = PathBuf::from(path);
    let file_name = temporary
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "model.bin".to_string());
    temporary.set_file_name(format!("{file_name}.tmp"));

    let temporary_text = temporary.to_string_lossy().into_owned();
    field
        .save_model(&temporary_text, compact)
        .map_err(|error| CliError::Runtime(format!("cannot save model {path}: {error}")))?;
    // Windows `rename` refuses to replace an existing target.
    if let Err(error) = fs::remove_file(target) {
        if error.kind() != std::io::ErrorKind::NotFound {
            return Err(CliError::Runtime(format!(
                "cannot replace model {path}: {error}"
            )));
        }
    }
    fs::rename(&temporary, target).map_err(|error| {
        let _ = fs::remove_file(&temporary);
        CliError::Runtime(format!("cannot rename model into place: {path}: {error}"))
    })
}

/// Fisher-Yates with the crate's MT19937-64, so `--shuffle-lines` is
/// reproducible from `--seed` without pulling in a dependency.
fn shuffle_lines(lines: &mut [String], rng: &mut Mt19937_64) {
    if lines.len() < 2 {
        return;
    }
    for index in (1..lines.len()).rev() {
        let bound = (index + 1) as u64;
        let pick = (rng.next_u64() % bound) as usize;
        lines.swap(index, pick);
    }
}

pub fn run(argv: &[String]) -> Result<(), CliError> {
    let Some(options) = parse_options(argv)? else {
        return Ok(());
    };
    let corpus_path = options
        .corpus
        .clone()
        .ok_or_else(|| CliError::Usage("--corpus is required".to_string()))?;
    let lines = read_corpus(&corpus_path, &options)?;

    let mut field = Field::new(options.oscillators, options.dimensions, options.seed);
    if let Some(load_path) = &options.load_model {
        field
            .load_model(load_path)
            .map_err(|error| CliError::Runtime(format!("cannot load model {load_path}: {error}")))?;
    }
    // Knobs after the load: the reference lets flags override saved values.
    field.set_generation_temperature(options.temperature);
    field.set_learning_rate(options.learning_rate);
    field.set_update_probability(options.update_probability);
    field.set_update_noise(options.update_noise);
    field.set_random_init_scale(options.random_init_scale);
    if options.dimension_interference_set || options.load_model.is_none() {
        field.set_dimension_interference(options.dimension_interference);
    }
    field.set_thread_count(options.threads);
    field.set_parallel_min_dimensions(options.parallel_min_dimensions);

    let mut shuffle_rng = Mt19937_64::new(if options.seed == 0 {
        entropy_seed()
    } else {
        options.seed
    });

    let mut lines = lines;
    {
        let stdout = std::io::stdout();
        let mut out = stdout.lock();
        write_banner(&mut out, &options, &corpus_path, lines.len(), &field)
            .map_err(|error| CliError::Runtime(format!("stdout write failed: {error}")))?;
    }

    let started = Instant::now();
    let deadline = started + Duration::from_secs(options.seconds as u64);
    let time_limited = options.seconds != 0;
    let mut next_progress = started + Duration::from_secs(options.progress_seconds as u64);
    let mut next_autosave = started + Duration::from_secs(options.autosave_seconds as u64);

    let mut lines_seen: usize = 0;
    let mut tokens_seen: usize = 0;
    let mut epochs: usize = 0;

    while (!time_limited || Instant::now() < deadline)
        && (options.target_lines == 0 || lines_seen < options.target_lines)
    {
        if options.shuffle_lines {
            shuffle_lines(&mut lines, &mut shuffle_rng);
        }
        for line in &lines {
            if (time_limited && Instant::now() >= deadline)
                || (options.target_lines != 0 && lines_seen >= options.target_lines)
            {
                break;
            }
            field.learn(line);
            lines_seen += 1;
            tokens_seen += tokenize_code(line, 0).len();

            let now = Instant::now();
            if options.progress_seconds != 0 && now >= next_progress {
                let elapsed_ms = now.duration_since(started).as_millis() as u64;
                let elapsed_seconds = (elapsed_ms.max(1) as f64) / 1000.0;
                eprintln!(
                    "progress elapsed_ms={elapsed_ms} lines_seen={lines_seen} observations={} \
                     contrastive_updates={} mean_loss={} tokens_per_second={}",
                    field.observation_count(),
                    field.contrastive_update_count(),
                    g(field.mean_loss(), 10),
                    g(tokens_seen as f64 / elapsed_seconds, 10)
                );
                next_progress = now + Duration::from_secs(options.progress_seconds as u64);
            }
            if options.autosave_seconds != 0 && now >= next_autosave {
                if let Some(save_path) = &options.save_model {
                    save_atomically(&field, save_path, options.save_compact)?;
                    eprintln!(
                        "autosave_model={save_path} elapsed_ms={}",
                        now.duration_since(started).as_millis()
                    );
                    next_autosave = Instant::now() + Duration::from_secs(options.autosave_seconds as u64);
                }
            }
        }
        epochs += 1;
    }

    let finished = Instant::now();
    let elapsed_ms = finished.duration_since(started).as_millis() as u64;
    let elapsed_seconds = (elapsed_ms.max(1) as f64) / 1000.0;

    let mut report = String::new();
    for line in [
        format!("elapsed_ms={elapsed_ms}"),
        format!("epochs_completed={epochs}"),
        format!("lines_seen={lines_seen}"),
        format!("lines_per_second={}", g(lines_seen as f64 / elapsed_seconds, 10)),
        format!("tokens_per_second={}", g(tokens_seen as f64 / elapsed_seconds, 10)),
        format!("oscillators={}", field.size()),
        format!("observations={}", field.observation_count()),
        format!("contrastive_updates={}", field.contrastive_update_count()),
        format!("mean_loss={}", g(field.mean_loss(), 10)),
    ] {
        report.push_str(&with_newline(&line));
    }

    if let Some(save_path) = &options.save_model {
        save_atomically(&field, save_path, options.save_compact)?;
    }

    {
        use std::io::Write;
        let mut stdout = std::io::stdout().lock();
        let saved_line = match &options.save_model {
            Some(save_path) => format!("model_saved={save_path}\n"),
            None => String::new(),
        };
        stdout
            .write_all(report.as_bytes())
            .and_then(|()| stdout.write_all(saved_line.as_bytes()))
            .and_then(|()| stdout.flush())
            .map_err(|error| CliError::Runtime(format!("stdout write failed: {error}")))?;
    }
    Ok(())
}

fn write_banner(
    out: &mut impl std::io::Write,
    options: &Options,
    corpus_path: &str,
    corpus_lines: usize,
    field: &Field,
) -> std::io::Result<()> {
    write_line(out, "dzeta_train_begin")?;
    write_line(out, &format!("corpus_path={corpus_path}"))?;
    write_line(out, &format!("corpus_lines={corpus_lines}"))?;
    write_line(out, &format!("oscillators_limit={}", options.oscillators))?;
    write_line(out, &format!("dimensions={}", options.dimensions))?;
    write_line(out, &format!("seconds_budget={}", options.seconds))?;
    write_line(out, &format!("target_lines={}", options.target_lines))?;
    write_line(out, &format!("progress_seconds={}", options.progress_seconds))?;
    write_line(out, &format!("autosave_seconds={}", options.autosave_seconds))?;
    write_line(out, &format!("tokens_per_prompt={}", options.tokens))?;
    write_line(
        out,
        &format!(
            "seed={}{}",
            options.seed,
            if options.seed == 0 { " (entropy)" } else { "" }
        ),
    )?;
    write_line(
        out,
        &format!("generation_temperature={}", g(options.temperature, 10)),
    )?;
    write_line(
        out,
        &format!("learning_rate={}", g(options.learning_rate, 10)),
    )?;
    write_line(
        out,
        &format!("update_probability={}", g(options.update_probability, 10)),
    )?;
    write_line(out, &format!("update_noise={}", g(options.update_noise, 10)))?;
    write_line(
        out,
        &format!("random_init_scale={}", g(options.random_init_scale, 10)),
    )?;
    write_line(
        out,
        &format!("dim_interference={}", g(field.dimension_interference(), 10)),
    )?;
    write_line(out, &format!("shuffle_lines={}", options.shuffle_lines))?;
    if let Some(load_path) = &options.load_model {
        write_line(out, &format!("load_model_path={load_path}"))?;
    }
    if let Some(save_path) = &options.save_model {
        write_line(out, &format!("save_model_path={save_path}"))?;
    }
    write_line(out, &format!("threads={}", field.thread_count()))?;
    write_line(
        out,
        &format!(
            "parallel_min_dimensions={}",
            options.parallel_min_dimensions
        ),
    )?;
    write_line(
        out,
        &format!("observations_initial={}", field.observation_count()),
    )?;
    write_line(
        out,
        &format!(
            "contrastive_updates_initial={}",
            field.contrastive_update_count()
        ),
    )?;
    write_line(
        out,
        &format!("mean_loss_initial={}", g(field.mean_loss(), 10)),
    )?;
    out.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncation_keeps_utf8_intact() {
        assert_eq!(truncate_chars("abcdef", 0), "abcdef");
        assert_eq!(truncate_chars("abcdef", 3), "abc");
        assert_eq!(truncate_chars("привет", 4), "пр");
    }

    #[test]
    fn shuffle_is_seed_reproducible() {
        let mut left: Vec<String> = (0..64).map(|index| index.to_string()).collect();
        let mut right = left.clone();
        shuffle_lines(&mut left, &mut Mt19937_64::new(99));
        shuffle_lines(&mut right, &mut Mt19937_64::new(99));
        assert_eq!(left, right);
        let mut numbers: Vec<usize> = left.iter().map(|value| value.parse().expect("index")).collect();
        numbers.sort_unstable();
        assert_eq!(numbers, (0..64).collect::<Vec<usize>>(), "shuffle must preserve the multiset");
    }

    #[test]
    fn options_defaults_match_the_reference() {
        let options = Options::default();
        assert_eq!(options.oscillators, 65_536);
        assert_eq!(options.dimensions, 192);
        assert_eq!(options.seconds, 60);
        assert_eq!(options.max_line_chars, 512);
        assert_eq!(options.progress_seconds, 30);
        assert_eq!(options.parallel_min_dimensions, 2048);
        assert_eq!(options.temperature, 0.08);
        assert!(!options.dimension_interference_set);
    }

    #[test]
    fn seconds_zero_needs_target_lines() {
        let argv: Vec<String> = ["--corpus", "x.txt", "--seconds", "0"]
            .iter()
            .map(|item| (*item).to_string())
            .collect();
        match parse_options(&argv) {
            Err(CliError::Usage(message)) => {
                assert_eq!(message, "--seconds 0 requires --target-lines N")
            }
            other => panic!("unexpected result: {:?}", other.map(|option| option.is_some())),
        }
    }
}
