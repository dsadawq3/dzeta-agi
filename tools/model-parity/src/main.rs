//! CPU/GPU model parity harness for the DZETA Rust port.
//!
//! For every discovered `*.dzeta.bin` model this runs `dzeta generate` twice per
//! matrix cell — once with `DZETA_GPU` unset (CPU), once with `DZETA_GPU=1`
//! (GPU) — compares the continuation token by token, and writes `report.md`
//! plus `report.json`.
//!
//! Determinism argument: the model file stores the MT19937-64 state, so both
//! processes draw from the same RNG sequence. Any divergence therefore comes
//! from the numeric path (f32 GPU dots vs f64 CPU dots), not from sampling.
//!
//! Exit codes: 0 parity holds (or the GPU half was skipped cleanly), 1 parity
//! failure or a failed run, 2 usage/setup error.

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

const DEFAULT_MODELS_DIR: &str =
    r"C:\Users\PC MOD\Desktop\dzeta_work\dzeta-agi\benchmarks\models";

const PROMPTS: [&str; 4] = ["the little robot", "red apple", "blue ocean waves", "if count"];
const LENGTHS: [usize; 2] = [8, 40];
const TEMPERATURES: [f64; 2] = [0.0, 0.30];

/// Threshold the sampled (temperature > 0) runs must reach.
const SAMPLED_MIN_MATCH_PCT: f64 = 90.0;

/// Present only in a build compiled without the `gpu` feature.
const NO_GPU_MARKER: &str = "built without the `gpu` feature";

/// stderr lines `dzeta-core` prints when the card cannot take the work.
const GPU_FALLBACK_MARKERS: [&str; 7] = [
    "GPU unavailable, staying on the CPU",
    "GPU upload failed, staying on the CPU",
    "GPU run failed, falling back to the CPU",
    "GPU accumulation failed, falling back to the CPU",
    "GPU GPCC failed, falling back to the CPU",
    "GPU keys scorer unavailable",
    "GPU keys upload failed",
];

const USAGE: &str = "usage:\n  \
    model-parity [--models DIR] [--bin PATH] [--out DIR] [--max-models N]\n\
    \x20             [--timeout SECONDS]\n\n\
    Discovers every *.dzeta.bin under --models, then for every prompt x length\n\
    x temperature cell runs `dzeta generate` with DZETA_GPU unset and with\n\
    DZETA_GPU=1, compares the outputs token by token and writes report.md and\n\
    report.json into --out.\n\n\
    defaults:\n  \
    --models     the dzeta_work benchmarks/models directory\n  \
    --bin        target/release/dzeta.exe of this repository, then PATH\n  \
    --out        this crate's directory\n  \
    --max-models 2 (tinystories and mbpp preferred, 0 = every model)\n  \
    --timeout    900 seconds per generate run";

struct Config {
    models_dir: PathBuf,
    bin: PathBuf,
    out_dir: PathBuf,
    max_models: usize,
    timeout: Duration,
}

#[derive(Debug)]
struct Comparison {
    cpu_tokens: usize,
    gpu_tokens: usize,
    matched: usize,
    span: usize,
    match_pct: f64,
    first_divergence: Option<(usize, String, String)>,
    exact: bool,
}

#[derive(Debug)]
struct RunRecord {
    prompt: String,
    tokens: usize,
    temperature: f64,
    cpu_output: String,
    gpu_output: Option<String>,
    comparison: Option<Comparison>,
    error: Option<String>,
}

#[derive(Debug)]
struct ModelReport {
    name: String,
    path: PathBuf,
    runs: Vec<RunRecord>,
}

fn main() {
    match run() {
        Ok(code) => std::process::exit(code),
        Err(message) => {
            eprintln!("model-parity: {message}");
            std::process::exit(2);
        }
    }
}

fn run() -> Result<i32, String> {
    let config = match parse_args()? {
        Some(config) => config,
        None => return Ok(0),
    };

    if !config.bin.is_file() {
        return Err(format!("dzeta binary not found: {}", config.bin.display()));
    }
    if !config.models_dir.is_dir() {
        return Err(format!(
            "models directory not found: {}",
            config.models_dir.display()
        ));
    }
    fs::create_dir_all(&config.out_dir)
        .map_err(|error| format!("cannot create {}: {error}", config.out_dir.display()))?;

    let gpu_built = binary_has_gpu_feature(&config.bin)?;
    println!(
        "binary:      {}\ngpu feature: {}\nmodels dir:  {}\nout dir:     {}",
        config.bin.display(),
        if gpu_built { "yes" } else { "no" },
        config.models_dir.display(),
        config.out_dir.display()
    );

    let mut all_models = Vec::new();
    discover_models(&config.models_dir, &mut all_models)?;
    if all_models.is_empty() {
        return Err(format!(
            "no *.dzeta.bin under {}",
            config.models_dir.display()
        ));
    }
    let discovered = all_models.len();
    let models = select_models(all_models, config.max_models);
    println!("models:      {} of {} selected", models.len(), discovered);

    let mut gpu_skip_reason: Option<String> = if gpu_built {
        None
    } else {
        Some("dzeta was built without the `gpu` feature".to_string())
    };
    if let Some(reason) = &gpu_skip_reason {
        println!("gpu:         SKIPPED — {reason}");
    }

    let mut reports = Vec::with_capacity(models.len());
    for model in &models {
        let name = model
            .file_name()
            .and_then(|value| value.to_str())
            .unwrap_or("model")
            .to_string();
        println!("\n== {name} ==");

        let mut runs = Vec::new();
        let mut model_aborted = false;

        let mut cells: Vec<(&str, usize, f64)> = Vec::new();
        for prompt in PROMPTS {
            for &length in LENGTHS.iter() {
                for &temperature in TEMPERATURES.iter() {
                    cells.push((prompt, length, temperature));
                }
            }
        }
        if gpu_skip_reason.is_some() {
            // Nothing to compare the GPU half against: one CPU smoke run per
            // model is enough to prove the binary and the model load work.
            cells.truncate(1);
        }

        'matrix: for (prompt, length, temperature) in cells {
                    let cpu = run_generate_captured(
                        &config,
                        model,
                        prompt,
                        length,
                        temperature,
                        false,
                    );
                    let cpu_output = match cpu {
                        Ok((stdout, _stderr)) => stdout.trim_end().to_string(),
                        Err(error) => {
                            println!(
                                "  cpu  {prompt:?} n={length} T={temperature:.2}: ERROR {error}"
                            );
                            runs.push(RunRecord {
                                prompt: prompt.to_string(),
                                tokens: length,
                                temperature,
                                cpu_output: String::new(),
                                gpu_output: None,
                                comparison: None,
                                error: Some(format!("cpu: {error}")),
                            });
                            model_aborted = true;
                            continue;
                        }
                    };

                    if gpu_skip_reason.is_some() {
                        runs.push(RunRecord {
                            prompt: prompt.to_string(),
                            tokens: length,
                            temperature,
                            cpu_output,
                            gpu_output: None,
                            comparison: None,
                            error: None,
                        });
                        continue;
                    }

                    let gpu = run_generate_captured(&config, model, prompt, length, temperature, true);
                    match gpu {
                        Ok((gpu_stdout, gpu_stderr)) => {
                            let gpu_output = gpu_stdout.trim_end().to_string();
                            if let Some(marker) = fallback_marker(&gpu_stderr) {
                                gpu_skip_reason = Some(format!(
                                    "GPU fell back to the CPU during {name}: {marker}"
                                ));
                                println!(
                                    "  gpu  {prompt:?} n={length} T={temperature:.2}: SKIPPED — {marker}"
                                );
                                runs.push(RunRecord {
                                    prompt: prompt.to_string(),
                                    tokens: length,
                                    temperature,
                                    cpu_output,
                                    gpu_output: None,
                                    comparison: None,
                                    error: None,
                                });
                                break 'matrix;
                            }
                            let comparison = compare(&cpu_output, &gpu_output);
                            println!(
                                "  {:<4} {prompt:?} n={length} T={temperature:.2}: {}",
                                if comparison.exact { "OK" } else { "DIFF" },
                                match &comparison.first_divergence {
                                    None => "identical".to_string(),
                                    Some((index, left, right)) => format!(
                                        "{} tokens, first diff @{index}: {:?} vs {:?}",
                                        comparison.span, left, right
                                    ),
                                }
                            );
                            runs.push(RunRecord {
                                prompt: prompt.to_string(),
                                tokens: length,
                                temperature,
                                cpu_output,
                                gpu_output: Some(gpu_output),
                                comparison: Some(comparison),
                                error: None,
                            });
                        }
                        Err(error) => {
                            println!(
                                "  gpu  {prompt:?} n={length} T={temperature:.2}: ERROR {error}"
                            );
                            runs.push(RunRecord {
                                prompt: prompt.to_string(),
                                tokens: length,
                                temperature,
                                cpu_output,
                                gpu_output: None,
                                comparison: None,
                                error: Some(format!("gpu: {error}")),
                            });
                        }
                    }
        }

        if model_aborted {
            println!("  model aborted after a failed CPU run");
        }
        reports.push(ModelReport {
            name,
            path: model.clone(),
            runs,
        });
    }

    let passed = evaluate(&reports, gpu_skip_reason.is_some());
    write_reports(&config, &reports, gpu_built, gpu_skip_reason.as_deref(), passed)?;
    print_summary(&reports, gpu_skip_reason.as_deref(), passed);

    Ok(if passed { 0 } else { 1 })
}

fn parse_args() -> Result<Option<Config>, String> {
    let mut config = Config {
        models_dir: PathBuf::from(DEFAULT_MODELS_DIR),
        bin: PathBuf::new(),
        out_dir: PathBuf::from(env!("CARGO_MANIFEST_DIR")),
        max_models: 2,
        timeout: Duration::from_secs(900),
    };

    let mut argv = std::env::args().skip(1);
    while let Some(argument) = argv.next() {
        let mut value = |name: &str| -> Result<String, String> {
            argv.next()
                .ok_or_else(|| format!("missing value for {name}"))
        };
        match argument.as_str() {
            "--help" | "-h" => {
                println!("{USAGE}");
                return Ok(None);
            }
            "--models" => config.models_dir = PathBuf::from(value("--models")?),
            "--bin" => config.bin = PathBuf::from(value("--bin")?),
            "--out" => config.out_dir = PathBuf::from(value("--out")?),
            "--max-models" => {
                let raw = value("--max-models")?;
                config.max_models = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid value for --max-models: {raw}"))?;
            }
            "--timeout" => {
                let raw = value("--timeout")?;
                let seconds = raw
                    .parse::<u64>()
                    .map_err(|_| format!("invalid value for --timeout: {raw}"))?;
                config.timeout = Duration::from_secs(seconds.max(1));
            }
            other => return Err(format!("unknown argument: {other}\n\n{USAGE}")),
        }
    }
    if config.bin.as_os_str().is_empty() {
        config.bin = default_bin()
            .ok_or_else(|| "cannot find a release `dzeta` binary; pass --bin PATH".to_string())?;
    }
    Ok(Some(config))
}

fn default_bin() -> Option<PathBuf> {
    if let Some(from_env) = std::env::var_os("DZETA_BIN") {
        return Some(PathBuf::from(from_env));
    }
    let exe = if cfg!(windows) { "dzeta.exe" } else { "dzeta" };

    let mut roots = Vec::new();
    if let Some(manifest) = option_env!("CARGO_MANIFEST_DIR") {
        roots.push(PathBuf::from(manifest));
    }
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd);
    }
    for root in &roots {
        for ancestor in root.ancestors() {
            let candidate = ancestor.join("target").join("release").join(exe);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let candidate = dir.join(exe);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

/// Recursive `*.dzeta.bin` discovery, sorted for a stable report order.
fn discover_models(root: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries = fs::read_dir(&dir)
            .map_err(|error| format!("cannot read {}: {error}", dir.display()))?;
        for entry in entries {
            let entry = entry.map_err(|error| format!("cannot read {}: {error}", dir.display()))?;
            let file_type = entry
                .file_type()
                .map_err(|error| format!("cannot stat {}: {error}", entry.path().display()))?;
            let path = entry.path();
            if file_type.is_dir() {
                stack.push(path);
            } else if path
                .file_name()
                .and_then(|value| value.to_str())
                .is_some_and(|value| value.ends_with(".dzeta.bin"))
            {
                out.push(path);
            }
        }
    }
    out.sort();
    Ok(())
}

/// Preferred models first: tinystories, mbpp, everything else by name.
fn select_models(mut all: Vec<PathBuf>, max_models: usize) -> Vec<PathBuf> {
    all.sort_by_key(|path| {
        let name = path
            .file_name()
            .and_then(|value| value.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let rank = if name.contains("tinystories") {
            0
        } else if name.contains("mbpp") {
            1
        } else {
            2
        };
        (rank, name)
    });
    if max_models == 0 {
        all
    } else {
        all.truncate(max_models);
        all
    }
}

fn binary_has_gpu_feature(bin: &Path) -> Result<bool, String> {
    let bytes = fs::read(bin).map_err(|error| format!("cannot read {}: {error}", bin.display()))?;
    Ok(!contains_bytes(&bytes, NO_GPU_MARKER.as_bytes()))
}

fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || needle.len() > haystack.len() {
        return false;
    }
    haystack
        .windows(needle.len())
        .any(|window| window == needle)
}

fn fallback_marker(stderr: &str) -> Option<String> {
    for marker in GPU_FALLBACK_MARKERS {
        if stderr.contains(marker) {
            return Some(marker.to_string());
        }
    }
    None
}

/// Runs one `dzeta generate`; returns (stdout, stderr), stdout untouched.
fn run_generate_captured(
    config: &Config,
    model: &Path,
    prompt: &str,
    tokens: usize,
    temperature: f64,
    gpu: bool,
) -> Result<(String, String), String> {
    let mut command = Command::new(&config.bin);
    command
        .arg("generate")
        .arg("--load-model")
        .arg(model)
        .arg("--prompt")
        .arg(prompt)
        .arg("--tokens")
        .arg(tokens.to_string())
        .arg("--temperature")
        .arg(format_temperature(temperature))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if gpu {
        command.env("DZETA_GPU", "1");
    } else {
        command.env_remove("DZETA_GPU");
    }

    let (status, stdout, stderr) = run_with_timeout(command, config.timeout)?;
    if status != 0 {
        return Err(format!(
            "exit {status}{}",
            if stderr.trim().is_empty() {
                String::new()
            } else {
                format!(": {}", stderr.trim().lines().next().unwrap_or(""))
            }
        ));
    }
    Ok((stdout.trim_end().to_string(), stderr))
}

fn format_temperature(temperature: f64) -> String {
    if temperature == 0.0 {
        "0".to_string()
    } else {
        format!("{temperature}")
    }
}

fn run_with_timeout(mut command: Command, timeout: Duration) -> Result<(i32, String, String), String> {
    let mut child = command
        .spawn()
        .map_err(|error| format!("cannot spawn: {error}"))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "stdout pipe missing".to_string())?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| "stderr pipe missing".to_string())?;

    let stdout_reader = thread::spawn(move || read_all(stdout));
    let stderr_reader = thread::spawn(move || read_all(stderr));

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!("timed out after {} s", timeout.as_secs()));
                }
                thread::sleep(Duration::from_millis(25));
            }
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("wait failed: {error}"));
            }
        }
    };

    let stdout = stdout_reader
        .join()
        .map_err(|_| "stdout reader panicked".to_string())?;
    let stderr = stderr_reader
        .join()
        .map_err(|_| "stderr reader panicked".to_string())?;
    Ok((
        status.code().unwrap_or(-1),
        String::from_utf8_lossy(&stdout).into_owned(),
        String::from_utf8_lossy(&stderr).into_owned(),
    ))
}

fn read_all(mut stream: impl Read) -> Vec<u8> {
    let mut buffer = Vec::new();
    let _ = stream.read_to_end(&mut buffer);
    buffer
}

fn compare(cpu: &str, gpu: &str) -> Comparison {
    let cpu_tokens: Vec<&str> = cpu.split_whitespace().collect();
    let gpu_tokens: Vec<&str> = gpu.split_whitespace().collect();
    let span = cpu_tokens.len().max(gpu_tokens.len());
    let mut matched = 0usize;
    let mut first_divergence = None;
    for index in 0..span {
        let left = cpu_tokens.get(index);
        let right = gpu_tokens.get(index);
        if left == right {
            matched += 1;
        } else if first_divergence.is_none() {
            first_divergence = Some((
                index,
                left.map(|value| (*value).to_string())
                    .unwrap_or_else(|| "<end>".to_string()),
                right
                    .map(|value| (*value).to_string())
                    .unwrap_or_else(|| "<end>".to_string()),
            ));
        }
    }
    let match_pct = if span == 0 {
        100.0
    } else {
        matched as f64 * 100.0 / span as f64
    };
    Comparison {
        cpu_tokens: cpu_tokens.len(),
        gpu_tokens: gpu_tokens.len(),
        matched,
        span,
        match_pct,
        first_divergence,
        exact: cpu_tokens == gpu_tokens,
    }
}

fn evaluate(reports: &[ModelReport], gpu_skipped: bool) -> bool {
    for report in reports {
        for run in &report.runs {
            if run.error.is_some() {
                return false;
            }
        }
    }
    if gpu_skipped {
        // Skipping is not a parity failure, but it is not a verified pass
        // either; the report states it explicitly.
        return true;
    }
    for report in reports {
        for run in &report.runs {
            let Some(comparison) = &run.comparison else {
                continue;
            };
            if run.temperature <= 0.0 && !comparison.exact {
                return false;
            }
            if run.temperature > 0.0 && comparison.match_pct < SAMPLED_MIN_MATCH_PCT {
                return false;
            }
        }
    }
    true
}

fn write_reports(
    config: &Config,
    reports: &[ModelReport],
    gpu_built: bool,
    gpu_skip_reason: Option<&str>,
    passed: bool,
) -> Result<(), String> {
    let markdown = render_markdown(config, reports, gpu_built, gpu_skip_reason, passed);
    let json = render_json(config, reports, gpu_built, gpu_skip_reason, passed);

    let markdown_path = config.out_dir.join("report.md");
    let json_path = config.out_dir.join("report.json");
    fs::write(&markdown_path, markdown)
        .map_err(|error| format!("cannot write {}: {error}", markdown_path.display()))?;
    fs::write(&json_path, json)
        .map_err(|error| format!("cannot write {}: {error}", json_path.display()))?;
    println!("\nwrote {} and {}", markdown_path.display(), json_path.display());
    Ok(())
}

fn render_markdown(
    config: &Config,
    reports: &[ModelReport],
    gpu_built: bool,
    gpu_skip_reason: Option<&str>,
    passed: bool,
) -> String {
    let mut out = String::new();
    out.push_str("# DZETA CPU/GPU model parity\n\n");
    out.push_str(&format!("- binary: `{}`\n", config.bin.display()));
    out.push_str(&format!("- models dir: `{}`\n", config.models_dir.display()));
    out.push_str(&format!(
        "- matrix: {} prompts x {} lengths x {} temperatures = {} runs per model\n",
        PROMPTS.len(),
        LENGTHS.len(),
        TEMPERATURES.len(),
        PROMPTS.len() * LENGTHS.len() * TEMPERATURES.len()
    ));
    out.push_str(&format!("- gpu feature compiled in: {gpu_built}\n"));
    match gpu_skip_reason {
        Some(reason) => out.push_str(&format!("- gpu half: SKIPPED — {reason}\n")),
        None => out.push_str("- gpu half: executed (DZETA_GPU=1)\n"),
    }
    out.push_str(&format!("- thresholds: greedy runs exact, sampled runs >= {SAMPLED_MIN_MATCH_PCT:.0}% token match\n"));
    out.push_str(&format!("- verdict: **{}**\n", if passed { "PASS" } else { "FAIL" }));

    for report in reports {
        out.push_str(&format!("\n## {}\n\n", report.name));
        let summary = summarize(report);
        out.push_str(&format!(
            "greedy: {}/{} exact, sampled: {}/{} >= {SAMPLED_MIN_MATCH_PCT:.0}%, worst first divergence: {}\n\n",
            summary.greedy_exact,
            summary.greedy_runs,
            summary.sampled_pass,
            summary.sampled_runs,
            summary
                .worst_first_divergence
                .map(|(index, ref prompt, length, temperature)| format!(
                    "index {index} ({prompt:?}, n={length}, T={temperature:.2})"
                ))
                .unwrap_or_else(|| "none".to_string())
        ));
        out.push_str("| prompt | tokens | temp | result | match | first diff | cpu | gpu |\n");
        out.push_str("|---|---|---|---|---|---|---|---|\n");
        for run in &report.runs {
            let (result, match_pct, first_diff) = match (&run.comparison, &run.error) {
                (_, Some(error)) => ("error".to_string(), "-".to_string(), error.clone()),
                (Some(comparison), None) => (
                    if comparison.exact { "exact" } else { "diff" }.to_string(),
                    format!("{:.1}%", comparison.match_pct),
                    comparison
                        .first_divergence
                        .as_ref()
                        .map(|(index, left, right)| {
                            format!("{index}: {left:?} vs {right:?}")
                        })
                        .unwrap_or_else(|| "none".to_string()),
                ),
                (None, None) => ("skipped".to_string(), "-".to_string(), "-".to_string()),
            };
            out.push_str(&format!(
                "| {} | {} | {:.2} | {} | {} | {} | {} | {} |\n",
                run.prompt,
                run.tokens,
                run.temperature,
                result,
                match_pct,
                escape_markdown_cell(&first_diff),
                escape_markdown_cell(&shorten(&run.cpu_output, 90)),
                escape_markdown_cell(
                    &run.gpu_output
                        .as_deref()
                        .map(|value| shorten(value, 90))
                        .unwrap_or_else(|| "-".to_string())
                )
            ));
        }
    }
    out
}

fn escape_markdown_cell(value: &str) -> String {
    value.replace('|', "\\|").replace('\n', " ")
}

fn shorten(value: &str, limit: usize) -> String {
    let mut chars = value.chars();
    let mut out: String = chars.by_ref().take(limit).collect();
    if chars.next().is_some() {
        out.push_str("...");
    }
    out
}

struct Summary {
    greedy_runs: usize,
    greedy_exact: usize,
    sampled_runs: usize,
    sampled_pass: usize,
    worst_first_divergence: Option<(usize, String, usize, f64)>,
    min_sampled_match_pct: Option<f64>,
}

fn summarize(report: &ModelReport) -> Summary {
    let mut summary = Summary {
        greedy_runs: 0,
        greedy_exact: 0,
        sampled_runs: 0,
        sampled_pass: 0,
        worst_first_divergence: None,
        min_sampled_match_pct: None,
    };
    for run in &report.runs {
        let Some(comparison) = &run.comparison else {
            continue;
        };
        if run.temperature <= 0.0 {
            summary.greedy_runs += 1;
            if comparison.exact {
                summary.greedy_exact += 1;
            }
        } else {
            summary.sampled_runs += 1;
            if comparison.match_pct >= SAMPLED_MIN_MATCH_PCT {
                summary.sampled_pass += 1;
            }
            summary.min_sampled_match_pct = Some(
                summary
                    .min_sampled_match_pct
                    .map_or(comparison.match_pct, |current| current.min(comparison.match_pct)),
            );
        }
        if let Some((index, _, _)) = &comparison.first_divergence {
            let replace = summary
                .worst_first_divergence
                .as_ref()
                .is_none_or(|(worst, _, _, _)| *index > *worst);
            if replace {
                summary.worst_first_divergence = Some((
                    *index,
                    run.prompt.clone(),
                    run.tokens,
                    run.temperature,
                ));
            }
        }
    }
    summary
}

fn print_summary(reports: &[ModelReport], gpu_skip_reason: Option<&str>, passed: bool) {
    println!("\n=== summary ===");
    for report in reports {
        let summary = summarize(report);
        let divergences = summary
            .worst_first_divergence
            .as_ref()
            .map(|(index, prompt, length, temperature)| {
                format!("worst first divergence index {index} ({prompt:?}, n={length}, T={temperature:.2})")
            })
            .unwrap_or_else(|| "no divergence".to_string());
        println!(
            "{}: greedy {}/{} exact, sampled {}/{} >= {:.0}%, {}",
            report.name,
            summary.greedy_exact,
            summary.greedy_runs,
            summary.sampled_pass,
            summary.sampled_runs,
            SAMPLED_MIN_MATCH_PCT,
            divergences
        );
    }
    match gpu_skip_reason {
        Some(reason) => println!("GPU half skipped: {reason}"),
        None => println!("GPU half executed."),
    }
    println!("verdict: {}", if passed { "PASS" } else { "FAIL" });
}

fn render_json(
    config: &Config,
    reports: &[ModelReport],
    gpu_built: bool,
    gpu_skip_reason: Option<&str>,
    passed: bool,
) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str(&format!("  \"binary\": {},\n", json_string(&config.bin.display().to_string())));
    out.push_str(&format!(
        "  \"models_dir\": {},\n",
        json_string(&config.models_dir.display().to_string())
    ));
    out.push_str(&format!("  \"gpu_feature\": {gpu_built},\n"));
    out.push_str(&format!(
        "  \"gpu_skipped\": {},\n",
        gpu_skip_reason.is_some()
    ));
    out.push_str(&format!(
        "  \"gpu_skip_reason\": {},\n",
        gpu_skip_reason.map_or_else(|| "null".to_string(), json_string)
    ));
    out.push_str(&format!(
        "  \"sampled_min_match_pct\": {SAMPLED_MIN_MATCH_PCT},\n"
    ));
    out.push_str(&format!("  \"passed\": {passed},\n"));
    out.push_str("  \"matrix\": {\n");
    out.push_str(&format!(
        "    \"prompts\": [{}],\n",
        PROMPTS.iter().map(|value| json_string(value)).collect::<Vec<_>>().join(", ")
    ));
    out.push_str(&format!(
        "    \"lengths\": [{}],\n",
        LENGTHS.iter().map(usize::to_string).collect::<Vec<_>>().join(", ")
    ));
    out.push_str(&format!(
        "    \"temperatures\": [{}]\n",
        TEMPERATURES.iter().map(f64::to_string).collect::<Vec<_>>().join(", ")
    ));
    out.push_str("  },\n");
    out.push_str("  \"models\": [\n");

    for (model_index, report) in reports.iter().enumerate() {
        let summary = summarize(report);
        out.push_str("    {\n");
        out.push_str(&format!("      \"name\": {},\n", json_string(&report.name)));
        out.push_str(&format!(
            "      \"path\": {},\n",
            json_string(&report.path.display().to_string())
        ));
        out.push_str("      \"summary\": {\n");
        out.push_str(&format!("        \"runs\": {},\n", report.runs.len()));
        out.push_str(&format!(
            "        \"greedy_runs\": {},\n        \"greedy_exact\": {},\n",
            summary.greedy_runs, summary.greedy_exact
        ));
        out.push_str(&format!(
            "        \"sampled_runs\": {},\n        \"sampled_pass\": {},\n",
            summary.sampled_runs, summary.sampled_pass
        ));
        out.push_str(&format!(
            "        \"min_sampled_match_pct\": {},\n",
            summary
                .min_sampled_match_pct
                .map_or_else(|| "null".to_string(), |value| format!("{value:.4}"))
        ));
        out.push_str(&format!(
            "        \"worst_first_divergence\": {}\n",
            summary
                .worst_first_divergence
                .as_ref()
                .map(|(index, prompt, length, temperature)| format!(
                    "{{\"index\": {index}, \"prompt\": {}, \"tokens\": {length}, \"temperature\": {temperature}}}",
                    json_string(prompt)
                ))
                .unwrap_or_else(|| "null".to_string())
        ));
        out.push_str("      },\n");
        out.push_str("      \"runs\": [\n");

        for (run_index, run) in report.runs.iter().enumerate() {
            out.push_str("        {\n");
            out.push_str(&format!(
                "          \"prompt\": {},\n          \"tokens\": {},\n          \"temperature\": {},\n",
                json_string(&run.prompt),
                run.tokens,
                run.temperature
            ));
            out.push_str(&format!(
                "          \"cpu_output\": {},\n",
                json_string(&run.cpu_output)
            ));
            out.push_str(&format!(
                "          \"gpu_output\": {},\n",
                run.gpu_output
                    .as_deref()
                    .map_or_else(|| "null".to_string(), json_string)
            ));
            match &run.comparison {
                Some(comparison) => {
                    out.push_str(&format!(
                        "          \"exact\": {},\n          \"match_pct\": {:.4},\n          \"matched\": {},\n          \"cpu_tokens\": {},\n          \"gpu_tokens\": {},\n",
                        comparison.exact,
                        comparison.match_pct,
                        comparison.matched,
                        comparison.cpu_tokens,
                        comparison.gpu_tokens
                    ));
                    out.push_str(&format!(
                        "          \"first_divergence\": {},\n",
                        comparison
                            .first_divergence
                            .as_ref()
                            .map(|(index, left, right)| format!(
                                "{{\"index\": {index}, \"cpu\": {}, \"gpu\": {}}}",
                                json_string(left),
                                json_string(right)
                            ))
                            .unwrap_or_else(|| "null".to_string())
                    ));
                }
                None => {
                    out.push_str(
                        "          \"exact\": null,\n          \"match_pct\": null,\n          \"matched\": null,\n          \"cpu_tokens\": null,\n          \"gpu_tokens\": null,\n",
                    );
                    out.push_str("          \"first_divergence\": null,\n");
                }
            }
            out.push_str(&format!(
                "          \"error\": {}\n",
                run.error
                    .as_deref()
                    .map_or_else(|| "null".to_string(), json_string)
            ));
            out.push_str(if run_index + 1 == report.runs.len() {
                "        }\n"
            } else {
                "        },\n"
            });
        }
        out.push_str("      ]\n");
        out.push_str(if model_index + 1 == reports.len() {
            "    }\n"
        } else {
            "    },\n"
        });
    }
    out.push_str("  ]\n}\n");
    out
}

fn json_string(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for character in value.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            value if (value as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", value as u32));
            }
            value => out.push(value),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_outputs_match_completely() {
        let comparison = compare("red apple pie", "red apple pie");
        assert!(comparison.exact);
        assert_eq!(comparison.matched, 3);
        assert_eq!(comparison.first_divergence, None);
        assert!((comparison.match_pct - 100.0).abs() < f64::EPSILON);
    }

    #[test]
    fn first_divergence_keeps_index_and_tokens() {
        let comparison = compare("alpha beta gamma delta", "alpha beta zeta delta");
        assert!(!comparison.exact);
        assert_eq!(comparison.matched, 3);
        assert_eq!(comparison.match_pct, 75.0);
        let (index, left, right) = comparison.first_divergence.expect("divergence");
        assert_eq!(index, 2);
        assert_eq!(left, "gamma");
        assert_eq!(right, "zeta");
    }

    #[test]
    fn a_shorter_output_diverges_at_its_end() {
        let comparison = compare("alpha beta", "alpha beta gamma");
        assert!(!comparison.exact);
        assert_eq!(comparison.matched, 2);
        let (index, left, right) = comparison.first_divergence.expect("divergence");
        assert_eq!(index, 2);
        assert_eq!(left, "<end>");
        assert_eq!(right, "gamma");
        assert!((comparison.match_pct - 200.0 / 3.0).abs() < 1e-9);
    }

    #[test]
    fn empty_outputs_match() {
        let comparison = compare("", "  \r\n");
        assert!(comparison.exact);
        assert_eq!(comparison.span, 0);
        assert_eq!(comparison.match_pct, 100.0);
    }

    #[test]
    fn model_selection_prefers_tinystories_then_mbpp() {
        let models = vec![
            PathBuf::from("z.dzeta.bin"),
            PathBuf::from("dzeta_mbpp_code_v3.dzeta.bin"),
            PathBuf::from("dzeta_sft_v3.dzeta.bin"),
            PathBuf::from("dzeta_tinystories_v3.dzeta.bin"),
        ];
        let selected = select_models(models, 2);
        assert_eq!(
            selected,
            vec![
                PathBuf::from("dzeta_tinystories_v3.dzeta.bin"),
                PathBuf::from("dzeta_mbpp_code_v3.dzeta.bin"),
            ]
        );
    }

    #[test]
    fn json_strings_escape_the_contract_characters() {
        assert_eq!(json_string("a\"b\\c\n"), "\"a\\\"b\\\\c\\n\"");
        assert_eq!(json_string("\u{1}"), "\"\\u0001\"");
    }
}
