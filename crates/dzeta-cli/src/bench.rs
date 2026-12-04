//! `dzeta bench` — load a saved model and time `forward()` per token.
//!
//! Same model, same prompt, same knobs as `tools/bench/bench.cpp`, so the two
//! builds can be compared directly:
//!   dzeta bench --load-model m.bin --prompt "the little robot" --tokens 32

use std::time::Instant;

use dzeta_core::Field;

use crate::args::{Args, CliError};

const USAGE: &str = "usage:\n  \
                     dzeta bench --load-model PATH [--prompt TEXT] [--tokens N]\n\
                     \x20            [--temperature X] [--threads N] [--repeat N]\n\
                     \x20            [--parallel-min-dim N] [--prompts FILE]\n\n\
                     Loads the model, then times full forward() calls (all requested\n\
                     tokens) and prints milliseconds per token for every run plus the\n\
                     median. With --prompts FILE the model is loaded once and one\n\
                     ms/token line is printed per prompt. Output is plain ASCII so it\n\
                     can be diffed against the C++ reference bench.";

const DEFAULT_PROMPT: &str = "the little robot";
const DEFAULT_TOKENS: usize = 32;

struct Options {
    model: String,
    prompt: String,
    prompt_file: Option<String>,
    tokens: usize,
    temperature: Option<f64>,
    threads: Option<usize>,
    parallel_min_dimensions: Option<usize>,
    interference: Option<f64>,
    repeat: usize,
}

fn parse_options(argv: &[String]) -> Result<Option<Options>, CliError> {
    let mut args = Args::new(argv);
    let mut model = None;
    let mut prompt = DEFAULT_PROMPT.to_string();
    let mut prompt_file = None;
    let mut prompt_given = false;
    let mut tokens = DEFAULT_TOKENS;
    let mut temperature = None;
    let mut threads = None;
    let mut parallel_min_dimensions = None;
    let mut interference = None;
    let mut repeat = 3usize;

    while let Some(argument) = args.next_arg() {
        match argument.as_str() {
            "--help" | "-h" => {
                println!("{USAGE}");
                return Ok(None);
            }
            "--load-model" | "--model" => model = Some(args.value(&argument)?),
            "--prompt" => {
                prompt = args.value("--prompt")?;
                prompt_given = true;
            }
            "--prompts" => prompt_file = Some(args.value("--prompts")?),
            "--tokens" => tokens = args.size("--tokens")?,
            "--temperature" => temperature = Some(args.float("--temperature")?),
            "--threads" => threads = Some(args.size("--threads")?),
            "--parallel-min-dim" => parallel_min_dimensions = Some(args.size("--parallel-min-dim")?),
            "--dim-interference" => interference = Some(args.float("--dim-interference")?),
            "--repeat" => repeat = args.size("--repeat")?.max(1),
            other => {
                return Err(CliError::Usage(format!(
                    "unknown argument: {other}\n\n{USAGE}"
                )));
            }
        }
    }

    let Some(model) = model else {
        return Err(CliError::Usage("--load-model is required".to_string()));
    };
    if prompt_given && prompt_file.is_some() {
        return Err(CliError::Usage(
            "use either --prompt or --prompts, not both".to_string(),
        ));
    }
    Ok(Some(Options {
        model,
        prompt,
        prompt_file,
        tokens,
        temperature,
        threads,
        parallel_min_dimensions,
        interference,
        repeat,
    }))
}

pub fn run(argv: &[String]) -> Result<(), CliError> {
    let Some(options) = parse_options(argv)? else {
        return Ok(());
    };

    let mut field = Field::new(128, 16, 1);
    let load_start = Instant::now();
    field
        .load_model(&options.model)
        .map_err(|error| CliError::Runtime(error.to_string()))?;
    let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;

    if let Some(threads) = options.threads {
        field.set_thread_count(threads);
    }
    if let Some(dimensions) = options.parallel_min_dimensions {
        field.set_parallel_min_dimensions(dimensions);
    }
    if let Some(temperature) = options.temperature {
        field.set_generation_temperature(temperature);
    }
    if let Some(interference) = options.interference {
        field.set_dimension_interference(interference);
    }

    if let Some(path) = options.prompt_file.as_deref() {
        return run_prompt_set(&mut field, &options, path, load_ms);
    }

    // One untimed call so allocator growth and CPU frequency ramp do not land
    // in the measured runs.
    let _ = field.forward(&options.prompt, options.tokens);

    let mut per_run = Vec::with_capacity(options.repeat);
    let mut last_output = String::new();
    for _ in 0..options.repeat {
        let start = Instant::now();
        last_output = field.forward(&options.prompt, options.tokens);
        let seconds = start.elapsed().as_secs_f64();
        per_run.push(seconds);
    }

    let mut sorted = per_run.clone();
    sorted.sort_by(|left, right| left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal));
    let median = sorted[sorted.len() / 2];

    write_header(&field, &options.model, options.tokens, load_ms);
    for (index, seconds) in per_run.iter().enumerate() {
        let ms = seconds * 1000.0;
        let per_token = if options.tokens == 0 {
            0.0
        } else {
            ms / options.tokens as f64
        };
        println!(
            "run={} total_ms={ms:.3} ms_per_token={per_token:.3}",
            index + 1
        );
    }
    let median_ms = median * 1000.0;
    let median_per_token = if options.tokens == 0 {
        0.0
    } else {
        median_ms / options.tokens as f64
    };
    println!("median_ms={median_ms:.3}");
    println!("median_ms_per_token={median_per_token:.3}");
    println!("output_chars={}", last_output.len());
    println!("dzeta_bench_end");
    Ok(())
}

/// Header fields shared by the single-prompt and `--prompts` runs.
fn write_header(field: &Field, model: &str, tokens: usize, load_ms: f64) {
    println!("dzeta_bench_begin");
    println!("model={}", model.replace('\\', "/"));
    println!("oscillators={}", field.size());
    println!("dimensions={}", field.dimensions());
    println!("threads={}", field.thread_count());
    println!("tokens={tokens}");
    println!("temperature={}", field.generation_temperature());
    println!("load_ms={load_ms:.3}");
}

/// `--prompts`: one measured forward per prompt, model loaded once.
fn run_prompt_set(
    field: &mut Field,
    options: &Options,
    path: &str,
    load_ms: f64,
) -> Result<(), CliError> {
    let prompts = crate::prompts::read(path)?;
    write_header(field, &options.model, options.tokens, load_ms);
    println!("prompts={}", prompts.len());

    // Same ramp warm-up as the single-prompt path, not part of the numbers.
    let _ = field.forward(&prompts[0], options.tokens);

    let mut per_token = Vec::with_capacity(prompts.len());
    for (index, prompt) in prompts.iter().enumerate() {
        let start = Instant::now();
        let output = field.forward(prompt, options.tokens);
        let ms = start.elapsed().as_secs_f64() * 1000.0;
        let token_ms = if options.tokens == 0 {
            0.0
        } else {
            ms / options.tokens as f64
        };
        per_token.push(token_ms);
        println!(
            "prompt={} total_ms={ms:.3} ms_per_token={token_ms:.3} output_chars={}",
            index + 1,
            output.len()
        );
    }

    let mut sorted = per_token.clone();
    sorted.sort_by(|left, right| left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal));
    println!("median_ms_per_token={:.3}", sorted[sorted.len() / 2]);
    println!("dzeta_bench_end");
    Ok(())
}
