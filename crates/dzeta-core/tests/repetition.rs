//! Port of `tests/repetition.cpp`: long-generation loop control. Periodic
//! cycles and window-scale repetition stay bounded far past trained line
//! lengths, and long outputs are bit-identical across worker counts.

use std::collections::HashMap;

use dzeta_core::Field;

const CORPUS: [&str; 8] = [
    "the silver comet streaks across the night sky over quiet hills",
    "children waved when the silver comet streaks across the night sky",
    "a historian compares archives and old treaties in the library",
    "the chef prepares warm soup with careful spices tonight",
    "a telescope tracks distant planets beyond the cold mountains",
    "the child learns fractions from colored blocks after school",
    "open intelligence publishes reproducible code and safety notes",
    "a princess returns a hidden crown to the village gate",
];

fn split_words(text: &str) -> Vec<String> {
    text.split_whitespace().map(str::to_string).collect()
}

fn max_periodic_run(words: &[String], period: usize) -> usize {
    let mut best = 0usize;
    let mut run = 0usize;
    let mut index = 0usize;
    while index + period < words.len() {
        if words[index] == words[index + period] {
            run += 1;
            best = best.max(run);
        } else {
            run = 0;
        }
        index += 1;
    }
    best
}

fn max_window_occurrences(words: &[String]) -> usize {
    let mut worst = 0usize;
    for begin in 0..words.len() {
        let end = words.len().min(begin + 32);
        let mut counts: HashMap<&str, usize> = HashMap::new();
        for word in &words[begin..end] {
            if word.len() > 3 {
                let counter = counts.entry(word.as_str()).or_insert(0);
                *counter += 1;
                worst = worst.max(*counter);
            }
        }
    }
    worst
}

fn trained_field(interference: f64, threads: usize) -> Field {
    let mut field = Field::new(8192, 256, 1337);
    field.set_generation_temperature(0.0);
    field.set_learning_rate(1.0);
    field.set_thread_count(threads);
    field.set_parallel_min_dimensions(1);
    field.set_dimension_interference(interference);
    for _ in 0..3 {
        for line in CORPUS {
            field.learn(line);
        }
    }
    field
}

fn check(interference: f64) {
    let mut field = trained_field(interference, 4);
    let mut serial = trained_field(interference, 1);
    const PROMPTS: [&str; 3] = [
        "the silver comet streaks",
        "a historian compares",
        "open intelligence",
    ];
    for prompt in PROMPTS {
        let output = field.forward(prompt, 48);
        let words = split_words(&output);
        assert!(
            words.len() >= 32,
            "[interference {interference}] '{prompt}' produced {} words: {output}",
            words.len()
        );
        // (a) periodic cycles must stay bounded.
        let period2 = max_periodic_run(&words, 2);
        assert!(
            period2 <= 6,
            "[interference {interference}] '{prompt}' period-2 run = {period2}: {output}"
        );
        let period3 = max_periodic_run(&words, 3);
        assert!(
            period3 <= 9,
            "[interference {interference}] '{prompt}' period-3 run = {period3}: {output}"
        );
        // (b) no content word floods a 32-token window.
        let window = max_window_occurrences(&words);
        assert!(
            window <= 5,
            "[interference {interference}] '{prompt}' window repeat = {window}: {output}"
        );
        // (c) lexical diversity over the long output.
        let mut distinct: HashMap<&str, usize> = HashMap::new();
        for word in &words {
            *distinct.entry(word.as_str()).or_insert(0) += 1;
        }
        assert!(
            distinct.len() * 100 >= words.len() * 35,
            "[interference {interference}] '{prompt}' diversity = {}% over {} words: {output}",
            distinct.len() * 100 / words.len(),
            words.len()
        );
        // (d) long-generation determinism across worker counts.
        let serial_output = serial.forward(prompt, 48);
        assert_eq!(
            serial_output, output,
            "[interference {interference}] '{prompt}' differs across thread counts"
        );
    }
}

#[test]
fn repetition() {
    check(0.0);
    check(0.25);
}
