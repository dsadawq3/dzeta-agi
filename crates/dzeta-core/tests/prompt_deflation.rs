//! Port of `tests/prompt_deflation.cpp`: prompt-specific context must not
//! collapse every continuation onto the same generic phrasing. With
//! `dimension_interference = 0` the outputs share most of their vocabulary;
//! raising it to 0.25 must deflate that overlap by at least 0.20.

use std::collections::BTreeSet;

use dzeta_core::Field;

const CORPUS: [&str; 24] = [
    "common bright garden path everyone carefully follows the same beautiful pattern while the princess finds a hidden crown",
    "common bright garden path everyone carefully follows the same beautiful pattern while the robot repairs a silver sensor",
    "common bright garden path everyone carefully follows the same beautiful pattern while the assistant explains a safe medical warning",
    "common bright garden path everyone carefully follows the same beautiful pattern while the child learns fractions from colored blocks",
    "common bright garden path everyone carefully follows the same beautiful pattern while open intelligence shares transparent research notes",
    "common bright garden path everyone carefully follows the same beautiful pattern while a telescope tracks planets and comet dust",
    "common bright garden path everyone carefully follows the same beautiful pattern while a chef balances spices in a quiet kitchen",
    "common bright garden path everyone carefully follows the same beautiful pattern while a historian compares archives and treaties",
    "common bright garden path everyone carefully follows the same beautiful pattern while the robot calibrates motors and checks a battery",
    "common bright garden path everyone carefully follows the same beautiful pattern while the robot maps a hallway with sonar",
    "common bright garden path everyone carefully follows the same beautiful pattern while the assistant warns about allergies and dosage",
    "common bright garden path everyone carefully follows the same beautiful pattern while the assistant summarizes instructions for a patient",
    "common bright garden path everyone carefully follows the same beautiful pattern while the child solves fractions with patient practice",
    "common bright garden path everyone carefully follows the same beautiful pattern while the child reads a lesson about numbers",
    "common bright garden path everyone carefully follows the same beautiful pattern while open intelligence publishes reproducible code",
    "common bright garden path everyone carefully follows the same beautiful pattern while open intelligence audits safety claims",
    "common bright garden path everyone carefully follows the same beautiful pattern while a princess returns a crown to the village",
    "common bright garden path everyone carefully follows the same beautiful pattern while a castle guard unlocks a moonlit gate",
    "common bright garden path everyone carefully follows the same beautiful pattern while a telescope measures a distant orbit",
    "common bright garden path everyone carefully follows the same beautiful pattern while a comet leaves silver dust behind",
    "common bright garden path everyone carefully follows the same beautiful pattern while a chef prepares soup with careful spices",
    "common bright garden path everyone carefully follows the same beautiful pattern while a kitchen timer rings before dinner",
    "common bright garden path everyone carefully follows the same beautiful pattern while a historian restores maps from an archive",
    "common bright garden path everyone carefully follows the same beautiful pattern while treaties explain old borders and trade",
];

const PROMPTS: [&str; 5] = [
    "Once upon a time",
    "The little robot",
    "A safe assistant",
    "The child learned",
    "Open intelligence",
];

/// Lowercased alphanumeric runs longer than one character, as a set.
fn words(text: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for run in text.split(|ch: char| !ch.is_ascii_alphanumeric()) {
        if run.len() > 1 {
            out.insert(run.to_ascii_lowercase());
        }
    }
    out
}

fn pair_overlap(left: &BTreeSet<String>, right: &BTreeSet<String>) -> f64 {
    if left.is_empty() || right.is_empty() {
        return 0.0;
    }
    let shared = left.intersection(right).count();
    shared as f64 / left.len().min(right.len()) as f64
}

fn mean_overlap(outputs: &[String]) -> f64 {
    let token_sets: Vec<BTreeSet<String>> = outputs.iter().map(|output| words(output)).collect();
    let mut total = 0.0;
    let mut pairs = 0usize;
    for i in 0..token_sets.len() {
        for j in (i + 1)..token_sets.len() {
            total += pair_overlap(&token_sets[i], &token_sets[j]);
            pairs += 1;
        }
    }
    if pairs == 0 { 0.0 } else { total / pairs as f64 }
}

fn trained_field(dim_interference: f64) -> Field {
    let mut field = Field::new(8192, 768, 424242);
    field.set_generation_temperature(0.0);
    field.set_learning_rate(1.0);
    field.set_thread_count(4);
    field.set_parallel_min_dimensions(1);
    field.set_dimension_interference(dim_interference);
    for _ in 0..3 {
        for line in CORPUS {
            field.learn(line);
        }
    }
    field
}

fn outputs_for(field: &mut Field) -> Vec<String> {
    PROMPTS
        .iter()
        .map(|prompt| field.forward(prompt, 10))
        .collect()
}

#[test]
fn prompt_deflation() {
    let mut baseline = trained_field(0.0);
    let mut experimental = trained_field(0.25);

    let baseline_outputs = outputs_for(&mut baseline);
    let experimental_outputs = outputs_for(&mut experimental);
    let baseline_overlap = mean_overlap(&baseline_outputs);
    let experimental_overlap = mean_overlap(&experimental_outputs);

    assert!(
        baseline_overlap > 0.70,
        "baseline overlap = {baseline_overlap}, outputs = {baseline_outputs:?}"
    );
    assert!(
        experimental_overlap < baseline_overlap - 0.20,
        "experimental overlap = {experimental_overlap} did not deflate below {} (baseline = {baseline_overlap}), outputs = {experimental_outputs:?}",
        baseline_overlap - 0.20
    );
}
