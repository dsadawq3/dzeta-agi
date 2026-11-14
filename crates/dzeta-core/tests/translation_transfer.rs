//! Port of `tests/translation_transfer.cpp`: a continuation trained at several
//! line offsets must fire from a prompt that places the same marker context at
//! a novel offset, and the repeated n-gram must merge into one (or at most two)
//! context prototypes instead of one per offset.

use std::collections::{HashMap, HashSet};

use dzeta_core::Field;

const CORPUS: [&str; 6] = [
    "the silver comet streaks across the night sky over quiet hills",
    "children waved when the silver comet streaks across the night sky",
    "yesterday evening people near the tower saw the silver comet streaks across the night sky",
    "a historian compares archives and old treaties in the library",
    "the chef prepares warm soup with careful spices tonight",
    "a telescope tracks distant planets beyond the cold mountains",
];

fn split_words(text: &str) -> Vec<&str> {
    text.split_whitespace().collect()
}

fn count_hits(output: &str, targets: &HashSet<&str>) -> usize {
    split_words(output)
        .iter()
        .filter(|word| targets.contains(*word))
        .count()
}

fn check(interference: f64) {
    let mut field = Field::new(8192, 512, 20260726);
    field.set_generation_temperature(0.0);
    field.set_learning_rate(1.0);
    field.set_thread_count(4);
    field.set_parallel_min_dimensions(1);
    field.set_dimension_interference(interference);
    for _ in 0..3 {
        for line in CORPUS {
            field.learn(line);
        }
    }

    let targets: HashSet<&str> = ["across", "night", "sky"].into_iter().collect();

    // Marker at a trained offset.
    let trained = field.forward("the silver comet streaks", 8);
    let hits = count_hits(&trained, &targets);
    assert!(
        hits >= 2,
        "[interference {interference}] trained-offset hits = {hits}: {trained}"
    );

    // Marker at a NOVEL offset behind a novel prefix.
    let novel = field.forward("yesterday evening we watched the silver comet streaks", 8);
    let hits = count_hits(&novel, &targets);
    assert!(
        hits >= 2,
        "[interference {interference}] novel-offset hits = {hits}: {novel}"
    );

    // Sample-efficiency guarantee: 3 offsets x 3 passes of the same n-gram
    // context land in one (or at most two) prototypes, not one per offset.
    let mut found_across = false;
    for summary in field.token_summaries(0) {
        if summary.token == "across" {
            found_across = true;
            assert_eq!(
                summary.observations, 9,
                "[interference {interference}] 'across' observations = {}",
                summary.observations
            );
            assert!(
                summary.prototypes <= 2,
                "[interference {interference}] 'across' prototypes = {}",
                summary.prototypes
            );
        }
    }
    assert!(found_across, "[interference {interference}] no 'across' oscillator");

    // Long-generation guard: past all trained line lengths the output must stay
    // populated and lexically diverse.
    let long = field.forward("the silver comet streaks", 48);
    let words = split_words(&long);
    assert!(
        words.len() >= 40,
        "[interference {interference}] long generation produced {} words: {long}",
        words.len()
    );
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for word in &words {
        *counts.entry(*word).or_insert(0) += 1;
    }
    assert!(
        counts.len() >= 12,
        "[interference {interference}] long generation has {} distinct words: {long}",
        counts.len()
    );
}

#[test]
fn translation_transfer() {
    check(0.0);
    check(0.25);
}
