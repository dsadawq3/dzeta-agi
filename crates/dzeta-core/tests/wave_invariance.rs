//! Port of `tests/wave_invariance.cpp`: pure-kernel invariance properties of
//! the multi-scale context waves (shift, order, horizon, insertion, unrelated,
//! purity). Thresholds carry the same margins as the reference.

use dzeta_core::field_state::{field_cosine_similarity, field_impulse_signature};

const WIDTH: usize = 64;

fn sig(text: &str) -> Vec<f64> {
    field_impulse_signature(text, WIDTH)
}

#[test]
fn wave_invariance() {
    // (a) Shift transfer: the same recent context at a different absolute
    // offset must stay strongly correlated.
    let shift = field_cosine_similarity(
        &sig("silver comet streaks across night"),
        &sig("yesterday we watched the silver comet streaks across night"),
    );
    assert!(shift > 0.85, "shift similarity = {shift}");

    // (b) Order sensitivity: a reversed window must be measurably farther than
    // a shifted copy of the same window.
    let order = field_cosine_similarity(
        &sig("alpha beta gamma delta"),
        &sig("delta gamma beta alpha"),
    );
    assert!(
        order < shift - 0.10,
        "order similarity = {order}, shift = {shift}"
    );

    // (c) Horizon decay: context older than the slow horizon must stop
    // influencing the signature.
    let mut filler = String::new();
    for i in 0..60 {
        filler.push_str(&format!("filler{i} "));
    }
    let horizon = field_cosine_similarity(
        &sig(&format!(
            "apple banana cherry {filler}quiet fox jumps over rivers"
        )),
        &sig(&format!(
            "table window chair {filler}quiet fox jumps over rivers"
        )),
    );
    assert!(horizon > 0.95, "horizon similarity = {horizon}");

    // (d) One-token insertion degrades gracefully, not catastrophically.
    let insertion = field_cosine_similarity(
        &sig("the quiet fox jumps over rivers"),
        &sig("the very quiet fox jumps over rivers"),
    );
    assert!(insertion > 0.90, "insertion similarity = {insertion}");

    // (e) Unrelated text stays well separated.
    let unrelated = field_cosine_similarity(
        &sig("silver comet streaks across night"),
        &sig("historian compares archives treaties maps"),
    );
    assert!(unrelated < 0.35, "unrelated similarity = {unrelated}");

    // (f) The kernel is a pure function: bitwise deterministic.
    assert!(
        sig("the little robot started walking") == sig("the little robot started walking"),
        "signature is not a pure function"
    );
}
