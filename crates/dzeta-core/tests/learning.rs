//! Port of `tests/learning.cpp`: observation counting, monotone mean loss,
//! deterministic greedy generation, stochastic generation and contrastive
//! updates.

use dzeta_core::Field;

#[test]
fn learning() {
    let mut field = Field::new(4096, 64, 12345);
    field.set_generation_temperature(0.0);

    field.learn("alpha beta gamma delta");
    let observations_after_first = field.observation_count();
    let loss_after_first = field.mean_loss();

    for _ in 0..8 {
        field.learn("alpha beta gamma delta");
    }

    assert!(field.size() >= 4, "size = {}", field.size());
    assert!(
        field.observation_count() > observations_after_first,
        "observations did not grow: {} -> {}",
        observations_after_first,
        field.observation_count()
    );
    assert!(
        field.mean_loss().is_finite(),
        "mean loss is not finite: {}",
        field.mean_loss()
    );
    assert!(
        field.mean_loss() <= loss_after_first + 1.0e-9,
        "mean loss rose: {} -> {}",
        loss_after_first,
        field.mean_loss()
    );

    let deterministic = field.forward("alpha", 4);
    assert!(!deterministic.is_empty(), "greedy forward returned nothing");

    let mut stochastic = Field::new(4096, 64, 0);
    stochastic.set_generation_temperature(0.25);
    stochastic.learn("safe open intelligence helps people");
    stochastic.learn("safe open intelligence runs locally");
    assert!(
        stochastic.mean_loss() >= 0.0,
        "stochastic mean loss = {}",
        stochastic.mean_loss()
    );

    let mut contrastive = Field::new(4096, 64, 12345);
    contrastive.set_generation_temperature(0.0);
    for _ in 0..10 {
        contrastive.learn("red apple grows sweet fruit");
        contrastive.learn("blue ocean waves deep water");
        contrastive.learn("green forest grows quiet moss");
    }
    assert!(
        contrastive.contrastive_update_count() > 0,
        "no contrastive updates"
    );
    let red = contrastive.forward("red apple", 4);
    let blue = contrastive.forward("blue ocean", 4);
    assert_ne!(red, blue, "contrastive prompts produced the same output");
}
