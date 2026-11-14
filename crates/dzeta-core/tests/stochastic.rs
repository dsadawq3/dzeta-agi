//! Port of `tests/stochastic.cpp`: `update_probability = 0` registers
//! oscillators without training them, and switching it back on resumes
//! training.

use dzeta_core::Field;

#[test]
fn stochastic() {
    let mut field = Field::new(4096, 128, 0);
    field.set_update_probability(0.0);
    field.set_update_noise(0.01);
    field.set_random_init_scale(0.01);

    field.learn("silver robot learns safe local tools beside a quiet child");

    assert!(field.size() > 0, "field stayed empty");
    assert_eq!(field.observation_count(), 0, "observations were trained");
    assert_eq!(
        field.contrastive_update_count(),
        0,
        "contrastive updates ran"
    );

    field.set_update_probability(1.0);
    field.learn("silver robot learns safe local tools beside a quiet child");

    assert!(
        field.observation_count() > 0,
        "training did not resume: {}",
        field.observation_count()
    );
}
