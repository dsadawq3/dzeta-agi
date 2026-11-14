//! Port of `tests/parallel.cpp`: one and four workers train the same corpus
//! and must agree on every observable and on the generated text.

use dzeta_core::Field;

#[test]
fn parallel() {
    const CORPUS: [&str; 4] = [
        "red apple grows sweet fruit beside a warm kitchen",
        "blue ocean waves carry a small boat home",
        "green forest moss hides a quiet path",
        "silver robot learns safe local tools",
    ];

    let mut serial = Field::new(4096, 128, 12345);
    serial.set_generation_temperature(0.0);
    serial.set_thread_count(1);
    serial.set_parallel_min_dimensions(1);

    let mut parallel = Field::new(4096, 128, 12345);
    parallel.set_generation_temperature(0.0);
    parallel.set_thread_count(4);
    parallel.set_parallel_min_dimensions(1);

    for _ in 0..4 {
        for line in CORPUS {
            serial.learn(line);
            parallel.learn(line);
        }
    }

    assert_eq!(serial.size(), parallel.size(), "oscillator counts differ");
    assert_eq!(
        serial.observation_count(),
        parallel.observation_count(),
        "observation counts differ"
    );
    assert_eq!(
        serial.contrastive_update_count(),
        parallel.contrastive_update_count(),
        "contrastive update counts differ"
    );
    assert!(
        parallel.mean_loss().is_finite(),
        "parallel mean loss is not finite: {}",
        parallel.mean_loss()
    );
    assert_eq!(parallel.thread_count(), 4, "thread count was not kept");

    let serial_red = serial.forward("red apple", 6);
    let parallel_red = parallel.forward("red apple", 6);
    assert_eq!(serial_red, parallel_red, "1 vs 4 workers diverge on 'red apple'");

    let serial_robot = serial.forward("silver robot", 6);
    let parallel_robot = parallel.forward("silver robot", 6);
    assert_eq!(
        serial_robot, parallel_robot,
        "1 vs 4 workers diverge on 'silver robot'"
    );
}
