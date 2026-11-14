//! Port of `tests/persistence.cpp`: a full v2 round trip keeps the learned
//! state, the counters, the non-default scoring knobs and greedy output.

use std::fs;
use std::path::PathBuf;

use dzeta_core::Field;

/// Process-unique temp model file, removed when the test ends.
struct TempFile(PathBuf);

impl TempFile {
    fn new(name: &str) -> Self {
        TempFile(
            std::env::temp_dir().join(format!("dzeta_{name}_{}.bin", std::process::id())),
        )
    }

    fn path(&self) -> String {
        self.0.to_string_lossy().into_owned()
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[test]
fn persistence() {
    let mut field = Field::new(4096, 128, 12345);
    field.set_generation_temperature(0.0);
    field.set_dimension_interference(0.02);
    field.set_thread_count(2);
    field.set_parallel_min_dimensions(1);
    // Non-default scoring knobs must survive the round trip.
    field.set_contrast_beta(0.9);
    field.set_surprise_floor(0.4);

    for _ in 0..4 {
        field.learn("red apple grows sweet fruit beside a warm kitchen");
        field.learn("blue ocean waves carry a small boat home");
        field.learn("silver robot learns safe local tools");
    }

    let before_size = field.size();
    let before_observations = field.observation_count();
    let before = field.forward("red apple", 6);
    assert!(!before.is_empty(), "greedy forward returned nothing");

    let path = TempFile::new("persistence_test");
    field.save_model(&path.path(), false).expect("save model");

    let mut loaded = Field::new(128, 16, 999);
    loaded.load_model(&path.path()).expect("load model");
    loaded.set_generation_temperature(0.0);
    loaded.set_thread_count(2);
    loaded.set_parallel_min_dimensions(1);

    assert_eq!(loaded.size(), before_size, "oscillator count changed");
    assert_eq!(
        loaded.observation_count(),
        before_observations,
        "observation count changed"
    );
    assert!(
        loaded.dimension_interference() > 0.019,
        "dimension interference = {}",
        loaded.dimension_interference()
    );
    assert_eq!(
        loaded.contrast_beta(),
        field.contrast_beta(),
        "contrast beta changed"
    );
    assert_eq!(
        loaded.surprise_floor(),
        field.surprise_floor(),
        "surprise floor changed"
    );
    let after = loaded.forward("red apple", 6);
    assert_eq!(after, before, "greedy output changed across the round trip");
}
