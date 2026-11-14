//! Port of `tests/persistence_v3.cpp`: compact int16 max-abs persistence is
//! auto-detected on load, much smaller than v2, keeps greedy output, is stable
//! under re-quantization, and a corrupted scheme byte is rejected.

use std::fs::{self, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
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

    fn len(&self) -> u64 {
        fs::metadata(&self.0).expect("model metadata").len()
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[test]
fn persistence_v3() {
    let mut field = Field::new(4096, 128, 12345);
    field.set_generation_temperature(0.0);
    field.set_dimension_interference(0.02);
    field.set_thread_count(2);
    field.set_parallel_min_dimensions(1);

    for _ in 0..4 {
        field.learn("red apple grows sweet fruit beside a warm kitchen");
        field.learn("blue ocean waves carry a small boat home");
        field.learn("silver robot learns safe local tools");
    }

    let before = field.forward("red apple", 6);
    assert!(!before.is_empty(), "greedy forward returned nothing");

    let path_v2 = TempFile::new("persistence_v3_full");
    let path_v3 = TempFile::new("persistence_v3_compact");
    let path_v3b = TempFile::new("persistence_v3_requant");
    field.save_model(&path_v2.path(), false).expect("save v2");
    field.save_model(&path_v3.path(), true).expect("save v3");

    // Quantized vectors are int16 instead of 16-byte long doubles.
    let v2_len = path_v2.len();
    let v3_len = path_v3.len();
    assert!(
        v3_len * 3 < v2_len,
        "compact model is not small enough: v3 = {v3_len}, v2 = {v2_len}"
    );

    let mut loaded = Field::new(128, 16, 999);
    loaded.load_model(&path_v3.path()).expect("load v3");
    loaded.set_generation_temperature(0.0);
    loaded.set_thread_count(2);
    loaded.set_parallel_min_dimensions(1);
    assert_eq!(loaded.size(), field.size(), "oscillator count changed");
    assert_eq!(
        loaded.observation_count(),
        field.observation_count(),
        "observation count changed"
    );
    let after = loaded.forward("red apple", 6);
    assert_eq!(after, before, "greedy output changed across the v3 round trip");

    // Requantization is stable: compact save of an already-quantized field
    // reproduces the same greedy output.
    loaded.save_model(&path_v3b.path(), true).expect("save v3b");
    let mut requantized = Field::new(128, 16, 998);
    requantized.load_model(&path_v3b.path()).expect("load v3b");
    requantized.set_generation_temperature(0.0);
    requantized.set_thread_count(2);
    requantized.set_parallel_min_dimensions(1);
    let requantized_output = requantized.forward("red apple", 6);
    assert_eq!(
        requantized_output, before,
        "requantization changed the greedy output"
    );

    // Corrupting the scheme byte must be rejected loudly. Offset: uint64 magic
    // length + 15 magic bytes + uint32 version.
    {
        let mut corrupt = OpenOptions::new()
            .write(true)
            .open(&path_v3.0)
            .expect("open compact model for corruption");
        corrupt
            .seek(SeekFrom::Start(8 + 15 + 4))
            .expect("seek to scheme byte");
        corrupt.write_all(&[0xFF]).expect("write corrupt scheme byte");
        corrupt.flush().expect("flush corrupt byte");
    }
    let mut victim = Field::new(128, 16, 997);
    let outcome = victim.load_model(&path_v3.path());
    assert!(
        outcome.is_err(),
        "a corrupted quantization scheme loaded successfully"
    );
}
