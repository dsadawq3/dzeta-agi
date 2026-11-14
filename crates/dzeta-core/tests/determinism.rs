//! Port of `tests/determinism.cpp`: sampled generation is reproducible from
//! the constructor seed and bit-identical across worker counts, and saving the
//! same state twice produces byte-identical files.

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

const CORPUS: [&str; 4] = [
    "red apple grows sweet fruit beside a warm kitchen",
    "blue ocean waves carry a small boat home",
    "green forest moss hides a quiet path",
    "silver robot learns safe local tools",
];

fn trained_field(threads: usize) -> Field {
    let mut field = Field::new(4096, 128, 777);
    field.set_generation_temperature(0.30);
    field.set_thread_count(threads);
    field.set_parallel_min_dimensions(1);
    for _ in 0..3 {
        for line in CORPUS {
            field.learn(line);
        }
    }
    field
}

fn first_mismatch(left: &[u8], right: &[u8]) -> Option<usize> {
    let shorter = left.len().min(right.len());
    for index in 0..shorter {
        if left[index] != right[index] {
            return Some(index);
        }
    }
    if left.len() == right.len() {
        None
    } else {
        Some(shorter)
    }
}

#[test]
fn determinism() {
    // Sampled generation (temperature > 0) must be reproducible from the
    // constructor seed, and bit-identical across thread counts.
    let mut serial = trained_field(1);
    let mut parallel = trained_field(4);

    let first_serial = serial.forward("silver robot", 8);
    let first_parallel = parallel.forward("silver robot", 8);
    assert!(!first_serial.is_empty(), "sampled forward returned nothing");
    assert_eq!(
        first_serial, first_parallel,
        "sampled generation differs across thread counts"
    );

    // The seeded stream continues identically on the next call too.
    let second_serial = serial.forward("red apple", 8);
    let second_parallel = parallel.forward("red apple", 8);
    assert_eq!(
        second_serial, second_parallel,
        "second sampled call differs across thread counts"
    );

    // Saving the same state twice must produce byte-identical files.
    let path_a = TempFile::new("determinism_a");
    let path_b = TempFile::new("determinism_b");
    serial.save_model(&path_a.path(), false).expect("save a");
    serial.save_model(&path_b.path(), false).expect("save b");

    let bytes_a = fs::read(path_a.0.as_path()).expect("read a");
    let bytes_b = fs::read(path_b.0.as_path()).expect("read b");
    assert_eq!(bytes_a.len(), bytes_b.len(), "saved file sizes differ");
    match first_mismatch(&bytes_a, &bytes_b) {
        None => {}
        Some(offset) => panic!(
            "saved files differ at offset {offset}: {:?} vs {:?}",
            bytes_a.get(offset),
            bytes_b.get(offset)
        ),
    }
}
