//! Opt-in phase timing for `forward()`.
//!
//! Enabled by setting `DZETA_PROFILE=1`; costs two `Instant::now()` calls per
//! lap and nothing else. Totals are per `forward()` call, so a run of N tokens
//! reports the cost of all N steps (divide by N when comparing).
//!
//! Kept in the library rather than the CLI because the hot sections are private
//! to `field::generate`; without this there is no way to tell which phase owns
//! the milliseconds.

use std::time::Instant;

pub struct Profile {
    enabled: bool,
    totals: Vec<(&'static str, f64)>,
    started: Instant,
}

impl Profile {
    pub fn new() -> Self {
        Profile {
            enabled: std::env::var_os("DZETA_PROFILE").is_some(),
            totals: Vec::new(),
            started: Instant::now(),
        }
    }

    /// Closes the lap `label` and returns the instant the next lap starts at.
    pub fn lap(&mut self, label: &'static str, since: Instant) -> Instant {
        if self.enabled {
            let milliseconds = since.elapsed().as_secs_f64() * 1000.0;
            match self.totals.iter_mut().find(|(name, _)| *name == label) {
                Some(entry) => entry.1 += milliseconds,
                None => self.totals.push((label, milliseconds)),
            }
        }
        Instant::now()
    }

    pub fn report(&self, tokens: usize, characters: usize) {
        if !self.enabled {
            return;
        }
        let total = self.started.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "profile forward tokens={tokens} chars={characters} total_ms={total:.3} ms_per_token={:.3}",
            if tokens == 0 { 0.0 } else { total / tokens as f64 }
        );
        for (label, milliseconds) in &self.totals {
            eprintln!(
                "  {label}: {milliseconds:.3} ms ({:.3} ms/token)",
                if tokens == 0 { 0.0 } else { milliseconds / tokens as f64 }
            );
        }
    }
}
